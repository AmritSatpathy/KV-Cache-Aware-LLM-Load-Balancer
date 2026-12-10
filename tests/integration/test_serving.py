import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import pytest

pytest.importorskip("fastapi")

import anyio.lowlevel
from anyio import Event, create_task_group, fail_after, sleep, sleep_forever
from fastapi import FastAPI
from httpx import (
    ASGITransport,
    AsyncBaseTransport,
    AsyncByteStream,
    AsyncClient,
    MockTransport,
    ReadError,
    ReadTimeout,
    Request,
    Response,
)
from prometheus_client.parser import text_string_to_metric_families
from starlette.types import Message, Scope

from kv_router.routing import PolicyName
from kv_router.serving.gateway import create_app
from kv_router.serving.mock import create_mock_app
from kv_router.serving.models import CHAT_PATH, ServingConfig, WorkerRegistration

_CHAT = {"model": "mock", "messages": [{"role": "user", "content": "hello"}]}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def registration(name: str) -> WorkerRegistration:
    return WorkerRegistration(
        worker_id=name, base_url=f"http://{name}", max_in_flight=1
    )


@asynccontextmanager
async def gateway(
    transport: AsyncBaseTransport,
    *workers: str,
    policy: PolicyName = PolicyName.LEAST_OUTSTANDING,
    admin_token: str | None = None,
    nonstream_retries: int = 0,
) -> AsyncIterator[tuple[FastAPI, AsyncClient]]:
    app = create_app(
        ServingConfig(
            workers=tuple(registration(key) for key in workers),
            policy=policy,
            health_interval_s=0.02,
            health_timeout_s=0.1,
            nonstream_retries=nonstream_retries,
        ),
        transport=transport,
        admin_token=admin_token,
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app), base_url="http://gateway"
        ) as client,
    ):
        yield app, client


async def wait_for_worker(
    client: AsyncClient, name: str, criterion: Callable[[dict], bool]
) -> None:
    with fail_after(2):
        while True:
            states = (await client.get("/workers")).json()
            if any(criterion(state) for state in states if state["worker_id"] == name):
                return
            await sleep(0.005)


async def metric(client: AsyncClient, name: str, **labels: str) -> float:
    response = await client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    samples = [
        sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == name and sample.labels == labels
    ]
    assert len(samples) == 1
    return samples[0]


@pytest.mark.anyio
async def test_registration_health_changes_round_robin_and_openai_shape() -> None:
    a, b = create_mock_app("a", token_delay_s=0), create_mock_app("b", token_delay_s=0)
    backends = {"a": ASGITransport(app=a), "b": ASGITransport(app=b)}

    async def upstream(request: Request) -> Response:
        return await backends[request.url.host].handle_async_request(request)

    async with gateway(
        MockTransport(upstream),
        "a",
        policy=PolicyName.ROUND_ROBIN,
        admin_token="test-key",
    ) as (_, client):
        assert (await client.get("/health")).json() == {"status": "ok"}
        worker = registration("b").model_dump(mode="json")
        assert (await client.post("/workers", json=worker)).status_code == 403
        headers = {"X-KV-Router-Admin-Token": "test-key"}
        assert (
            await client.post("/workers", json=worker, headers=headers)
        ).status_code == 201
        assert (
            await client.post("/workers", json=worker, headers=headers)
        ).status_code == 409
        await wait_for_worker(client, "b", lambda status: status["healthy"])

        routed = []
        for _ in range(4):
            response = await client.post(
                CHAT_PATH, json={**_CHAT, "max_completion_tokens": 2}
            )
            assert response.status_code == 200
            routed.append(response.headers["x-kv-router-worker"])
            body = response.json()
            assert body["object"] == "chat.completion"
            assert body["choices"][0]["message"] == {
                "role": "assistant",
                "content": "Mock reply",
            }
            assert body["choices"][0]["finish_reason"] == "length"
            assert body["usage"]["completion_tokens"] == 2
        assert routed == ["a", "b", "a", "b"]
        streamed = await client.post(
            CHAT_PATH, json={**_CHAT, "stream": True, "max_tokens": 2}
        )
        assert streamed.headers["content-type"] == "text/event-stream"
        events = [
            line.removeprefix("data: ")
            for line in streamed.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1] == "[DONE]"
        choices = [json.loads(event)["choices"][0] for event in events[:-1]]
        assert choices[0]["delta"] == {"role": "assistant"}
        assert [item["delta"].get("content") for item in choices[1:-1]] == [
            "Mock",
            " reply",
        ]
        assert choices[-1]["finish_reason"] == "length"
        assert await metric(client, "kv_router_requests_total", outcome="success") == 5
        assert await metric(client, "kv_router_worker_in_flight", worker="b") == 0

        a.state.healthy = False
        await wait_for_worker(client, "a", lambda status: not status["healthy"])
        assert await metric(client, "kv_router_worker_healthy", worker="a") == 0
        assert (await client.post(CHAT_PATH, json=_CHAT)).headers[
            "x-kv-router-worker"
        ] == "b"
        b.state.healthy = False
        await wait_for_worker(client, "b", lambda status: not status["healthy"])
        unavailable = await client.post(CHAT_PATH, json=_CHAT)
        assert (
            unavailable.status_code == 503
            and unavailable.json()["error"]["code"] == "unavailable"
        )
        a.state.healthy = True
        await wait_for_worker(client, "a", lambda status: status["healthy"])
        assert (await client.post(CHAT_PATH, json=_CHAT)).headers[
            "x-kv-router-worker"
        ] == "a"


@pytest.mark.anyio
async def test_concurrent_admission_has_no_overbooking() -> None:
    entered = {name: Event() for name in ("a", "b")}
    release = Event()
    backends = {
        name: ASGITransport(app=create_mock_app(name, token_delay_s=0))
        for name in entered
    }

    async def upstream(request: Request) -> Response:
        if request.url.path == CHAT_PATH:
            entered[request.url.host].set()
            await release.wait()
        return await backends[request.url.host].handle_async_request(request)

    async with gateway(MockTransport(upstream), "a", "b") as (_, client):
        outcomes = []

        async def request_chat() -> None:
            outcomes.append(await client.post(CHAT_PATH, json=_CHAT))

        with fail_after(2):
            async with create_task_group() as group:
                group.start_soon(request_chat)
                await entered["a"].wait()
                group.start_soon(request_chat)
                await entered["b"].wait()
                saturated = await client.post(CHAT_PATH, json=_CHAT)
                assert saturated.status_code == 429
                for name in entered:
                    assert (
                        await metric(client, "kv_router_worker_in_flight", worker=name)
                        == 1
                    )
                release.set()
        assert {result.headers["x-kv-router-worker"] for result in outcomes} == {
            "a",
            "b",
        }
        assert all(result.status_code == 200 for result in outcomes)
        for name in entered:
            assert await metric(client, "kv_router_worker_in_flight", worker=name) == 0


class ASGIChat:
    """Expose ASGI response events and a controllable client disconnect."""

    def __init__(self, *, streaming: bool) -> None:
        self.payload = json.dumps({**_CHAT, "stream": streaming}).encode()
        self.disconnected = Event()
        self.first_chunk = Event()
        self.finished = Event()
        self.messages: list[Message] = []
        self.body_sent = False

    async def receive(self) -> Message:
        if not self.body_sent:
            self.body_sent = True
            return {"type": "http.request", "body": self.payload, "more_body": False}
        await self.disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: Message) -> None:
        self.messages.append(message)
        if message.get("body"):
            self.first_chunk.set()

    async def run(self, app: FastAPI) -> None:
        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": CHAT_PATH,
            "root_path": "",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        try:
            await app(scope, self.receive, self.send)
        finally:
            self.finished.set()

    @property
    def content(self) -> bytes:
        return b"".join(item.get("body", b"") for item in self.messages)


class ControlledStream(AsyncByteStream):
    def __init__(self, failure: bool) -> None:
        self.proceed = Event()
        self.closed = Event()
        self.failure = failure

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'data: {"choices":[]}\n\n'
        await self.proceed.wait()
        if self.failure:
            raise ReadError("worker stopped")
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        await anyio.lowlevel.checkpoint()
        self.closed.set()


@pytest.mark.anyio
@pytest.mark.parametrize("outcome", ["success", "cancelled", "upstream_error"])
async def test_stream_forwards_before_completion_and_closes_upstream(
    outcome: str,
) -> None:
    stream = ControlledStream(failure=outcome == "upstream_error")
    attempted = []

    def upstream(request: Request) -> Response:
        if request.url.path == "/health":
            return Response(200)
        attempted.append(request.url.host)
        assert request.url.host == "a"
        return Response(
            200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            stream=stream,
        )

    async with gateway(MockTransport(upstream), "a", "b", nonstream_retries=2) as (
        app,
        client,
    ):
        await wait_for_worker(client, "a", lambda status: status["healthy"])
        await wait_for_worker(client, "b", lambda status: status["healthy"])
        call = ASGIChat(streaming=True)
        with fail_after(2):
            async with create_task_group() as group:
                group.start_soon(call.run, app)
                await call.first_chunk.wait()
                assert call.messages[0]["status"] == 200
                assert b"[DONE]" not in call.content
                assert not call.finished.is_set()
                assert (
                    await metric(client, "kv_router_worker_in_flight", worker="a") == 1
                )
                if outcome == "cancelled":
                    call.disconnected.set()
                else:
                    stream.proceed.set()
                await call.finished.wait()
        assert stream.closed.is_set()
        assert (b"[DONE]" in call.content) == (outcome == "success")
        assert await metric(client, "kv_router_worker_in_flight", worker="a") == 0
        assert await metric(client, "kv_router_requests_total", outcome=outcome) == 1
        assert attempted == ["a"]
        assert await metric(client, "kv_router_retries_total") == 0


@pytest.mark.anyio
async def test_disconnect_reported_by_asgi_send_releases_the_stream() -> None:
    stream = ControlledStream(failure=False)

    class ClosedConnection(ASGIChat):
        async def send(self, message: Message) -> None:
            if message.get("body"):
                raise BrokenPipeError("peer disconnected before send")
            await super().send(message)

    def upstream(request: Request) -> Response:
        if request.url.path == "/health":
            return Response(200)
        return Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=stream
        )

    async with gateway(MockTransport(upstream), "a") as (app, client):
        with fail_after(2):
            await ClosedConnection(streaming=True).run(app)
        assert stream.closed.is_set()
        assert await metric(client, "kv_router_worker_in_flight", worker="a") == 0
        assert (
            await metric(client, "kv_router_requests_total", outcome="cancelled") == 1
        )


@pytest.mark.anyio
@pytest.mark.parametrize("streaming", [False, True])
async def test_disconnect_before_headers_cancels_the_upstream_request(
    streaming: bool,
) -> None:
    entered = Event()
    cancelled = Event()

    async def upstream(request: Request) -> Response:
        if request.url.path == "/health":
            return Response(200)
        entered.set()
        try:
            await sleep_forever()
        finally:
            cancelled.set()

    async with gateway(MockTransport(upstream), "a") as (app, client):
        call = ASGIChat(streaming=streaming)
        with fail_after(2):
            async with create_task_group() as group:
                group.start_soon(call.run, app)
                await entered.wait()
                call.disconnected.set()
                await call.finished.wait()
        assert cancelled.is_set()
        assert call.messages == []
        assert await metric(client, "kv_router_worker_in_flight", worker="a") == 0
        assert (
            await metric(client, "kv_router_requests_total", outcome="cancelled") == 1
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "outcome"),
    [(502, "upstream_error"), (504, "upstream_timeout")],
)
async def test_upstream_failures_before_response_release_admission(
    status: int, outcome: str
) -> None:
    def upstream(request: Request) -> Response:
        if request.url.path == "/health":
            return Response(200)
        if status == 504:
            raise ReadTimeout("worker timed out")
        return Response(500, json={"private": "worker details"})

    async with gateway(MockTransport(upstream), "a") as (_, client):
        response = await client.post(CHAT_PATH, json=_CHAT)
        assert response.status_code == status
        assert response.json()["error"]["code"] == outcome
        assert "private" not in response.text
        assert await metric(client, "kv_router_worker_in_flight", worker="a") == 0
        assert await metric(client, "kv_router_requests_total", outcome=outcome) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("streaming", "status", "workers", "expected_status", "outcome", "attempts"),
    [
        (False, 500, ("a", "b"), 200, "success", ["a", "b"]),
        (False, 504, ("a", "b"), 200, "success", ["a", "b"]),
        (False, 504, ("a",), 504, "upstream_timeout", ["a"]),
        (False, 400, ("a", "b"), 400, "upstream_rejected", ["a"]),
        (True, 504, ("a", "b"), 504, "upstream_timeout", ["a"]),
    ],
)
async def test_retry_only_when_nonstreaming_and_another_worker_is_available(
    streaming: bool,
    status: int,
    workers: tuple[str, ...],
    expected_status: int,
    outcome: str,
    attempts: list[str],
) -> None:
    attempted = []

    def upstream(request: Request) -> Response:
        if request.url.path == "/health":
            return Response(200)
        attempted.append(request.url.host)
        if request.url.host == "b":
            return Response(200, json={"choices": []})
        if status == 504:
            raise ReadTimeout("worker timed out")
        return Response(status, json={"error": {"message": "worker rejected request"}})

    async with gateway(MockTransport(upstream), *workers, nonstream_retries=2) as (
        _,
        client,
    ):
        for worker in workers:
            await wait_for_worker(client, worker, lambda status: status["healthy"])
        response = await client.post(CHAT_PATH, json={**_CHAT, "stream": streaming})
        assert response.status_code == expected_status
        assert attempted == attempts
        if expected_status == 200:
            assert response.json() == {"choices": []}
            assert response.headers["x-kv-router-worker"] == "b"
        assert await metric(client, "kv_router_retries_total") == len(attempts) - 1
        assert await metric(client, "kv_router_requests_total", outcome=outcome) == 1
        for worker in workers:
            assert (
                await metric(client, "kv_router_worker_in_flight", worker=worker) == 0
            )


@pytest.mark.anyio
@pytest.mark.parametrize("retry_budget", [0, 1, 2])
async def test_nonstream_retry_budget_applies_to_interrupted_response_bodies(
    retry_budget: int,
) -> None:
    attempted = []
    body = ControlledStream(failure=True)
    body.proceed.set()

    def upstream(request: Request) -> Response:
        if request.url.path == "/health":
            return Response(200)
        attempted.append(request.url.host)
        if request.url.host == "a":
            return Response(
                200, headers={"Content-Type": "application/json"}, stream=body
            )
        if request.url.host == "b":
            return Response(500)
        return Response(200, json={"choices": []})

    async with gateway(
        MockTransport(upstream), "a", "b", "c", nonstream_retries=retry_budget
    ) as (_, client):
        for worker in ("a", "b", "c"):
            await wait_for_worker(client, worker, lambda status: status["healthy"])
        response = await client.post(CHAT_PATH, json=_CHAT)
        assert attempted == list("abc"[: retry_budget + 1])
        assert body.closed.is_set()
        assert response.status_code == (200 if retry_budget == 2 else 502)
        assert response.headers.get("x-kv-router-worker") == (
            "c" if retry_budget == 2 else None
        )
        assert await metric(client, "kv_router_retries_total") == retry_budget
        for worker in ("a", "b", "c"):
            assert (
                await metric(client, "kv_router_worker_in_flight", worker=worker) == 0
            )
