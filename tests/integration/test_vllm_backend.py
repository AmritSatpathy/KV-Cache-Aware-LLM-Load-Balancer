import json

import pytest

pytest.importorskip("fastapi")

from anyio import fail_after, sleep
from httpx import ASGITransport, AsyncClient, MockTransport, Request, Response

from kv_router.serving.gateway import create_app
from kv_router.serving.models import CHAT_PATH, ServingConfig, WorkerRegistration

MODEL = "served-model"
PUBLIC_MODEL = "local-chat"
CHAT = {"model": PUBLIC_MODEL, "messages": [{"role": "user", "content": "Hello"}]}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def worker(*, api_key_env: str | None = None) -> WorkerRegistration:
    return WorkerRegistration.model_validate(
        {
            "worker_id": "external",
            "base_url": "http://vllm",
            "backend": "vllm",
            "model": PUBLIC_MODEL,
            "upstream_model": MODEL,
            "api_key_env": api_key_env,
        }
    )


@pytest.mark.anyio
@pytest.mark.parametrize("authenticated", [False, True])
async def test_vllm_chat_contract_for_model_alias_and_credentials(
    authenticated: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_key = "Bearer test-vllm-key" if authenticated else None
    monkeypatch.setenv("KV_ROUTER_TEST_VLLM_API_KEY", "test-vllm-key")
    record: list[Request] = []

    def vllm(request: Request) -> Response:
        record.append(request)
        assert request.url.host == "vllm"
        if request.url.path == "/health":
            assert request.headers.get("authorization") is None
            return Response(200)
        assert request.headers.get("authorization") == expected_key
        if request.url.path == "/v1/models":
            return Response(200, json={"object": "list", "data": [{"id": MODEL}]})
        assert request.method == "POST" and request.url.path == CHAT_PATH
        chat = json.loads(request.content)
        assert chat["model"] == MODEL and chat["messages"] == CHAT["messages"]
        assert chat["max_completion_tokens"] == 4
        if chat["stream"]:
            assert request.headers["accept"] == "text/event-stream"
            frame = json.dumps(
                {"model": MODEL, "choices": [{"delta": {"content": "Hello"}}]}
            )
            return Response(
                200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
                content=f"data: {frame}\n\ndata: [DONE]\n\n",
            )
        assert request.headers["accept"] == "application/json"
        return Response(
            200,
            json={
                "object": "chat.completion",
                "model": MODEL,
                "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 1,
                    "total_tokens": 8,
                },
            },
        )

    registration = worker(
        api_key_env="KV_ROUTER_TEST_VLLM_API_KEY" if authenticated else None
    )
    app = create_app(
        ServingConfig(workers=(registration,)), transport=MockTransport(vllm)
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://gateway",
        ) as client,
    ):
        assert (await client.get("/workers")).json()[0]["healthy"]
        headers = {"Authorization": "Bearer incoming-frontend-token"}
        result = await client.post(
            CHAT_PATH, json={**CHAT, "max_completion_tokens": 4}, headers=headers
        )
        assert (
            result.status_code == 200
            and result.headers["x-kv-router-worker"] == "external"
        )
        assert result.json()["model"] == MODEL
        streamed = await client.post(
            CHAT_PATH,
            json={**CHAT, "max_completion_tokens": 4, "stream": True},
            headers=headers,
        )
        assert streamed.status_code == 200 and "data: [DONE]" in streamed.text
        assert streamed.headers["content-type"] == "text/event-stream"
        assert (await client.get("/workers")).json()[0]["in_flight"] == 0
        assert (
            await client.post(CHAT_PATH, json={**CHAT, "model": MODEL})
        ).status_code == 404
    assert [request.url.path for request in record][:2] == ["/health", "/v1/models"]


@pytest.mark.anyio
@pytest.mark.parametrize("unavailable", ["different-model", "bad-list", "unauthorized"])
async def test_vllm_readiness_requires_the_served_model_and_recovers(
    unavailable: str,
) -> None:
    advertised = False

    def vllm(request: Request) -> Response:
        if request.url.path == "/health":
            return Response(200)
        assert request.url.path == "/v1/models"
        if advertised:
            return Response(200, json={"data": [{"id": MODEL}]})
        if unavailable == "unauthorized":
            return Response(401)
        if unavailable == "bad-list":
            return Response(200, content=b"invalid document")
        return Response(200, json={"data": [{"id": "another-model"}]})

    app = create_app(
        ServingConfig(workers=(worker(),), health_interval_s=0.01),
        transport=MockTransport(vllm),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://gateway",
        ) as client,
    ):
        assert (await client.post(CHAT_PATH, json=CHAT)).status_code == 503
        advertised = True
        with fail_after(1):
            while not (await client.get("/workers")).json()[0]["healthy"]:
                await sleep(0.005)


@pytest.mark.anyio
async def test_registration_cannot_read_gateway_environment_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KV_ROUTER_TEST_VLLM_API_KEY", "test-vllm-key")

    def no_upstream(_request: Request) -> Response:
        pytest.fail("a rejected registration must not be probed")

    app = create_app(
        ServingConfig(health_interval_s=0.01),
        admin_token="test-admin",
        transport=MockTransport(no_upstream),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://gateway",
        ) as client,
    ):
        response = await client.post(
            "/workers",
            headers={"X-KV-Router-Admin-Token": "test-admin"},
            json=worker(api_key_env="KV_ROUTER_TEST_VLLM_API_KEY").model_dump(
                mode="json"
            ),
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "worker_credentials_static_only"
        assert (await client.get("/workers")).json() == []


def test_configured_bearer_key_is_required_at_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = "KV_ROUTER_TEST_VLLM_API_KEY"
    monkeypatch.delenv(env, raising=False)
    with pytest.raises(ValueError, match=env):
        create_app(ServingConfig(workers=(worker(api_key_env=env),)))
