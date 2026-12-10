"""ASGI response that owns admission and upstream cleanup for the whole request."""

import logging
from dataclasses import dataclass
from time import monotonic

from anyio import CancelScope, create_task_group
from fastapi.responses import JSONResponse, Response
from httpx import AsyncClient, HTTPError, RemoteProtocolError, TimeoutException
from httpx import Response as UpstreamResponse
from starlette.types import Receive, Scope, Send

from ..routing import RoutingRequest
from .metrics import ServingMetrics
from .models import ChatRequest
from .registry import AdmissionError, Reservation, WorkerRegistry

_LOGGER = logging.getLogger(__name__)


def error_response(status: int, code: str, message: str) -> JSONResponse:
    if status == 429:
        error_type = "rate_limit_error"
    elif status >= 500:
        error_type = "server_error"
    else:
        error_type = "invalid_request_error"
    return JSONResponse(
        {"error": {"message": message, "type": error_type, "code": code}},
        status_code=status,
    )


async def _cancel_on_disconnect(receive: Receive, cancel_scope: CancelScope) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass
    cancel_scope.cancel()


@dataclass(frozen=True, slots=True)
class _UpstreamFailure:
    started: bool
    timed_out: bool

    @property
    def outcome(self) -> str:
        return "upstream_timeout" if self.timed_out else "upstream_error"

    def response(self) -> JSONResponse:
        return error_response(
            504 if self.timed_out else 502,
            self.outcome,
            "Worker timed out." if self.timed_out else "Worker response failed.",
        )


class ForwardedChat(Response):
    """Use one ASGI lifetime for admission, forwarding and disconnect handling."""

    def __init__(
        self,
        client: AsyncClient,
        registry: WorkerRegistry,
        metrics: ServingMetrics,
        chat: ChatRequest,
        routing_request: RoutingRequest,
        *,
        nonstream_retries: int = 0,
    ) -> None:
        super().__init__()
        self.client = client
        self.registry = registry
        self.metrics = metrics
        self.chat = chat
        self.routing_request = routing_request
        self.nonstream_retries = nonstream_retries

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with create_task_group() as group:
            group.start_soon(_cancel_on_disconnect, receive, group.cancel_scope)
            try:
                await self._relay(scope, receive, send)
            except OSError:
                # HTTP ASGI servers may raise when send races with disconnect.
                pass
            finally:
                group.cancel_scope.cancel()

    async def _relay(self, scope: Scope, receive: Receive, send: Send) -> None:
        opened_at = monotonic()
        outcome = "cancelled"
        attempted: set[str] = set()
        failure: _UpstreamFailure | None = None
        attempts = 1 if self.chat.stream else 1 + self.nonstream_retries
        try:
            for _ in range(attempts):
                try:
                    reservation = self.registry.reserve(
                        self.chat.model, self.routing_request, exclude=attempted
                    )
                except AdmissionError as exc:
                    if failure is not None:
                        break
                    outcome = exc.code
                    await error_response(exc.status, outcome, str(exc))(
                        scope, receive, send
                    )
                    return

                if attempted:
                    self.metrics.retries.inc()
                attempted.add(reservation.worker.worker_id)
                outcome = "cancelled"
                try:
                    result = await self._attempt(reservation, scope, receive, send)
                finally:
                    self.registry.release(reservation)
                if isinstance(result, str):
                    outcome = result
                    return
                outcome = result.outcome
                if result.started:
                    await send(
                        {"type": "http.response.body", "body": b"", "more_body": False}
                    )
                    return
                failure = result

            assert failure is not None
            await failure.response()(scope, receive, send)
        finally:
            self.metrics.requests.labels(outcome).inc()
            if attempted:
                self.metrics.duration.labels(outcome).observe(monotonic() - opened_at)

    async def _attempt(
        self, reservation: Reservation, scope: Scope, receive: Receive, send: Send
    ) -> str | _UpstreamFailure:
        started = False
        upstream: UpstreamResponse | None = None
        worker_id = reservation.worker.worker_id
        try:
            request = reservation.backend.build_chat_request(self.client, self.chat)
            upstream = await self.client.send(request, stream=True)
            client_error = upstream.is_client_error
            streaming = self.chat.stream and upstream.is_success
            expected = "text/event-stream" if streaming else "application/json"
            media_type = (
                upstream.headers.get("content-type", "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            if not (client_error or upstream.is_success) or media_type != expected:
                raise RemoteProtocolError("unexpected worker status or response type")

            if streaming:
                await send(
                    {
                        "type": "http.response.start",
                        "status": upstream.status_code,
                        "headers": [
                            (b"content-type", b"text/event-stream"),
                            (b"cache-control", b"no-cache"),
                            (b"x-kv-router-worker", worker_id.encode("ascii")),
                        ],
                    }
                )
                started = True
                async for chunk in upstream.aiter_bytes():
                    await send(
                        {"type": "http.response.body", "body": chunk, "more_body": True}
                    )
                await send(
                    {"type": "http.response.body", "body": b"", "more_body": False}
                )
            else:
                body = await upstream.aread()
                response = Response(
                    body,
                    status_code=upstream.status_code,
                    media_type=expected,
                    headers={"X-KV-Router-Worker": worker_id},
                )
                await response(scope, receive, send)
            return "upstream_rejected" if client_error else "success"
        except HTTPError as exc:
            return _UpstreamFailure(
                started=started, timed_out=isinstance(exc, TimeoutException)
            )
        finally:
            try:
                if upstream is not None:
                    with CancelScope(shield=True):
                        await upstream.aclose()
            except HTTPError:
                _LOGGER.warning(
                    "Closing upstream response failed for worker %s", worker_id
                )
