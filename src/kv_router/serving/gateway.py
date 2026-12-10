"""FastAPI routing gateway for registered HTTP workers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from secrets import compare_digest
from time import monotonic_ns
from typing import Annotated
from uuid import uuid4

from anyio import create_task_group
from fastapi import FastAPI, Header, Request
from fastapi.responses import Response
from httpx import AsyncBaseTransport, AsyncClient
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..routing import LatencySLO, RoutingRequest, make_policy
from .backend import load_api_key
from .metrics import ServingMetrics
from .models import (
    CHAT_PATH,
    HEALTH_PATH,
    ChatRequest,
    ServingConfig,
    WorkerRegistration,
    WorkerStatus,
)
from .proxy import ForwardedChat, error_response
from .registry import WorkerRegistry


def create_app(
    config: ServingConfig,
    *,
    admin_token: str | None = None,
    transport: AsyncBaseTransport | None = None,
) -> FastAPI:
    metrics = ServingMetrics()
    registry = WorkerRegistry(
        make_policy(config.policy, seed=config.routing_seed), metrics
    )
    for worker in config.workers:
        registry.register(worker, api_key=load_api_key(worker))
    admin_key = admin_token.encode() if admin_token else None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncClient(
            timeout=config.upstream_timeout_s,
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            app.state.upstream = client
            await registry.refresh(client, config.health_timeout_s)
            async with create_task_group() as nursery:
                nursery.start_soon(
                    registry.monitor,
                    client,
                    config.health_interval_s,
                    config.health_timeout_s,
                )
                try:
                    yield
                finally:
                    nursery.cancel_scope.cancel()

    gateway = FastAPI(title="KV Router gateway", lifespan=lifespan)

    @gateway.get(HEALTH_PATH)
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @gateway.get("/workers")
    async def workers() -> list[WorkerStatus]:
        return registry.statuses()

    @gateway.post("/workers", status_code=201, response_model=None)
    async def register(
        worker: WorkerRegistration,
        token: Annotated[str | None, Header(alias="X-KV-Router-Admin-Token")] = None,
    ) -> dict[str, str] | Response:
        if (
            admin_key is None
            or token is None
            or not compare_digest(token.encode(), admin_key)
        ):
            return error_response(
                403,
                "worker_registration_denied",
                "Worker registration requires authorization.",
            )
        if worker.api_key_env is not None:
            return error_response(
                403,
                "worker_credentials_static_only",
                "Configure worker credentials in the gateway startup file.",
            )
        try:
            registry.register(worker)
        except ValueError as exc:
            return error_response(409, "worker_exists", str(exc))
        return {"worker_id": worker.worker_id}

    @gateway.get("/metrics")
    async def scrape() -> Response:
        return Response(
            generate_latest(metrics.registry),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    @gateway.post(CHAT_PATH)
    async def chat(
        payload: ChatRequest,
        request: Request,
        ttft_us: Annotated[
            int | None, Header(alias="X-KV-Router-TTFT-Us", gt=0)
        ] = None,
        tpot_us: Annotated[
            int | None, Header(alias="X-KV-Router-TPOT-Us", gt=0)
        ] = None,
        e2e_us: Annotated[int | None, Header(alias="X-KV-Router-E2E-Us", gt=0)] = None,
    ) -> Response:
        routing_request = RoutingRequest(
            uuid4().hex,
            monotonic_ns() // 1000,
            payload.prompt_token_estimate,
            payload.output_token_hint,
            LatencySLO(ttft_us, tpot_us, e2e_us),
        )
        return ForwardedChat(
            request.app.state.upstream,
            registry,
            metrics,
            payload,
            routing_request,
            nonstream_retries=config.nonstream_retries,
        )

    return gateway
