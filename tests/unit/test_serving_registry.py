import pytest

pytest.importorskip("fastapi")

from anyio import sleep_forever
from httpx import AsyncClient, MockTransport, Request, Response
from pydantic import ValidationError

from kv_router.routing import LeastOutstanding, RoutingRequest
from kv_router.serving.metrics import ServingMetrics
from kv_router.serving.models import ChatRequest, ServingConfig, WorkerRegistration
from kv_router.serving.registry import AdmissionError, WorkerRegistry


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_typed_worker_and_chat_validation() -> None:
    with pytest.raises(ValidationError, match=r"HTTP\(S\) origin"):
        WorkerRegistration(worker_id="worker", base_url="http://worker/internal")
    with pytest.raises(ValidationError, match=r"HTTP\(S\) origin"):
        WorkerRegistration(worker_id="worker", base_url="http://user:secret@worker")
    with pytest.raises(ValidationError, match="unique"):
        worker = WorkerRegistration(worker_id="worker", base_url="http://worker")
        ServingConfig(workers=(worker, worker))
    chat = ChatRequest.model_validate(
        {
            "model": "mock",
            "messages": [{"role": "user", "content": "hello world"}],
            "max_completion_tokens": 2,
        }
    )
    assert chat.prompt_token_estimate == 3
    assert chat.output_token_hint == 2
    with pytest.raises(ValidationError, match="single output token limit"):
        ChatRequest.model_validate({**chat.model_dump(), "max_tokens": 3})


@pytest.mark.anyio
async def test_registry_admission_is_atomic_model_scoped_and_capacity_bounded() -> None:
    metrics = ServingMetrics()
    registry = WorkerRegistry(LeastOutstanding(), metrics)
    for key, model in (("b", "mock"), ("a", "mock"), ("other", "another-model")):
        registry.register(
            WorkerRegistration(
                worker_id=key, base_url=f"http://{key}", model=model, max_in_flight=1
            )
        )
    request = RoutingRequest("request", 0, prompt_token_count=5, output_token_hint=3)
    with pytest.raises(AdmissionError) as unavailable:
        registry.reserve("mock", request)
    assert unavailable.value.status == 503

    def handle_http(request: Request) -> Response:
        assert request.url.path == "/health"
        return Response(200)

    async with AsyncClient(transport=MockTransport(handle_http)) as client:
        await registry.refresh(client, timeout_s=0.2)
    first = registry.reserve("mock", request)
    second = registry.reserve("mock", request)
    assert (first.worker.worker_id, second.worker.worker_id) == ("a", "b")
    with pytest.raises(AdmissionError) as saturation:
        registry.reserve("mock", request)
    assert saturation.value.status == 429
    with pytest.raises(AdmissionError) as unknown:
        registry.reserve("unknown-model", request)
    assert unknown.value.status == 404
    assert (
        metrics.registry.get_sample_value("kv_router_worker_in_flight", {"worker": "a"})
        == 1
    )
    registry.release(first)
    registry.release(second)
    assert [entry.in_flight for entry in registry.statuses()] == [0, 0, 0]
    assert (
        metrics.registry.get_sample_value("kv_router_worker_in_flight", {"worker": "a"})
        == 0
    )


@pytest.mark.anyio
async def test_health_probe_timeout_isolated_from_other_workers() -> None:
    registry = WorkerRegistry(LeastOutstanding(), ServingMetrics())
    for name in ("healthy", "stalled"):
        registry.register(WorkerRegistration(worker_id=name, base_url=f"http://{name}"))

    async def handle_http(request: Request) -> Response:
        if request.url.host == "stalled":
            await sleep_forever()
        return Response(200)

    async with AsyncClient(transport=MockTransport(handle_http)) as client:
        await registry.refresh(client, timeout_s=0.05)
    assert {worker.worker_id: worker.healthy for worker in registry.statuses()} == {
        "healthy": True,
        "stalled": False,
    }
