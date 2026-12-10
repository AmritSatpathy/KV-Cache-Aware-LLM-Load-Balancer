"""Single-event-loop worker admission and periodic HTTP health probes."""

from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from anyio import create_task_group, fail_after, sleep
from httpx import AsyncClient, HTTPError

from ..routing import RoutingCost, RoutingPolicy, RoutingRequest, WorkerObservation
from .backend import OpenAIBackend
from .metrics import ServingMetrics
from .models import WorkerRegistration, WorkerStatus


class AdmissionError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass(slots=True)
class _Worker:
    registration: WorkerRegistration
    backend: OpenAIBackend
    cost: RoutingCost
    healthy: bool = False
    in_flight: int = 0
    prompt_tokens: int = 0
    decode_steps: int = 0

    def observe(self) -> WorkerObservation:
        # The HTTP gateway can observe reservations; phases are approximated.
        return WorkerObservation(
            worker_id=self.registration.worker_id,
            max_sequences=self.registration.max_in_flight,
            queued_requests=0,
            active_prefills=0,
            active_decodes=self.in_flight,
            pending_prefill_tokens=self.prompt_tokens,
            estimated_decode_steps=self.decode_steps,
            cost=self.cost,
        )


@dataclass(frozen=True, slots=True)
class Reservation:
    worker: WorkerRegistration
    backend: OpenAIBackend
    prompt_tokens: int
    decode_steps: int


class WorkerRegistry:
    def __init__(self, policy: RoutingPolicy, metrics: ServingMetrics) -> None:
        self._policy = policy
        self._metrics = metrics
        self._workers: dict[str, _Worker] = {}

    def register(
        self, worker: WorkerRegistration, *, api_key: str | None = None
    ) -> None:
        if worker.worker_id in self._workers:
            raise ValueError(f"worker {worker.worker_id!r} already registered")
        self._workers[worker.worker_id] = _Worker(
            worker,
            OpenAIBackend(worker, api_key),
            RoutingCost(worker.prefill_us_per_token, worker.decode_us_per_token),
        )
        self._metrics.in_flight.labels(worker.worker_id).set(0)
        self._metrics.healthy.labels(worker.worker_id).set(0)

    def statuses(self) -> list[WorkerStatus]:
        return [
            WorkerStatus(
                worker_id=key,
                model=worker.registration.model,
                healthy=worker.healthy,
                in_flight=worker.in_flight,
                max_in_flight=worker.registration.max_in_flight,
            )
            for key, worker in sorted(self._workers.items())
        ]

    def reserve(
        self,
        model: str,
        request: RoutingRequest,
        *,
        exclude: AbstractSet[str] = frozenset(),
    ) -> Reservation:
        matching = [
            worker
            for _, worker in sorted(self._workers.items())
            if worker.registration.model == model
        ]
        healthy = [worker for worker in matching if worker.healthy]
        if not healthy:
            if self._workers and not matching:
                raise AdmissionError(404, "model_not_found", "Model is not registered.")
            raise AdmissionError(503, "unavailable", "No healthy worker is available.")
        eligible = {
            worker.registration.worker_id: worker
            for worker in healthy
            if worker.in_flight < worker.registration.max_in_flight
            and worker.registration.worker_id not in exclude
        }
        if not eligible:
            raise AdmissionError(429, "busy", "All healthy workers are occupied.")

        worker_id = self._policy.select(
            request, tuple(worker.observe() for worker in eligible.values())
        )
        worker = eligible[worker_id]
        decode_steps = request.output_token_hint - 1
        worker.in_flight += 1
        worker.prompt_tokens += request.prompt_token_count
        worker.decode_steps += decode_steps
        self._metrics.in_flight.labels(worker_id).set(worker.in_flight)
        return Reservation(
            worker.registration,
            worker.backend,
            request.prompt_token_count,
            decode_steps,
        )

    def release(self, reservation: Reservation) -> None:
        worker = self._workers[reservation.worker.worker_id]
        worker.in_flight -= 1
        worker.prompt_tokens -= reservation.prompt_tokens
        worker.decode_steps -= reservation.decode_steps
        self._metrics.in_flight.labels(reservation.worker.worker_id).set(
            worker.in_flight
        )

    async def refresh(self, client: AsyncClient, timeout_s: float) -> None:
        async with create_task_group() as group:
            for worker in self._workers.values():
                group.start_soon(self._probe, client, worker, timeout_s)

    async def monitor(
        self, client: AsyncClient, interval_s: float, timeout_s: float
    ) -> None:
        while True:
            await sleep(interval_s)
            await self.refresh(client, timeout_s)

    async def _probe(
        self, client: AsyncClient, worker: _Worker, timeout_s: float
    ) -> None:
        try:
            with fail_after(timeout_s):
                worker.healthy = await worker.backend.healthy(client)
        except (HTTPError, TimeoutError):
            worker.healthy = False
        self._metrics.healthy.labels(worker.registration.worker_id).set(worker.healthy)
