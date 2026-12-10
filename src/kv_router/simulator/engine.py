"""Replay inference requests with an iteration-boundary scheduler."""

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from heapq import heapify, heappop, heappush
from itertools import count
from time import perf_counter_ns
from typing import Literal

from ..cache import CacheObservation
from ..cache.allocator import CacheReservation, KVCache
from ..cache.metadata import CacheUpdate, RouterCacheIndex
from ..cache.prefix import Prefix, prefix_keys
from ..routing import RoutingCost, RoutingPolicy, RoutingRequest, WorkerObservation
from .faults import FaultRunStats, RequestFailure, WorkerOutage
from .latency import LinearLatency
from .model import (
    AssignedRequest,
    CacheRunStats,
    ObservationWindow,
    RejectedRequest,
    Request,
    RequestCacheStats,
    RequestTiming,
    RoutingDecision,
    SimulationResult,
    WindowStats,
    WorkerCacheStats,
    WorkerConfig,
    WorkerTiming,
    WorkerWindowStats,
)

type _CacheProbe = tuple[Prefix, CacheObservation]


@dataclass(slots=True)
class _QueuedRequest:
    request: Request
    prefix: Prefix = ()
    required_blocks: int = 0
    observation: CacheObservation | None = None


@dataclass(slots=True)
class _Sequence:
    request: Request
    prefill_start_us: int
    first_token_us: int | None = None
    reservation: CacheReservation | None = None
    emitted_tokens: int = 0


@dataclass(slots=True)
class _Iteration:
    worker_id: str
    sequences: list[_Sequence]
    started_at_us: int


@dataclass(slots=True)
class _Worker:
    config: WorkerConfig
    cache: KVCache | None = None
    routing_cost: RoutingCost = field(default_factory=RoutingCost)
    queue: deque[_QueuedRequest] = field(default_factory=deque)
    queued_prompt_tokens: int = 0
    queued_decode_steps: int = 0
    decoding: list[_Sequence] = field(default_factory=list)
    in_flight: _Iteration | None = None
    busy_us: int = 0
    peak_batch_size: int = 0
    cache_revision: int = 0
    epoch: int = 0
    online: bool = True
    visible: bool = True
    pre_crash_load: tuple[WorkerObservation, int] | None = None

    def crash(self, now_us: int) -> list[RequestFailure]:
        self.pre_crash_load = (self.observe(None, now_us), now_us)
        worker_id = self.config.worker_id
        active = self.decoding if self.in_flight is None else self.in_flight.sequences
        failures = [
            RequestFailure(
                item.request.request_id,
                worker_id,
                now_us,
                "crashed_in_flight",
                item.emitted_tokens,
            )
            for item in active
        ]
        failures.extend(
            RequestFailure(item.request.request_id, worker_id, now_us, "crashed_queued")
            for item in self.queue
        )
        self.online = False
        self.in_flight = None
        self.decoding = []
        self.queue.clear()
        self.queued_prompt_tokens = self.queued_decode_steps = 0
        self.epoch += 1
        self.cache_revision = 0
        if self.cache is not None:
            self.cache.reset()
        return failures

    def enqueue(
        self,
        request: Request,
        router_index: RouterCacheIndex,
        probe: _CacheProbe | None = None,
    ) -> RejectedRequest | None:
        cache = self.cache
        if cache is None:
            self._append_to_queue(_QueuedRequest(request))
            return None

        config = cache.config
        required_blocks = config.blocks_for(
            len(request.prompt_tokens) + request.output_token_count
        )
        if required_blocks > config.capacity_blocks:
            return RejectedRequest(
                request.request_id,
                self.config.worker_id,
                request.arrival_us,
                required_blocks,
                config.capacity_blocks,
            )

        if probe is None:
            prefix = prefix_keys(
                request.prompt_tokens, config.block_size_tokens, request.cache_namespace
            )
            observation = router_index.observe(
                self.config.worker_id, prefix, request.arrival_us
            )
        else:
            prefix, observation = probe
        self._append_to_queue(
            _QueuedRequest(request, prefix, required_blocks, observation)
        )
        return None

    def _append_to_queue(self, queued: _QueuedRequest) -> None:
        self.queue.append(queued)
        self.queued_prompt_tokens += len(queued.request.prompt_tokens)
        self.queued_decode_steps += queued.request.output_token_hint - 1

    def observe(self, cache: CacheObservation | None, now_us: int) -> WorkerObservation:
        if self.pre_crash_load is not None:
            load, observed_at_us = self.pre_crash_load
            elapsed = load.iteration_elapsed_us
            return replace(
                load,
                cache=cache,
                iteration_elapsed_us=None
                if elapsed is None
                else elapsed + now_us - observed_at_us,
            )
        iteration = self.in_flight
        active = self.decoding if iteration is None else iteration.sequences
        active_prefills = 0
        active_prefill_tokens = 0
        estimated_decode_steps = self.queued_decode_steps
        for sequence in active:
            emitted = sequence.emitted_tokens
            hint = sequence.request.output_token_hint
            if emitted == 0:
                active_prefills += 1
                active_prefill_tokens += len(sequence.request.prompt_tokens)
                estimated_decode_steps += hint - 1
            else:
                estimated_decode_steps += max(1, hint - emitted)
        return WorkerObservation(
            worker_id=self.config.worker_id,
            max_sequences=self.config.max_sequences,
            queued_requests=len(self.queue),
            active_prefills=active_prefills,
            active_decodes=len(active) - active_prefills,
            pending_prefill_tokens=self.queued_prompt_tokens + active_prefill_tokens,
            estimated_decode_steps=estimated_decode_steps,
            cost=self.routing_cost,
            cache=cache,
            active_prefill_tokens=active_prefill_tokens,
            iteration_elapsed_us=None
            if iteration is None
            else now_us - iteration.started_at_us,
        )

    def start_iteration(
        self, now_us: int, cache_timings: list[RequestCacheStats]
    ) -> tuple[int, _Iteration] | None:
        if (
            not self.online
            or self.in_flight is not None
            or not (self.queue or self.decoding)
        ):
            return None

        batch = self.decoding
        self.decoding = []
        decoding_count = len(batch)
        prefill_tokens = 0
        cache = self.cache
        while self.queue and len(batch) < self.config.max_sequences:
            queued = self.queue[0]
            request = queued.request
            uncached_tokens = len(request.prompt_tokens)
            reservation = None
            if cache is not None:
                reservation = cache.reserve(queued.prefix, queued.required_blocks)
                if reservation is None:
                    break
                reused_tokens = (
                    reservation.reused_blocks * cache.config.block_size_tokens
                )
                uncached_tokens -= reused_tokens
                assert queued.observation is not None
                cache_timings.append(
                    RequestCacheStats(
                        request.request_id,
                        self.config.worker_id,
                        queued.observation,
                        reused_tokens,
                    )
                )
                # A fully reused prompt still needs a first-token iteration.
                if uncached_tokens == 0:
                    decoding_count += 1
            self.queue.popleft()
            self.queued_prompt_tokens -= len(request.prompt_tokens)
            self.queued_decode_steps -= request.output_token_hint - 1
            batch.append(_Sequence(request, now_us, reservation=reservation))
            prefill_tokens += uncached_tokens

        if not batch:
            return None

        duration_us = self.config.latency.iteration_us(
            prefill_tokens=prefill_tokens, decoding_sequences=decoding_count
        )
        if type(duration_us) is not int or duration_us < 1:
            raise ValueError(
                f"worker {self.config.worker_id!r} latency must be a positive integer"
            )

        self.in_flight = _Iteration(self.config.worker_id, batch, now_us)
        self.peak_batch_size = max(self.peak_batch_size, len(batch))
        return now_us + duration_us, self.in_flight

    def finish_iteration(
        self, iteration: _Iteration, now_us: int, timings: list[RequestTiming]
    ) -> None:
        self.in_flight = None
        cache = self.cache
        for sequence in iteration.sequences:
            if sequence.first_token_us is None:
                sequence.first_token_us = now_us
                if cache is not None and sequence.reservation is not None:
                    cache.commit(sequence.reservation)
            sequence.emitted_tokens += 1
            if sequence.emitted_tokens < sequence.request.output_token_count:
                self.decoding.append(sequence)
            else:
                if cache is not None and sequence.reservation is not None:
                    cache.release(sequence.reservation)
                request = sequence.request
                timings.append(
                    RequestTiming(
                        request_id=request.request_id,
                        worker_id=self.config.worker_id,
                        arrival_us=request.arrival_us,
                        prefill_start_us=sequence.prefill_start_us,
                        first_token_us=sequence.first_token_us,
                        completion_us=now_us,
                        prompt_token_count=len(request.prompt_tokens),
                        output_token_count=request.output_token_count,
                    )
                )


@dataclass(frozen=True, slots=True)
class _Transition:
    worker_id: str
    kind: Literal["crash", "discover", "recover"]


type _Event = tuple[
    int, int, AssignedRequest | Request | _Iteration | CacheUpdate | _Transition
]


@dataclass(slots=True)
class _WindowActivity:
    busy_us: int = 0
    output_tokens: int = 0
    evicted_blocks: int = 0


def simulate(
    workers: Iterable[WorkerConfig],
    arrivals: Iterable[AssignedRequest],
    *,
    window: ObservationWindow | None = None,
    outages: Iterable[WorkerOutage] = (),
) -> SimulationResult:
    """Run a finite trace to completion and report timings in completion order.

    Equal-time arrivals enter worker queues in input order. Completions and
    due cache updates take effect before those arrivals are observed.
    """
    return _simulate(workers, arrivals, None, window, None, outages)


def simulate_routed(
    workers: Iterable[WorkerConfig],
    arrivals: Iterable[Request],
    policy: RoutingPolicy,
    *,
    window: ObservationWindow | None = None,
    on_route_ns: Callable[[int], None] | None = None,
    outages: Iterable[WorkerOutage] = (),
) -> SimulationResult:
    """Replay unassigned requests with a fresh per-run policy instance."""
    return _simulate(workers, arrivals, policy, window, on_route_ns, outages)


def _select_worker(
    request: Request,
    policy: RoutingPolicy,
    workers: tuple[_Worker, ...],
    router_index: RouterCacheIndex,
) -> tuple[str, _CacheProbe | None]:
    prefixes: dict[int, Prefix] = {}
    probes: dict[str, _CacheProbe] = {}
    candidates: list[WorkerObservation] = []
    for worker in workers:
        config = worker.config
        observation = None
        if config.cache is not None:
            size = config.cache.block_size_tokens
            if size not in prefixes:
                prefixes[size] = prefix_keys(
                    request.prompt_tokens, size, request.cache_namespace
                )
            prefix = prefixes[size]
            observation = router_index.observe(
                config.worker_id, prefix, request.arrival_us
            )
            probes[config.worker_id] = (prefix, observation)
        candidates.append(worker.observe(observation, request.arrival_us))

    routing_request = RoutingRequest(
        request.request_id,
        request.arrival_us,
        len(request.prompt_tokens),
        request.output_token_hint,
        slo=request.slo,
    )
    chosen = policy.select(routing_request, tuple(candidates))
    return chosen, probes.get(chosen)


def _routing_cost(config: WorkerConfig) -> RoutingCost:
    if config.routing_cost is not None:
        return config.routing_cost
    if isinstance(config.latency, LinearLatency):
        return RoutingCost(
            config.latency.prefill_us_per_token,
            config.latency.decode_us_per_token,
            iteration_overhead_us=config.latency.overhead_us,
        )
    return RoutingCost()


def _simulate(
    workers: Iterable[WorkerConfig],
    arrivals: Iterable[AssignedRequest | Request],
    policy: RoutingPolicy | None,
    window: ObservationWindow | None,
    on_route_ns: Callable[[int], None] | None,
    outages: Iterable[WorkerOutage],
) -> SimulationResult:
    worker_states: dict[str, _Worker] = {}
    for config in workers:
        if config.worker_id in worker_states:
            raise ValueError(f"duplicate worker_id {config.worker_id!r}")
        cache = KVCache(config.cache) if config.cache is not None else None
        worker_states[config.worker_id] = _Worker(
            config, cache, routing_cost=_routing_cost(config)
        )
    if not worker_states:
        raise ValueError("at least one worker is required")

    cache_configs = {
        worker_id: worker.config.cache
        for worker_id, worker in worker_states.items()
        if worker.config.cache is not None
    }
    router_index = RouterCacheIndex(cache_configs)
    candidates = (
        tuple(worker_states[key] for key in sorted(worker_states))
        if policy is not None
        else ()
    )
    activity = {key: _WindowActivity() for key in worker_states} if window else {}
    event_order = count()
    events: list[_Event] = []
    planned = tuple(sorted(outages, key=lambda item: (item.crash_us, item.worker_id)))
    last_recovery: dict[str, int] = {}
    for outage in planned:
        key = outage.worker_id
        if key not in worker_states or outage.crash_us < last_recovery.get(key, 0):
            raise ValueError(
                f"outages must be nonoverlapping and name a known worker: {key!r}"
            )
        last_recovery[key] = outage.recovery_us
        events.extend(
            (
                (outage.crash_us, next(event_order), _Transition(key, "crash")),
                (outage.discovery_us, next(event_order), _Transition(key, "discover")),
                (outage.recovery_us, next(event_order), _Transition(key, "recover")),
            )
        )
    request_ids: set[str] = set()
    for arrival in arrivals:
        if isinstance(arrival, AssignedRequest):
            request = arrival.request
            if arrival.worker_id not in worker_states:
                raise ValueError(f"unknown worker_id {arrival.worker_id!r}")
        else:
            request = arrival
        if request.request_id in request_ids:
            raise ValueError(f"duplicate request_id {request.request_id!r}")
        request_ids.add(request.request_id)
        events.append((request.arrival_us, next(event_order), arrival))
    heapify(events)

    def publish_cache(worker: _Worker, source_us: int) -> None:
        cache = worker.cache
        if cache is None:
            return
        delta = cache.take_delta()
        if delta is not None:
            worker.cache_revision += 1
            update = CacheUpdate(
                worker.config.worker_id,
                worker.cache_revision,
                source_us,
                delta,
                epoch=worker.epoch,
            )
            delivery_us = source_us + cache.config.metadata_delay_us
            heappush(events, (delivery_us, next(event_order), update))

    def account_iteration(
        worker: _Worker, iteration: _Iteration, end_us: int, emitted: int
    ) -> None:
        start_us = iteration.started_at_us
        worker.busy_us += end_us - start_us
        if window is not None:
            measured = activity[iteration.worker_id]
            measured.busy_us += max(
                0, min(window.end_us, end_us) - max(window.start_us, start_us)
            )
            if window.contains(end_us):
                measured.output_tokens += emitted

    now_us = finished_at_us = 0
    last_delivery_us = None
    timings: list[RequestTiming] = []
    cache_timings: list[RequestCacheStats] = []
    rejected_requests: list[RejectedRequest] = []
    routing_decisions: list[RoutingDecision] = []
    failures: list[RequestFailure] = []
    stale_updates = 0
    while events:
        now_us = events[0][0]
        completed_workers: dict[str, _Worker] = {}
        arriving: list[AssignedRequest | Request] = []
        while events and events[0][0] == now_us:
            _, _, event = heappop(events)
            if isinstance(event, CacheUpdate):
                if router_index.apply(event):
                    last_delivery_us = now_us
                else:
                    stale_updates += 1
                continue

            if isinstance(event, _Transition):
                worker = worker_states[event.worker_id]
                if event.kind == "crash":
                    if worker.in_flight is not None:
                        account_iteration(worker, worker.in_flight, now_us, emitted=0)
                    aborted = worker.crash(now_us)
                    if aborted:
                        failures.extend(aborted)
                        finished_at_us = now_us
                elif event.kind == "discover":
                    worker.visible = False
                    worker.pre_crash_load = None
                    if worker.cache is not None:
                        router_index.reset(event.worker_id, worker.epoch)
                else:
                    worker.online = worker.visible = True
                continue

            if isinstance(event, _Iteration):
                worker = worker_states[event.worker_id]
                if worker.in_flight is not event:
                    continue
                finished_at_us = now_us
                completed_workers[event.worker_id] = worker
                account_iteration(worker, event, now_us, emitted=len(event.sequences))
                worker.finish_iteration(event, now_us, timings)
                publish_cache(worker, now_us)
            else:
                arriving.append(event)

        touched_workers: dict[str, _Worker] = {}
        for arrival in arriving:
            finished_at_us = now_us
            probe = None
            if isinstance(arrival, AssignedRequest):
                request, worker_id = arrival.request, arrival.worker_id
            else:
                assert policy is not None
                request = arrival
                eligible = (
                    tuple(worker for worker in candidates if worker.visible)
                    if planned
                    else candidates
                )
                if not eligible:
                    failures.append(
                        RequestFailure(
                            request.request_id, None, now_us, "no_available_workers"
                        )
                    )
                    continue
                started_ns = perf_counter_ns() if on_route_ns is not None else 0
                worker_id, probe = _select_worker(
                    request, policy, eligible, router_index
                )
                if on_route_ns is not None:
                    on_route_ns(perf_counter_ns() - started_ns)
                if (
                    worker_id not in worker_states
                    or not worker_states[worker_id].visible
                ):
                    raise ValueError(
                        f"routing policy chose unknown worker_id {worker_id!r}"
                    )
                routing_decisions.append(
                    RoutingDecision(request.request_id, now_us, worker_id)
                )

            worker = worker_states[worker_id]
            if not worker.online:
                failures.append(
                    RequestFailure(request.request_id, worker_id, now_us, "worker_down")
                )
                continue
            touched_workers[worker_id] = worker
            rejected = worker.enqueue(request, router_index, probe)
            if rejected is not None:
                rejected_requests.append(rejected)

        touched_workers.update(completed_workers)
        for worker in touched_workers.values():
            cache = (
                worker.cache if window is not None and window.contains(now_us) else None
            )
            previous_evictions = cache.evictions if cache is not None else 0
            iteration = worker.start_iteration(now_us, cache_timings)
            if cache is not None:
                activity[worker.config.worker_id].evicted_blocks += (
                    cache.evictions - previous_evictions
                )
            if iteration is not None:
                finish_us, payload = iteration
                heappush(events, (finish_us, next(event_order), payload))
                publish_cache(worker, now_us)

    cache_run = None
    if cache_configs:
        worker_cache_timings = []
        for worker_id, worker in worker_states.items():
            cache = worker.cache
            if cache is not None:
                observed = router_index.observe(worker_id, (), now_us)
                worker_cache_timings.append(
                    WorkerCacheStats(
                        worker_id=worker_id,
                        occupancy=cache.occupancy,
                        peak_used_blocks=cache.peak_used_blocks,
                        evictions=cache.evictions,
                        published_revision=worker.cache_revision,
                        router_occupancy=observed.occupancy,
                        router_revision=observed.revision,
                    )
                )
        cache_run = CacheRunStats(
            requests=tuple(cache_timings),
            rejected_requests=tuple(rejected_requests),
            workers=tuple(worker_cache_timings),
            last_delivery_us=last_delivery_us,
        )

    return SimulationResult(
        finished_at_us=finished_at_us,
        requests=tuple(timings),
        workers=tuple(
            WorkerTiming(worker_id, worker.busy_us, worker.peak_batch_size)
            for worker_id, worker in worker_states.items()
        ),
        cache=cache_run,
        routing=None if policy is None else tuple(routing_decisions),
        window=None
        if window is None
        else WindowStats(
            window,
            tuple(
                WorkerWindowStats(
                    key, value.busy_us, value.output_tokens, value.evicted_blocks
                )
                for key, value in activity.items()
            ),
        ),
        faults=FaultRunStats(planned, tuple(failures), stale_updates)
        if planned
        else None,
    )
