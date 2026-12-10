import pytest

from kv_router.benchmarks.metrics import summarize
from kv_router.cache import CacheConfig
from kv_router.routing import MaxPrefixReuse, RoutingRequest, WorkerObservation
from kv_router.simulator import (
    AssignedRequest,
    LinearLatency,
    ObservationWindow,
    Request,
    WorkerConfig,
    WorkerOutage,
    simulate,
    simulate_routed,
)
from kv_router.workloads import TraceEntry, WorkloadTrace


class ObservingPolicy:
    def __init__(self) -> None:
        self.observations: dict[str, tuple[WorkerObservation, ...]] = {}

    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        self.observations[request.request_id] = workers
        return MaxPrefixReuse().select(request, workers)


def test_crash_discovery_and_recovery_preserve_admission_and_token_accounting() -> None:
    workers = tuple(
        WorkerConfig(name, 1, LinearLatency(2, 3), cache=CacheConfig(16, 2))
        for name in "ab"
    )
    requests = [
        Request("warm", 0, (1, 2), 1),
        Request("active", 6, (1, 2), 4),
        Request("queued", 8, (4, 5), 1),
        Request("unseen", 11, (1, 2), 1),
        Request("failover", 12, (6, 7), 1),
        Request("recovered", 22, (1, 2), 1),
    ]
    policy = ObservingPolicy()
    window = ObservationWindow(0, 30)
    outage = WorkerOutage("a", crash_us=10, recovery_us=22, detection_delay_us=2)
    result = simulate_routed(
        workers, requests, policy, outages=(outage,), window=window
    )
    assert result == simulate_routed(
        workers, requests, ObservingPolicy(), outages=(outage,), window=window
    )
    assert result.routing is not None
    routes = {entry.request_id: entry.worker_id for entry in result.routing}
    assert routes == {
        "warm": "a",
        "active": "a",
        "queued": "a",
        "unseen": "a",
        "failover": "b",
        "recovered": "a",
    }
    assert result.faults is not None
    failures = {entry.request_id: entry for entry in result.faults.failures}
    assert {
        key: (item.reason, item.emitted_tokens) for key, item in failures.items()
    } == {
        "queued": ("crashed_queued", 0),
        "active": ("crashed_in_flight", 1),
        "unseen": ("worker_down", 0),
    }
    assert tuple(worker.worker_id for worker in policy.observations["failover"]) == (
        "b",
    )
    undiscovered = policy.observations["unseen"][0]
    assert (undiscovered.queued_requests, undiscovered.active_decodes) == (1, 1)
    assert undiscovered.iteration_elapsed_us == 2
    cold = policy.observations["recovered"][0]
    assert (
        cold.cached_prompt_tokens
        == cold.queued_requests
        == cold.estimated_decode_steps
        == 0
    )
    assert result.finished_at_us == 26
    assert {item.request_id for item in result.requests} == {
        "warm",
        "failover",
        "recovered",
    }
    assert [(worker.worker_id, worker.busy_us) for worker in result.workers] == [
        ("a", 12),
        ("b", 4),
    ]
    assert result.window is not None
    assert sum(item.output_tokens for item in result.window.workers) == 4
    assert result.cache is not None
    assert result.cache.workers[0].occupancy.used_blocks == 1
    trace = WorkloadTrace(30, 0, tuple(TraceEntry(request) for request in requests))
    metrics = summarize(trace, result, worker_configs=workers)
    assert metrics.activity.outstanding_requests_at_end == 0
    assert (metrics.cohort.completed_requests, metrics.cohort.failed_requests) == (3, 3)
    assert metrics.cache.prompt_tokens_at_prefill == 8
    assert metrics.cache.prefill_tokens_avoided == 2


def test_old_cache_packets_cannot_restore_entries_after_restart() -> None:
    workers = (
        WorkerConfig(
            "a", 1, LinearLatency(2, 3), cache=CacheConfig(16, 2, metadata_delay_us=20)
        ),
    )
    requests = [
        Request(name, time_us, (1, 2), 1)
        for name, time_us in (
            ("warm", 0),
            ("down", 13),
            ("recovered", 25),
            ("new-epoch-hit", 50),
        )
    ]
    policy = ObservingPolicy()
    result = simulate_routed(
        workers, requests, policy, outages=(WorkerOutage("a", 10, 14, 2),)
    )
    assert result.faults is not None and result.faults.stale_cache_updates == 2
    assert len(result.faults.failures) == 1
    assert result.faults.failures[0].reason == "no_available_workers"
    assert "down" not in policy.observations
    assert policy.observations["recovered"][0].cached_prompt_tokens == 0
    assert policy.observations["new-epoch-hit"][0].cached_prompt_tokens == 2
    assert result.cache is not None
    assert [item.reused_prompt_tokens for item in result.cache.requests] == [0, 0, 2]


def test_crash_precedes_same_timestamp_completion_on_assigned_trace() -> None:
    workers = (WorkerConfig("a", 1, LinearLatency(2, 3)),)
    arrivals = tuple(
        AssignedRequest(Request(name, time_us, (1, 2), 1), "a")
        for name, time_us in (("boundary", 0), ("down", 5), ("back", 6))
    )
    result = simulate(
        workers,
        arrivals,
        outages=(WorkerOutage("a", 4, 6),),
        window=ObservationWindow(0, 11),
    )
    assert [item.request_id for item in result.requests] == ["back"]
    assert result.faults is not None
    assert [item.emitted_tokens for item in result.faults.failures] == [0, 0]
    assert result.window is not None
    assert result.window.workers[0].output_tokens == 1


def test_outages_must_name_a_worker_and_cannot_overlap() -> None:
    workers = (WorkerConfig("a", 1, LinearLatency(2, 3)),)
    with pytest.raises(ValueError, match="known worker"):
        simulate(workers, (), outages=(WorkerOutage("missing", 1, 2),))
    with pytest.raises(ValueError, match="nonoverlapping"):
        simulate(
            workers, (), outages=(WorkerOutage("a", 1, 4), WorkerOutage("a", 3, 7))
        )


def test_cancelled_iteration_cannot_complete_during_next_worker_epoch() -> None:
    worker = WorkerConfig("a", 1, LinearLatency(2, 3), cache=CacheConfig(16, 2))
    arrivals = [
        AssignedRequest(Request("cancelled", 0, tuple(range(6)), 1), "a"),
        AssignedRequest(Request("restarted", 4, tuple(range(8)), 1), "a"),
    ]
    result = simulate((worker,), arrivals, outages=(WorkerOutage("a", 2, 4),))
    assert [(item.request_id, item.completion_us) for item in result.requests] == [
        ("restarted", 20)
    ]
    assert result.workers[0].busy_us == 18
    assert result.faults is not None
    assert result.faults.failures[0].request_id == "cancelled"
