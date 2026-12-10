import pytest

from kv_router.benchmarks import summarize
from kv_router.cache import CacheConfig
from kv_router.routing import LatencySLO
from kv_router.simulator import (
    AssignedRequest,
    LinearLatency,
    ObservationWindow,
    Request,
    WorkerConfig,
    simulate,
)
from kv_router.workloads import TraceEntry, WorkloadTrace


def test_window_and_drained_cohort_match_hand_computed_metrics() -> None:
    workers = (
        WorkerConfig(
            "a", 1, LinearLatency(2, 3), cache=CacheConfig(3, 2, metadata_delay_us=100)
        ),
        WorkerConfig("b", 1, LinearLatency(2, 3)),
    )
    assigned = [
        AssignedRequest(Request("warm", 0, (1, 2), 1), "a"),
        AssignedRequest(Request("warm-b", 2, (7, 8), 3), "b"),
        AssignedRequest(
            Request("hit", 5, (1, 2), 1, slo=LatencySLO(ttft_us=3, tpot_us=1)), "a"
        ),
        AssignedRequest(Request("slow", 8, (3, 4), 3, slo=LatencySLO(tpot_us=2)), "a"),
        AssignedRequest(Request("reject", 9, tuple(range(8)), 1), "a"),
        AssignedRequest(
            Request("last", 13, (9,), 1, slo=LatencySLO(end_to_end_us=2)), "b"
        ),
    ]
    trace = WorkloadTrace(
        20,
        11,
        tuple(
            TraceEntry(item.request, "other" if item.worker_id == "b" else "cache")
            for item in assigned
        ),
    )
    result = simulate(workers, assigned, window=ObservationWindow(5, 15))
    metrics = summarize(trace, result, worker_configs=workers)

    cohort = metrics.cohort
    assert (
        cohort.offered_requests,
        cohort.completed_requests,
        cohort.failed_requests,
        cohort.rejected_requests,
    ) == (4, 3, 1, 1)
    assert cohort.slo_met_requests == 2
    assert cohort.slo_attainment == 0.5
    assert cohort.slo_goodput_requests_per_s == pytest.approx(200_000)
    assert cohort.in_window_slo_goodput_requests_per_s == pytest.approx(100_000)
    assert cohort.offered_requests_per_s == pytest.approx(400_000)
    assert cohort.ttft_us.mean == cohort.ttft_us.p50 == 3
    assert cohort.ttft_us.p95 == pytest.approx(3.9)
    assert cohort.ttft_us.p99 == pytest.approx(3.98)
    assert cohort.tpot_us.count == 1 and cohort.tpot_us.mean == 3
    assert cohort.end_to_end_us.mean == 5
    assert cohort.classes["cache"].slo_attainment == pytest.approx(1 / 3)
    assert cohort.classes["other"].slo_attainment == 1

    activity = metrics.activity
    assert (
        activity.completed_requests,
        activity.output_tokens,
        activity.outstanding_requests_at_end,
    ) == (2, 5, 2)
    assert [worker.busy_us for worker in activity.workers] == [10, 9]
    assert [worker.output_tokens for worker in activity.workers] == [2, 3]
    assert activity.request_throughput_per_s == pytest.approx(200_000)
    assert activity.output_token_throughput_per_s == pytest.approx(500_000)
    assert activity.mean_worker_utilization == pytest.approx(0.95)
    assert activity.worker_utilization_stddev == pytest.approx(0.05)
    assert activity.evicted_blocks == 1
    assert activity.evictions_per_s == pytest.approx(100_000)
    assert metrics.cache.prompt_tokens_at_prefill == 5
    assert metrics.cache.prefill_tokens_avoided == 2
    assert metrics.cache.modeled_prefill_savings_us == 1
    assert metrics.cache.token_hit_ratio == 0.4
    assert metrics.cache.mean_metadata_age_us is None
    assert metrics.cache.mean_observed_minus_realized_tokens == -1


def test_empty_cohort_has_zero_rates_and_null_distributions() -> None:
    workers = (WorkerConfig("a", 2, LinearLatency(2, 3)),)
    trace = WorkloadTrace(25, 2, ())
    result = simulate(workers, [], window=ObservationWindow(0, 25))
    report = summarize(trace, result)
    assert report.cohort.slo_attainment is None
    assert report.cohort.ttft_us.p95 is None
    assert report.cohort.tpot_us.count == 0
    assert report.cache.token_hit_ratio is None
    assert report.activity.output_token_throughput_per_s == 0
    assert report.activity.mean_worker_utilization == 0
    assert report.activity.worker_utilization_stddev == 0
