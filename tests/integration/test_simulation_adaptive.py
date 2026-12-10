import pytest

from kv_router.cache import CacheConfig
from kv_router.routing import (
    LatencySLO,
    RoutingPolicy,
    RoutingRequest,
    WorkerObservation,
    make_policy,
)
from kv_router.simulator import LinearLatency, Request, WorkerConfig, simulate_routed


class ProbePolicy:
    """Hold setup placements fixed so the probe compares policy decisions."""

    def __init__(self, policy: RoutingPolicy, warm_worker: str) -> None:
        self.policy = policy
        self.warm_worker = warm_worker
        self.observations: tuple[WorkerObservation, ...] = ()
        self.slo: LatencySLO | None = None

    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        if request.request_id != "probe":
            return self.warm_worker
        self.observations = workers
        self.slo = request.slo
        return self.policy.select(request, workers)


@pytest.mark.parametrize(
    ("name", "budget", "chosen", "realized_ttft"),
    [
        ("adaptive", 30, "a", 26),
        ("adaptive", 18, "b", 16),
        ("adaptive-no-slo", 18, "a", 26),
    ],
)
def test_policy_uses_delivered_cache_and_live_load_to_route_a_request_budget(
    name: str, budget: int, chosen: str, realized_ttft: int
) -> None:
    workers = [
        WorkerConfig(key, 1, LinearLatency(2, 3), cache=CacheConfig(32, 2))
        for key in "ab"
    ]
    prefix = tuple(range(8))
    slo = LatencySLO(ttft_us=budget)
    trace = [
        Request("warm", 0, prefix, 1, output_token_hint=1),
        Request("load", 20, (99,), 9, output_token_hint=9),
        Request("probe", 23, prefix, 1, output_token_hint=1, slo=slo),
    ]
    policy = ProbePolicy(make_policy(name), "a")
    result = simulate_routed(workers, trace, policy)
    assert policy.slo == slo
    warm, cold = policy.observations
    assert (warm.cached_prompt_tokens, cold.cached_prompt_tokens) == (8, 0)
    assert (warm.active_decodes, warm.iteration_elapsed_us) == (1, 1)
    assert result.routing is not None and result.routing[-1].worker_id == chosen
    probe = next(timing for timing in result.requests if timing.request_id == "probe")
    assert probe.ttft_us == realized_ttft


@pytest.mark.parametrize(
    ("name", "chosen"), [("adaptive", "a"), ("adaptive-no-freshness", "b")]
)
def test_aging_delivered_hit_changes_adaptive_placement(name: str, chosen: str) -> None:
    config = CacheConfig(32, 2, metadata_delay_us=10)
    workers = [
        WorkerConfig("a", 1, LinearLatency(2, 3), cache=config),
        WorkerConfig("b", 1, LinearLatency(3, 3), cache=config),
    ]
    prefix = tuple(range(8))
    trace = [
        Request("warm", 0, prefix, 1),
        Request("probe", 224, prefix, 1),
    ]
    policy = ProbePolicy(make_policy(name), "b")
    result = simulate_routed(workers, trace, policy)
    observation = policy.observations[1].cache
    assert observation is not None and observation.age_us == 200
    assert observation.matched_tokens == 8
    assert result.routing is not None and result.routing[-1].worker_id == chosen
    assert result.cache is not None
    assert result.cache.requests[-1].reused_prompt_tokens == (8 if chosen == "b" else 0)


def test_observed_iteration_progress_counts_cold_prefill_without_a_future_end_time() -> (
    None
):
    policy = ProbePolicy(make_policy("adaptive"), "a")
    workers = [WorkerConfig("a", 2, LinearLatency(2, 3, overhead_us=1))]
    trace = [Request("in-flight", 0, (1, 2, 3), 1), Request("probe", 2, (4,), 1)]
    result = simulate_routed(workers, trace, policy)

    (observation,) = policy.observations
    assert (observation.active_prefills, observation.active_prefill_tokens) == (1, 3)
    assert observation.iteration_elapsed_us == 2
    assert observation.cost.iteration_overhead_us == 1
    assert observation.cache is None
    assert result.requests[-1].prefill_start_us == 7
