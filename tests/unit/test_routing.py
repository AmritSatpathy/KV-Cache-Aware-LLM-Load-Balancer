from dataclasses import replace

import pytest

from kv_router.cache import CacheObservation, CacheOccupancy
from kv_router.routing import (
    FixedWeightCacheLoad,
    LeastEstimatedWorkload,
    LeastOutstanding,
    LoadThresholdAffinity,
    MaxPrefixReuse,
    PolicyName,
    RoutingCost,
    RoutingRequest,
    WorkerObservation,
    make_policy,
)

REQUEST = RoutingRequest("r", 20, prompt_token_count=10, output_token_hint=2)


def worker(
    worker_id: str, *, queued: int = 0, prompt_work: int = 0, hit: int = 0
) -> WorkerObservation:
    return WorkerObservation(
        worker_id=worker_id,
        max_sequences=2,
        queued_requests=queued,
        active_prefills=0,
        active_decodes=0,
        pending_prefill_tokens=prompt_work,
        estimated_decode_steps=0,
        cost=RoutingCost(),
        cache=CacheObservation(hit, CacheOccupancy(8), 1, 10, 20),
    )


def test_count_work_and_cache_baselines_choose_on_their_own_signal() -> None:
    workers = (
        worker("a", queued=1, prompt_work=14, hit=10),
        worker("b", queued=2, prompt_work=3),
    )
    assert LeastOutstanding().select(REQUEST, workers) == "a"
    assert LeastEstimatedWorkload().select(REQUEST, workers) == "b"
    assert MaxPrefixReuse().select(REQUEST, workers) == "a"
    # Projected work is 25 vs 14. Full reuse on a saves 9 time units.
    assert FixedWeightCacheLoad().select(REQUEST, workers) == "b"
    assert FixedWeightCacheLoad(cache_weight=2).select(REQUEST, workers) == "a"
    assert FixedWeightCacheLoad(cache_weight=0).select(REQUEST, workers) == "b"


def test_projected_work_uses_heterogeneous_cost_and_the_output_hint() -> None:
    workers = (
        replace(worker("a"), cost=RoutingCost(1, 5)),
        replace(worker("b"), cost=RoutingCost(2, 1)),
    )
    policy = LeastEstimatedWorkload()
    assert policy.select(REQUEST, workers) == "a"  # 15 vs 21
    assert (
        policy.select(replace(REQUEST, output_token_hint=4), workers) == "b"
    )  # 25 vs 23


def test_fixed_weight_charges_first_token_work_for_a_full_hit() -> None:
    request = replace(REQUEST, prompt_token_count=2, output_token_hint=1)
    cost = RoutingCost(1, 10)
    workers = (
        replace(worker("a", hit=2), cost=cost),
        replace(worker("b"), cost=cost),
    )
    assert FixedWeightCacheLoad().select(request, workers) == "b"


def test_zero_cache_weight_preserves_workload_order_for_large_integers() -> None:
    request = replace(REQUEST, prompt_token_count=1, output_token_hint=1)
    workers = (
        worker("a", queued=1, prompt_work=2**53),
        worker("b", queued=1, prompt_work=2**53 - 1),
    )
    assert FixedWeightCacheLoad(cache_weight=0).select(request, workers) == "b"


def test_load_threshold_affinity_falls_back_by_load_or_match_size() -> None:
    workers = (worker("a"), worker("b", queued=1, hit=4))
    assert LoadThresholdAffinity().select(REQUEST, workers) == "b"
    assert LoadThresholdAffinity(max_outstanding_gap=0).select(REQUEST, workers) == "a"
    assert LoadThresholdAffinity(min_matched_tokens=5).select(REQUEST, workers) == "a"


@pytest.mark.parametrize(
    "name",
    [
        PolicyName.LEAST_OUTSTANDING,
        PolicyName.LEAST_WORKLOAD,
        PolicyName.MAX_PREFIX,
        PolicyName.FIXED_WEIGHT,
        PolicyName.LOAD_THRESHOLD_AFFINITY,
    ],
)
def test_score_ties_choose_lexical_worker_id(name: PolicyName) -> None:
    assert make_policy(name).select(REQUEST, (worker("a"), worker("b"))) == "a"


def test_round_robin_wraps_and_starts_fresh_for_each_instance() -> None:
    workers = (worker("a"), worker("b"), worker("c"))
    policy = make_policy(PolicyName.ROUND_ROBIN)
    assert [policy.select(REQUEST, workers) for _ in range(5)] == [
        "a",
        "b",
        "c",
        "a",
        "b",
    ]
    assert make_policy(PolicyName.ROUND_ROBIN).select(REQUEST, workers) == "a"


def test_random_policy_uses_a_reproducible_local_stream() -> None:
    workers = (worker("a"), worker("b"), worker("c"))
    policy = make_policy(PolicyName.RANDOM, seed=0)
    assert [policy.select(REQUEST, workers) for _ in range(6)] == [
        "b",
        "b",
        "a",
        "b",
        "c",
        "b",
    ]


@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
def test_invalid_cache_weights(weight: float) -> None:
    with pytest.raises(ValueError, match="cache_weight"):
        FixedWeightCacheLoad(weight)


def test_invalid_cost_and_affinity_limits() -> None:
    with pytest.raises(ValueError, match="decode_us_per_token"):
        RoutingCost(decode_us_per_token=0)
    with pytest.raises(ValueError, match="max_outstanding_gap"):
        LoadThresholdAffinity(max_outstanding_gap=-1)
    with pytest.raises(ValueError, match="min_matched_tokens"):
        LoadThresholdAffinity(min_matched_tokens=0)
