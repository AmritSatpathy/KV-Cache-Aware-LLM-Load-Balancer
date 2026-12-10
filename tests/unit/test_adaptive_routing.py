from dataclasses import replace

import pytest

from kv_router.cache import CacheObservation, CacheOccupancy
from kv_router.routing import (
    AdaptiveSLOAware,
    FixedWeightCacheLoad,
    LatencySLO,
    RoutingCost,
    RoutingRequest,
    WorkerObservation,
    make_policy,
)

REQUEST = RoutingRequest("probe", 100, prompt_token_count=8, output_token_hint=1)


def worker(worker_id: str) -> WorkerObservation:
    return WorkerObservation(worker_id, 1, 0, 0, 0, 0, 0, RoutingCost(2, 3))


def cache(matched: int, *, age: int | None = 0, used: int = 4) -> CacheObservation:
    return CacheObservation(
        matched,
        CacheOccupancy(32, cached_blocks=used),
        0 if age is None else 1,
        None if age is None else REQUEST.arrival_us - age,
        REQUEST.arrival_us,
    )


def test_ttft_budget_flips_the_cache_work_and_queue_wait_tradeoff() -> None:
    warm = replace(
        worker("a"), active_decodes=1, estimated_decode_steps=8, cache=cache(8)
    )
    workers = (warm, worker("b"))
    tight = replace(REQUEST, slo=LatencySLO(ttft_us=18))
    loose = replace(REQUEST, slo=LatencySLO(ttft_us=30))
    policy = AdaptiveSLOAware()

    assert policy.estimate(loose, warm).ttft_us == 27
    assert policy.estimate(tight, warm).slo_tardiness_us == 9
    assert policy.select(loose, workers) == "a"
    assert policy.select(tight, workers) == "b"
    assert make_policy("adaptive-no-slo").select(tight, workers) == "a"


def test_old_full_hit_blends_cold_prefill_and_first_token_work() -> None:
    warm = replace(
        worker("a"),
        active_decodes=1,
        estimated_decode_steps=8,
        cache=cache(8, age=100),
    )
    policy = AdaptiveSLOAware(freshness_half_life_us=50)
    prediction = policy.estimate(REQUEST, warm)
    assert prediction.cache_confidence == 0.25
    assert prediction.uncached_prompt_tokens == 6
    assert prediction.prefill_work_us == 12.75
    workers = (warm, worker("b"))
    assert policy.select(REQUEST, workers) == "b"
    assert make_policy("adaptive-no-freshness").select(REQUEST, workers) == "a"


def test_phase_load_and_slot_limits_contribute_to_latency_estimates() -> None:
    busy = replace(
        worker("a"),
        cost=RoutingCost(2, 3, iteration_overhead_us=1),
        max_sequences=2,
        queued_requests=1,
        active_prefills=1,
        active_prefill_tokens=4,
        active_decodes=1,
        pending_prefill_tokens=8,
        estimated_decode_steps=5,
        iteration_elapsed_us=2,
        cache=cache(4, used=16),
    )
    request = RoutingRequest("probe", 100, 6, 3, LatencySLO(25, 6, 40))
    policy = AdaptiveSLOAware()
    prediction = policy.estimate(request, busy)
    assert prediction.uncached_prompt_tokens == 2
    assert prediction.queue_wait_us == pytest.approx(62 / 3)
    assert prediction.ttft_us == pytest.approx(62 / 3 + 8)
    assert prediction.tpot_us == 7
    assert prediction.end_to_end_us == pytest.approx(62 / 3 + 22)
    assert prediction.slo_tardiness_us == pytest.approx(25 / 3)
    assert prediction.score_us == pytest.approx(106 / 3)

    spare_slots = replace(busy, max_sequences=4)
    assert policy.estimate(request, spare_slots).queue_wait_us == 10
    at_boundary = replace(spare_slots, iteration_elapsed_us=None)
    assert policy.estimate(request, at_boundary).queue_wait_us == 0


def test_tpot_budget_steers_work_away_from_active_decode_and_skips_one_token() -> None:
    faster_prefill = replace(
        worker("a"),
        max_sequences=4,
        active_decodes=2,
        estimated_decode_steps=4,
        cost=RoutingCost(1, 3),
    )
    workers = (faster_prefill, worker("b"))
    request = replace(REQUEST, output_token_hint=4)
    constrained = replace(request, slo=LatencySLO(tpot_us=4))
    policy = AdaptiveSLOAware()

    assert policy.estimate(constrained, faster_prefill).tpot_us == 9
    assert policy.select(request, workers) == "a"
    assert policy.select(constrained, workers) == "b"

    one_token = replace(constrained, output_token_hint=1)
    prediction = policy.estimate(one_token, faster_prefill)
    assert prediction.tpot_us is None
    assert prediction.slo_tardiness_us == 0
    assert prediction.end_to_end_us == prediction.ttft_us


def test_cache_pressure_ablation_and_fixed_comparator() -> None:
    workers = (replace(worker("a"), cache=cache(0, used=30)), worker("b"))
    assert AdaptiveSLOAware().select(REQUEST, workers) == "b"
    assert make_policy("adaptive-no-pressure").select(REQUEST, workers) == "a"
    assert isinstance(make_policy("fixed-weight"), FixedWeightCacheLoad)


@pytest.mark.parametrize("metadata", [None, cache(8, age=None)])
def test_missing_metadata_falls_back_to_cold_queue_and_service_cost(
    metadata: CacheObservation | None,
) -> None:
    candidates = (
        replace(
            worker("a"), queued_requests=1, pending_prefill_tokens=8, cache=metadata
        ),
        worker("b"),
    )
    policy = AdaptiveSLOAware(freshness_half_life_us=None)
    prediction = policy.estimate(REQUEST, candidates[0])
    assert prediction.cache_confidence == prediction.cache_pressure == 0
    assert prediction.uncached_prompt_tokens == 8
    assert policy.select(REQUEST, candidates) == "b"


@pytest.mark.parametrize("metric", ["ttft_us", "tpot_us", "end_to_end_us"])
def test_latency_slos_require_positive_integer_budgets(metric: str) -> None:
    with pytest.raises(ValueError, match=metric):
        LatencySLO(**{metric: 0})


def test_invalid_adaptive_configuration() -> None:
    with pytest.raises(ValueError, match="freshness_half_life_us"):
        AdaptiveSLOAware(freshness_half_life_us=0)
    with pytest.raises(ValueError, match="queue_weight"):
        AdaptiveSLOAware(queue_weight=-1)
    with pytest.raises(ValueError, match="pressure_weight"):
        AdaptiveSLOAware(pressure_weight=float("nan"))
    with pytest.raises(ValueError, match="slo_weight"):
        AdaptiveSLOAware(slo_weight=float("inf"))
    with pytest.raises(ValueError, match="iteration_overhead_us"):
        RoutingCost(iteration_overhead_us=-1)
