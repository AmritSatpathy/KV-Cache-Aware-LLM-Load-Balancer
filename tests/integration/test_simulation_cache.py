import pytest

from kv_router.cache import CacheConfig, CacheNamespace, CacheOccupancy
from kv_router.simulator import (
    AssignedRequest,
    LinearLatency,
    RejectedRequest,
    Request,
    WorkerConfig,
    simulate,
)


def assigned(
    request_id: str, arrival_us: int, tokens: tuple[int, ...], output: int = 1
) -> AssignedRequest:
    return AssignedRequest(Request(request_id, arrival_us, tokens, output), "w")


@pytest.mark.parametrize("delay_us", [0, 10])
def test_cache_insert_is_visible_only_after_delivery(delay_us: int) -> None:
    worker = WorkerConfig(
        "w", 1, LinearLatency(2, 3), cache=CacheConfig(2, 2, delay_us)
    )
    arrivals = [
        assigned("a", 0, (1, 2)),
        assigned("b", 4, (1, 2)),
        assigned("c", 14, (1, 2)),
    ]
    result = simulate([worker], arrivals)
    assert result == simulate([worker], iter(arrivals))
    assert [timing.ttft_us for timing in result.requests] == [4, 3, 3]
    assert result.finished_at_us == 17

    assert result.cache is not None
    cold, early, late = result.cache.requests
    assert cold.observed_on_arrival.revision == 0
    assert cold.reused_prompt_tokens == 0
    assert early.reused_prompt_tokens == late.reused_prompt_tokens == 2
    if delay_us:
        assert early.observed_on_arrival.matched_tokens == 0
        assert early.observed_on_arrival.age_us is None
        assert late.observed_on_arrival.revision == 3
        assert late.observed_on_arrival.age_us == 10
        assert late.observed_on_arrival.occupancy.reserved_blocks == 1
    else:
        assert early.observed_on_arrival.matched_tokens == 2
        assert early.observed_on_arrival.age_us == 0
        assert late.observed_on_arrival.occupancy.reserved_blocks == 0
    assert late.observed_on_arrival.matched_tokens == 2
    assert result.cache.last_delivery_us == result.finished_at_us + delay_us
    summary = result.cache.workers[0]
    assert summary.published_revision == summary.router_revision == 6
    assert summary.occupancy == summary.router_occupancy == CacheOccupancy(2, 1)


def test_eviction_can_still_look_like_a_hit_until_its_update_arrives() -> None:
    worker = WorkerConfig("w", 1, LinearLatency(2, 3), cache=CacheConfig(2, 2, 10))
    result = simulate(
        [worker],
        [
            assigned("warm", 0, (1, 2)),
            assigned("evict", 20, (3, 4)),
            assigned("stale-hit", 25, (1, 2)),
            assigned("after-delivery", 40, (3, 4)),
        ],
    )
    assert result.cache is not None
    _, _, stale, fresh = result.cache.requests
    assert stale.observed_on_arrival.matched_tokens == 2
    assert stale.observed_on_arrival.age_us == 21
    assert stale.reused_prompt_tokens == 0
    assert fresh.observed_on_arrival.matched_tokens == fresh.reused_prompt_tokens == 0
    assert result.cache.workers[0].evictions == 3


def test_capacity_pressure_preserves_fifo_and_waits_for_active_decode() -> None:
    worker = WorkerConfig("w", 3, LinearLatency(2, 3), cache=CacheConfig(4, 2))
    result = simulate(
        [worker],
        [
            assigned("active", 0, (1, 2, 3), output=3),
            assigned("head", 1, (4, 5)),
            assigned("smaller", 2, (6,)),
        ],
    )
    active, head, smaller = result.requests
    assert (
        active.completion_us == head.prefill_start_us == smaller.prefill_start_us == 12
    )
    assert head.first_token_us == smaller.first_token_us == 18
    assert result.workers[0].peak_batch_size == 2
    assert result.cache is not None
    summary = result.cache.workers[0]
    assert summary.peak_used_blocks == 4
    assert summary.evictions == 0
    assert summary.occupancy == CacheOccupancy(4, cached_blocks=2)


def test_completed_prefill_can_be_reused_while_its_request_is_decoding() -> None:
    worker = WorkerConfig("w", 2, LinearLatency(2, 3), cache=CacheConfig(4, 2))
    result = simulate(
        [worker],
        [assigned("active", 0, (1, 2), output=3), assigned("reuse", 4, (1, 2))],
    )
    reuse, active = result.requests
    assert (reuse.request_id, reuse.prefill_start_us, reuse.ttft_us) == ("reuse", 4, 6)
    assert active.completion_us == 13
    assert result.cache is not None
    hit = result.cache.requests[1]
    assert hit.observed_on_arrival.occupancy.pinned_blocks == 1
    assert hit.observed_on_arrival.matched_tokens == hit.reused_prompt_tokens == 2


def test_namespaces_and_workers_do_not_share_full_blocks() -> None:
    config = CacheConfig(8, 2)
    workers = [
        WorkerConfig(worker, 1, LinearLatency(2, 3), cache=config)
        for worker in ("w", "other")
    ]
    tokens = (1, 2, 3, 4, 5)
    different_tenant = AssignedRequest(
        Request(
            "tenant", 20, tokens, 1, cache_namespace=CacheNamespace(tenant="other")
        ),
        "w",
    )
    result = simulate(
        workers,
        [
            assigned("warm", 0, tokens),
            assigned("partial-hit", 10, tokens),
            different_tenant,
            AssignedRequest(Request("other-worker", 20, tokens, 1), "other"),
        ],
    )
    assert result.cache is not None
    hits = {
        stats.request_id: stats.reused_prompt_tokens for stats in result.cache.requests
    }
    assert hits == {"warm": 0, "partial-hit": 4, "tenant": 0, "other-worker": 0}
    assert result.requests[1].ttft_us == 2


def test_oversized_request_is_rejected_without_blocking_following_request() -> None:
    worker = WorkerConfig("w", 1, LinearLatency(2, 3), cache=CacheConfig(2, 2))
    result = simulate(
        [worker],
        [assigned("too-big", 6, (1, 2, 3, 4), output=3), assigned("fits", 6, (1, 2))],
    )
    assert [request.request_id for request in result.requests] == ["fits"]
    assert result.requests[0].prefill_start_us == 6
    assert result.cache is not None
    assert result.cache.rejected_requests == (RejectedRequest("too-big", "w", 6, 4, 2),)


def test_cache_enabled_empty_trace_has_no_published_metadata() -> None:
    worker = WorkerConfig("w", 1, LinearLatency(2, 3), cache=CacheConfig(2, 2))
    result = simulate([worker], [])
    assert result.cache is not None
    assert result.cache.last_delivery_us is None
    assert result.cache.workers[0].router_occupancy == CacheOccupancy(2)
