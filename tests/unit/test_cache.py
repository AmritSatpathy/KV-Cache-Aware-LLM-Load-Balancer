from dataclasses import replace

import pytest

from kv_router.cache import CacheConfig, CacheNamespace, CacheOccupancy
from kv_router.cache.allocator import KVCache
from kv_router.cache.metadata import CacheUpdate, RouterCacheIndex
from kv_router.cache.prefix import Prefix, matching_blocks, prefix_keys


def keys(*tokens: int) -> Prefix:
    return prefix_keys(tokens, 2, CacheNamespace())


@pytest.mark.parametrize(
    "values",
    [(0, 2, 0), (2, 0, 0), (2, 2, -1)],
)
def test_invalid_cache_config(values: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="must be an integer"):
        CacheConfig(*values)


def test_full_block_keys_use_tokens_and_entire_prefix() -> None:
    original = keys(256, 0, 5, 6, 7)
    assert len(original) == 2
    assert original == keys(256, 0, 5, 6, 8)
    assert original[:1] == keys(256, 0, 5)
    assert original[:1] == keys(256, 0, 8, 6)[:1]
    assert original[1] != keys(1, 0, 5, 6)[1]
    assert original[1] != keys(1, 0, 5, 6)[0]
    assert keys(1, 256) != keys(256, 0)
    assert keys(1) == ()
    assert len(keys(1 << 160, 0)) == 1
    assert matching_blocks(original, {original[1]}) == 0


@pytest.mark.parametrize("identity", ["model", "tokenizer", "adapter", "tenant"])
def test_namespace_partitions_the_entire_chain(identity: str) -> None:
    tokens = (1, 2, 3, 4)
    namespace = CacheNamespace()
    other = replace(namespace, **{identity: "other"})
    assert set(prefix_keys(tokens, 2, namespace)).isdisjoint(
        prefix_keys(tokens, 2, other)
    )


def test_full_blocks_are_published_at_commit_and_partial_capacity_is_released() -> None:
    cache = KVCache(CacheConfig(4, 2))
    prefix = keys(1, 2, 3, 4, 5)
    reservation = cache.reserve(prefix, cache.config.blocks_for(5 + 1))
    assert reservation is not None
    assert reservation.reused_blocks == 0
    assert cache.occupancy == CacheOccupancy(4, reserved_blocks=3)
    reservation_delta = cache.take_delta()
    assert reservation_delta is not None
    assert reservation_delta.inserted == ()

    cache.commit(reservation)
    assert cache.occupancy == CacheOccupancy(4, 2, 1, 2)
    committed_delta = cache.take_delta()
    assert committed_delta is not None
    assert committed_delta.inserted == prefix
    cache.release(reservation)
    assert cache.occupancy == CacheOccupancy(4, cached_blocks=2)

    next_reservation = cache.reserve(keys(1, 2, 3, 4, 9), 3)
    assert next_reservation is not None
    assert next_reservation.reused_blocks == 2
    cache.release(next_reservation)
    assert cache.occupancy == CacheOccupancy(4, cached_blocks=2)


def test_failed_reservation_keeps_shared_pins_and_occupancy_intact() -> None:
    cache = KVCache(CacheConfig(5, 2))
    evictable = cache.reserve(keys(7, 8), 2)
    assert evictable is not None
    cache.commit(evictable)
    cache.release(evictable)

    prefix = keys(1, 2)
    first = cache.reserve(prefix, 2)
    assert first is not None
    cache.commit(first)
    second = cache.reserve(prefix, 2)
    assert second is not None
    assert second.reused_blocks == 1
    cache.commit(second)
    assert cache.reference_count(prefix[0]) == 2

    cache.release(first)
    cache.take_delta()
    before = cache.occupancy
    assert cache.reserve(keys(3, 4), 5) is None
    assert cache.reserve(keys(3, 4), 6) is None
    assert cache.occupancy == before
    assert cache.reference_count(prefix[0]) == 1
    assert cache.evictions == 0
    assert cache.take_delta() is None

    cache.release(second)
    assert cache.reference_count(prefix[0]) == 0
    third = cache.reserve(keys(3, 4), 5)
    assert third is not None
    assert cache.occupancy.used_blocks == 5
    assert cache.evictions == 2


def test_lru_prefers_the_unpinned_block_released_least_recently() -> None:
    cache = KVCache(CacheConfig(4, 2))
    a, b, c, d = [keys(token, 0) for token in range(4)]
    for prefix in (a, b, c, a):
        reservation = cache.reserve(prefix, 2)
        assert reservation is not None
        cache.commit(reservation)
        cache.release(reservation)
    cache.take_delta()

    reservation = cache.reserve(d, 2)
    assert reservation is not None
    delta = cache.take_delta()
    assert delta is not None
    assert delta.evicted == b
    assert delta.occupancy == CacheOccupancy(4, 2, 2, 0)


def test_concurrent_cold_prefills_share_blocks_only_after_commit() -> None:
    cache = KVCache(CacheConfig(6, 2))
    prefix = keys(1, 2, 3, 4)
    first, second = cache.reserve(prefix, 3), cache.reserve(prefix, 3)
    assert first is not None and second is not None
    assert first.reused_blocks == second.reused_blocks == 0
    assert cache.occupancy == CacheOccupancy(6, reserved_blocks=6)
    cache.commit(first)
    assert cache.occupancy == CacheOccupancy(6, 2, 4, 2)
    cache.commit(second)
    assert cache.occupancy == CacheOccupancy(6, 2, 2, 2)
    assert cache.peak_used_blocks == 6
    assert all(cache.reference_count(key) == 2 for key in prefix)
    cache.release(first)
    cache.release(second)
    assert cache.occupancy == CacheOccupancy(6, cached_blocks=2)


def test_repeated_eviction_and_delivery_keep_worker_and_router_consistent() -> None:
    config = CacheConfig(2, 2)
    cache = KVCache(config)
    router = RouterCacheIndex({"w": config})
    previous = ()
    for time_us in range(1, 26):
        prefix = keys(time_us, 0)
        reservation = cache.reserve(prefix, 2)
        assert reservation is not None
        assert cache.occupancy == CacheOccupancy(2, reserved_blocks=2)
        cache.commit(reservation)
        cache.release(reservation)

        delta = cache.take_delta()
        assert delta is not None
        assert delta.inserted == prefix
        assert delta.evicted == previous
        router.apply(CacheUpdate("w", time_us, time_us, delta))
        current = router.observe("w", prefix, now_us=time_us)
        assert current.matched_tokens == 2
        assert current.occupancy == cache.occupancy
        assert router.observe("w", previous, now_us=time_us).matched_tokens == 0
        previous = prefix
    assert cache.evictions == 24
    assert cache.peak_used_blocks == 2


def test_router_has_an_independent_view_and_requires_ordered_revisions() -> None:
    config = CacheConfig(2, 2)
    cache = KVCache(config)
    router = RouterCacheIndex({"w": config})
    prefix = keys(9, 0)
    reservation = cache.reserve(prefix, 2)
    assert reservation is not None
    cache.commit(reservation)
    delta = cache.take_delta()
    assert delta is not None
    before = router.observe("w", prefix, now_us=10)
    assert before.matched_tokens == 0
    assert before.age_us is None
    with pytest.raises(ValueError, match="out-of-order"):
        router.apply(CacheUpdate("w", 2, 10, delta))
    router.apply(CacheUpdate("w", 1, 10, delta))
    after = router.observe("w", prefix, now_us=15)
    assert after.matched_tokens == 2
    assert after.age_us == 5
    assert before.revision == 0
