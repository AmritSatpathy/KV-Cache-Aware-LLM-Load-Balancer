import pytest

from kv_router.cache import CacheConfig, CacheOccupancy
from kv_router.cache.allocator import CacheDelta
from kv_router.cache.metadata import CacheUpdate, RouterCacheIndex
from kv_router.simulator import WorkerOutage
from kv_router.workloads.faults import generate_outage


def test_seeded_outage_uses_a_stable_worker_order_and_valid_window() -> None:
    options = {
        "earliest_us": 20,
        "latest_us": 29,
        "duration_us": 10,
        "detection_delay_us": 3,
    }
    fault = generate_outage(("a", "b"), 88, **options)
    assert fault == generate_outage(("b", "a"), 88, **options)
    assert 20 <= fault.crash_us <= 29
    assert fault.discovery_us - fault.crash_us == 3
    assert fault.recovery_us - fault.crash_us == 10
    with pytest.raises(ValueError, match="detection by recovery"):
        WorkerOutage("a", 20, 30, 11)


def test_epoch_reset_clears_metadata_and_fences_older_revisions() -> None:
    router = RouterCacheIndex({"a": CacheConfig(16, 2)})
    old = CacheDelta(CacheOccupancy(16, cached_blocks=1), (b"old",), ())
    new = CacheDelta(CacheOccupancy(16, cached_blocks=1), (b"new",), ())
    assert router.apply(CacheUpdate("a", 1, 1, old))
    assert router.observe("a", (b"old",), 1).matched_tokens == 2
    router.reset("a", epoch=1)
    assert not router.apply(CacheUpdate("a", 2, 3, old))
    observed = router.observe("a", (b"old",), 3)
    assert (
        observed.revision
        == observed.occupancy.used_blocks
        == observed.matched_tokens
        == 0
    )
    assert observed.age_us is None
    assert router.apply(CacheUpdate("a", 1, 4, new, epoch=1))
    assert router.observe("a", (b"new",), 5).matched_tokens == 2
    with pytest.raises(ValueError, match="unannounced"):
        router.apply(CacheUpdate("a", 1, 5, new, epoch=2))
