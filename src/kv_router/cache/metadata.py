"""Router-side cache information reconstructed from delivered worker events."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from .allocator import CacheDelta
from .model import CacheConfig, CacheObservation, CacheOccupancy
from .prefix import BlockKey, Prefix, matching_blocks


@dataclass(frozen=True, slots=True)
class CacheUpdate:
    worker_id: str
    revision: int
    source_us: int
    delta: CacheDelta
    epoch: int = 0


@dataclass(slots=True)
class _CacheView:
    occupancy: CacheOccupancy
    block_size_tokens: int
    resident_keys: set[BlockKey] = field(default_factory=set)
    revision: int = 0
    source_us: int | None = None
    epoch: int = 0


class RouterCacheIndex:
    def __init__(self, configs: Mapping[str, CacheConfig]) -> None:
        self._views = {
            worker_id: _CacheView(
                CacheOccupancy(config.capacity_blocks), config.block_size_tokens
            )
            for worker_id, config in configs.items()
        }

    def reset(self, worker_id: str, epoch: int) -> None:
        view = self._views[worker_id]
        if epoch <= view.epoch:
            raise ValueError(f"cache epoch must advance for {worker_id!r}")
        view.epoch = epoch
        view.revision = 0
        view.source_us = None
        view.resident_keys.clear()
        view.occupancy = CacheOccupancy(view.occupancy.capacity_blocks)

    def apply(self, update: CacheUpdate) -> bool:
        view = self._views[update.worker_id]
        if update.epoch < view.epoch:
            return False
        if update.epoch > view.epoch:
            raise ValueError(f"unannounced cache epoch for {update.worker_id!r}")
        if update.revision != view.revision + 1:
            raise ValueError(f"out-of-order cache revision for {update.worker_id!r}")
        view.resident_keys.difference_update(update.delta.evicted)
        view.resident_keys.update(update.delta.inserted)
        view.occupancy = update.delta.occupancy
        view.revision = update.revision
        view.source_us = update.source_us
        return True

    def observe(self, worker_id: str, prefix: Prefix, now_us: int) -> CacheObservation:
        view = self._views[worker_id]
        return CacheObservation(
            matched_tokens=matching_blocks(prefix, view.resident_keys)
            * view.block_size_tokens,
            occupancy=view.occupancy,
            revision=view.revision,
            source_us=view.source_us,
            observed_at_us=now_us,
        )
