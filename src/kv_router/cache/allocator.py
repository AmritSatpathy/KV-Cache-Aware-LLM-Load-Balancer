"""Ground-truth allocation and eviction for one simulated inference worker."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from .model import CacheConfig, CacheOccupancy
from .prefix import BlockKey, Prefix, matching_blocks


@dataclass(frozen=True, slots=True)
class CacheDelta:
    occupancy: CacheOccupancy
    inserted: tuple[BlockKey, ...]
    evicted: tuple[BlockKey, ...]


@dataclass(slots=True)
class CacheReservation:
    owner: KVCache
    prefix: Prefix
    reused_blocks: int
    private_blocks: int
    committed: bool = False
    released: bool = False


class KVCache:
    def __init__(self, config: CacheConfig) -> None:
        self.config = config
        self._references: dict[BlockKey, int] = {}
        self._evictable: OrderedDict[BlockKey, None] = OrderedDict()
        self._reserved_blocks = 0
        self._changed_keys: dict[BlockKey, None] = {}
        self._last_published = self.occupancy
        self.evictions = 0
        self.peak_used_blocks = 0

    @property
    def occupancy(self) -> CacheOccupancy:
        return CacheOccupancy(
            capacity_blocks=self.config.capacity_blocks,
            cached_blocks=len(self._references),
            reserved_blocks=self._reserved_blocks,
            pinned_blocks=len(self._references) - len(self._evictable),
        )

    def reference_count(self, key: BlockKey) -> int:
        return self._references.get(key, 0)

    def reset(self) -> None:
        """Drop resident state and reservations after a worker crash."""
        self._references.clear()
        self._evictable.clear()
        self._reserved_blocks = 0
        self._changed_keys.clear()
        self._last_published = self.occupancy

    def reserve(self, prefix: Prefix, required_blocks: int) -> CacheReservation | None:
        """Pin committed hits and reserve the remainder atomically if it fits."""
        if required_blocks < max(1, len(prefix)):
            raise ValueError("required_blocks must cover the full prefix")
        if required_blocks > self.config.capacity_blocks:
            return None

        reused_blocks = matching_blocks(prefix, self._references)
        reused_keys = prefix[:reused_blocks]
        private_blocks = required_blocks - reused_blocks
        used_blocks = len(self._references) + self._reserved_blocks
        needed_evictions = max(
            0, used_blocks + private_blocks - self.config.capacity_blocks
        )
        evictable_after_pinning = len(self._evictable) - sum(
            key in self._evictable for key in reused_keys
        )
        if needed_evictions > evictable_after_pinning:
            return None

        for key in reused_keys:
            self._pin(key)
        for _ in range(needed_evictions):
            key, _ = self._evictable.popitem(last=False)
            del self._references[key]
            self._changed_keys[key] = None

        self.evictions += needed_evictions
        self._reserved_blocks += private_blocks
        self.peak_used_blocks = max(
            self.peak_used_blocks, len(self._references) + self._reserved_blocks
        )
        return CacheReservation(self, prefix, reused_blocks, private_blocks)

    def commit(self, reservation: CacheReservation) -> None:
        """Make the computed full prompt blocks available to later prefills."""
        self._require_active(reservation)
        if reservation.committed:
            raise ValueError("reservation has already been committed")
        computed = reservation.prefix[reservation.reused_blocks :]
        for key in computed:
            if key in self._references:
                self._pin(key)
            else:
                self._references[key] = 1
                self._changed_keys[key] = None

        reservation.private_blocks -= len(computed)
        self._reserved_blocks -= len(computed)
        reservation.committed = True

    def release(self, reservation: CacheReservation) -> None:
        """Release private capacity and make unreferenced blocks evictable."""
        self._require_active(reservation)
        pinned = (
            reservation.prefix
            if reservation.committed
            else reservation.prefix[: reservation.reused_blocks]
        )
        for key in reversed(pinned):
            self._references[key] -= 1
            if self._references[key] == 0:
                self._evictable[key] = None
        self._reserved_blocks -= reservation.private_blocks
        reservation.released = True

    def take_delta(self) -> CacheDelta | None:
        occupancy = self.occupancy
        if occupancy == self._last_published and not self._changed_keys:
            return None
        # A key can be inserted and evicted between publications (or vice versa).
        # Its final membership determines the change to apply after older deltas.
        delta = CacheDelta(
            occupancy,
            inserted=tuple(
                key for key in self._changed_keys if key in self._references
            ),
            evicted=tuple(
                key for key in self._changed_keys if key not in self._references
            ),
        )
        self._last_published = occupancy
        self._changed_keys.clear()
        return delta

    def _pin(self, key: BlockKey) -> None:
        self._evictable.pop(key, None)
        self._references[key] += 1

    def _require_active(self, reservation: CacheReservation) -> None:
        if reservation.owner is not self or reservation.released:
            raise ValueError("reservation is not active in this cache")
