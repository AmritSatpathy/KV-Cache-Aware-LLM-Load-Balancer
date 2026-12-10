"""Shared value types for cache allocation and metadata delivery."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CacheConfig:
    capacity_blocks: int
    block_size_tokens: int
    metadata_delay_us: int = 0

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("capacity_blocks", self.capacity_blocks, 1),
            ("block_size_tokens", self.block_size_tokens, 1),
            ("metadata_delay_us", self.metadata_delay_us, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

    def blocks_for(self, token_count: int) -> int:
        return (token_count + self.block_size_tokens - 1) // self.block_size_tokens


@dataclass(frozen=True, slots=True)
class CacheNamespace:
    """Identity of the model, prompt encoding, and cache-sharing scope."""

    model: str = "default"
    tokenizer: str = "default"
    adapter: str = ""
    tenant: str = ""


@dataclass(frozen=True, slots=True)
class CacheOccupancy:
    capacity_blocks: int
    cached_blocks: int = 0
    reserved_blocks: int = 0
    pinned_blocks: int = 0

    @property
    def used_blocks(self) -> int:
        return self.cached_blocks + self.reserved_blocks


@dataclass(frozen=True, slots=True)
class CacheObservation:
    """The prefix match and occupancy visible at one router lookup."""

    matched_tokens: int
    occupancy: CacheOccupancy
    revision: int
    source_us: int | None
    observed_at_us: int

    @property
    def age_us(self) -> int | None:
        if self.source_us is None:
            return None
        return self.observed_at_us - self.source_us
