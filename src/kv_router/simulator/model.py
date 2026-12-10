"""Immutable simulator inputs and observations."""

from dataclasses import dataclass, field

from ..cache import CacheConfig, CacheNamespace, CacheObservation, CacheOccupancy
from ..routing import DEFAULT_OUTPUT_TOKEN_HINT, LatencySLO, RoutingCost
from .faults import FaultRunStats
from .latency import LatencyModel


@dataclass(frozen=True, slots=True)
class Request:
    request_id: str
    arrival_us: int
    prompt_tokens: tuple[int, ...]
    output_token_count: int
    cache_namespace: CacheNamespace = field(
        default_factory=CacheNamespace, kw_only=True
    )
    output_token_hint: int = field(default=DEFAULT_OUTPUT_TOKEN_HINT, kw_only=True)
    slo: LatencySLO | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be nonempty")
        if type(self.arrival_us) is not int or self.arrival_us < 0:
            raise ValueError("arrival_us must be a nonnegative integer")
        if not isinstance(self.prompt_tokens, tuple) or not self.prompt_tokens:
            raise ValueError("prompt_tokens must be a nonempty tuple")
        if any(type(token) is not int or token < 0 for token in self.prompt_tokens):
            raise ValueError("prompt_tokens must contain nonnegative integer IDs")
        if type(self.output_token_count) is not int or self.output_token_count < 1:
            raise ValueError("output_token_count must be a positive integer")
        if type(self.output_token_hint) is not int or self.output_token_hint < 1:
            raise ValueError("output_token_hint must be a positive integer")


@dataclass(frozen=True, slots=True)
class AssignedRequest:
    request: Request
    worker_id: str


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    worker_id: str
    max_sequences: int
    latency: LatencyModel
    cache: CacheConfig | None = field(default=None, kw_only=True)
    routing_cost: RoutingCost | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not self.worker_id:
            raise ValueError("worker_id must be nonempty")
        if type(self.max_sequences) is not int or self.max_sequences < 1:
            raise ValueError("max_sequences must be a positive integer")


@dataclass(frozen=True, slots=True)
class RequestTiming:
    request_id: str
    worker_id: str
    arrival_us: int
    prefill_start_us: int
    first_token_us: int
    completion_us: int
    prompt_token_count: int
    output_token_count: int

    @property
    def queue_wait_us(self) -> int:
        return self.prefill_start_us - self.arrival_us

    @property
    def ttft_us(self) -> int:
        return self.first_token_us - self.arrival_us

    @property
    def end_to_end_us(self) -> int:
        return self.completion_us - self.arrival_us

    @property
    def tpot_us(self) -> float | None:
        if self.output_token_count == 1:
            return None
        return (self.completion_us - self.first_token_us) / (
            self.output_token_count - 1
        )


@dataclass(frozen=True, slots=True)
class WorkerTiming:
    worker_id: str
    busy_us: int
    peak_batch_size: int


@dataclass(frozen=True, slots=True)
class RequestCacheStats:
    request_id: str
    worker_id: str
    observed_on_arrival: CacheObservation
    reused_prompt_tokens: int


@dataclass(frozen=True, slots=True)
class RejectedRequest:
    request_id: str
    worker_id: str
    rejected_at_us: int
    required_blocks: int
    capacity_blocks: int


@dataclass(frozen=True, slots=True)
class WorkerCacheStats:
    worker_id: str
    occupancy: CacheOccupancy
    peak_used_blocks: int
    evictions: int
    published_revision: int
    router_occupancy: CacheOccupancy
    router_revision: int


@dataclass(frozen=True, slots=True)
class CacheRunStats:
    requests: tuple[RequestCacheStats, ...]
    rejected_requests: tuple[RejectedRequest, ...]
    workers: tuple[WorkerCacheStats, ...]
    last_delivery_us: int | None


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    request_id: str
    arrival_us: int
    worker_id: str


@dataclass(frozen=True, slots=True)
class ObservationWindow:
    """A half-open interval on the virtual clock."""

    start_us: int
    end_us: int

    def __post_init__(self) -> None:
        if (
            type(self.start_us) is not int
            or type(self.end_us) is not int
            or not 0 <= self.start_us < self.end_us
        ):
            raise ValueError(
                "observation window requires integer 0 <= start_us < end_us"
            )

    def contains(self, time_us: int) -> bool:
        return self.start_us <= time_us < self.end_us


@dataclass(frozen=True, slots=True)
class WorkerWindowStats:
    worker_id: str
    busy_us: int
    output_tokens: int
    evicted_blocks: int


@dataclass(frozen=True, slots=True)
class WindowStats:
    window: ObservationWindow
    workers: tuple[WorkerWindowStats, ...]


@dataclass(frozen=True, slots=True)
class SimulationResult:
    finished_at_us: int
    requests: tuple[RequestTiming, ...]
    workers: tuple[WorkerTiming, ...]
    cache: CacheRunStats | None = field(default=None, kw_only=True)
    routing: tuple[RoutingDecision, ...] | None = field(default=None, kw_only=True)
    window: WindowStats | None = field(default=None, kw_only=True)
    faults: FaultRunStats | None = field(default=None, kw_only=True)
