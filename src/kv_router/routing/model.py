"""Information available to a policy at the arrival of a request."""

from dataclasses import dataclass
from typing import Protocol

from ..cache import CacheObservation

DEFAULT_OUTPUT_TOKEN_HINT = 8


@dataclass(frozen=True, slots=True)
class LatencySLO:
    """Optional request latency budgets in microseconds."""

    ttft_us: int | None = None
    tpot_us: int | None = None
    end_to_end_us: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("ttft_us", self.ttft_us),
            ("tpot_us", self.tpot_us),
            ("end_to_end_us", self.end_to_end_us),
        ):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class RoutingRequest:
    request_id: str
    arrival_us: int
    prompt_token_count: int
    output_token_hint: int
    slo: LatencySLO | None = None


@dataclass(frozen=True, slots=True)
class RoutingCost:
    """Per-token work estimates, in synthetic microseconds."""

    prefill_us_per_token: int = 1
    decode_us_per_token: int = 1
    iteration_overhead_us: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("prefill_us_per_token", self.prefill_us_per_token),
            ("decode_us_per_token", self.decode_us_per_token),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            type(self.iteration_overhead_us) is not int
            or self.iteration_overhead_us < 0
        ):
            raise ValueError("iteration_overhead_us must be a nonnegative integer")

    def work_us(self, prefill_tokens: int, decode_steps: int) -> int:
        return (
            prefill_tokens * self.prefill_us_per_token
            + decode_steps * self.decode_us_per_token
        )


@dataclass(frozen=True, slots=True)
class WorkerObservation:
    worker_id: str
    max_sequences: int
    queued_requests: int
    active_prefills: int
    active_decodes: int
    pending_prefill_tokens: int
    estimated_decode_steps: int
    cost: RoutingCost
    cache: CacheObservation | None = None
    active_prefill_tokens: int = 0
    iteration_elapsed_us: int | None = None

    @property
    def outstanding_requests(self) -> int:
        return self.queued_requests + self.active_prefills + self.active_decodes

    @property
    def estimated_work_us(self) -> int:
        return self.cost.work_us(
            self.pending_prefill_tokens, self.estimated_decode_steps
        )

    @property
    def cached_prompt_tokens(self) -> int:
        return 0 if self.cache is None else self.cache.matched_tokens


class RoutingPolicy(Protocol):
    """Choose among a nonempty tuple of workers in worker-ID order."""

    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        """Return a candidate worker ID."""
        ...
