"""Baseline routing policies for use with the simulator's shared observations."""

import math
from dataclasses import dataclass, replace
from enum import StrEnum
from random import Random

from .adaptive import AdaptiveSLOAware
from .model import RoutingPolicy, RoutingRequest, WorkerObservation


class RandomRouting:
    def __init__(self, seed: int = 0) -> None:
        self._rng = Random(seed)

    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        return self._rng.choice(workers).worker_id


class RoundRobin:
    def __init__(self) -> None:
        self._index = 0

    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        worker = workers[self._index % len(workers)]
        self._index += 1
        return worker.worker_id


def _outstanding_key(worker: WorkerObservation) -> tuple[int, str]:
    return worker.outstanding_requests, worker.worker_id


class LeastOutstanding:
    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        return min(workers, key=_outstanding_key).worker_id


def _projected_work_us(request: RoutingRequest, worker: WorkerObservation) -> int:
    return worker.estimated_work_us + worker.cost.work_us(
        request.prompt_token_count, request.output_token_hint - 1
    )


class LeastEstimatedWorkload:
    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        return min(
            workers,
            key=lambda worker: (_projected_work_us(request, worker), worker.worker_id),
        ).worker_id


class MaxPrefixReuse:
    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        return min(
            workers, key=lambda worker: (-worker.cached_prompt_tokens, worker.worker_id)
        ).worker_id


@dataclass(frozen=True, slots=True)
class FixedWeightCacheLoad:
    cache_weight: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.cache_weight) or self.cache_weight < 0:
            raise ValueError("cache_weight must be finite and nonnegative")

    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        weight, scale = self.cache_weight.as_integer_ratio()

        def score(worker: WorkerObservation) -> tuple[int, str]:
            uncached = request.prompt_token_count - worker.cached_prompt_tokens
            cold_prefill_us = worker.cost.work_us(request.prompt_token_count, 0)
            decode_equivalents = int(uncached == 0)
            cached_prefill_us = worker.cost.work_us(uncached, decode_equivalents)
            return (
                scale * _projected_work_us(request, worker)
                - weight * (cold_prefill_us - cached_prefill_us),
                worker.worker_id,
            )

        return min(workers, key=score).worker_id


@dataclass(frozen=True, slots=True)
class LoadThresholdAffinity:
    """Prefer a prefix hit if the affinity worker is within a load gap."""

    min_matched_tokens: int = 1
    max_outstanding_gap: int = 1

    def __post_init__(self) -> None:
        if type(self.min_matched_tokens) is not int or self.min_matched_tokens < 1:
            raise ValueError("min_matched_tokens must be a positive integer")
        if type(self.max_outstanding_gap) is not int or self.max_outstanding_gap < 0:
            raise ValueError("max_outstanding_gap must be a nonnegative integer")

    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        least_loaded = min(workers, key=_outstanding_key)
        affinity = min(
            workers,
            key=lambda worker: (
                -worker.cached_prompt_tokens,
                *_outstanding_key(worker),
            ),
        )
        if (
            affinity.cached_prompt_tokens >= self.min_matched_tokens
            and affinity.outstanding_requests
            <= least_loaded.outstanding_requests + self.max_outstanding_gap
        ):
            return affinity.worker_id
        return least_loaded.worker_id


class PolicyName(StrEnum):
    RANDOM = "random"
    ROUND_ROBIN = "round-robin"
    LEAST_OUTSTANDING = "least-outstanding"
    LEAST_WORKLOAD = "least-workload"
    MAX_PREFIX = "max-prefix"
    FIXED_WEIGHT = "fixed-weight"
    LOAD_THRESHOLD_AFFINITY = "load-threshold-affinity"
    ADAPTIVE = "adaptive"
    ADAPTIVE_NO_FRESHNESS = "adaptive-no-freshness"
    ADAPTIVE_NO_PRESSURE = "adaptive-no-pressure"
    ADAPTIVE_NO_SLO = "adaptive-no-slo"


def make_policy(
    name: PolicyName | str,
    *,
    seed: int = 0,
    cache_weight: float = 1.0,
    adaptive: AdaptiveSLOAware | None = None,
) -> RoutingPolicy:
    """Construct a fresh policy for one replay."""
    if adaptive is None:
        adaptive = AdaptiveSLOAware()
    match PolicyName(name):
        case PolicyName.RANDOM:
            return RandomRouting(seed)
        case PolicyName.ROUND_ROBIN:
            return RoundRobin()
        case PolicyName.LEAST_OUTSTANDING:
            return LeastOutstanding()
        case PolicyName.LEAST_WORKLOAD:
            return LeastEstimatedWorkload()
        case PolicyName.MAX_PREFIX:
            return MaxPrefixReuse()
        case PolicyName.FIXED_WEIGHT:
            return FixedWeightCacheLoad(cache_weight)
        case PolicyName.LOAD_THRESHOLD_AFFINITY:
            return LoadThresholdAffinity()
        case PolicyName.ADAPTIVE:
            return adaptive
        case PolicyName.ADAPTIVE_NO_FRESHNESS:
            return replace(adaptive, freshness_half_life_us=None)
        case PolicyName.ADAPTIVE_NO_PRESSURE:
            return replace(adaptive, pressure_weight=0)
        case PolicyName.ADAPTIVE_NO_SLO:
            return replace(adaptive, slo_weight=0)
