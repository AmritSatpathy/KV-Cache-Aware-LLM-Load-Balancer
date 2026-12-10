"""Estimate service work and deadline pressure from arrival-time observations."""

import math
from dataclasses import dataclass

from .model import RoutingRequest, WorkerObservation


@dataclass(frozen=True, slots=True)
class AdaptiveEstimate:
    """Per-candidate estimates, in tokens, fractions, and microseconds."""

    cache_confidence: float
    uncached_prompt_tokens: float
    prefill_work_us: float
    queue_wait_us: float
    ttft_us: float
    tpot_us: float | None
    end_to_end_us: float
    cache_pressure: float
    slo_tardiness_us: float
    score_us: float


def _queue_wait_us(worker: WorkerObservation) -> float:
    ahead = worker.outstanding_requests
    full_wave_slots = (ahead // worker.max_sequences) * worker.max_sequences
    wave_work_us = worker.estimated_work_us * full_wave_slots / max(1, ahead)
    elapsed_us = worker.iteration_elapsed_us
    if elapsed_us is None:
        return wave_work_us

    busy_iteration_us = worker.cost.iteration_overhead_us + worker.cost.work_us(
        worker.active_prefill_tokens, worker.active_decodes
    )
    # Both proxies include current work. Adding them would count it twice.
    return max(wave_work_us, busy_iteration_us - elapsed_us)


def _late_us(predicted_us: float, budget_us: int | None) -> float:
    return 0.0 if budget_us is None else max(0.0, predicted_us - budget_us)


@dataclass(frozen=True, slots=True)
class AdaptiveSLOAware:
    """Balance expected worker time, cache pressure, and predicted SLO misses."""

    freshness_half_life_us: int | None = 50
    queue_weight: float = 0.25
    pressure_weight: float = 0.5
    slo_weight: float = 2.0

    def __post_init__(self) -> None:
        half_life = self.freshness_half_life_us
        if half_life is not None and (type(half_life) is not int or half_life < 1):
            raise ValueError("freshness_half_life_us must be a positive integer")
        for name, value in (
            ("queue_weight", self.queue_weight),
            ("pressure_weight", self.pressure_weight),
            ("slo_weight", self.slo_weight),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    def estimate(
        self, request: RoutingRequest, worker: WorkerObservation
    ) -> AdaptiveEstimate:
        cache_confidence = cache_pressure = 0.0
        cache = worker.cache
        if cache is not None:
            age_us = cache.age_us
            if age_us is not None:
                half_life = self.freshness_half_life_us
                cache_confidence = (
                    1.0 if half_life is None else 2.0 ** (-max(0, age_us) / half_life)
                )
                occupancy = cache.occupancy
                cache_pressure = occupancy.used_blocks / occupancy.capacity_blocks

        cost = worker.cost
        matched = worker.cached_prompt_tokens
        uncached = request.prompt_token_count - cache_confidence * matched
        prefill_work_us = uncached * cost.prefill_us_per_token
        if matched == request.prompt_token_count:
            # A hit on the entire prompt still requires first-token work.
            prefill_work_us += cache_confidence * cost.decode_us_per_token

        queue_wait_us = _queue_wait_us(worker)
        co_decodes = min(worker.active_decodes, worker.max_sequences - 1)
        shared_decode_us = co_decodes * cost.decode_us_per_token
        first_token_work_us = prefill_work_us + cost.iteration_overhead_us
        solo_decode_us = cost.decode_us_per_token + cost.iteration_overhead_us
        decode_steps = request.output_token_hint - 1
        decode_iteration_us = solo_decode_us + shared_decode_us
        ttft_us = queue_wait_us + first_token_work_us + shared_decode_us
        end_to_end_us = ttft_us + decode_steps * decode_iteration_us

        slo_tardiness_us = 0.0
        if request.slo is not None:
            slo = request.slo
            slo_tardiness_us = (
                _late_us(ttft_us, slo.ttft_us)
                + decode_steps * _late_us(decode_iteration_us, slo.tpot_us)
                + _late_us(end_to_end_us, slo.end_to_end_us)
            )

        score_us = (
            first_token_work_us
            + decode_steps * solo_decode_us
            + self.queue_weight * queue_wait_us
            + self.pressure_weight * cache_pressure**2 * prefill_work_us
            + self.slo_weight * slo_tardiness_us
        )
        return AdaptiveEstimate(
            cache_confidence=cache_confidence,
            uncached_prompt_tokens=uncached,
            prefill_work_us=prefill_work_us,
            queue_wait_us=queue_wait_us,
            ttft_us=ttft_us,
            tpot_us=decode_iteration_us if decode_steps else None,
            end_to_end_us=end_to_end_us,
            cache_pressure=cache_pressure,
            slo_tardiness_us=slo_tardiness_us,
            score_us=score_us,
        )

    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        return min(
            workers,
            key=lambda worker: (
                self.estimate(request, worker).score_us,
                worker.worker_id,
            ),
        ).worker_id
