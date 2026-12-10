"""Fixed-window activity and drained request-cohort metrics."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import fmean, pstdev

from ..simulator import (
    LinearLatency,
    Request,
    RequestTiming,
    SimulationResult,
    WorkerConfig,
)
from ..workloads import WorkloadTrace


@dataclass(frozen=True, slots=True)
class Distribution:
    count: int
    mean: float | None
    p50: float | None
    p95: float | None
    p99: float | None


def distribution(values: Iterable[int | float]) -> Distribution:
    samples = sorted(values)
    if not samples:
        return Distribution(0, None, None, None, None)

    def quantile(fraction: float) -> float:
        index = fraction * (len(samples) - 1)
        lower = int(index)
        upper = min(lower + 1, len(samples) - 1)
        return samples[lower] + (index - lower) * (samples[upper] - samples[lower])

    return Distribution(
        len(samples), fmean(samples), quantile(0.50), quantile(0.95), quantile(0.99)
    )


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    offered_requests: int
    completed_requests: int
    slo_met_requests: int
    slo_attainment: float | None


@dataclass(frozen=True, slots=True)
class CohortMetrics:
    offered_requests: int
    completed_requests: int
    failed_requests: int
    rejected_requests: int
    offered_requests_per_s: float
    slo_met_requests: int
    slo_attainment: float | None
    slo_goodput_requests_per_s: float
    in_window_slo_goodput_requests_per_s: float
    ttft_us: Distribution
    end_to_end_us: Distribution
    tpot_us: Distribution
    queue_wait_us: Distribution
    classes: dict[str, ClassMetrics]


@dataclass(frozen=True, slots=True)
class WorkerMetrics:
    worker_id: str
    busy_us: int
    utilization: float
    output_tokens: int
    evicted_blocks: int


@dataclass(frozen=True, slots=True)
class ActivityMetrics:
    start_us: int
    end_us: int
    completed_requests: int
    output_tokens: int
    outstanding_requests_at_end: int
    request_throughput_per_s: float
    output_token_throughput_per_s: float
    evicted_blocks: int
    evictions_per_s: float
    mean_worker_utilization: float
    worker_utilization_stddev: float
    workers: tuple[WorkerMetrics, ...]


@dataclass(frozen=True, slots=True)
class CacheMetrics:
    prompt_tokens_at_prefill: int
    prefill_tokens_avoided: int
    modeled_prefill_savings_us: int | None
    token_hit_ratio: float | None
    mean_observed_minus_realized_tokens: float | None
    mean_metadata_age_us: float | None


@dataclass(frozen=True, slots=True)
class RunMetrics:
    cohort: CohortMetrics
    activity: ActivityMetrics
    cache: CacheMetrics


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def meets_slo(request: Request, timing: RequestTiming) -> bool:
    slo = request.slo
    if slo is None:
        return True
    tpot = timing.tpot_us
    return (
        (slo.ttft_us is None or timing.ttft_us <= slo.ttft_us)
        and (slo.tpot_us is None or tpot is None or tpot <= slo.tpot_us)
        and (slo.end_to_end_us is None or timing.end_to_end_us <= slo.end_to_end_us)
    )


def summarize(
    trace: WorkloadTrace,
    result: SimulationResult,
    *,
    worker_configs: Iterable[WorkerConfig] | None = None,
) -> RunMetrics:
    """Join the input cohort to the drained result and measured activity."""
    measured = result.window
    if measured is None or measured.window.end_us > trace.duration_us:
        raise ValueError(
            "metrics require a measurement window inside the trace horizon"
        )
    window = measured.window
    duration_us = window.end_us - window.start_us
    seconds = duration_us / 1_000_000

    cohort = [
        entry for entry in trace.entries if window.contains(entry.request.arrival_us)
    ]
    completed = {timing.request_id: timing for timing in result.requests}
    failures = (
        {item.request_id: item for item in result.faults.failures}
        if result.faults
        else {}
    )
    rejected = (
        {
            item.request_id: item.rejected_at_us
            for item in result.cache.rejected_requests
        }
        if result.cache
        else {}
    )
    times = []
    satisfied = satisfied_in_window = rejected_count = 0
    by_class: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for entry in cohort:
        request = entry.request
        timing = completed.get(request.request_id)
        met = timing is not None and meets_slo(request, timing)
        by_class[entry.class_name].append((timing is not None, met))
        rejected_count += request.request_id in rejected
        if timing is not None:
            times.append(timing)
            satisfied += met
            satisfied_in_window += met and window.contains(timing.completion_us)

    classes = {}
    for name, outcomes in by_class.items():
        met_count = sum(met for _, met in outcomes)
        classes[name] = ClassMetrics(
            len(outcomes),
            sum(done for done, _ in outcomes),
            met_count,
            _ratio(met_count, len(outcomes)),
        )
    cohort_metrics = CohortMetrics(
        offered_requests=len(cohort),
        completed_requests=len(times),
        failed_requests=len(cohort) - len(times),
        rejected_requests=rejected_count,
        offered_requests_per_s=len(cohort) / seconds,
        slo_met_requests=satisfied,
        slo_attainment=_ratio(satisfied, len(cohort)),
        slo_goodput_requests_per_s=satisfied / seconds,
        in_window_slo_goodput_requests_per_s=satisfied_in_window / seconds,
        ttft_us=distribution(item.ttft_us for item in times),
        end_to_end_us=distribution(item.end_to_end_us for item in times),
        tpot_us=distribution(
            tpot for item in times if (tpot := item.tpot_us) is not None
        ),
        queue_wait_us=distribution(item.queue_wait_us for item in times),
        classes=classes,
    )

    terminal_before_end = (
        {
            item.request_id
            for item in result.requests
            if item.completion_us < window.end_us
        }
        | {key for key, at_us in rejected.items() if at_us < window.end_us}
        | {
            key
            for key, failure in failures.items()
            if failure.failed_at_us < window.end_us
        }
    )
    outstanding = sum(
        entry.request.arrival_us < window.end_us
        and entry.request.request_id not in terminal_before_end
        for entry in trace.entries
    )
    workers = tuple(
        WorkerMetrics(
            item.worker_id,
            item.busy_us,
            item.busy_us / duration_us,
            item.output_tokens,
            item.evicted_blocks,
        )
        for item in measured.workers
    )
    utilizations = [item.utilization for item in workers]
    completed_in_window = sum(
        window.contains(item.completion_us) for item in result.requests
    )
    output_tokens = sum(item.output_tokens for item in workers)
    evictions = sum(item.evicted_blocks for item in workers)
    activity = ActivityMetrics(
        start_us=window.start_us,
        end_us=window.end_us,
        completed_requests=completed_in_window,
        output_tokens=output_tokens,
        outstanding_requests_at_end=outstanding,
        request_throughput_per_s=completed_in_window / seconds,
        output_token_throughput_per_s=output_tokens / seconds,
        evicted_blocks=evictions,
        evictions_per_s=evictions / seconds,
        mean_worker_utilization=fmean(utilizations),
        worker_utilization_stddev=pstdev(utilizations),
        workers=workers,
    )

    prefill_lengths = {item.request_id: item.prompt_token_count for item in times}
    for entry in cohort:
        failure = failures.get(entry.request.request_id)
        if failure is not None and failure.entered_prefill:
            prefill_lengths[entry.request.request_id] = len(entry.request.prompt_tokens)
    cache_requests = (
        [item for item in result.cache.requests if item.request_id in prefill_lengths]
        if result.cache
        else []
    )
    input_tokens = sum(prefill_lengths.values())
    reused_tokens = sum(item.reused_prompt_tokens for item in cache_requests)
    metadata_ages = [
        age
        for item in cache_requests
        if (age := item.observed_on_arrival.age_us) is not None
    ]
    modeled_savings_us = None
    if worker_configs is not None:
        models = {worker.worker_id: worker.latency for worker in worker_configs}
        modeled_savings_us = 0
        for item in cache_requests:
            failure = failures.get(item.request_id)
            if item.reused_prompt_tokens == 0 or (
                failure is not None and failure.emitted_tokens == 0
            ):
                continue
            model = models.get(item.worker_id)
            if not isinstance(model, LinearLatency):
                modeled_savings_us = None
                break
            modeled_savings_us += item.reused_prompt_tokens * model.prefill_us_per_token
            if item.reused_prompt_tokens == prefill_lengths[item.request_id]:
                modeled_savings_us -= model.decode_us_per_token
    cache_metrics = CacheMetrics(
        prompt_tokens_at_prefill=input_tokens,
        prefill_tokens_avoided=reused_tokens,
        modeled_prefill_savings_us=modeled_savings_us,
        token_hit_ratio=_ratio(reused_tokens, input_tokens),
        mean_observed_minus_realized_tokens=fmean(
            item.observed_on_arrival.matched_tokens - item.reused_prompt_tokens
            for item in cache_requests
        )
        if cache_requests
        else None,
        mean_metadata_age_us=fmean(metadata_ages) if metadata_ages else None,
    )
    return RunMetrics(cohort_metrics, activity, cache_metrics)
