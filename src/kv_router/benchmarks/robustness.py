"""Paired no-outage and outage runs with seed-level recovery and tail metrics."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Literal

import numpy as np

from ..experiments.analysis import Estimate, bootstrap_mean
from ..routing import PolicyName, make_policy
from ..simulator import (
    ObservationWindow,
    RequestTiming,
    SimulationResult,
    WorkerOutage,
    simulate_routed,
)
from ..workloads import WorkloadTrace, generate_trace
from ..workloads.faults import generate_outage
from .config import BenchmarkConfig, parse_config
from .metrics import RunMetrics, distribution, meets_slo, summarize
from .runner import RunIdentity, _source_id, routing_seed_for


@dataclass(frozen=True, slots=True)
class RobustnessConfig:
    benchmark: BenchmarkConfig
    fault_seed: int
    earliest_us: int
    latest_us: int
    duration_us: int
    detection_delay_us: int

    def __post_init__(self) -> None:
        fields = (
            self.fault_seed,
            self.earliest_us,
            self.latest_us,
            self.duration_us,
            self.detection_delay_us,
        )
        if not all(type(value) is int for value in fields) or not (
            self.benchmark.warmup_us <= self.earliest_us <= self.latest_us
            and 0 <= self.detection_delay_us <= self.duration_us
            and self.duration_us > 0
            and all(
                self.latest_us + self.duration_us < scenario.workload.duration_us
                for scenario in self.benchmark.scenarios
            )
        ):
            raise ValueError(
                "the crash and recovery must fit inside every observation window"
            )


@dataclass(frozen=True, slots=True)
class ClassTail:
    offered: int
    completed: int
    p95_ttft_us: float | None
    p95_end_to_end_us: float | None


@dataclass(frozen=True, slots=True)
class FaultObservation:
    goodput_requests_per_s: float
    failed_requests: int
    first_slo_completion_delay_us: int | None
    by_class: dict[str, ClassTail]


@dataclass(frozen=True, slots=True)
class FaultPair:
    identity: RunIdentity
    fault_seed: int
    outage: WorkerOutage
    stale_cache_updates: int
    failure_reasons: dict[str, int]
    control: FaultObservation
    crash: FaultObservation


@dataclass(frozen=True, slots=True)
class FaultSummary:
    scenario: str
    policy: PolicyName
    goodput_loss_requests_per_s: Estimate
    observed_recoveries: int
    control_observations: int
    median_recovery_us: float | None
    control_median_us: float | None
    recovery_delay_us: Estimate | None
    class_p95_ttft_delta_us: dict[str, Estimate | None]
    class_p95_end_to_end_delta_us: dict[str, Estimate | None]


@dataclass(frozen=True, slots=True)
class RobustnessReport:
    schema_version: Literal[1]
    measurement_kind: Literal["simulation"]
    config: RobustnessConfig
    source_id: str
    pairs: tuple[FaultPair, ...]
    summaries: tuple[FaultSummary, ...]


def load_robustness_config(path: Path) -> RobustnessConfig:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise TypeError("robustness configuration must be a JSON object")
    values["benchmark"] = parse_config(values["benchmark"])
    return RobustnessConfig(**values)


def _observation(
    trace: WorkloadTrace,
    result: SimulationResult,
    metrics: RunMetrics,
    outage: WorkerOutage,
) -> FaultObservation:
    assert result.window is not None
    window = result.window.window
    entries = {entry.request.request_id: entry for entry in trace.entries}
    by_class: dict[str, list[RequestTiming]] = defaultdict(list)
    recovery: int | None = None
    for timing in result.requests:
        entry = entries[timing.request_id]
        if window.contains(timing.arrival_us):
            by_class[entry.class_name].append(timing)
        if (
            recovery is None
            and timing.worker_id == outage.worker_id
            and timing.arrival_us >= outage.recovery_us
            and window.contains(timing.completion_us)
            and meets_slo(entry.request, timing)
        ):
            recovery = timing.completion_us - outage.recovery_us
    return FaultObservation(
        metrics.cohort.slo_goodput_requests_per_s,
        metrics.cohort.failed_requests,
        recovery,
        {
            name: ClassTail(
                outcomes.offered_requests,
                outcomes.completed_requests,
                distribution(item.ttft_us for item in by_class[name]).p95,
                distribution(item.end_to_end_us for item in by_class[name]).p95,
            )
            for name, outcomes in metrics.cohort.classes.items()
        },
    )


def _summary(pairs: list[FaultPair], seed: int) -> FaultSummary:
    indices = np.random.default_rng(seed).integers(
        len(pairs), size=(10_000, len(pairs)), dtype=np.int64
    )
    recovered = [
        delay
        for pair in pairs
        if (delay := pair.crash.first_slo_completion_delay_us) is not None
    ]
    control = [
        delay
        for pair in pairs
        if (delay := pair.control.first_slo_completion_delay_us) is not None
    ]

    def class_delta(
        name: str, metric: Literal["p95_ttft_us", "p95_end_to_end_us"]
    ) -> Estimate | None:
        values = []
        for pair in pairs:
            control_tail = pair.control.by_class.get(name)
            crash_tail = pair.crash.by_class.get(name)
            if control_tail is None or crash_tail is None:
                return None
            control_value, crash_value = (
                getattr(control_tail, metric),
                getattr(crash_tail, metric),
            )
            if control_value is None or crash_value is None:
                return None
            values.append(crash_value - control_value)
        return bootstrap_mean(tuple(values), indices)

    class_names = sorted({name for pair in pairs for name in pair.control.by_class})
    return FaultSummary(
        pairs[0].identity.scenario,
        pairs[0].identity.policy,
        bootstrap_mean(
            tuple(
                pair.control.goodput_requests_per_s - pair.crash.goodput_requests_per_s
                for pair in pairs
            ),
            indices,
        ),
        len(recovered),
        len(control),
        float(median(recovered)) if recovered else None,
        float(median(control)) if control else None,
        bootstrap_mean(
            tuple(
                float(fault - healthy)
                for fault, healthy in zip(recovered, control, strict=True)
            ),
            indices,
        )
        if len(recovered) == len(control) == len(pairs)
        else None,
        {name: class_delta(name, "p95_ttft_us") for name in class_names},
        {name: class_delta(name, "p95_end_to_end_us") for name in class_names},
    )


def run_robustness(config: RobustnessConfig) -> RobustnessReport:
    pairs: list[FaultPair] = []
    grouped: dict[tuple[str, PolicyName], list[FaultPair]] = defaultdict(list)
    bench = config.benchmark
    for scenario in bench.scenarios:
        window = ObservationWindow(bench.warmup_us, scenario.workload.duration_us)
        workers = scenario.fleet.workers()
        worker_ids = tuple(worker.worker_id for worker in workers)
        for trace_seed in bench.trace_seeds:
            trace = generate_trace(scenario.workload, trace_seed)
            requests = trace.requests
            routing_seed = routing_seed_for(bench.routing_seed, trace_seed)
            fault_seed = routing_seed_for(config.fault_seed, trace_seed)
            outage = generate_outage(
                worker_ids,
                fault_seed,
                earliest_us=config.earliest_us,
                latest_us=config.latest_us,
                duration_us=config.duration_us,
                detection_delay_us=config.detection_delay_us,
            )
            for name in bench.policies:
                observations = []
                for outages in ((), (outage,)):
                    policy = make_policy(
                        name,
                        seed=routing_seed,
                        cache_weight=bench.fixed_cache_weight,
                        adaptive=bench.adaptive,
                    )
                    result = simulate_routed(
                        workers, requests, policy, window=window, outages=outages
                    )
                    metrics = summarize(trace, result, worker_configs=workers)
                    observations.append(_observation(trace, result, metrics, outage))
                assert result.faults is not None
                control, crash = observations
                pair = FaultPair(
                    RunIdentity(
                        scenario.name, trace_seed, trace.trace_id, name, routing_seed
                    ),
                    fault_seed,
                    outage,
                    result.faults.stale_cache_updates,
                    dict(Counter(failure.reason for failure in result.faults.failures)),
                    control,
                    crash,
                )
                pairs.append(pair)
                grouped[scenario.name, name].append(pair)
    bootstrap_seed = routing_seed_for(config.fault_seed, bench.routing_seed)
    return RobustnessReport(
        1,
        "simulation",
        config,
        _source_id(),
        tuple(pairs),
        tuple(_summary(group, bootstrap_seed) for group in grouped.values()),
    )
