"""Summarize held-out, paired seed differences and latency sensitivity."""

from dataclasses import dataclass
from statistics import fmean

import numpy as np
from numpy.typing import NDArray

from ..benchmarks import BenchmarkReport
from ..benchmarks.runner import BenchmarkRun
from ..routing import PolicyName
from .config import StudyConfig

PRIMARY_OUTCOME = "drained-cohort SLO goodput (requests/s)"


@dataclass(frozen=True, slots=True)
class Estimate:
    mean: float
    lower_95: float
    upper_95: float
    n_seeds: int
    seed_values: tuple[float, ...]


def bootstrap_mean(values: tuple[float, ...], indices: NDArray[np.int64]) -> Estimate:
    """Use one common seed resampling matrix for the study's estimates."""
    samples = np.asarray(values, dtype=np.float64)
    means = samples[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return Estimate(fmean(values), float(lower), float(upper), len(values), values)


@dataclass(frozen=True, slots=True)
class SensitivityEffect:
    scenario: str
    reference: str
    change_in_goodput_delta_rps: Estimate


@dataclass(frozen=True, slots=True)
class StudyAnalysis:
    primary_outcome: str
    evaluation_seeds: tuple[int, ...]
    core_scenarios: tuple[str, ...]
    primary_adaptive_minus_fixed_rps: Estimate
    pooled_goodput_rps: dict[PolicyName, Estimate]
    pooled_adaptive_minus_policy_rps: dict[PolicyName, Estimate]
    scenario_adaptive_minus_fixed_rps: dict[str, Estimate]
    per_class_attainment_pct: dict[str, dict[PolicyName, Estimate]]
    per_class_adaptive_minus_fixed_pp: dict[str, Estimate]
    unavailable_classes: tuple[str, ...]
    sensitivity: tuple[SensitivityEffect, ...]


def _paired_runs(
    config: StudyConfig, report: BenchmarkReport
) -> dict[tuple[str, int, PolicyName], BenchmarkRun]:
    bench = config.benchmark
    expected = {
        (scenario.name, seed, policy)
        for scenario in bench.scenarios
        for seed in bench.trace_seeds
        for policy in bench.policies
    }
    indexed = {}
    for run in report.runs:
        identity = run.identity
        key = (identity.scenario, identity.trace_seed, identity.policy)
        if key in indexed:
            raise ValueError(f"duplicate evaluation run {key!r}")
        indexed[key] = run
    if indexed.keys() != expected:
        raise ValueError(
            "evaluation report must contain every planned scenario, seed, and policy"
        )
    for scenario in bench.scenarios:
        for seed in bench.trace_seeds:
            runs = [indexed[scenario.name, seed, policy] for policy in bench.policies]
            pairs = {
                (
                    item.identity.trace_id,
                    item.identity.routing_seed,
                    item.metrics.cohort.offered_requests,
                )
                for item in runs
            }
            if len(pairs) != 1:
                raise ValueError(
                    f"unpaired evaluation runs for {scenario.name!r}, seed {seed}"
                )
    for case in config.sensitivity:
        for seed in bench.trace_seeds:
            first = indexed[case.scenario, seed, PolicyName.ADAPTIVE].identity
            second = indexed[case.reference, seed, PolicyName.ADAPTIVE].identity
            if (first.trace_id, first.routing_seed) != (
                second.trace_id,
                second.routing_seed,
            ):
                raise ValueError(
                    f"unpaired latency sensitivity run for {case.scenario!r}, seed {seed}"
                )
    return indexed


def _difference(left: tuple[float, ...], right: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(a - b for a, b in zip(left, right, strict=True))


def analyze(config: StudyConfig, report: BenchmarkReport) -> StudyAnalysis:
    runs = _paired_runs(config, report)
    seeds = config.benchmark.trace_seeds
    policies = config.benchmark.policies
    scenarios = tuple(scenario.name for scenario in config.core_scenarios)
    indices = np.random.default_rng(config.bootstrap_seed).integers(
        len(seeds), size=(config.bootstrap_resamples, len(seeds)), dtype=np.int64
    )

    def goodput(scenario: str, seed: int, policy: PolicyName) -> float:
        return runs[scenario, seed, policy].metrics.cohort.slo_goodput_requests_per_s

    pooled = {
        policy: tuple(
            fmean(goodput(scenario, seed, policy) for scenario in scenarios)
            for seed in seeds
        )
        for policy in policies
    }
    adaptive = PolicyName.ADAPTIVE
    fixed = PolicyName.FIXED_WEIGHT
    comparisons = {
        policy: bootstrap_mean(_difference(pooled[adaptive], pooled[policy]), indices)
        for policy in policies
        if policy != adaptive
    }
    scenario_effects = {
        scenario.name: bootstrap_mean(
            tuple(
                goodput(scenario.name, seed, adaptive)
                - goodput(scenario.name, seed, fixed)
                for seed in seeds
            ),
            indices,
        )
        for scenario in config.benchmark.scenarios
    }
    sensitivity = tuple(
        SensitivityEffect(
            item.scenario,
            item.reference,
            bootstrap_mean(
                _difference(
                    scenario_effects[item.scenario].seed_values,
                    scenario_effects[item.reference].seed_values,
                ),
                indices,
            ),
        )
        for item in config.sensitivity
    )

    class_names = sorted(
        {
            request_class.name
            for scenario in config.core_scenarios
            for request_class in scenario.workload.classes
        }
    )
    class_attainment = {}
    class_comparisons = {}
    unavailable = []
    for name in class_names:
        by_policy = {}
        for policy in policies:
            values = []
            for seed in seeds:
                outcomes = [
                    item
                    for scenario in scenarios
                    if (
                        item := runs[scenario, seed, policy].metrics.cohort.classes.get(
                            name
                        )
                    )
                    is not None
                ]
                offered = sum(item.offered_requests for item in outcomes)
                if offered:
                    values.append(
                        100 * sum(item.slo_met_requests for item in outcomes) / offered
                    )
            by_policy[policy] = tuple(values)
        if any(len(values) != len(seeds) for values in by_policy.values()):
            unavailable.append(name)
            continue
        class_attainment[name] = {
            policy: bootstrap_mean(values, indices)
            for policy, values in by_policy.items()
        }
        class_comparisons[name] = bootstrap_mean(
            _difference(by_policy[adaptive], by_policy[fixed]), indices
        )

    return StudyAnalysis(
        primary_outcome=PRIMARY_OUTCOME,
        evaluation_seeds=seeds,
        core_scenarios=scenarios,
        primary_adaptive_minus_fixed_rps=comparisons[fixed],
        pooled_goodput_rps={
            policy: bootstrap_mean(values, indices) for policy, values in pooled.items()
        },
        pooled_adaptive_minus_policy_rps=comparisons,
        scenario_adaptive_minus_fixed_rps=scenario_effects,
        per_class_attainment_pct=class_attainment,
        per_class_adaptive_minus_fixed_pp=class_comparisons,
        unavailable_classes=tuple(unavailable),
        sensitivity=sensitivity,
    )
