"""Tune on development data, then run a frozen held-out benchmark."""

from dataclasses import dataclass, replace
from statistics import fmean
from typing import Literal

from ..benchmarks import BenchmarkReport, run_benchmark
from ..routing import AdaptiveSLOAware, PolicyName
from .analysis import StudyAnalysis, analyze
from .config import StudyConfig


@dataclass(frozen=True, slots=True)
class DevelopmentOutcome:
    scenario: str
    trace_seed: int
    trace_id: str
    slo_goodput_rps: float


@dataclass(frozen=True, slots=True)
class CandidateScore:
    policy: PolicyName
    setting: float | AdaptiveSLOAware
    mean_goodput_rps: float
    outcomes: tuple[DevelopmentOutcome, ...]


@dataclass(frozen=True, slots=True)
class TuningReport:
    selected_fixed_weight: float
    selected_adaptive: AdaptiveSLOAware
    fixed_candidates: tuple[CandidateScore, ...]
    adaptive_candidates: tuple[CandidateScore, ...]


@dataclass(frozen=True, slots=True)
class StudyReport:
    schema_version: Literal[1]
    measurement_kind: Literal["simulation"]
    python_version: str
    source_id: str
    protocol: StudyConfig
    tuning: TuningReport
    analysis: StudyAnalysis


def _score(
    report: BenchmarkReport, policy: PolicyName, setting: float | AdaptiveSLOAware
) -> CandidateScore:
    outcomes = tuple(
        DevelopmentOutcome(
            run.identity.scenario,
            run.identity.trace_seed,
            run.identity.trace_id,
            run.metrics.cohort.slo_goodput_requests_per_s,
        )
        for run in report.runs
    )
    return CandidateScore(
        policy, setting, fmean(item.slo_goodput_rps for item in outcomes), outcomes
    )


def tune(config: StudyConfig) -> TuningReport:
    development = replace(
        config.benchmark,
        trace_seeds=config.development_seeds,
        scenarios=tuple(
            scenario
            for scenario in config.core_scenarios
            if scenario.name in config.tuning_scenarios
        ),
    )
    fixed = tuple(
        _score(
            run_benchmark(
                replace(
                    development,
                    policies=(PolicyName.FIXED_WEIGHT,),
                    fixed_cache_weight=weight,
                )
            ),
            PolicyName.FIXED_WEIGHT,
            weight,
        )
        for weight in config.fixed_candidates
    )
    adaptive = tuple(
        _score(
            run_benchmark(
                replace(development, policies=(PolicyName.ADAPTIVE,), adaptive=setting)
            ),
            PolicyName.ADAPTIVE,
            setting,
        )
        for setting in config.adaptive_candidates
    )
    best_fixed = max(range(len(fixed)), key=lambda index: fixed[index].mean_goodput_rps)
    best_adaptive = max(
        range(len(adaptive)), key=lambda index: adaptive[index].mean_goodput_rps
    )
    return TuningReport(
        config.fixed_candidates[best_fixed],
        config.adaptive_candidates[best_adaptive],
        fixed,
        adaptive,
    )


def run_study(config: StudyConfig) -> tuple[StudyReport, BenchmarkReport]:
    tuning = tune(config)
    evaluation = run_benchmark(
        replace(
            config.benchmark,
            fixed_cache_weight=tuning.selected_fixed_weight,
            adaptive=tuning.selected_adaptive,
        )
    )
    development_traces = {
        item.trace_id
        for score in (*tuning.fixed_candidates, *tuning.adaptive_candidates)
        for item in score.outcomes
    }
    if development_traces.intersection(
        run.identity.trace_id for run in evaluation.runs
    ):
        raise ValueError("development and held-out traces share a content fingerprint")
    return StudyReport(
        schema_version=1,
        measurement_kind="simulation",
        python_version=evaluation.python_version,
        source_id=evaluation.source_id,
        protocol=config,
        tuning=tuning,
        analysis=analyze(config, evaluation),
    ), evaluation
