from dataclasses import replace

import numpy as np
import pytest

from kv_router.benchmarks import BenchmarkConfig, FleetConfig, Scenario, run_benchmark
from kv_router.benchmarks.metrics import ClassMetrics
from kv_router.experiments.analysis import analyze, bootstrap_mean
from kv_router.experiments.config import LatencySensitivity, StudyConfig
from kv_router.routing import AdaptiveSLOAware, PolicyName
from kv_router.workloads import WorkloadConfig


def study_config() -> StudyConfig:
    workload = WorkloadConfig(duration_us=1000)
    fleet = FleetConfig()
    slower = replace(fleet, latency=replace(fleet.latency, decode_us_per_token=36))
    return StudyConfig(
        study_name="fixture",
        benchmark=BenchmarkConfig(
            scenarios=(
                Scenario("reference", workload, fleet),
                Scenario("second", workload, fleet),
                Scenario("slower", workload, slower),
            ),
            trace_seeds=tuple(range(10, 20)),
            policies=(PolicyName.ADAPTIVE, PolicyName.FIXED_WEIGHT),
        ),
        development_seeds=(1, 2),
        tuning_scenarios=("reference",),
        fixed_candidates=(1,),
        adaptive_candidates=(AdaptiveSLOAware(),),
        bootstrap_resamples=400,
        sensitivity=(LatencySensitivity("slower", "reference"),),
    )


def test_bootstrap_percentile_interval_matches_explicit_resamples() -> None:
    indices = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int64)
    estimate = bootstrap_mean((1.0, 3.0), indices)
    assert estimate.mean == 2
    assert estimate.n_seeds == 2
    assert estimate.lower_95 == pytest.approx(1.075)
    assert estimate.upper_95 == pytest.approx(2.925)


def test_analysis_averages_paired_seed_differences_and_references_sensitivity() -> None:
    config = study_config()
    report = run_benchmark(config.benchmark)
    rows = []
    for run in report.runs:
        identity = run.identity
        offset = {"reference": 0, "second": 4, "slower": -5}[identity.scenario]
        delta = identity.trace_seed - 14 + offset
        adaptive = identity.policy == PolicyName.ADAPTIVE
        offered = 30 if identity.scenario == "second" else 10
        met = (18 if offered == 30 else 7) if adaptive else offered // 2
        cohort = replace(
            run.metrics.cohort,
            slo_goodput_requests_per_s=100 + delta if adaptive else 100,
            classes={"default": ClassMetrics(offered, offered, met, met / offered)},
        )
        rows.append(replace(run, metrics=replace(run.metrics, cohort=cohort)))
    report = replace(report, runs=tuple(rows))

    analysis = analyze(config, report)
    assert analyze(config, report) == analysis
    assert analysis.core_scenarios == ("reference", "second")
    primary = analysis.primary_adaptive_minus_fixed_rps
    assert primary.seed_values == tuple(range(-2, 8))
    assert primary.mean == 2.5 and primary.n_seeds == 10
    assert analysis.scenario_adaptive_minus_fixed_rps["reference"].mean == 0.5
    assert analysis.scenario_adaptive_minus_fixed_rps["slower"].mean == -4.5
    (sensitivity,) = analysis.sensitivity
    assert sensitivity.change_in_goodput_delta_rps.lower_95 == -5
    assert sensitivity.change_in_goodput_delta_rps.upper_95 == -5
    assert (
        analysis.per_class_attainment_pct["default"][PolicyName.ADAPTIVE].mean == 62.5
    )
    assert analysis.per_class_adaptive_minus_fixed_pp["default"].mean == 12.5


def test_incomplete_or_unpaired_evaluation_is_rejected() -> None:
    config = study_config()
    report = run_benchmark(config.benchmark)
    with pytest.raises(ValueError, match="every planned"):
        analyze(config, replace(report, runs=report.runs[1:]))
    first = report.runs[0]
    altered = replace(first, identity=replace(first.identity, trace_id="different"))
    with pytest.raises(ValueError, match="unpaired evaluation"):
        analyze(config, replace(report, runs=(altered, *report.runs[1:])))


def test_study_requires_disjoint_seeds_and_latency_only_sensitivity() -> None:
    config = study_config()
    with pytest.raises(ValueError, match="disjoint"):
        replace(config, development_seeds=(11,))
    with pytest.raises(ValueError, match="10 held-out"):
        replace(config, benchmark=replace(config.benchmark, trace_seeds=(11, 12)))
    *preceding, slower = config.benchmark.scenarios
    altered = replace(slower, fleet=replace(slower.fleet, worker_count=4))
    with pytest.raises(ValueError, match="only worker latency"):
        replace(
            config, benchmark=replace(config.benchmark, scenarios=(*preceding, altered))
        )
