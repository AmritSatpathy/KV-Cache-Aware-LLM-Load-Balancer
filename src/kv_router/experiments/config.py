"""Study protocol, development grids, and held-out benchmark settings."""

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from ..benchmarks import BenchmarkConfig, Scenario
from ..benchmarks.config import parse_config
from ..routing import AdaptiveSLOAware, PolicyName


@dataclass(frozen=True, slots=True)
class LatencySensitivity:
    scenario: str
    reference: str


@dataclass(frozen=True, slots=True)
class StudyConfig:
    study_name: str
    benchmark: BenchmarkConfig
    development_seeds: tuple[int, ...]
    tuning_scenarios: tuple[str, ...]
    fixed_candidates: tuple[float, ...]
    adaptive_candidates: tuple[AdaptiveSLOAware, ...]
    bootstrap_seed: int = 6200
    bootstrap_resamples: int = 10_000
    sensitivity: tuple[LatencySensitivity, ...] = ()

    def __post_init__(self) -> None:
        if not self.study_name:
            raise ValueError("study_name must be nonempty")
        if len(self.benchmark.trace_seeds) < 10:
            raise ValueError("a study requires at least 10 held-out seeds")
        development = set(self.development_seeds)
        if (
            not development
            or any(type(seed) is not int for seed in development)
            or len(development) != len(self.development_seeds)
            or development.intersection(self.benchmark.trace_seeds)
        ):
            raise ValueError(
                "development seeds must be unique integers disjoint from held-out seeds"
            )
        if not {PolicyName.ADAPTIVE, PolicyName.FIXED_WEIGHT}.issubset(
            self.benchmark.policies
        ):
            raise ValueError("the study requires adaptive and fixed-weight policies")

        fixed = self.fixed_candidates
        adaptive = self.adaptive_candidates
        if (
            not fixed
            or len(fixed) != len(set(fixed))
            or any(not math.isfinite(weight) or weight < 0 for weight in fixed)
        ):
            raise ValueError(
                "fixed candidates must be unique finite nonnegative weights"
            )
        if not adaptive or len(adaptive) != len(set(adaptive)):
            raise ValueError("adaptive candidates must be nonempty and unique")
        if type(self.bootstrap_seed) is not int or self.bootstrap_seed < 0:
            raise ValueError("bootstrap_seed must be a nonnegative integer")
        if type(self.bootstrap_resamples) is not int or self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be a positive integer")

        scenarios = {scenario.name: scenario for scenario in self.benchmark.scenarios}
        sensitivity_names = {item.scenario for item in self.sensitivity}
        if len(sensitivity_names) != len(self.sensitivity):
            raise ValueError("latency sensitivity scenarios must be unique")
        core_names = scenarios.keys() - sensitivity_names
        if (
            not self.tuning_scenarios
            or len(set(self.tuning_scenarios)) != len(self.tuning_scenarios)
            or not set(self.tuning_scenarios).issubset(core_names)
        ):
            raise ValueError("tuning_scenarios must contain unique core scenario names")
        for item in self.sensitivity:
            if item.scenario not in scenarios or item.reference not in core_names:
                raise ValueError(
                    "latency sensitivity requires an evaluated case and a core reference"
                )
            case, reference = scenarios[item.scenario], scenarios[item.reference]
            if (
                case.workload != reference.workload
                or case.fleet == reference.fleet
                or replace(
                    case.fleet,
                    latency=reference.fleet.latency,
                    alternate_latency=reference.fleet.alternate_latency,
                )
                != reference.fleet
            ):
                raise ValueError(
                    "a latency sensitivity case must change only worker latency"
                )

    @property
    def core_scenarios(self) -> tuple[Scenario, ...]:
        sensitivity_names = {item.scenario for item in self.sensitivity}
        return tuple(
            scenario
            for scenario in self.benchmark.scenarios
            if scenario.name not in sensitivity_names
        )


def load_study_config(path: Path) -> StudyConfig:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise TypeError("study configuration must be a JSON object")
    values["benchmark"] = parse_config(values["benchmark"])
    for key in ("development_seeds", "tuning_scenarios", "fixed_candidates"):
        values[key] = tuple(values[key])
    values["adaptive_candidates"] = tuple(
        AdaptiveSLOAware(**candidate) for candidate in values["adaptive_candidates"]
    )
    values["sensitivity"] = tuple(
        LatencySensitivity(**case) for case in values.get("sensitivity", ())
    )
    return StudyConfig(**values)
