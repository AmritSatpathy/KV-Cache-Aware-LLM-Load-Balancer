"""Typed benchmark settings and a JSON loader for named scenario overrides."""

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..cache import CacheConfig
from ..routing import AdaptiveSLOAware, LatencySLO, PolicyName
from ..simulator import LinearLatency, WorkerConfig
from ..workloads import ArrivalPattern, RequestClass, WorkloadConfig


@dataclass(frozen=True, slots=True)
class FleetConfig:
    worker_count: int = 2
    max_sequences: int = 4
    latency: LinearLatency = field(
        default_factory=lambda: LinearLatency(14, 24, overhead_us=15)
    )
    cache: CacheConfig | None = field(default_factory=lambda: CacheConfig(64, 8))
    alternate_latency: LinearLatency | None = None

    def __post_init__(self) -> None:
        if type(self.worker_count) is not int or self.worker_count < 1:
            raise ValueError("worker_count must be a positive integer")
        if type(self.max_sequences) is not int or self.max_sequences < 1:
            raise ValueError("max_sequences must be a positive integer")

    def workers(self) -> tuple[WorkerConfig, ...]:
        return tuple(
            WorkerConfig(
                f"worker-{index:04d}",
                self.max_sequences,
                self.alternate_latency
                if index % 2 and self.alternate_latency is not None
                else self.latency,
                cache=self.cache,
            )
            for index in range(self.worker_count)
        )


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    workload: WorkloadConfig
    fleet: FleetConfig


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    scenarios: tuple[Scenario, ...]
    trace_seeds: tuple[int, ...] = (42,)
    routing_seed: int = 0
    warmup_us: int = 0
    policies: tuple[PolicyName, ...] = tuple(PolicyName)
    fixed_cache_weight: float = 1.0
    adaptive: AdaptiveSLOAware = field(default_factory=AdaptiveSLOAware)

    def __post_init__(self) -> None:
        scenario_names = [item.name for item in self.scenarios]
        if (
            not scenario_names
            or not all(scenario_names)
            or len(set(scenario_names)) != len(scenario_names)
        ):
            raise ValueError("scenarios must have unique, nonempty names")
        if not self.trace_seeds or any(
            type(seed) is not int for seed in self.trace_seeds
        ):
            raise ValueError("trace_seeds must contain at least one integer seed")
        if (
            len(set(self.trace_seeds)) != len(self.trace_seeds)
            or type(self.routing_seed) is not int
        ):
            raise ValueError(
                "trace seeds must be unique and routing_seed must be an integer"
            )
        if not self.policies or len(set(self.policies)) != len(self.policies):
            raise ValueError("policies must be nonempty and unique")
        for name in self.policies:
            PolicyName(name)
        if type(self.warmup_us) is not int or not all(
            0 <= self.warmup_us < item.workload.duration_us for item in self.scenarios
        ):
            raise ValueError(
                "warmup_us must be an integer inside every scenario horizon"
            )
        if not math.isfinite(self.fixed_cache_weight) or self.fixed_cache_weight < 0:
            raise ValueError("fixed_cache_weight must be finite and nonnegative")


def _request_class(values: dict[str, Any]) -> RequestClass:
    options = dict(values)
    for name in ("prompt_tokens", "output_tokens"):
        if name in options:
            options[name] = tuple(options[name])
    if options.get("slo") is not None:
        options["slo"] = LatencySLO(**options["slo"])
    return RequestClass(**options)


def _workload(base: WorkloadConfig, values: dict[str, Any]) -> WorkloadConfig:
    options = dict(values)
    if "arrival_pattern" in options:
        options["arrival_pattern"] = ArrivalPattern(options["arrival_pattern"])
    if "classes" in options:
        options["classes"] = tuple(_request_class(item) for item in options["classes"])
    return replace(base, **options)


def _fleet(base: FleetConfig, values: dict[str, Any]) -> FleetConfig:
    options = dict(values)
    if "latency" in options:
        options["latency"] = replace(base.latency, **options["latency"])
    if "alternate_latency" in options and options["alternate_latency"] is not None:
        latency = base.alternate_latency or options.get("latency", base.latency)
        options["alternate_latency"] = replace(latency, **options["alternate_latency"])
    if "cache" in options and options["cache"] is not None:
        options["cache"] = replace(base.cache or CacheConfig(64, 8), **options["cache"])
    return replace(base, **options)


def load_config(path: Path) -> BenchmarkConfig:
    """Resolve a base workload and fleet plus named scenario overrides."""
    return parse_config(json.loads(path.read_text(encoding="utf-8")))


def parse_config(values: dict[str, Any]) -> BenchmarkConfig:
    if not isinstance(values, dict):
        raise TypeError("benchmark configuration must be a JSON object")
    values = dict(values)
    base_workload = _workload(WorkloadConfig(), values.pop("workload", {}))
    base_fleet = _fleet(FleetConfig(), values.pop("fleet", {}))

    scenarios = []
    for item in values.pop("scenarios", [{"name": "reference"}]):
        options = dict(item)
        options["workload"] = _workload(base_workload, options.get("workload", {}))
        options["fleet"] = _fleet(base_fleet, options.get("fleet", {}))
        scenarios.append(Scenario(**options))
    if "trace_seeds" in values:
        values["trace_seeds"] = tuple(values["trace_seeds"])
    if "policies" in values:
        values["policies"] = tuple(PolicyName(name) for name in values["policies"])
    if "adaptive" in values:
        values["adaptive"] = AdaptiveSLOAware(**values["adaptive"])
    return BenchmarkConfig(scenarios=tuple(scenarios), **values)
