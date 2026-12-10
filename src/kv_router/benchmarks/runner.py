"""Replay paired traces with deterministic metrics and optional separate timing."""

import platform
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from ..routing import PolicyName, make_policy
from ..simulator import ObservationWindow, simulate_routed
from ..workloads import generate_trace
from .config import BenchmarkConfig
from .metrics import Distribution, RunMetrics, distribution, summarize


@dataclass(frozen=True, slots=True)
class RunIdentity:
    scenario: str
    trace_seed: int
    trace_id: str
    policy: PolicyName
    routing_seed: int


@dataclass(frozen=True, slots=True)
class BenchmarkRun:
    identity: RunIdentity
    metrics: RunMetrics


@dataclass(frozen=True, slots=True)
class RoutingOverhead:
    identity: RunIdentity
    decision_ns: Distribution


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    schema_version: Literal[1]
    measurement_kind: Literal["simulation"]
    python_version: str
    source_id: str
    config: BenchmarkConfig
    runs: tuple[BenchmarkRun, ...]
    routing_overhead: tuple[RoutingOverhead, ...] | None


def _source_id() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = sha256()
    for source in sorted(root.rglob("*.py")):
        digest.update(source.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def routing_seed_for(root_seed: int, trace_seed: int) -> int:
    return int.from_bytes(
        sha256(f"{root_seed}:{trace_seed}".encode()).digest()[:8], "big"
    )


def run_benchmark(
    config: BenchmarkConfig, *, measure_routing_overhead: bool = False
) -> BenchmarkReport:
    """Reuse one materialized trace per scenario and trace seed."""
    runs: list[BenchmarkRun] = []
    overhead: list[RoutingOverhead] = []
    for scenario in config.scenarios:
        window = ObservationWindow(config.warmup_us, scenario.workload.duration_us)
        workers = scenario.fleet.workers()
        for trace_seed in config.trace_seeds:
            trace = generate_trace(scenario.workload, trace_seed)
            requests = trace.requests
            routing_seed = routing_seed_for(config.routing_seed, trace_seed)
            for name in config.policies:
                identity = RunIdentity(
                    scenario.name, trace_seed, trace.trace_id, name, routing_seed
                )
                policy = make_policy(
                    name,
                    seed=routing_seed,
                    cache_weight=config.fixed_cache_weight,
                    adaptive=config.adaptive,
                )
                result = simulate_routed(workers, requests, policy, window=window)
                runs.append(
                    BenchmarkRun(
                        identity, summarize(trace, result, worker_configs=workers)
                    )
                )
                if measure_routing_overhead:
                    samples_ns: list[int] = []
                    timed_policy = make_policy(
                        name,
                        seed=routing_seed,
                        cache_weight=config.fixed_cache_weight,
                        adaptive=config.adaptive,
                    )
                    timed = simulate_routed(
                        workers, requests, timed_policy, on_route_ns=samples_ns.append
                    )
                    assert timed.routing is not None
                    measured_samples = (
                        sample
                        for decision, sample in zip(
                            timed.routing, samples_ns, strict=True
                        )
                        if window.contains(decision.arrival_us)
                    )
                    overhead.append(
                        RoutingOverhead(identity, distribution(measured_samples))
                    )
    return BenchmarkReport(
        schema_version=1,
        measurement_kind="simulation",
        python_version=platform.python_version(),
        source_id=_source_id(),
        config=config,
        runs=tuple(runs),
        routing_overhead=tuple(overhead) if measure_routing_overhead else None,
    )
