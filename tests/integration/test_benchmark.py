import json
import subprocess
import sys
from pathlib import Path

import pytest

from kv_router.benchmarks import (
    BenchmarkConfig,
    FleetConfig,
    Scenario,
    load_config,
    run_benchmark,
    runner,
)
from kv_router.routing import AdaptiveSLOAware, PolicyName, make_policy
from kv_router.workloads import WorkloadConfig, WorkloadTrace


def test_paired_runner_materializes_once_per_seed_and_replays_identically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_generate = runner.generate_trace
    seen: list[int] = []

    def generate(config: WorkloadConfig, seed: int) -> WorkloadTrace:
        seen.append(seed)
        return original_generate(config, seed)

    monkeypatch.setattr(runner, "generate_trace", generate)
    config = BenchmarkConfig(
        scenarios=(Scenario("tiny", WorkloadConfig(duration_us=9000), FleetConfig()),),
        trace_seeds=(3, 9),
        warmup_us=2000,
        policies=(PolicyName.RANDOM, PolicyName.ROUND_ROBIN, PolicyName.ADAPTIVE),
    )
    original = run_benchmark(config)
    assert seen == [3, 9]
    assert original == run_benchmark(config)
    assert original.routing_overhead is None
    assert len(original.runs) == 6
    for seed in config.trace_seeds:
        paired = [item for item in original.runs if item.identity.trace_seed == seed]
        assert {item.identity.policy for item in paired} == set(config.policies)
        assert len({item.identity.trace_id for item in paired}) == 1
        assert len({item.identity.routing_seed for item in paired}) == 1
        assert len({item.metrics.cohort.offered_requests for item in paired}) == 1
    assert len({item.identity.routing_seed for item in original.runs}) == 2

    timed = run_benchmark(config, measure_routing_overhead=True)
    assert timed.runs == original.runs
    assert timed.routing_overhead is not None
    for run, timing in zip(original.runs, timed.routing_overhead, strict=True):
        assert timing.identity == run.identity
        assert timing.decision_ns.count == run.metrics.cohort.offered_requests
        assert timing.decision_ns.mean is not None and timing.decision_ns.mean > 0


def test_adaptive_ablations_use_the_configured_comparator_settings() -> None:
    template = AdaptiveSLOAware(
        freshness_half_life_us=75, queue_weight=0.75, pressure_weight=0.25, slo_weight=3
    )
    assert make_policy("adaptive", adaptive=template) == template
    assert make_policy("adaptive-no-freshness", adaptive=template) == AdaptiveSLOAware(
        None, 0.75, 0.25, 3
    )
    assert make_policy("adaptive-no-pressure", adaptive=template) == AdaptiveSLOAware(
        75, 0.75, 0, 3
    )
    assert make_policy("adaptive-no-slo", adaptive=template) == AdaptiveSLOAware(
        75, 0.75, 0.25, 0
    )


def test_benchmark_cli_writes_deterministic_json_and_resolves_overrides(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "benchmark.json"
    config_path.write_text(
        json.dumps(
            {
                "trace_seeds": [11],
                "policies": ["adaptive", "fixed-weight"],
                "workload": {
                    "duration_us": 9000,
                    "classes": [
                        {
                            "name": "tight",
                            "slo": {"ttft_us": 2000},
                            "prompt_tokens": [48, 50],
                        }
                    ],
                },
                "fleet": {"cache": {"metadata_delay_us": 20}},
                "scenarios": [
                    {"name": "base"},
                    {"name": "override", "fleet": {"worker_count": 3, "cache": None}},
                ],
            }
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.scenarios[0].fleet.cache is not None
    assert config.scenarios[0].fleet.cache.metadata_delay_us == 20
    assert config.scenarios[1].fleet.worker_count == 3
    assert config.scenarios[1].fleet.cache is None
    assert config.scenarios[0].workload.classes[0].prompt_tokens == (48, 50)
    output_path = tmp_path / "results" / "benchmark.json"
    command = [
        sys.executable,
        "-m",
        "kv_router.cli",
        "benchmark",
        "--config",
        str(config_path),
    ]
    subprocess.run([*command, "--output", str(output_path)], check=True)
    output = output_path.read_bytes()
    assert output == subprocess.check_output(command)
    payload = json.loads(output)
    assert payload["schema_version"] == 1
    assert payload["measurement_kind"] == "simulation"
    assert len(payload["source_id"]) == 64
    assert len(payload["runs"]) == 4
    assert payload["routing_overhead"] is None
