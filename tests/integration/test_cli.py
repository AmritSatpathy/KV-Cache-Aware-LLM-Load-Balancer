import json
import subprocess
import sys


def run_demo(seed: int, *options: str) -> bytes:
    return subprocess.check_output(
        [
            sys.executable,
            "-m",
            "kv_router.cli",
            "simulate",
            "--seed",
            str(seed),
            *options,
        ]
    )


def test_seeded_demo_replays_byte_identically() -> None:
    output = run_demo(43)
    assert output == run_demo(43)
    result = json.loads(output)
    other_seed = json.loads(run_demo(44))
    assert result["seed"] == 43
    assert len(result["requests"]) == 8
    assert result["requests"] != other_seed["requests"]
    assert set(result) == {"seed", "finished_at_us", "requests", "workers"}


def test_cache_enabled_cli_emits_deterministic_cache_stats() -> None:
    options = (
        "--cache-blocks",
        "8",
        "--block-size-tokens",
        "2",
        "--metadata-delay-us",
        "6",
    )
    output = run_demo(42, *options)
    assert output == run_demo(42, *options)
    result = json.loads(output)
    assert len(result["requests"]) == len(result["cache"]["requests"]) == 8
    assert any(
        request["reused_prompt_tokens"] for request in result["cache"]["requests"]
    )
    assert result["cache"]["last_delivery_us"] > result["finished_at_us"]


def test_routing_seed_changes_placement_without_changing_the_cli_trace() -> None:
    original = run_demo(42, "--policy", "random", "--routing-seed", "0")
    assert original == run_demo(42, "--policy", "random", "--routing-seed", "0")
    first = json.loads(original)
    second = json.loads(run_demo(42, "--policy", "random", "--routing-seed", "1"))
    assert first["routing"] != second["routing"]
    for result in (first, second):
        assert len(result["routing"]) == 8

    def request_trace(run: dict) -> list[tuple]:
        return sorted(
            (
                item["request_id"],
                item["arrival_us"],
                item["prompt_token_count"],
                item["output_token_count"],
            )
            for item in run["requests"]
        )

    assert (
        request_trace(first)
        == request_trace(second)
        == request_trace(json.loads(run_demo(42)))
    )


def test_adaptive_cli_runs_reproducibly_with_latency_budgets() -> None:
    options = (
        "--policy",
        "adaptive",
        "--slo-ttft-us",
        "18",
        "--slo-tpot-us",
        "6",
        "--slo-e2e-us",
        "40",
        "--cache-blocks",
        "8",
        "--metadata-delay-us",
        "6",
    )
    output = run_demo(42, *options)
    assert output == run_demo(42, *options)
    report = json.loads(output)
    assert len(report["requests"]) == len(report["routing"]) == 8
