import json
import subprocess
import sys
from pathlib import Path


def test_robustness_cli_pairs_outages_controls_and_metadata_scenarios(
    tmp_path: Path,
) -> None:
    config = tmp_path / "faults.json"
    config.write_text(
        json.dumps(
            {
                "fault_seed": 9,
                "earliest_us": 4000,
                "latest_us": 4300,
                "duration_us": 3000,
                "detection_delay_us": 500,
                "benchmark": {
                    "trace_seeds": [11, 12],
                    "policies": ["round-robin", "max-prefix"],
                    "warmup_us": 1000,
                    "workload": {"duration_us": 13000, "arrival_rate_rps": 4000},
                    "scenarios": [
                        {"name": "immediate"},
                        {
                            "name": "delayed",
                            "fleet": {"cache": {"metadata_delay_us": 5000}},
                        },
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    for output in (first, second):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "kv_router.cli",
                "robustness",
                "--config",
                str(config),
                "--output",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    assert first.read_bytes() == second.read_bytes()
    report = json.loads(first.read_text(encoding="utf-8"))
    assert report["measurement_kind"] == "simulation"
    assert len(report["pairs"]) == 8
    assert len(report["summaries"]) == 4
    for seed in (11, 12):
        across_policies = [
            pair for pair in report["pairs"] if pair["identity"]["trace_seed"] == seed
        ]
        first_pair = across_policies[0]
        for pair in across_policies:
            assert pair["identity"]["trace_id"] == first_pair["identity"]["trace_id"]
            assert (
                pair["identity"]["routing_seed"]
                == first_pair["identity"]["routing_seed"]
            )
            assert pair["outage"] == first_pair["outage"]
            assert pair["control"]["failed_requests"] == 0
            assert pair["crash"]["failed_requests"] > 0
    assert (
        sum(
            pair["stale_cache_updates"]
            for pair in report["pairs"]
            if pair["identity"]["scenario"] == "immediate"
        )
        == 0
    )
    assert all(
        pair["stale_cache_updates"] > 0
        for pair in report["pairs"]
        if pair["identity"]["scenario"] == "delayed"
    )
    for summary in report["summaries"]:
        pairs = [
            pair
            for pair in report["pairs"]
            if (pair["identity"]["scenario"], pair["identity"]["policy"])
            == (summary["scenario"], summary["policy"])
        ]
        expected = sum(
            pair["control"]["goodput_requests_per_s"]
            - pair["crash"]["goodput_requests_per_s"]
            for pair in pairs
        ) / len(pairs)
        assert summary["goodput_loss_requests_per_s"]["mean"] == expected
        assert summary["observed_recoveries"] == sum(
            pair["crash"]["first_slo_completion_delay_us"] is not None for pair in pairs
        )
