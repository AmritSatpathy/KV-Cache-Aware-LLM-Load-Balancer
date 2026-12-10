import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_study_cli_tunes_then_exports_held_out_pairs_and_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    config_path = tmp_path / "study.json"
    config_path.write_text(
        json.dumps(
            {
                "study_name": "test study",
                "development_seeds": [1, 2],
                "tuning_scenarios": ["reference"],
                "fixed_candidates": [1.0, 0.0],
                "adaptive_candidates": [{}, {"queue_weight": 0.75}],
                "bootstrap_resamples": 100,
                "sensitivity": [{"scenario": "higher-cost", "reference": "reference"}],
                "benchmark": {
                    "trace_seeds": list(range(10, 20)),
                    "policies": ["adaptive", "fixed-weight", "adaptive-no-slo"],
                    "workload": {"duration_us": 7000},
                    "scenarios": [
                        {"name": "reference"},
                        {
                            "name": "higher-cost",
                            "fleet": {"latency": {"decode_us_per_token": 36}},
                        },
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    output, raw = tmp_path / "public", tmp_path / "raw"
    command = [
        sys.executable,
        "-m",
        "kv_router.cli",
        "study",
        "--config",
        str(config_path),
    ]
    subprocess.run(
        [*command, "--output", str(output), "--raw-output", str(raw)], check=True
    )
    report = json.loads((output / "analysis.json").read_text())
    evaluation = json.loads((raw / "evaluation.json").read_text())
    assert len(evaluation["runs"]) == 60
    assert report["measurement_kind"] == "simulation"
    assert report["source_id"] == evaluation["source_id"]
    assert report["analysis"]["primary_adaptive_minus_fixed_rps"]["n_seeds"] == 10
    assert report["analysis"]["core_scenarios"] == ["reference"]
    assert set(report["analysis"]["per_class_attainment_pct"]["default"]) == {
        "adaptive",
        "fixed-weight",
        "adaptive-no-slo",
    }
    tuning = report["tuning"]
    for key, selected, config_key in (
        ("fixed_candidates", "selected_fixed_weight", "fixed_cache_weight"),
        ("adaptive_candidates", "selected_adaptive", "adaptive"),
    ):
        assert len(tuning[key]) == 2
        assert {
            item["trace_seed"] for score in tuning[key] for item in score["outcomes"]
        } == {1, 2}
        assert (
            tuning[selected]
            == max(tuning[key], key=lambda score: score["mean_goodput_rps"])["setting"]
        )
        assert tuning[selected] == evaluation["config"][config_key]
    assert {run["identity"]["trace_seed"] for run in evaluation["runs"]} == set(
        range(10, 20)
    )
    figure_names = (
        "goodput-paired.png",
        "scenario-effects.png",
        "class-attainment.png",
        "latency-sensitivity.png",
    )
    for name in figure_names:
        assert (output / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    replay_output, replay_raw = tmp_path / "replay", tmp_path / "replay-raw"
    subprocess.run(
        [*command, "--output", str(replay_output), "--raw-output", str(replay_raw)],
        check=True,
    )
    for name in ("analysis.json", *figure_names):
        assert (replay_output / name).read_bytes() == (output / name).read_bytes()
    assert (replay_raw / "evaluation.json").read_bytes() == (
        raw / "evaluation.json"
    ).read_bytes()
