"""Run simulated routing experiments or serve HTTP inference requests."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from random import Random

from .benchmarks import load_config, run_benchmark
from .cache import CacheConfig
from .routing import LatencySLO, PolicyName, make_policy
from .simulator import (
    AssignedRequest,
    LinearLatency,
    Request,
    WorkerConfig,
    simulate,
    simulate_routed,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="kv-router", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("simulate", help="replay a small synthetic trace")
    demo.add_argument(
        "--seed", type=int, default=0, help="demo trace seed (default: 0)"
    )
    demo.add_argument(
        "--cache-blocks", type=int, help="enable KV cache with this capacity per worker"
    )
    demo.add_argument(
        "--block-size-tokens", type=int, help="tokens per KV block (default: 2)"
    )
    demo.add_argument(
        "--metadata-delay-us", type=int, help="virtual cache update delay (default: 0)"
    )
    demo.add_argument("--policy", type=PolicyName, choices=list(PolicyName))
    demo.add_argument(
        "--routing-seed", type=int, help="random policy seed (default: 0)"
    )
    demo.add_argument(
        "--cache-weight", type=float, help="fixed-weight cache credit (default: 1)"
    )
    demo.add_argument("--slo-ttft-us", type=int, help="TTFT budget per demo request")
    demo.add_argument("--slo-tpot-us", type=int, help="TPOT budget per demo request")
    demo.add_argument(
        "--slo-e2e-us", type=int, help="end-to-end budget per demo request"
    )
    benchmark = commands.add_parser("benchmark", help="run paired synthetic scenarios")
    benchmark.add_argument(
        "--config", type=Path, required=True, help="JSON benchmark configuration"
    )
    benchmark.add_argument(
        "--output", type=Path, help="write the JSON report to this path"
    )
    benchmark.add_argument(
        "--measure-routing-overhead",
        action="store_true",
        help="time routing in a separate replay",
    )
    study = commands.add_parser(
        "study", help="tune, evaluate, and plot a paired policy study"
    )
    study.add_argument("--config", type=Path, required=True, help="JSON study protocol")
    study.add_argument(
        "--output", type=Path, required=True, help="directory for analysis and figures"
    )
    study.add_argument(
        "--raw-output",
        type=Path,
        help="directory for the optional full evaluation JSON",
    )
    serve = commands.add_parser("serve", help="run the HTTP routing gateway")
    serve.add_argument(
        "--config", type=Path, required=True, help="JSON serving configuration"
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    mock = commands.add_parser("mock-worker", help="run a CPU mock inference worker")
    mock.add_argument("--worker-id", default="mock-worker")
    mock.add_argument("--model", default="mock")
    mock.add_argument("--host", default="127.0.0.1")
    mock.add_argument("--port", type=int, default=8101)
    mock.add_argument("--token-delay-s", type=float, default=0.01)
    smoke = commands.add_parser(
        "vllm-smoke", help="measure two HTTP completions through a gateway"
    )
    smoke.add_argument("--gateway", default="http://127.0.0.1:8000")
    smoke.add_argument("--model", required=True, help="gateway model name")
    smoke.add_argument("--max-output-tokens", type=int, default=32)
    robustness = commands.add_parser(
        "robustness", help="replay paired worker outages and controls"
    )
    robustness.add_argument("--config", type=Path, required=True)
    robustness.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "robustness":
        _run_robustness(args, robustness)
        return
    if args.command == "vllm-smoke":
        _run_vllm_smoke(args, smoke)
        return
    if args.command in ("serve", "mock-worker"):
        _serve(args, serve if args.command == "serve" else mock)
        return
    if args.command == "study":
        _run_study(args, study)
        return
    if args.command == "benchmark":
        _run_benchmark(args, benchmark)
        return

    _run_demo(args, demo)


def _run_robustness(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from .benchmarks.robustness import load_robustness_config, run_robustness

    try:
        report = run_robustness(load_robustness_config(args.config))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(asdict(report), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


def _run_vllm_smoke(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        from httpx import Client, HTTPError, InvalidURL

        from .serving.smoke import run_smoke
    except ModuleNotFoundError:
        parser.error("install the serving extra with uv sync --locked --extra serving")

    try:
        with Client(base_url=args.gateway, timeout=30, trust_env=False) as client:
            report = run_smoke(client, args.model, args.max_output_tokens)
    except (HTTPError, InvalidURL, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(report), indent=2, allow_nan=False))


def _serve(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        import uvicorn

        from .serving.gateway import create_app
        from .serving.mock import create_mock_app
        from .serving.models import ServingConfig
    except ModuleNotFoundError:
        parser.error("install the serving extra with uv sync --locked --extra serving")

    try:
        if args.command == "serve":
            config = ServingConfig.model_validate_json(
                args.config.read_text(encoding="utf-8")
            )
            application = create_app(
                config, admin_token=os.getenv("KV_ROUTER_ADMIN_TOKEN")
            )
        else:
            application = create_mock_app(
                args.worker_id, model=args.model, token_delay_s=args.token_delay_s
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    uvicorn.run(application, host=args.host, port=args.port)


def _run_study(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from .experiments.config import load_study_config
    from .experiments.plots import write_plots
    from .experiments.runner import run_study

    try:
        config = load_study_config(args.config)
        report, evaluation = run_study(config)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "analysis.json").write_text(
            json.dumps(asdict(report), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        write_plots(report.analysis, args.output)
        if args.raw_output is not None:
            args.raw_output.mkdir(parents=True, exist_ok=True)
            (args.raw_output / "evaluation.json").write_text(
                json.dumps(asdict(evaluation), indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))


def _run_benchmark(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        config = load_config(args.config)
        report = run_benchmark(
            config, measure_routing_overhead=args.measure_routing_overhead
        )
        payload = json.dumps(asdict(report), indent=2, allow_nan=False)
        if args.output is None:
            print(payload)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


def _run_demo(args: argparse.Namespace, demo: argparse.ArgumentParser) -> None:
    if args.policy is None and args.routing_seed is not None:
        demo.error("--routing-seed requires --policy")
    if args.cache_weight is not None and args.policy != PolicyName.FIXED_WEIGHT:
        demo.error("--cache-weight requires --policy fixed-weight")

    cache = None
    if args.cache_blocks is not None:
        try:
            cache = CacheConfig(
                capacity_blocks=args.cache_blocks,
                block_size_tokens=2
                if args.block_size_tokens is None
                else args.block_size_tokens,
                metadata_delay_us=0
                if args.metadata_delay_us is None
                else args.metadata_delay_us,
            )
        except ValueError as exc:
            demo.error(str(exc))
    elif args.block_size_tokens is not None or args.metadata_delay_us is not None:
        demo.error("--block-size-tokens and --metadata-delay-us require --cache-blocks")

    slo = None
    budgets = (args.slo_ttft_us, args.slo_tpot_us, args.slo_e2e_us)
    if any(value is not None for value in budgets):
        try:
            slo = LatencySLO(*budgets)
        except ValueError as exc:
            demo.error(str(exc))

    workers = (
        WorkerConfig("worker-a", 2, LinearLatency(2, 3, overhead_us=1), cache=cache),
        WorkerConfig("worker-b", 1, LinearLatency(3, 5, overhead_us=1), cache=cache),
    )
    rng = Random(args.seed)
    arrivals = []
    for index in range(8):
        arrivals.append(
            Request(
                request_id=f"request-{index}",
                arrival_us=index * 5,
                prompt_tokens=tuple(range(rng.randint(2, 8))),
                output_token_count=rng.randint(1, 5),
                slo=slo,
            )
        )

    if args.policy is None:
        assigned = (
            AssignedRequest(request, workers[index % len(workers)].worker_id)
            for index, request in enumerate(arrivals)
        )
        result = simulate(workers, assigned)
    else:
        try:
            policy = make_policy(
                args.policy,
                seed=0 if args.routing_seed is None else args.routing_seed,
                cache_weight=1.0 if args.cache_weight is None else args.cache_weight,
            )
        except ValueError as exc:
            demo.error(str(exc))
        result = simulate_routed(workers, arrivals, policy)

    report = asdict(result)
    if result.cache is None:
        del report["cache"]
    if result.routing is None:
        del report["routing"]
    if result.window is None:
        del report["window"]
    if result.faults is None:
        del report["faults"]
    print(json.dumps({"seed": args.seed, **report}, indent=2))


if __name__ == "__main__":
    main()
