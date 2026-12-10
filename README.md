# KV Router

Adaptive SLO-Aware KV-Cache Routing for Distributed LLM Inference.

KV Router studies when an inference router should trade prefix reuse for lower worker congestion under request latency budgets. The CPU-only simulator supports per-worker KV capacity, delayed cache metadata, seeded worker outages, baseline and adaptive routing, and reproducible paired benchmarks. The optional FastAPI gateway supports CPU mock workers and externally managed vLLM servers. The held-out study found lower SLO goodput for adaptive than for tuned fixed-weight in the tested simulation. See [the study report](docs/results/M6.md).

## Run the simulator

Use Python 3.12 and uv. The distribution is `kv-cache-aware-llm-load-balancer`, the Python package is `kv_router`, and the command is `kv-router`. The simulator itself uses the Python standard library.

```bash
uv sync --locked
uv run --locked kv-router simulate --seed 42
uv run --locked pytest -q
```

The demo prints JSON with per-request timestamps and per-worker busy time in virtual microseconds. Running with the same seed and Python environment reproduces the trace and timings. The request placements and latency coefficients in the demo are synthetic.

Enable KV caching by supplying a capacity in blocks per worker.

```bash
uv run --locked kv-router simulate --seed 42 --cache-blocks 8 --block-size-tokens 2 --metadata-delay-us 6
```

The cache report includes each admitted request's observed prefix match at arrival and realized prompt reuse at admission. It also reports rejected oversized requests, worker occupancy and eviction counts, and the time of the final metadata delivery.

Use `--policy` to route the same seeded trace online. The baselines are `random`, `round-robin`, `least-outstanding`, `least-workload`, `max-prefix`, `fixed-weight`, and `load-threshold-affinity`.

```bash
uv run --locked kv-router simulate --seed 42 --policy fixed-weight --cache-weight 1 --cache-blocks 8 --metadata-delay-us 6
uv run --locked kv-router simulate --seed 42 --policy random --routing-seed 17
```

Routed reports add a `routing` entry for every assignment, including assignments rejected by a worker. The trace seed controls request generation. The routing seed controls random worker choices.

Use `adaptive` with optional TTFT, time-per-output-token, and end-to-end budgets. The CLI applies each supplied budget to every demo request. Use `adaptive-no-freshness`, `adaptive-no-pressure`, or `adaptive-no-slo` for the individual ablations and `fixed-weight` for the baseline comparison.

```bash
uv run --locked kv-router simulate --seed 42 --policy adaptive --cache-blocks 8 \
  --metadata-delay-us 6 --slo-ttft-us 18 --slo-tpot-us 6 --slo-e2e-us 40
```

## Replay your own trace

```python
from kv_router.simulator import AssignedRequest, LinearLatency, Request, WorkerConfig, simulate

worker = WorkerConfig("worker-1", max_sequences=2, latency=LinearLatency(2, 3))
request = Request("example", arrival_us=0, prompt_tokens=(10, 20), output_token_count=2)
result = simulate([worker], [AssignedRequest(request, worker.worker_id)])
print(result.requests[0].ttft_us)  # 4
```

The engine accepts an arbitrary number of explicitly assigned requests, including simultaneous arrivals and heterogeneous workers. At each worker iteration boundary, active decodes keep their slots and waiting prefills fill the available slots in arrival order. Long whole prefills can delay tokens for active decodes in this model. See [the timing example](docs/learning/inference-timing.md) for the arithmetic.

For a cache-enabled worker, pass `cache=CacheConfig(capacity_blocks=8, block_size_tokens=2, metadata_delay_us=6)` to `WorkerConfig` after importing `CacheConfig` from `kv_router.cache`. Read cache diagnostics from `result.cache`. Use a request's optional `cache_namespace` to scope reuse by model, tokenizer, adapter, and tenant. See [the allocation and telemetry design](DESIGN.md#kv-cache-admission-and-metadata).

For online placement, pass unassigned `Request` objects to `simulate_routed(workers, requests, make_policy("least-workload"))`. Import `simulate_routed` from `kv_router.simulator` and `make_policy` from `kv_router.routing`. Create a fresh policy for each replay, and set a request's `output_token_hint` to override the default eight-token estimate. See [the baseline scoring rules](DESIGN.md#routing-observations-and-baselines).

For mixed latency classes, pass a request-specific `slo=LatencySLO(ttft_us=18, tpot_us=6, end_to_end_us=40)` with any subset of those budgets. Import `LatencySLO` from `kv_router.routing`, which also exposes `AdaptiveSLOAware` for custom weights and inspection of per-worker estimates. See [the adaptive scoring rules](DESIGN.md#adaptive-slo-aware-routing).

## Run the paired benchmark

```bash
uv run --locked kv-router benchmark --config configs/m5-smoke.json \
  --output data/reproduction/m5-virtual.json
```

The [checked-in configuration](configs/m5-smoke.json) runs all 11 policies on the same trace per scenario and seed. It varies the nominal arrival rate, worker count, cache capacity, metadata delay, and arrival pattern. Edit the base workload or fleet and override fields in named scenarios. Workload options also include request classes, Zipf popularity, shared system tokens, conversation continuation, and a timed popularity shift.

The JSON report includes fully resolved settings, trace and source fingerprints, fixed-window throughput and utilization, and drained-cohort latency and SLO metrics. Use `--measure-routing-overhead` to measure wall-clock decision time in a separate replay. Repeated untimed runs on the same source and Python version produce identical output. See [the metric definitions](DESIGN.md#measurement-contracts).

## Reproduce the held-out study

```bash
uv run --locked kv-router study --config configs/m6-study.json \
  --output data/reproduction/m6 --raw-output data/reproduction/m6-raw
```

The command tunes on development seeds, evaluates frozen policies on 12 held-out seeds, and writes 95% paired bootstrap intervals, class and sensitivity summaries, and figures. See [the study configuration](configs/m6-study.json) and [the reported outcomes](docs/results/M6.md).

## Replay worker outages

```bash
uv run --locked kv-router robustness --config configs/m9-faults.json \
  --output data/reproduction/m9-robustness.json
```

Each policy sees the same seeded trace and outage as its peers. The command runs a no-outage control at each metadata delay and reports paired SLO goodput loss, time to an SLO-passing completion after restart, and class-specific p95 latency changes. For a custom trace, pass `outages=[WorkerOutage("worker-1", crash_us=50, recovery_us=100, detection_delay_us=5)]` to `simulate` or `simulate_routed` and inspect `result.faults`. Import `WorkerOutage` from `kv_router.simulator`. See [the fault study](docs/results/M9.md) and [the simulator fault model](DESIGN.md#worker-failure-and-recovery).

## Serve two CPU mock workers

Install the optional serving extra, then start the workers and gateway in separate terminals.

```bash
uv sync --locked --extra serving
uv run --locked --extra serving kv-router mock-worker --worker-id worker-a --port 8101
uv run --locked --extra serving kv-router mock-worker --worker-id worker-b --port 8102
uv run --locked --extra serving kv-router serve --config configs/m7-mock.json
```

```bash
curl http://127.0.0.1:8000/workers
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock","messages":[{"role":"user","content":"Hello"}],"stream":true}'
curl http://127.0.0.1:8000/metrics
```

The chat endpoint accepts text messages, an optional output token limit, and JSON or SSE delivery. The example config uses least-outstanding routing. Set `policy` in [m7-mock.json](configs/m7-mock.json) to use another existing policy. To enable runtime registration, set `KV_ROUTER_ADMIN_TOKEN` in the gateway environment and send it in the `X-KV-Router-Admin-Token` header on `POST /workers` with a worker record in the same format as the config. New workers become eligible after a successful health probe.

Clients can send latency budgets in the `X-KV-Router-TTFT-Us`, `X-KV-Router-TPOT-Us`, and `X-KV-Router-E2E-Us` headers. The response identifies the selected worker in `X-KV-Router-Worker`.

Set the gateway's top-level `nonstream_retries` to a positive integer to retry eligible JSON requests before sending a response. Each retry uses a different healthy worker with an available slot. The default is zero. SSE requests use a single attempt. A broken stream can end with partial text and no `[DONE]` marker. The `kv_router_retries_total` counter counts additional attempts.

Run the full suite with `uv run --locked --extra serving pytest -q`. See [the serving contract](DESIGN.md#mock-worker-serving).

## Connect an external vLLM server

Run a chat-capable model in your vLLM environment. The [example configuration](configs/m8-vllm.json) expects vLLM on port 8103 with a served model name of `qwen-instruct`. Set `KV_ROUTER_VLLM_API_KEY` in the gateway environment to the server's API key. The worker record names this environment variable. If the upstream is unauthenticated, omit `api_key_env`.

```bash
# In the separate vLLM environment with the model and key configured.
VLLM_API_KEY="$KV_ROUTER_VLLM_API_KEY" vllm serve "$VLLM_MODEL" \
  --host 127.0.0.1 --port 8103 --served-model-name qwen-instruct
```

```bash
# In the router project directory, with the same key available in the gateway environment.
uv run --locked --extra serving kv-router serve --config configs/m8-vllm.json
# In another terminal, after the worker becomes healthy.
uv run --locked --extra serving kv-router vllm-smoke --model local-chat
```

Use the HTTP(S) origin as `base_url`. The gateway checks `/health` and the advertised model list before routing. The `model` field is the name callers send to the gateway, and `upstream_model` can map it to the vLLM name. The smoke command sends one JSON request and one streamed request and prints client-observed timings. See [the vLLM quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/) and [the M8 verification status](EXPERIMENTS.md#m8-vllm-verification).

## Project documentation

- [Technical report and clean-checkout reproduction](docs/results/M10.md)
- [Research review](RESEARCH.md)
- [Design and metrics](DESIGN.md)
- [Milestones and acceptance criteria](PLANS.md)
- [Implemented work and verification](PROGRESS.md)
- [Experiment protocol](EXPERIMENTS.md)
