# KV-Cache-Aware LLM Load Balancer

KV Router is a CPU-first testbed for routing LLM requests across workers with different cached prefixes, queues, and service rates. It combines a deterministic simulator, 11 routing policies, paired workload experiments, and an optional HTTP gateway. The held-out study measures where a deadline-aware heuristic helps and where simpler policies do better.

**[Interactive Project Showcase](https://satpathy-amrit.vercel.app/projects/kv-router)**

The showcase lets you step through routing and cache events, compare policies on a shared browser-generated trace, explore the architecture, and inspect results exported from the Python experiments. Its browser simulator and website assets are maintained in the separate portfolio repository.

## Why cache-aware routing matters

Shared system prompts, repeated documents, and chat histories can make a worker's existing KV prefix valuable. Sending every request to the longest match can congest one worker and violate latency budgets. Sending every request to the shortest queue can recompute an expensive prefix. KV Router isolates this trade-off under finite KV capacity, stale observations, heterogeneous workers, and worker outages.

## Architecture

```mermaid
flowchart LR
    C["kv-router CLI"] --> W["Seeded workload and outage generator"]
    W --> S["Virtual-time simulator"]
    S --> P["Routing policy"]
    P --> S
    S --> E["Worker queues and iteration scheduler"]
    E --> K["Worker KV allocator"]
    K -- "Delayed metadata, revision and epoch" --> S
    S --> M["Benchmark, held-out study, fault analysis"]
    M --> R["JSON results and figures"]
    C --> G["Optional FastAPI gateway"]
    G --> P
    G -- "Pooled HTTP, JSON or SSE" --> H["CPU mock or external vLLM"]
```

- **Simulation.** A priority queue orders integer-microsecond events by time and insertion order. Workers schedule whole prefills at iteration boundaries, retain unfinished decodes, and emit one token per sequence when an iteration completes. A pluggable latency interface defaults to `overhead + uncached prompt tokens × prefill cost + decode-equivalent sequences × decode cost`. A complete prefix hit still costs one decode-equivalent step for the first output.
- **Prefix state.** SHA-256 keys chain exact full token blocks within a model, tokenizer, adapter, and tenant namespace. The allocator pins shared hits, reserves private blocks for remaining prompt and output, and evicts only unpinned LRU entries. Worker state and the router's delayed cache index are separate. Each crash clears worker cache and work. Discovery excludes the worker and advances its visible cache epoch to discard stale updates. Recovery starts cold.
- **Routing.** Policies receive immutable snapshots and an output-length hint. Baselines cover random, round robin, least outstanding, least estimated workload, max prefix, fixed-weight cache plus load, and load-threshold affinity. The adaptive heuristic adds three ablations that disable freshness decay, pressure cost, or SLO cost. Stable worker IDs break score ties.
- **Serving.** FastAPI uses a process-local registry, health probes, and an HTTPX pool. Admission reserves worker capacity before forwarding, then releases it on success, failure, or disconnect. SSE passes through incrementally with backpressure. Opt-in non-streaming retries use a different eligible worker before returning a response. The gateway uses proxy token and load estimates and has no live KV telemetry.

### Adaptive placement

Estimates are in synthetic microseconds. For timestamped metadata of age `a`, the half-life `H` gives prefix confidence `2^(−a/H)`. The estimated uncached prompt subtracts confidence times matched tokens. A full match also receives a proportionate first-token decode charge. Queue delay estimates work ahead in full waves of sequence slots, taking the maximum of the wave estimate and any predicted residual time in the active iteration. Predicted TTFT, TPOT, and end-to-end latency include co-decoding cost.

```text
score = solo service work
      + queue weight × estimated queue wait
      + pressure weight × occupied fraction² × estimated prefill work
      + SLO weight × predicted tardiness
```

Tardiness adds positive excess over supplied budgets and multiplies the TPOT excess by hinted later decode steps. The policy minimizes this score with weights fixed within each run. The age decay is a heuristic proxy for freshness. On an idle worker, old metadata can still describe a valid cache hit.

## Workload and evaluation

Inputs are synthetic token IDs with configurable uniform, Poisson, and bursty arrivals, Zipf-distributed popular prefixes, shared system prompts, open-loop conversation histories, and per-class prompt/output lengths and SLOs. No training data, model weights, or downloaded dataset are needed for the simulator.

- **Smoke benchmark.** The [M5 config](configs/m5-smoke.json) varies offered rate, fleet size, cache size, metadata delay, and arrival pattern. Three seeds across eight scenarios and 11 policies produce 264 run records. Optional decision timing is a separate host-clock replay.
- **Held-out study.** The [M6 config](configs/m6-study.json) tunes eight candidates each for adaptive and fixed-weight on development seeds 4101–4104. It freezes those settings for seeds 6101–6112 across 11 core scenarios and two latency sensitivity cases. Policies share inputs, warm-up, and routing seeds within each pair. The primary estimate averages the policy difference across core scenarios within each seed, then across seeds. A 10,000-replicate paired seed bootstrap gives the 95% interval. Secondary intervals are pointwise.
- **Outage study.** The [M9 config](configs/m9-faults.json) replays 220 healthy-control and outage pairs across 11 policies, two metadata delays, and ten seeds. Fault selection is independent of the trace. Control and outage share the workload and underlying fleet at each delay.

TTFT is arrival to first token. TPOT averages the gaps after the first token, and end-to-end latency ends at the final token. **SLO goodput** counts requests arriving in the observation window that complete within all specified budgets, including completions during drain, per observation second. Failures and rejections are SLO misses. Activity throughput and busy time use the fixed window. Latency percentiles use completed requests. Cache metrics distinguish observed matches from realized allocation and report both reuse and modeled prefill savings.

## Results

**CPU simulation.** Adaptive achieved **577.7 SLO-passing requests/s** versus **618.6** for tuned fixed weight in the core scenarios. The primary difference was **−40.9 requests/s**, with a paired 95% interval of **[−46.4, −36.0]**.

| Comparator | Adaptive minus comparator (SLO requests/s) | 95% paired interval |
| --- | ---: | ---: |
| Random | +78.0 | [+54.6, +98.9] |
| Round robin | −23.4 | [−30.1, −16.4] |
| Least outstanding | −35.1 | [−44.0, −26.3] |
| Least estimated workload | −24.0 | [−33.1, −16.0] |
| Max prefix | +409.4 | [+379.8, +442.0] |
| Tuned fixed weight | −40.9 | [−46.4, −36.0] |
| Load-threshold affinity | −48.6 | [−58.1, −39.3] |
| Adaptive without freshness | −31.9 | [−38.7, −25.6] |
| Adaptive without pressure | −4.6 | [−9.7, +0.3] |
| Adaptive without SLO cost | +16.5 | [+11.3, +21.3] |

![Adaptive minus comparator in simulated SLO goodput, with paired bootstrap intervals](results/m6/goodput-paired.png)

Removing freshness improved the tested adaptive policy. Removing the SLO term made it worse. The pressure ablation interval spans zero. Interactive attainment fell 6.8 percentage points against fixed weight, and batch attainment fell 1.6 points. Increasing prefill or decode costs by 50% kept the adaptive-minus-fixed point estimate negative. Both intervals for the change relative to the reference span zero. [Class attainment](results/m6/class-attainment.png) · [Scenario effects](results/m6/scenario-effects.png) · [Latency sensitivity](results/m6/latency-sensitivity.png) · [Full study analysis](results/m6/analysis.json)

In M9, adaptive lost **67.1 SLO requests/s** relative to a healthy control with immediate metadata and **98.6** with 35 ms delay, each against its own control. Median observed adaptive recovery was **3.45 ms** in both settings. Recovery is time from restart until the recovered worker completes an SLO-passing request that arrived after or at restart, within the observation window. Unobserved recoveries are censored. The delayed runs discarded 4,325 old-epoch updates across policy replays. Max-prefix recorded higher goodput during delayed-metadata outages alongside 51 request failures across ten traces. The outage changed placement and removed queued work. The raw output includes all comparisons, class tails, and observation counts. [Outage evidence](results/m9-robustness.json)

**Measured locally.** The [timed M5 report](results/m5-timed.json) records host-clock Python routing overhead, including candidate observation and selection. CPU mock-worker and authenticated vLLM-style fixtures tested the gateway's HTTP behavior. Real vLLM model timings and latency calibration remain unverified. The study used x86-64 Linux, CPython 3.12.3, and the numerical stack pinned in [uv.lock](uv.lock).

## Install and run

Python 3.12 and [uv](https://docs.astral.sh/uv/) are sufficient for the CPU path. NumPy handles resampling and Matplotlib renders figures. The optional serving extra adds FastAPI, Pydantic, HTTPX, AnyIO, Uvicorn, and Prometheus instrumentation.

```bash
uv sync --locked --python 3.12
uv run --locked kv-router simulate --seed 42
uv run --locked kv-router simulate --seed 42 --policy adaptive \
  --cache-blocks 8 --block-size-tokens 2 --metadata-delay-us 6 --slo-ttft-us 18
```

For custom workloads, import `Request`, `WorkerConfig`, `LinearLatency`, and `simulate_routed` from `kv_router.simulator`. Use `kv_router.routing.make_policy` for a fresh policy instance per replay. The `simulate` API accepts explicit `AssignedRequest` inputs.

### Reproduce experiments

These commands write new results under the ignored `data/` directory. Use a fresh writable `MPLCONFIGDIR` for headless runs.

```bash
export MPLCONFIGDIR="$(mktemp -d)"
uv run --locked kv-router benchmark --config configs/m5-smoke.json \
  --output data/reproduction/m5-virtual.json
uv run --locked kv-router benchmark --config configs/m5-smoke.json \
  --measure-routing-overhead --output data/reproduction/m5-timed.json
uv run --locked kv-router study --config configs/m6-study.json \
  --output data/reproduction/m6 --raw-output data/reproduction/m6-raw
uv run --locked kv-router robustness --config configs/m9-faults.json \
  --output data/reproduction/m9-robustness.json
sha256sum -c results/SHA256SUMS
```

[Released evidence](results/) includes the [virtual benchmark](results/m5-virtual.json), historical host timings, [held-out evaluation rows](results/m6/evaluation.json), study analysis, figures, and full outage pairs. Historical receipts retain their original `source_id`; compare paired run and metric fields when source fingerprints differ. Host timings depend on the machine, and PNG bytes can depend on the renderer and fonts.

### Serve mock workers and test

```bash
uv sync --locked --extra serving
# Run these three servers in separate terminals.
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

The gateway implements text chat, worker registration and health, concurrency limits, optional `X-KV-Router-{TTFT,TPOT,E2E}-Us` routing hints, and Prometheus metrics. Runtime registration requires a configured `KV_ROUTER_ADMIN_TOKEN` and the matching `X-KV-Router-Admin-Token` header. Non-streaming retry budgets default to zero. An interrupted stream may end without `[DONE]`.

To try real inference, run a compatible chat model in a separate vLLM environment. The [example config](configs/m8-vllm.json) expects an upstream at port 8103, served model name `qwen-instruct`, and a locally configured `KV_ROUTER_VLLM_API_KEY`. Set the upstream to use the same key and adjust the model mapping for your selected model. For an unauthenticated local worker, omit `api_key_env`. The gateway checks health and advertised model readiness. [vLLM quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/)

```bash
uv run --locked --extra serving kv-router serve --config configs/m8-vllm.json
# In another terminal, once the worker is healthy.
uv run --locked --extra serving kv-router vllm-smoke --model local-chat
```

### Automated checks

```bash
uv run --locked pytest -q tests/unit
uv run --locked --extra serving pytest -q
```

The base test run skips serving-dependent modules if the extra is absent. Serving integration tests use local fixtures and need no GPU or remote API.

## Repository structure

```text
src/kv_router/   Simulator, cache, routing, workloads, experiments, and serving
tests/           Unit and integration tests
configs/         Frozen studies and local serving configurations
results/         Frozen benchmark receipts, checksums, and study figures
pyproject.toml   Package, console entry point, and dependency groups
uv.lock          Resolved Python dependencies
```

## Limitations

Virtual time uses additive service costs, whole prefills, and conservative KV reservations. The model omits real attention kernels, bandwidth and network costs, chunked prefill, and KV migration. Short synthetic traces and pointwise intervals constrain generalization. Browser comparisons use a separate JavaScript simulator and can differ from the Python workload generator. The HTTP gateway's health, admission, and work estimates are process-local. A production deployment would need trusted discovery and egress, ingress authentication, and worker-authoritative admission across routers. Live KV telemetry, real GPU calibration, and end-to-end production benchmarks have no verified results here.

## References

- [PagedAttention](https://arxiv.org/abs/2309.06180) and [vLLM automatic prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) describe physical KV allocation and prefix reuse. KV Router independently models logical blocks and delayed metadata.
- [SGLang and RadixAttention](https://arxiv.org/abs/2312.07104), [NVIDIA Dynamo's router](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/router-design), and [Preble](https://arxiv.org/abs/2407.00023) provide context for prefix-aware serving and routing.
- [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) and [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) motivate iteration-level scheduling and the whole-prefill trade-off. [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) and [Llumnix](https://www.usenix.org/conference/osdi24/presentation/sun-biao) explore phase disaggregation and migration.
