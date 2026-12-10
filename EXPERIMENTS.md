# Experiments

The milestone tests verify simulator behavior with synthetic latency coefficients. M3 checks hand-calculated paired routing decisions. M4 checks how a latency budget or aged cache observation changes placement. M5 exercises the benchmark pipeline. M6 reports held-out simulator outcomes with paired seed-level uncertainty. See [the M6 report](docs/results/M6.md).

## M5 smoke sweep

The [sweep configuration](configs/m5-smoke.json) pairs all 11 policies on trace seeds 101, 202, and 303 for each of eight scenarios. The trace horizon is 160 ms with a 20 ms warm-up. The reference fleet has two workers, 64 eight-token blocks per worker, and immediate cache metadata. The sweep varies 250, 750 and 1,500 nominal requests/s, two and four workers, 64 and 192 blocks, metadata delays of 0 and 300 µs, and uniform, Poisson and bursty arrivals. The bursty scenario includes a popularity shift at 80 ms.

```bash
uv run --locked kv-router benchmark --config configs/m5-smoke.json \
  --output data/reproduction/m5-virtual.json
uv run --locked kv-router benchmark --config configs/m5-smoke.json \
  --measure-routing-overhead --output data/reproduction/m5-timed.json
```

The sweep uses default policy settings and short synthetic traces. Treat its reports as validation of the measurement pipeline. The virtual portion is reproducible and the optional timing section measures one host run.

## M6 evaluation protocol

The [M6 protocol](docs/decisions/0006-held-out-paired-evaluation.md) declares drained-cohort SLO goodput as primary. The [study configuration](configs/m6-study.json) specifies separate development and held-out seeds. The runner freezes the chosen settings, uses paired traces and identical warm-up, and exports the resolved configuration, fingerprints, fixed-window activity, and drained-cohort metrics.

The primary outcome is SLO goodput. The main comparison is adaptive routing versus fixed-weight cache/load routing tuned on development traces with equal access to telemetry. Compare load-only and cache-only policies, simple dispatch policies, and a load-threshold cache affinity policy in the same scenarios. Replay `adaptive-no-freshness`, `adaptive-no-pressure`, and `adaptive-no-slo` with the corresponding adaptive settings held fixed. Preserve request budgets for every policy, including `adaptive-no-slo`, when measuring outcomes. Use instantaneous cache visibility as a labeled diagnostic for the effect of delay. Report 95% paired bootstrap intervals for seed-level differences and show per-seed values when the estimates are unstable.

Use a new policy instance for every replay. Record the random policy seed separately from the trace seed. Keep worker estimates, request hints and candidate sets consistent across policies for each paired trace. Each policy's earlier decisions may change the queue and cache observations it receives on later arrivals.

Vary offered rate from light to overload, worker count and heterogeneity, KV capacity, cache update delay, and prompt-prefix popularity. Include stable and shifting workloads, early warm-up and sustained operation, and mixed SLO and output-length classes. Use a focused set of interaction sweeps for load × delay and cache capacity × skew before extending the grid. A later real-backend run will report engine version, model, hardware, and measurement method independently of simulator outcomes.

Use realized reused prompt tokens for the hit ratio and avoided prefill. Report the difference between the arrival-time router estimate and realized reuse alongside cache metadata age and request queue wait. Count cache-capacity rejections in the offered cohort and as SLO misses. Use the request observation window for throughput, which is independent of the time needed to drain delayed metadata.

## M7 serving verification

The mock-worker checks exercise live health changes, admission, forwarding, SSE, timeouts, metrics, and cancellation. Their outputs describe the HTTP path with CPU mocks. The M6 analysis and plots continue to describe the simulator. See [the serving contract](DESIGN.md#mock-worker-serving).

## M8 vLLM verification

Automated contract tests use an OpenAI-style mock for vLLM's health, model list, JSON chat, and SSE chat endpoints. These checks cover served-model discovery, credential use, alias resolution, recovery, and forwarding.

Real vLLM streaming, non-streaming, and calibration measurements are pending. In the development environment, `nvidia-smi` reported blocked GPU access inside the sandbox and failed to initialize NVML on the approved host-side check. The project environment had neither vLLM nor PyTorch installed, and the study had no configured external vLLM endpoint.

When a compatible server is available, save the `vllm-smoke` JSON alongside the vLLM version, model ID and revision, launch settings, GPU and driver details, and cache state for each run. Use a dedicated single-worker config for prefill and decode calibration. The command records non-streaming wall time with provider token counts, streaming time to first text, elapsed stream time, and content-event count. These timings include the HTTP path. Several output lengths and repeated requests are needed to fit service rates. See [the reproduction commands](README.md#connect-an-external-vllm-server).

## M9 fault protocol

Replay the same trace, routing seed, and initial fleet with and without one worker crash. The outage uses an independent seed to sample the worker and crash time. Keep the schedule paired across policies and across the immediate and delayed metadata scenarios. The 35 ms delay exceeds the 18 ms outage so packets from before crash can arrive after restart. Freeze settings at the M6 values and use the separate M9 trace seeds. See [the fault configuration](configs/m9-faults.json).

Use drained-cohort SLO goodput loss (control minus outage), the post-restart SLO completion delay for the affected worker, and per-class p95 TTFT and end-to-end latency differences (outage minus control). Compute 95% pointwise paired intervals over seeds. Track offered and completed counts with the tails, and report recovery observation counts against the observation horizon. The report includes results for both metadata delays and records the byte-identical replay checksum. See [the M9 results](docs/results/M9.md).

## M10 reproduction

The technical report gives the locked CPU setup, seed and configuration references, simulation scope, and separate evidence for the gateway and external adapter. The reproduction commands write generated outputs under `data/m10`. Published reference figures are in `docs/results/m6`. [Technical report](docs/results/M10.md#reproduce-from-a-clean-checkout)
