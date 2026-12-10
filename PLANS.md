# Implementation plan

## Repository structure

The simulator, cache, routing, workloads, benchmark runner, held-out analysis, mock-worker serving, external vLLM adapter, and fault experiments are implemented through M9. M10 records the system design, evidence, and clean-checkout reproduction. [Final technical report](docs/results/M10.md)

Real GPU checks are tracked in [EXPERIMENTS.md](EXPERIMENTS.md#m8-vllm-verification). The existing notebook is outside the simulator and is unnecessary to run it.

```text
src/kv_router/
  cli.py                 # Seeded demo, benchmark, study, robustness, and serving commands
  simulator/             # Requests and results, latency models, event engine
  cache/                 # Worker allocator, prefix index, router metadata (M2)
  routing/               # Observation contract, baseline and adaptive policies (M3–M4)
  workloads/             # Seeded trace generation and failure schedules (M5, M9)
  benchmarks/            # Policy replay, metrics, and paired outage controls (M5, M9)
  experiments/           # Development tuning, paired uncertainty, and plots (M6)
  serving/               # FastAPI app, worker registry, adapters, retries (M7–M9)
tests/
  unit/
  integration/
docs/
  decisions/
  learning/
```

## Milestones and acceptance criteria

| Milestone | Accept when |
| --- | --- |
| **M0 Research and design** | Review the required engine and routing systems plus primary scheduling literature, link sources, record verification gaps, and document at least three testable questions. Define module boundaries, assumptions, and these milestone criteria. |
| **M1 Discrete-event simulation** | A CPU CLI and Python API replay an explicitly assigned trace with heterogeneous workers and configurable latency and batch size. Unit tests cover arithmetic and invalid inputs. Integration tests verify exact TTFT/E2E/TPOT, overlapping workers, batching across iterations, late and simultaneous arrivals, and deterministic results. Identical demo seeds emit byte-identical output. |
| **M2 KV-cache management** | Tests verify exact full-block prefix boundaries, chains where later identical blocks have different parents, private partial blocks, reuse, LRU, reference counts, capacity, and release. Exercise an oversized request, repeated allocation/eviction, pinned blocks during pressure, and delayed insert/evict replay. Test that metadata diverges from ground truth and converges after events settle. |
| **M3 Baseline routing** | Implement random, round robin, least outstanding, least estimated workload, maximum prefix reuse, and fixed-weight cache/load policies behind one observation-only interface. Deterministic fixtures cover ties and hand-computed decisions for each policy, with a fixed seed for random. All receive the same arrival trace and observation schema. Include a load-threshold affinity comparator in the evaluation. |
| **M4 Adaptive routing** | Provide a documented score using effective uncached work, phase load, queue wait, capacity, cache pressure, deadlines, and metadata age. Test a cache/load trade-off that flips across SLOs, a stale-hit discount, and graceful fallback with missing telemetry. Expose fixed, freshness-disabled, pressure-disabled and SLO-disabled variants for experiments. |
| **M5 Workloads and benchmarking** | Generate regular uniform and Poisson arrivals, bursts, Zipf prefix reuse, shared system prompts, multi-turn traces, editable length/reuse/SLO mixes, and distribution shifts. The runner replays identical trace IDs across all policies, exports the metrics in the design with units, and reproduces virtual metrics on repeated runs. Validate metrics against hand-calculated fixtures including failures and single-token output. Sweep at least three arrival rates and two levels each of worker count, cache capacity, metadata delay, and workload family. |
| **M6 Experimental analysis** | Publish machine-readable results and plots for baselines and ablations, including negative results and per-class attainment. Tune on separate development traces and evaluate each reported contrast using at least 10 paired evaluation seeds and 95% seed-level uncertainty intervals. Document a predeclared primary outcome and a sensitivity analysis over latency assumptions. |
| **M7 Serving with mock workers** | On CPU, integration tests exercise worker registration, periodic health changes, policy configuration, asynchronous forwarding, OpenAI-compatible request shape, token streaming, Prometheus scrape, concurrent requests, and cancellation. Verify counters return to zero after completion, cancellation, and upstream failure. |
| **M8 Optional vLLM adapter** | An external vLLM endpoint can be configured without GPU dependencies in the base install. Automated contract tests use a mock OpenAI-style backend. If an accessible compatible GPU/model exists, log one streaming and one non-streaming smoke request and record hardware/software configuration and calibration measurements. Otherwise record which real checks remain pending with the concrete blocker. |
| **M9 Failure injection** | Reproduce seeded crash/recovery and metadata delay scenarios across policies. Tests cover routing away after failure discovery, stale epoch invalidation, queue accounting, and partial-stream behavior. Measure goodput loss, recovery time, and per-class tail effects against no-failure controls. |
| **M10 Final report** | From a clean checkout, reproduce the CPU test suite and regenerate at least one reported plot with pinned dependencies, configs, and disclosed seeds. Record design decisions, assumptions, and known fidelity limits. Label simulated, mock-serving, and any real inference evidence separately. |
