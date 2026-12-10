# KV Router design

KV Router is a trace-driven simulator for studying placement across colocated LLM inference workers. A worker represents one model replica with its own scheduler and KV memory. The simulator holds worker behavior constant across routing policies. The optional serving gateway uses the routing interface with HTTP mock workers and external vLLM servers.

The technical report summarizes which design choices were exercised by the experiments and how to reproduce the evidence. [Technical report](docs/results/M10.md)

## Execution model

- A trace supplies immutable requests with a unique ID, an arrival time in integer microseconds, prompt token IDs, and a positive output length. A replay can use explicit assignments or route on arrival. An optional output-token hint supplies the router's estimate. The trace's output length controls execution. A request can supply TTFT, TPOT and end-to-end budgets in positive integer microseconds.
- A min-heap advances virtual time to the next arrival or iteration completion. The engine processes every event at a timestamp before any worker starts its next iteration. Simultaneous arrivals targeting a worker enter its FCFS queue in input order. Workers run independently.
- At the next iteration boundary, a worker carries its active decodes forward and admits whole prefills into its remaining sequence slots. An arrival during a busy iteration waits for that boundary. A prefill emits the first output token at iteration completion. Each active decode emits one additional token at completion. Completed requests release their slots immediately at that boundary.
- Each worker accepts a latency model. The default linear model has duration `overhead_us + uncached_prefill_tokens × prefill_us_per_token + decode_equivalent_steps × decode_us_per_token`. Both phases share an iteration duration, so a long unchunked prefill can stall active decodes. Costs are synthetic. The additive formula omits GPU saturation, context-dependent attention cost, and other hardware effects. The latency interface can later support profiled iteration costs and context features.
- Each worker has a configurable sequence limit, its own rates, and an optional KV capacity. The engine drains arrivals, iterations, worker transitions, and metadata deliveries. It reports request phase timestamps, worker busy time, peak iteration batch size, and optional cache and fault statistics. The engine consumes no randomness. The demo materializes a trace with a local seeded PRNG. See [the virtual time decision](docs/decisions/0001-virtual-time-and-batching.md).

## KV-cache admission and metadata

For block size `B`, a cold request reserves `ceil((prompt_tokens + output_tokens) / B)` blocks. Every matched full prompt block consumes one fewer private slot and remains pinned until the request finishes. Keys chain SHA-256 over the parent digest and the exact token IDs, with model, tokenizer, adapter, and tenant identity in the chain root. Reuse stops at the first absent full block. Partial prompt blocks and generated output consume private capacity. The simulator sizes the reservation using the trace's output length. Policies see request hints and delivered aggregate occupancy.

At admission the worker evicts the least recently released unpinned blocks only if the full reservation can succeed. A request larger than the entire worker capacity is rejected on arrival. A feasible request blocked by transient pressure stays at the queue head until decode releases capacity. At first-token completion, full prompt blocks become reusable, and simultaneously computed copies share one committed block after they finish. A fully cached prompt still pays one decode-equivalent step to generate its first token. At final-token completion, private reservations are released and full prompt blocks are retained until eviction. Occupancy for capacity enforcement is committed blocks plus private reservations. Reserved blocks include the current private context and future generation headroom.

Worker revisions carry prefix inserts and evictions, plus occupancy, at the source time. The router replays them into its own index after a fixed per-worker delay. At a timestamp, completed iterations and due metadata deliveries are processed before arrivals are observed. Admissions follow arrival observation, so they can change the cache before later requests start prefill. The report pairs the observed prefix and metadata age at arrival with realized reuse at admission. Zero delay removes delivery lag. Queue wait and other admissions can still change the realized hit. Idle workers emit changes only when their state changes, so the age of an idle observation can grow while it remains accurate. `finished_at_us` is the final request boundary, including rejections and failures. `cache.last_delivery_us` records accepted telemetry that may settle later.

The simulator models logical block pressure and prefix reuse. Real device capacity also depends on cache bytes, model and runtime overhead, and allocation behavior. Generated output is private, reservations are conservative, and first-token cost is synthetic. See [the KV cache decision](docs/decisions/0002-kv-cache-admission-and-telemetry.md).

## Routing observations and baselines

The simulator delivers due cache updates and processes iteration completions before routing at a timestamp. It routes simultaneous arrivals in trace order. Each admitted placement immediately updates the selected worker's queue. All workers begin their next iterations after those decisions. Policies receive the same immutable request and worker observation types. The request view contains the ID, arrival time, prompt length and output-token hint. Candidate views use queue counts and decode progress, plus prefix match and occupancy from delivered cache metadata. They also include per-worker cost estimates and the sequence limit. Known-down workers are excluded from routing. An oversized placement is recorded and can be rejected by the worker.

Outstanding requests are queued requests, in-flight prefills, and active decodes. Estimated existing work sums full prompt work for queued and in-flight prefills, plus decode work. A queued or prefilling request contributes `hint − 1` decode steps. An active decode contributes `max(1, hint − emitted_tokens)`. Projected cold work adds the new request's full prompt cost and its hinted decode work to that backlog. Per-token costs default to the configured linear latency rates. Custom latency models can supply a separate `RoutingCost`, with unit costs as the fallback. These are work proxies in synthetic microseconds. They omit step overhead, batching and cache reuse in the backlog, and residual time within an in-flight iteration.

| Policy | Selection rule |
| --- | --- |
| Random | Choose uniformly over candidates with a local seeded stream. |
| Round robin | Cycle through worker IDs in lexical order. |
| Least outstanding | Minimize outstanding request count. |
| Least estimated workload | Minimize projected cold work after placement. |
| Maximum prefix reuse | Maximize observed matched prompt tokens. |
| Fixed-weight cache and load | Minimize projected cold work minus a fixed multiple of estimated incoming prefill savings. When the entire prompt is observed cached, price its first token as one decode-equivalent step. Cache weight defaults to one and zero recovers the workload policy. |
| Load-threshold affinity | Prefer the longest observed match if it clears a minimum token count and its worker is within a fixed outstanding-count gap of the least-loaded worker. Otherwise choose least outstanding. Defaults are one matched token and a gap of one request. |

Score ties fall to lexical worker ID. The affinity comparator prefers the lower outstanding count among equal prefix matches before using worker ID. Use a fresh policy instance for each replay. Policy RNG is independent of trace generation. See [the routing decision](docs/decisions/0003-observation-only-baseline-routing.md).

## Adaptive SLO-aware routing

`adaptive` estimates service work and latency for every candidate, then chooses the lowest score. The worker view adds active prefill prompt tokens, elapsed time in the current iteration when one is in flight, and a configured iteration overhead. It uses observable start times and cold prompt counts to estimate remaining iteration work. The scheduled finish timestamp and realized cache allocation stay in the simulator.

1. **Prefill work.** For metadata age `a` and half-life `H`, prefix confidence is `c = 2^(−a/H)`. Effective uncached tokens are `prompt_tokens − c × observed_matched_tokens`. Multiply by the worker's prefill rate. If the reported match covers the complete prompt, add `c × decode_rate` to model first-token work on a full hit. Missing or undelivered metadata gives zero prefix credit and zero pressure penalty.
2. **Queue and phase load.** With `N` outstanding requests and `C` sequence slots, estimate work ahead as `backlog_work × (floor(N/C) × C) / max(1,N)`. During an iteration, also estimate the remaining time from its cold prefill work, decode work and overhead minus elapsed time. Queue wait is the larger estimate, which accounts for the in-flight work once.
3. **Latency.** Estimate TTFT as queue wait plus prefill work, iteration overhead and the cost of up to `C − 1` active co-decodes. Estimate TPOT as one decode step plus overhead and the same co-decode cost. Estimated end-to-end latency adds `(output_hint − 1) × estimated_TPOT` to TTFT. A one-token hint omits the TPOT objective.
4. **Score.** Add solo service work, `queue_weight × queue_wait`, `pressure_weight × (used_blocks / capacity_blocks)^2 × prefill_work`, and `slo_weight × tardiness`. Tardiness sums the positive excess over each specified budget. Multiply per-token excess by the hinted number of post-first-token steps. Score components have units of synthetic microseconds. Break ties by lexical worker ID.

Defaults are a 50 µs metadata half-life and queue, pressure, and SLO weights of 0.25, 0.5 and 2.0. They are heuristic starting points. The work-ahead estimate assumes comparable jobs within each wave, co-decode load is carried forward from the arrival snapshot, and the pressure term prices occupancy without predicting exact KV admission. Long queue waits, inaccurate output hints and changes in batching can shift realized latency. Idle caches can retain valid prefixes after their metadata ages. A request lacking a budget still uses the work, queue and pressure terms.

`adaptive-no-freshness` trusts any delivered timestamped match at full credit. `adaptive-no-pressure` removes the occupancy cost. `adaptive-no-slo` removes the tardiness cost. `fixed-weight` remains the existing cache/load comparator. Tune coefficients on separate development traces before evaluation. Instantaneous cache visibility remains an experimental diagnostic. See [the adaptive routing decision](docs/decisions/0004-adaptive-slo-scoring.md).

## Worker failure and recovery

An optional outage schedule sets physical crash and restart times and a failure discovery delay for each targeted worker. Worker transitions run ahead of same-tick iteration completions, metadata deliveries, and arrivals. The crash ends queued and active requests, keeps tokens delivered by earlier iterations, clips busy time at the crash, and clears the worker KV store. Until discovery, the router can still choose the worker using its last load snapshot and any delivered cache metadata. A placement to an offline worker fails immediately. Discovery removes the worker from the candidate set. Restart returns it with an empty queue and cache.

Cache updates carry a worker epoch and a per-epoch revision. Discovery advances the router index to the new epoch and clears the worker's prefix and occupancy view. Late packets from earlier epochs are dropped, even if they arrive after restart. Within an epoch, revisions still apply in order after the configured delay. If all candidates are discovered down, the simulator records a failure without assigning the request. The simulator uses terminal fault outcomes without automatic retries, cache migration, or network service costs. See [the outage decision](docs/decisions/0009-worker-outages-and-retries.md).

## Workloads and paired replay

The workload generator uses separate local random streams for arrival times and request content. Uniform arrivals are regularly spaced from time zero. Poisson arrivals use exponential gaps. Bursty arrivals alternate between high- and low-rate Poisson phases centered on the configured nominal rate. Timestamps are quantized to integer microseconds. Named request classes sample prompt and output lengths from inclusive ranges and supply fixed output hints and optional SLOs independently of the actual output draw.

Every prompt can share a system prefix. New conversations can append a popular prefix sampled from a finite Zipf catalog. The reuse probability controls that choice. A configured shift rotates catalog popularity while preserving prefix identities. A continuation carries forward the previous prompt and synthetic response IDs, then appends fresh tokens. The generator draws from a bounded pool of histories that fit the sampled prompt length. Continuations are open-loop and may arrive before the preceding response finishes. Only previously computed prompt blocks can be reused by the cache.

The benchmark materializes one trace per scenario and seed and gives each policy the same immutable requests with fresh simulator and policy state. It fingerprints the ordered inputs and horizon, records resolved settings and a Python source fingerprint, and derives a routing RNG seed independently of workload generation. A fleet can specify one linear profile or alternate two profiles to model heterogeneous workers. See [the benchmark decision](docs/decisions/0005-paired-benchmarks-and-measurement-windows.md).

## Measurement contracts

The activity window is half-open `[warmup_us, duration_us)`. Completions and generated tokens from earlier arrivals can contribute if their events occur inside the window. The request cohort starts and ends at the same bounds and follows its requests through drain. Cache and latency summaries use this cohort.

| Metric | Definition |
| --- | --- |
| TTFT and end-to-end latency | First token and final token times minus arrival. Export count, mean and p50/p95/p99 using linear interpolation between sorted samples. |
| TPOT and queue wait | TPOT is first-to-final time divided by output length minus one. Single-token requests have no TPOT sample. Queue wait ends when prefill starts. |
| SLO attainment and goodput | Count drained completions that satisfy every applicable bound. Divide by cohort arrivals for attainment and by observation seconds for goodput. Also report goodput for cohort requests completed within the window. Rejections and noncompletions count as misses. A completion with no latency bounds qualifies. |
| Throughput and backlog | Count completions and emitted tokens inside the window and divide separately by its duration in seconds. Report the measured offered rate and requests outstanding immediately before the upper boundary. |
| Cache reuse and avoided prefill | Divide reused prompt tokens by input prompt tokens at prefill. For linear latency, multiply avoided tokens by the worker prefill rate and subtract the decode-equivalent first-token cost for a full hit. This holds observed batches fixed. Count actual worker evictions inside the window. |
| Utilization and imbalance | Clip busy iteration intervals to the observation window. Divide by window duration per worker, then report fleet mean and population standard deviation. |
| Routing overhead | Optionally time observation construction and policy selection in a separate replay, in nanoseconds per decision for the arrival cohort. Exclude wall time from virtual metrics. |

Empty samples or undefined ratios appear as JSON null. SLO attainment is reported by request class. Cache diagnostics include mean observed-minus-realized reuse and mean metadata age for timestamped observations. Cache-capacity rejections and fault outcomes terminate backlog and are SLO misses. Activity counts tokens emitted before a crash. Latency samples use completed requests, and cache admission statistics include prefills that started before a crash.

Use common exogenous traces per policy, including failures, and freeze arrivals, prompt tokens, length draws, and SLOs before routing. Use separate RNG streams for trace generation and routing. Define any tuning, warm-up, or calibration procedures before running evaluation. Confidence intervals use paired seed-level differences to respect dependencies within traces. Report units, trace identity, regime, latency model, seeds, and method with each outcome.

## Held-out analysis

The study selects adaptive and fixed-weight settings by mean development goodput and freezes the settings before replaying the held-out seeds. The primary contrast averages paired goodput differences across core scenarios within each seed. Bootstrap resamples draw whole seeds, preserving correlations between scenarios. Class estimates pool counts within seed. Latency sensitivity uses identical trace IDs for the modified and reference scenarios, then compares their paired effects by seed. See [the study decision](docs/decisions/0006-held-out-paired-evaluation.md).

## Mock worker serving

The gateway uses a single FastAPI process and one HTTPX client for all registered workers. Static workers load from JSON at startup. Runtime registration uses an optional admin token, accepts an HTTP(S) origin, and checks for duplicate IDs. The initial probe and periodic `GET /health` probes run concurrently with bounded timeouts. The gateway keeps a worker eligible while its latest probe is successful. `GET /workers` reports health and in-flight counts. See [the serving decision](docs/decisions/0007-mock-serving-lifecycle.md).

Admission filters by model, health, and per-worker capacity before invoking the configured routing policy. The selection and reservation run together without an await on the gateway event loop. An unknown model returns 404 when workers are registered. An unavailable model returns 503 and a saturated pool returns 429. Workers added at runtime start unavailable until probed. Health changes affect new selections. Requests already admitted finish or fail through their existing upstream connection.

`POST /v1/chat/completions` implements a text-only single-choice subset. The gateway forwards `model`, `messages`, `stream`, and either `max_tokens` or `max_completion_tokens` to the registered worker. Optional `X-KV-Router-TTFT-Us`, `X-KV-Router-TPOT-Us`, and `X-KV-Router-E2E-Us` headers inform the routing estimate. The gateway counts whitespace-delimited words and message roles as a prompt-size proxy. Outstanding reservations supply coarse work estimates. Cache metadata and exact generation progress are absent from the live observations. See [the OpenAI chat reference](https://developers.openai.com/api/reference/resources/chat).

The gateway monitors ASGI disconnects before upstream headers and during delivery. It reads the full body for JSON responses and relays each SSE chunk with backpressure. Each attempt holds a per-worker reservation until the response is closed. For JSON requests, the opt-in `nonstream_retries` budget permits retries on a different eligible worker after upstream transport failures, timeout, or unexpected status or media type before sending a response. The default budget is zero. An exhausted attempt returns 502 for upstream errors or 504 for timeouts. Compatible upstream 4xx JSON responses pass through. SSE uses a single attempt and an interrupted stream ends at the last received data without adding a completion marker. See [the outage decision](docs/decisions/0009-worker-outages-and-retries.md).

`GET /metrics` exports a counter by terminal request outcome, a retry counter, admitted request duration, and worker health and in-flight gauges. A retry adds an upstream attempt while the request keeps one terminal outcome. Reservations are released when an attempt finishes, disconnects, or fails. Mock HTTP serving and virtual-time experiments are measured separately.

## External vLLM adapter

A worker configured with `backend: "vllm"` uses the same HTTP client, admission, forwarding, streaming, and cleanup as a mock worker. Its probe requires a successful `GET /health` and a `GET /v1/models` response that lists its served model. The pair shares the worker health timeout. The request model maps to `upstream_model` if configured. JSON and SSE responses retain the upstream model ID. See [vLLM's chat API](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) and [model registry](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/models/serving/).

The gateway resolves `api_key_env` from trusted startup configuration and sends the bearer key on model-list and chat calls. Runtime registration can add unauthenticated workers. Client credentials stay on the inbound connection. This path leaves model execution, tokenizer behavior, cache state and GPU scheduling to the upstream process. See [the adapter decision](docs/decisions/0008-external-vllm-adapter.md).

## Key assumptions and risks

| Assumption or risk | How to check it |
| --- | --- |
| An additive batch model can misrank policies by exaggerating interference. | Stress-test phase rates and use profiled or alternative interaction models before broader claims. |
| Whole-request reservations and block rounding can amplify cache pressure. | Check pinned references, capacity, and FCFS head-of-line blocking. Sweep block size and report private reservations separately from committed memory. |
| Stale telemetry can create reinforcing hotspots. | Measure false hit predictions and route distribution by metadata age. Sweep delay and test abrupt changes in popularity. |
| Future output length is tempting to use in workload estimates. | Separate observable request hints from execution ground truth and test the policy interface for leakage. |
| Optimizing global goodput can harm a subset of users. | Report per-class attainment and tails for prefill-heavy, decode-heavy and tight-deadline requests. |
| Synthetic traffic and one laptop GPU constrain external validity. | Treat synthetic results as simulation evidence. Record calibration error, hardware and model config for any optional real runs. |
| Streaming failure may produce a partial response. | Test partial SSE delivery and cleanup with a healthy fallback worker available. Use the completion marker to detect an incomplete stream. |
