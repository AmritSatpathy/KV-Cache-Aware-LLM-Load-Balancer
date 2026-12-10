# Research review

Initial review on 2026-12-09. The question is when a router should trade estimated prefix reuse for a less congested worker, given that requests have different latency budgets and the router may have outdated cache information.

## Existing systems

| System | Verified capability | Implication for this project |
| --- | --- | --- |
| vLLM and PagedAttention | PagedAttention maps logical KV blocks to physical blocks, allocates as sequences grow, and enables block sharing. vLLM couples block management with iteration-level scheduling and preemption. | Model slot scheduling and block accounting separately. Prefill and decode timing here needs calibration before it can approximate device latency. [Kwon et al., SOSP 2023](https://arxiv.org/abs/2309.06180) |
| vLLM automatic prefix caching | APC builds full-block keys from the previous block hash, exact block tokens, and additional identities such as adapters or cache salts. Its cache manager tracks block references and maintains an eviction order for unreferenced blocks. Prefix hits save prompt computation. | Build full-block matching first, with tenant/model identity in the key and explicit pinning. Decode can still dominate latency after a successful hit. [vLLM design](https://docs.vllm.ai/en/stable/design/prefix_caching/), [APC feature guide](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) |
| SGLang and RadixAttention | RadixAttention stores reusable token prefixes in a radix tree and supports reuse across program calls and conversations. Its serving router documents a worker-event-driven prefix index, a minimum match threshold, and load-sensitive fallback. | Longest-prefix routing is a baseline. Add a stronger threshold-based comparison so a fixed weighted sum is not the only cache-and-load comparator. [Zheng et al., NeurIPS 2024](https://arxiv.org/abs/2312.07104), [SGLang router guide](https://docs.sglang.io/docs/advanced_features/dp_dpa_router_guide) |
| NVIDIA Dynamo | The documented KV router combines cached-prefix overlap, already assigned prompt work, estimated decode blocks and optionally active-request cost. Workers publish KV events for the router's index. An approximate event-free mode uses local prediction and expiration. | Compare against a simulator-native load-plus-overlap proxy and call it a proxy. An exact-hit oracle can help quantify the cost of stale metadata. [Dynamo v1.6.2 router design](https://docs.dynamo.nvidia.com/dynamo/v1.6.2/knowledge-base/modular-components/router/router-design), [Dynamo v1.3.0 router guide](https://docs.dynamo.nvidia.com/dynamo/v1.3.0/user-guides/kv-cache-aware-routing) |

## Related scheduling and evaluation work

- **Orca** schedules at iteration granularity with selective batching. **Sarathi-Serve** chunks prefills and schedules them with decode work to reduce stalls. KV Router starts with boundary admission and whole prefills. Vary the modeled prefill interference before treating a routing result as robust. [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu), [Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- **Preble** jointly considers prompt reuse and workload distribution across GPUs. Its global scheduler alternates exploiting shared prefixes with exploring placement options and includes separate worker scheduling. This is direct precedent for dynamically balancing reuse and congestion. [Preble, arXiv v2](https://arxiv.org/html/2407.00023v2)
- **DistServe** separates prefill and decode and evaluates goodput under separate TTFT and TPOT constraints. **Llumnix** uses live request migration to adapt to load and service requirements. **JITServe** studies SLO-aware serving with incomplete request information. KV Router initially holds worker scheduling and deployment fixed and varies only placement and router information. [DistServe, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin), [Llumnix, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/sun-biao), [JITServe, NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/zhang-wei)
- **Cascade** uses latency slack and explicitly considers KV reuse and heterogeneous requests. Recent work on **freshness-aware cloud-edge routing** evaluates stale telemetry with SLO-risk calibration. These overlap with the proposed research questions and preclude a novelty claim based on combining latency budgets with freshness. [Cascade, arXiv preprint](https://arxiv.org/abs/2608.06557), [Freshness-aware routing, Network 2026](https://www.mdpi.com/2673-8732/6/4/108)
- **Vidur** predicts operator and request latency using profiling and learned estimators. KV Router trades hardware fidelity for a small CPU simulator where telemetry delay, admission, and placement can be controlled. An optional real backend could test how sensitive simulator conclusions are to the cost model. [Vidur, MLSys 2024](https://proceedings.mlsys.org/paper_files/paper/2024/hash/b74a8de47d2b3c928360e0a011f48351-Abstract-Conference.html)

## Questions to test

1. At which arrival rates, prefix skews, and cache capacities does prefix affinity help or hurt goodput compared with workload routing and tuned fixed-weight routing?
2. Is cache metadata age a useful predictor of stale hits under changing prefix popularity and high cache turnover? Measure estimated versus realized hits and vary update delay independently from true cache capacity.
3. Does weighting placement by request-specific SLO slack increase overall attainment, and how does it affect each latency class? Include tight/slack classes, decode-heavy traffic, and asymmetric workers.
4. Which component explains any measured difference? Remove the freshness, SLO, and cache-pressure terms individually, and compare paired runs with the same traces. Include an oracle cache view as a diagnostic.

The baseline suite includes a request-count threshold for affinity and a fixed-weight cost model. Both use the simulator's own observation contract and have deterministic decision fixtures. See [the implemented scoring rules](DESIGN.md#routing-observations-and-baselines).

The adaptive candidate implements these hypotheses as a heuristic for predicted deadline excess, metadata age and cache pressure. Each feature can be tested independently on paired traces. See [the adaptive scoring rules](DESIGN.md#adaptive-slo-aware-routing).

The paired benchmark supports reuse, conversational histories and popularity shifts so those conditions can be tested with reproducible arrivals and a fixed observation window. The M6 study found lower SLO goodput for adaptive than for tuned fixed-weight across the tested core scenarios. Its freshness-disabled ablation achieved higher goodput than the full adaptive policy. See [the held-out results and their scope](docs/results/M6.md).

The M9 experiment pairs single-worker crashes with healthy controls at two metadata delays. It reports discarded old-epoch telemetry alongside goodput, recovery, and per-class latency for each policy. The results characterize one synthetic fleet and fault regime. See [the worker-outage results](docs/results/M9.md).

## Verification limits

The sources above were opened during this review. The SGLang GitHub gateway README could not be opened, so the routing description relies on the official router guide. Preble's venue was not independently verified, so it is cited by its verified arXiv revision. The engine documentation describes the cited versions or pages. Observed performance outcomes are scoped to the KV Router simulator.
