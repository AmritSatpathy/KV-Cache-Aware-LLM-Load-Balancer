# 0003 Route with immutable observations and local policy state

Accepted for M3 on 2026-12-10.

Keep assigned and routed traces on the same scheduler. At each arrival, prepare one request snapshot and one observation per worker. Worker observations use queue entries, emitted-token progress, and delivered cache metadata. Arrivals at the same timestamp observe prior placements in that group. Candidate IDs are sorted for stable scoring, round robin, and seeded random choice. Exact cache fit and worker admission remain execution decisions.

Use a configurable request output hint for load estimates, with eight tokens as the fallback. Queue work prices whole prompts and future output steps at per-token worker rates. A fully observed prefix match earns a credit on the incoming request only, accounting for the first-token cost. The cost model is deliberately additive. Estimating time to a free slot would require modeling batching, memory pressure, and uncertain completion times more closely. M4 can build a deadline-aware estimate using the same observation boundary.

Random and round robin keep local state. A fresh policy instance makes each replay independent of previous runs. Placement logs include every decision, so the same placements can be replayed explicitly to verify timing and cache behavior. Benchmark runs will retain the same input trace across policies and use independent routing and trace seeds.
