# 0004 Score placement with predicted deadline misses

Accepted for M4 on 2026-12-10.

Pass request SLOs through the existing observation interface as relative latency budgets. Keep execution output lengths out of the request view. Use elapsed iteration time, visible phase counts, and hinted remaining work to estimate wait and decode contention. The adaptive score combines estimated worker time and a penalty for predicted budget overruns. Loose budgets leave room for cache affinity, while overruns can make a lower-wait worker preferable.

Discount delivered prefix credit by metadata age. Exponential decay gives a configurable half-life without a sharp threshold. Age is a proxy for risk, and a quiet worker can retain an accurate old observation. Estimate cache pressure from delivered occupancy. Both heuristics can be turned off individually for comparison. A trusted full-prefix hit still has first-token work, so the estimate blends that cost with cold prefill as confidence drops.

Keep the same scheduler and observation boundary across policies. The workload estimate groups outstanding requests by sequence capacity and uses average work per request. A simulator lookahead could predict some completion events more precisely, but it would use information an online router cannot observe. Validate placement arithmetic and decision changes with controlled traces. Tune and assess policy quality on paired development and held-out experiments in M5–M6.
