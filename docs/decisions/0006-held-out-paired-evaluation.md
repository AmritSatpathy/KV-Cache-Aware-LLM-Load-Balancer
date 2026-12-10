# 0006 Evaluate tuned policies on held-out paired traces

Protocol specified before the M6 evaluation on 2026-12-10. The [study configuration](../../configs/m6-study.json) records the grids, scenarios, and seeds.

The primary outcome is drained-cohort SLO goodput in requests per second. The primary contrast is adaptive minus fixed-weight. Compute the difference on the same trace for each scenario, average equally over the 11 core scenarios within each seed, then average over the 12 evaluation seeds. This keeps each scenario at the same weight and preserves correlations between scenarios that share a seed.

Tune adaptive and fixed-weight on four development seeds and four specified core scenarios. Each policy has eight candidates. Select the greatest mean development goodput, using the first configured candidate for ties. Freeze both settings for every evaluation scenario. The adaptive ablations use the selected template and remove one feature each. Keep latency budgets identical for all policies.

Report 95% percentile bootstrap intervals using 10,000 resamples of paired seed-level effects. For secondary class attainment, pool class successes and offered requests across core scenarios within each seed, compute the ratio, then give each seed equal weight. Report per-policy class attainment and paired adaptive-minus-fixed differences in percentage points. Secondary intervals are pointwise.

Treat the immediate-metadata reference as a diagnostic for the delayed case. In separate sensitivity cases, increase the reference prefill cost or decode cost by 50%, with the same requests, hints, budgets, and selected settings. Report the paired change in the adaptive-minus-fixed effect relative to the reference. Keep these sensitivity cases outside the primary average. The study measures synthetic simulation outcomes.
