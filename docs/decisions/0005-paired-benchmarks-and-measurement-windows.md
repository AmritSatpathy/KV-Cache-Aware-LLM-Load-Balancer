# 0005 Materialize paired traces and measure a fixed virtual window

Accepted for M5 on 2026-12-10.

Generate arrivals, prompt tokens, output lengths, router hints and request budgets before executing any policy. Use independent streams for arrivals, request content and random routing. Pass the same immutable trace through every policy in a scenario. Open-loop conversations preserve the offered traffic across policies, even if the previous turn would still be running in a given simulation.

Count token emission at iteration completion and evictions at the worker when they happen. Clip worker busy time to the half-open measurement window. Follow the arrival cohort through drain for latency and SLO attainment. Report fixed-window goodput alongside drained-cohort goodput so completions after the observation boundary remain visible. Cache-capacity rejections count in the offered cohort.

Export virtual metrics with the resolved configuration, seeds, and content fingerprints. Optional routing timing uses a separate replay and measures observation construction and policy selection. This keeps host wall-clock variation out of virtual benchmarks. Save generated reports under the ignored data directory. The checked-in smoke settings support reproduction, while M6 will use separate development and held-out evaluation seeds.
