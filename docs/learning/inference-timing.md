# Reading the simulator's latency

Suppose two requests arrive at time zero. A worker has two slots, prefill costs 2 µs per token, decode costs 3 µs per sequence per step, and overhead is 1 µs per iteration. Their prompts each contain two tokens. Request A produces two tokens and B produces three.

The first iteration includes four prompt tokens and ends at 9 µs. Both requests emit their first token then. Two active sequences cost 7 µs in the second iteration, so A completes at 16 µs. B completes at 20 µs after a 4 µs iteration on its own. Their TTFT is 9 µs. A's TPOT is 7 µs and B's is 5.5 µs, computed over the gaps after the first token.

With prefix reuse, a later request might prefill fewer tokens for the same prompt length. Its full context still contributes to KV memory and it still needs every decode step. If its entire prompt is cached, the simulator charges one decode-equivalent step for the first output token. Cache hits and goodput therefore measure different outcomes.

With 2-token blocks, a 5-token prompt and 1-token output reserve three blocks on a cold worker. At prefill completion two full prompt blocks become reusable. The final prompt token and output use private capacity. A later matching prompt reuses four tokens and recomputes one. With a 6 µs metadata delay, the worker can reuse those blocks immediately after prefill, while the router only learns about them 6 µs later. See [the experiment plan](../../EXPERIMENTS.md).
