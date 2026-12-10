# 0001 Use virtual time and iteration-boundary admission

Accepted for M1 on 2026-12-09.

Maintain a timestamp-ordered heap for arrivals and worker iteration completions. Use integer microseconds to keep coincident events exact. After applying all events at a timestamp, let each affected worker fill empty sequence slots from a FIFO queue. Workers admit whole prefills and retain active decodes across iterations. The iteration latency model is independently replaceable per worker.

A serial service model loses the interaction between prefills and active decodes. A scheduler that advances in fixed clock ticks adds work during idle periods and makes results depend on tick size. A kernel-level or chunked-prefill model would need more parameters and validation data. The event model captures boundary admission and contention with a small, hand-checkable timing model, at the cost of modeling long whole prefills as shared stalls. Cache memory and stale router observations enter in M2 through additional admission constraints and timestamped events.
