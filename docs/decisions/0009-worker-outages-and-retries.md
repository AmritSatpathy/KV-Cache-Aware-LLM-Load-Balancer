# 0009 Worker outages and retries

## Decision

Schedule the physical crash, router discovery, and restart as separate events. At equal timestamps, process these transitions before iteration completions, telemetry deliveries, and request arrivals. The crash ends admitted work, clears the worker cache, and starts a new epoch. Until discovery, the router sees the last load snapshot alongside cache updates that still arrive. A request sent to the crashed worker fails immediately.

Discovery clears the router's view of the crashed worker and makes its earlier epoch obsolete. Within a worker epoch, monotonic revisions preserve the normal delta sequence. At restart the worker becomes eligible with empty state. Late packets from earlier epochs are discarded. This models delayed discovery with immediate restart visibility and fixed delivery lag.

Keep retries opt-in at the HTTP gateway. A non-streaming retry uses another eligible worker and can occur only before the gateway sends its response. Each attempt owns and releases its reservation. Compatible upstream 4xx JSON responses are final. A streaming request uses one attempt, so an interrupted response contains only bytes received before the error. A transport failure can still occur after the upstream starts generating, so retrying may duplicate upstream compute. Aggregated outcome metrics count each client request once and record retries separately.

## Measurement

Pair each outage run with a no-outage run using the same trace, initial fleet, policy settings, routing seed, and observation window. An independent fault seed selects the worker and crash time. Repeat for each metadata delay. Count failures as SLO misses and keep emitted tokens in output activity. Compute latency tails from completed requests and export completion counts for interpretation.

Measure from restart to the first SLO-passing completion on the restarted worker for an arrival at or after restart. Measure the analogous control from the same timestamp and worker. When the event has not been observed by the end of the window, export null and count the censoring. A paired recovery estimate requires both observations for every seed. This measure includes post-restart dispatch, queueing, and service.

The model treats queued requests as lost at crash and leaves simulator retries, network transfer costs, correlated faults, and state migration out of the study. The HTTP gateway continues to use health polling and proxy-side load estimates. See [the study report](../results/M9.md).
