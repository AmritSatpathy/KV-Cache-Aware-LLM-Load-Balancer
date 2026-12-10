# 0002 Reserve KV capacity at admission and deliver versioned cache updates

Accepted for M2 on 2026-12-10.

Use a worker-local cache of full prompt blocks. Key each block by a SHA-256 chain rooted in its cache namespace. Retain committed blocks and exclude all active references from eviction. Evict the least recently released unpinned blocks. When a single request releases multiple blocks together, enqueue its suffix blocks before its ancestors to favor preserving the shared prefix.

Reserve space for the full simulated prompt and output at admission. Pinned hits count once against capacity across requests. A successful reservation can evict unpinned blocks immediately. A failed reservation leaves both occupancy and recency intact. Commit full prompt blocks after prefill. Release the private reservation after the final output token. This keeps the memory bound simple and makes waiting under pressure predictable. Incremental decode allocation would need a policy for when active sequences outgrow the remaining KV capacity. The conservative reservation can reduce concurrency and leaves actual decode allocation fidelity for a future model.

Send ordered deltas on the simulator heap. This avoids copying the full cache index every time worker occupancy changes. The router sees only delivered events, including occupancy and source time. Fixed delay, reliable delivery, and stable worker identities are M2 assumptions. A metadata-free or oracle path would answer a different experimental question and can be added with the routing baselines. Recovery and epoch resets are planned for M9.
