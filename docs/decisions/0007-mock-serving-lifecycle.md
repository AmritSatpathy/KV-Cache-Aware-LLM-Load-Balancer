# 0007 Keep admission and HTTP cleanup in one request lifetime

Accepted for M7 on 2026-12-10.

Use FastAPI with one lifespan-owned HTTPX client and a background worker probe loop. Install serving dependencies through the optional uv extra. Companion mock worker processes expose the same text chat shape over HTTP. Configured worker origins supply backend destinations. Runtime registration requires an opt-in admin token. See [FastAPI lifespan events](https://fastapi.tiangolo.com/advanced/events/) and [HTTPX async clients](https://www.python-httpx.org/async/).

Reserve a healthy worker after policy selection in the same event-loop turn, then forward with async network I/O. Return overload errors when every matching healthy worker is full. Keep this state local to a single gateway process. Observations use known outstanding requests, approximate prompt lengths, and client output hints. The mock interface supplies no KV metadata.

Own the reservation inside the ASGI response. Keep a disconnect watcher active while opening the upstream request and sending its body. Close the upstream response in a shielded cleanup scope and release admission in a finalizer. Forward SSE incrementally. Once the HTTP status is committed, terminate a failed stream without injecting a success event. See [ASGI disconnect handling](https://asgi.readthedocs.io/en/latest/specs/www.html#disconnect-receive-event).
