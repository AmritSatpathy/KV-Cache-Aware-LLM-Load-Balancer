"""Gateway metrics scoped to one ASGI application instance."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class ServingMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "kv_router_requests_total",
            "Terminal chat requests by outcome.",
            ["outcome"],
            registry=self.registry,
        )
        self.retries = Counter(
            "kv_router_retries_total",
            "Additional forwarding attempts on another worker.",
            registry=self.registry,
        )
        self.duration = Histogram(
            "kv_router_request_duration_seconds",
            "Admitted request duration including delivery.",
            ["outcome"],
            registry=self.registry,
        )
        self.in_flight = Gauge(
            "kv_router_worker_in_flight",
            "Reserved requests on a worker.",
            ["worker"],
            registry=self.registry,
        )
        self.healthy = Gauge(
            "kv_router_worker_healthy",
            "Whether the last worker probe succeeded.",
            ["worker"],
            registry=self.registry,
        )
