"""Worker outage schedules and request-level fault outcomes."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class WorkerOutage:
    worker_id: str
    crash_us: int
    recovery_us: int
    detection_delay_us: int = 0

    def __post_init__(self) -> None:
        if (
            not self.worker_id
            or type(self.crash_us) is not int
            or type(self.recovery_us) is not int
            or type(self.detection_delay_us) is not int
            or not 0 <= self.crash_us < self.recovery_us
            or not 0 <= self.detection_delay_us <= self.recovery_us - self.crash_us
        ):
            raise ValueError(
                "outage requires a worker, crash before recovery, and detection by recovery"
            )

    @property
    def discovery_us(self) -> int:
        return self.crash_us + self.detection_delay_us


@dataclass(frozen=True, slots=True)
class RequestFailure:
    request_id: str
    worker_id: str | None
    failed_at_us: int
    reason: Literal[
        "worker_down", "no_available_workers", "crashed_in_flight", "crashed_queued"
    ]
    emitted_tokens: int = 0

    @property
    def entered_prefill(self) -> bool:
        return self.reason == "crashed_in_flight"


@dataclass(frozen=True, slots=True)
class FaultRunStats:
    outages: tuple[WorkerOutage, ...]
    failures: tuple[RequestFailure, ...]
    stale_cache_updates: int
