"""Sample an exogenous crash window without consuming workload or policy RNG."""

from random import Random

from ..simulator import WorkerOutage


def generate_outage(
    worker_ids: tuple[str, ...],
    seed: int,
    *,
    earliest_us: int,
    latest_us: int,
    duration_us: int,
    detection_delay_us: int,
) -> WorkerOutage:
    rng = Random(seed)
    worker = rng.choice(sorted(worker_ids))
    crash_us = rng.randint(earliest_us, latest_us)
    return WorkerOutage(worker, crash_us, crash_us + duration_us, detection_delay_us)
