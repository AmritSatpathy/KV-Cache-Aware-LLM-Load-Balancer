from kv_router.simulator import (
    AssignedRequest,
    LinearLatency,
    Request,
    WorkerConfig,
    WorkerTiming,
    simulate,
)


def test_simultaneous_arrivals_share_prefill_and_decode_iterations() -> None:
    worker = WorkerConfig("w", 2, LinearLatency(2, 3, overhead_us=1))
    arrivals = [
        AssignedRequest(Request("a", 0, (3, 4), 2), "w"),
        AssignedRequest(Request("b", 0, (5, 6), 3), "w"),
    ]
    result = simulate([worker], arrivals)
    a, b = result.requests
    assert (a.request_id, b.request_id) == ("a", "b")
    assert (a.ttft_us, b.ttft_us) == (9, 9)
    assert (a.end_to_end_us, b.end_to_end_us) == (16, 20)
    assert (a.tpot_us, b.tpot_us) == (7, 5.5)
    assert result.finished_at_us == 20
    assert result.workers == (WorkerTiming("w", busy_us=20, peak_batch_size=2),)
    assert result == simulate([worker], iter(arrivals))


def test_admission_waits_for_boundary_and_preserves_queue_order() -> None:
    worker = WorkerConfig("w", 2, LinearLatency(2, 3, overhead_us=1))
    # Submit the last arrival first to exercise chronological ordering.
    arrivals = [
        AssignedRequest(Request("c", 5, (7,), 2), "w"),
        AssignedRequest(Request("a", 0, (1, 2), 3), "w"),
        AssignedRequest(Request("b", 1, (4, 5, 6), 1), "w"),
    ]
    result = simulate([worker], arrivals)
    b, a, c = result.requests
    assert (b.request_id, a.request_id, c.request_id) == ("b", "a", "c")
    assert (a.first_token_us, a.completion_us) == (5, 21)
    assert (b.prefill_start_us, b.first_token_us, b.queue_wait_us) == (5, 15, 4)
    assert b.tpot_us is None
    assert (c.prefill_start_us, c.first_token_us, c.completion_us) == (15, 21, 25)
    assert c.queue_wait_us == 10


def test_boundary_arrival_can_join_active_decode_without_extra_wait() -> None:
    worker = WorkerConfig("w", 2, LinearLatency(2, 3))
    arrivals = [
        AssignedRequest(Request("a", 0, (1, 2), 2), "w"),
        AssignedRequest(Request("b", 4, (3,), 1), "w"),
    ]
    a, b = simulate([worker], arrivals).requests
    assert a.completion_us == b.first_token_us == 9
    assert b.prefill_start_us == 4


def test_worker_capacity_preserves_fifo_for_equal_time_arrivals() -> None:
    worker = WorkerConfig("w", 1, LinearLatency(2, 3))
    arrivals = [
        AssignedRequest(Request("z", 0, (4,), 2), "w"),
        AssignedRequest(Request("a", 0, (5,), 1), "w"),
    ]
    result = simulate([worker], arrivals)
    first, second = result.requests
    assert (first.request_id, second.request_id) == ("z", "a")
    assert first.completion_us == second.prefill_start_us == 5
    assert second.completion_us == 7
    assert result.workers == (WorkerTiming("w", busy_us=7, peak_batch_size=1),)


class ConstantLatency:
    def iteration_us(self, *, prefill_tokens: int, decoding_sequences: int) -> int:
        return 2


def test_workers_overlap_with_different_latency_models_and_idle_time() -> None:
    workers = [
        WorkerConfig("slow", 1, LinearLatency(6, 3)),
        WorkerConfig("fast", 1, ConstantLatency()),
    ]
    arrivals = [
        AssignedRequest(Request("a", 1_000_000, (1, 2), 1), "slow"),
        AssignedRequest(Request("b", 1_000_000, (1, 2), 2), "fast"),
    ]
    result = simulate(workers, arrivals)
    fast, slow = result.requests
    assert (fast.ttft_us, slow.ttft_us) == (2, 12)
    assert (fast.end_to_end_us, slow.end_to_end_us) == (4, 12)
    assert result.finished_at_us == 1_000_012
    assert result.workers == (WorkerTiming("slow", 12, 1), WorkerTiming("fast", 4, 1))


def test_empty_trace_has_zero_elapsed_and_busy_time() -> None:
    worker = WorkerConfig("w", 1, LinearLatency(2, 3))
    result = simulate([worker], [])
    assert result.finished_at_us == 0
    assert result.requests == ()
    assert result.workers == (WorkerTiming("w", 0, 0),)
