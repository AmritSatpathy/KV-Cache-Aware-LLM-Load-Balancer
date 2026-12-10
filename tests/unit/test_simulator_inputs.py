import pytest

from kv_router.simulator import (
    AssignedRequest,
    LinearLatency,
    Request,
    WorkerConfig,
    simulate,
)


def test_linear_iteration_costs() -> None:
    model = LinearLatency(2, 3, overhead_us=1)
    assert model.iteration_us(prefill_tokens=4, decoding_sequences=0) == 9
    assert model.iteration_us(prefill_tokens=0, decoding_sequences=2) == 7
    assert model.iteration_us(prefill_tokens=4, decoding_sequences=2) == 15


@pytest.mark.parametrize("rates", [(0, 3, 1), (2, 0, 1), (2, 3, -1)])
def test_invalid_rates(rates: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="must be an integer"):
        LinearLatency(*rates)


@pytest.mark.parametrize(
    ("arrival_us", "tokens", "output", "message"),
    [
        (-1, (4,), 1, "arrival_us"),
        (0, (), 1, "prompt_tokens"),
        (0, (-1,), 1, "prompt_tokens"),
        (0, (4,), 0, "output_token_count"),
    ],
)
def test_invalid_request(
    arrival_us: int, tokens: tuple[int, ...], output: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Request("r", arrival_us, tokens, output)


def test_invalid_worker_capacity() -> None:
    with pytest.raises(ValueError, match="max_sequences"):
        WorkerConfig("w", 0, LinearLatency(1, 1))


def test_invalid_trace() -> None:
    worker = WorkerConfig("w", 1, LinearLatency(1, 1))
    request = Request("r", 0, (4,), 1)
    with pytest.raises(ValueError, match="at least one worker"):
        simulate([], [])
    with pytest.raises(ValueError, match="duplicate worker_id"):
        simulate([worker, worker], [])
    with pytest.raises(ValueError, match="unknown worker_id"):
        simulate([worker], [AssignedRequest(request, "missing")])
    with pytest.raises(ValueError, match="duplicate request_id"):
        simulate([worker], [AssignedRequest(request, "w")] * 2)


class ZeroLatency:
    def iteration_us(self, *, prefill_tokens: int, decoding_sequences: int) -> int:
        return 0


def test_invalid_custom_latency_cannot_schedule_a_zero_duration_event() -> None:
    worker = WorkerConfig("w", 1, ZeroLatency())
    arrival = AssignedRequest(Request("r", 0, (4,), 1), "w")
    with pytest.raises(ValueError, match="latency must be a positive integer"):
        simulate([worker], [arrival])
