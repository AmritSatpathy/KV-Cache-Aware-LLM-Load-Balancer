from dataclasses import FrozenInstanceError, replace

import pytest

from kv_router.cache import CacheConfig
from kv_router.routing import (
    LeastOutstanding,
    MaxPrefixReuse,
    PolicyName,
    RoutingCost,
    RoutingPolicy,
    RoutingRequest,
    WorkerObservation,
    make_policy,
)
from kv_router.simulator import (
    AssignedRequest,
    LinearLatency,
    Request,
    RoutingDecision,
    WorkerConfig,
    simulate,
    simulate_routed,
)


class RecordingPolicy:
    def __init__(
        self, policy: RoutingPolicy, *, placements: dict[str, str] | None = None
    ) -> None:
        self.policy = policy
        self.placements = {} if placements is None else placements
        self.calls: list[tuple[RoutingRequest, tuple[WorkerObservation, ...]]] = []

    def select(
        self, request: RoutingRequest, workers: tuple[WorkerObservation, ...]
    ) -> str:
        self.calls.append((request, workers))
        if request.request_id in self.placements:
            return self.placements[request.request_id]
        return self.policy.select(request, workers)


def test_paired_baselines_route_the_same_trace_with_the_same_observations() -> None:
    workers = tuple(
        WorkerConfig(worker_id, 4, LinearLatency(2, 3), cache=CacheConfig(16, 2))
        for worker_id in ("b", "a")
    )
    arrivals = (
        Request("warm", 0, (1, 2, 3, 4), 1, output_token_hint=1),
        Request("load", 10, (8, 9), 4, output_token_hint=2),
        Request("probe", 11, (1, 2, 3, 4), 1, output_token_hint=1),
    )
    expected = {
        PolicyName.RANDOM: "b",
        PolicyName.ROUND_ROBIN: "a",
        PolicyName.LEAST_OUTSTANDING: "b",
        PolicyName.LEAST_WORKLOAD: "b",
        PolicyName.MAX_PREFIX: "a",
        PolicyName.FIXED_WEIGHT: "b",
        PolicyName.LOAD_THRESHOLD_AFFINITY: "a",
    }
    reference = None
    for name, chosen in expected.items():
        policy = RecordingPolicy(
            make_policy(name), placements={"warm": "a", "load": "a"}
        )
        result = simulate_routed(workers, iter(arrivals), policy)
        assert result.routing is not None
        assert result.routing[-1] == RoutingDecision("probe", 11, chosen)
        assert {
            (
                item.request_id,
                item.arrival_us,
                item.prompt_token_count,
                item.output_token_count,
            )
            for item in result.requests
        } == {
            (
                item.request_id,
                item.arrival_us,
                len(item.prompt_tokens),
                item.output_token_count,
            )
            for item in arrivals
        }
        if reference is None:
            reference = policy.calls
        assert policy.calls == reference
        _, (a, b) = policy.calls[-1]
        assert (a.cached_prompt_tokens, b.cached_prompt_tokens) == (4, 0)
        assert (a.estimated_work_us, b.estimated_work_us) == (7, 0)


def test_same_time_arrivals_see_prior_enqueues_and_completed_iterations() -> None:
    workers = [WorkerConfig(key, 1, LinearLatency(2, 3)) for key in ("b", "a")]
    arrivals = [
        Request("first", 0, (1, 2), 1),
        Request("second", 0, (1, 2), 1),
        Request("third", 4, (1, 2), 1),
    ]
    policy = RecordingPolicy(LeastOutstanding())
    result = simulate_routed(workers, arrivals, policy)
    assert result.routing == (
        RoutingDecision("first", 0, "a"),
        RoutingDecision("second", 0, "b"),
        RoutingDecision("third", 4, "a"),
    )
    _, (a, b) = policy.calls[1]
    assert (a.queued_requests, b.queued_requests) == (1, 0)
    _, (a, b) = policy.calls[2]
    assert a.outstanding_requests == b.outstanding_requests == 0


def test_observations_use_hints_and_emitted_tokens_without_execution_lookahead() -> (
    None
):
    workers = [WorkerConfig(key, 1, LinearLatency(2, 3)) for key in ("a", "b")]
    arrivals = [
        Request("active", 0, (1, 2), 5, output_token_hint=2),
        Request("queued", 0, (1, 2, 3), 2, output_token_hint=3),
        Request("before-prefill", 2, (1,), 1, output_token_hint=1),
        Request("after-prefill", 4, (1,), 1, output_token_hint=1),
        Request("past-hint", 7, (1,), 1, output_token_hint=1),
    ]
    placements = {request.request_id: "b" for request in arrivals[2:]}
    placements.update(active="a", queued="a")
    policy = RecordingPolicy(LeastOutstanding(), placements=placements)
    simulate_routed(workers, arrivals, policy)
    alternative = RecordingPolicy(LeastOutstanding(), placements=placements)
    simulate_routed(
        workers,
        [
            Request("future", 100, (9,), 100),
            replace(arrivals[0], output_token_count=9),
            replace(arrivals[1], output_token_count=12),
            *arrivals[2:],
        ],
        alternative,
    )
    assert policy.calls == alternative.calls[: len(arrivals)]
    _, (before, _) = policy.calls[2]
    assert (before.active_prefills, before.queued_requests) == (1, 1)
    assert before.pending_prefill_tokens == 5
    assert before.estimated_decode_steps == 3
    request, (after, _) = policy.calls[3]
    assert not hasattr(request, "output_token_count")
    assert (after.active_prefills, after.active_decodes) == (0, 1)
    assert after.pending_prefill_tokens == 3
    assert (
        after.estimated_decode_steps
        == policy.calls[4][1][0].estimated_decode_steps
        == 3
    )
    with pytest.raises(FrozenInstanceError):
        after.queued_requests = 0  # type: ignore[misc]


@pytest.mark.parametrize("delay_us", [0, 5])
def test_cache_aware_route_uses_only_metadata_delivered_at_arrival(
    delay_us: int,
) -> None:
    workers = [
        WorkerConfig("a", 1, LinearLatency(2, 3), cache=CacheConfig(8, 3, delay_us)),
        WorkerConfig("b", 1, LinearLatency(2, 3), cache=CacheConfig(8, 2, delay_us)),
    ]
    tokens = (1, 2, 3, 4)
    policy = RecordingPolicy(MaxPrefixReuse(), placements={"warm": "b"})
    result = simulate_routed(
        workers,
        [
            Request("warm", 0, tokens, 1),
            Request("before-delay", 8, tokens, 1),
            Request("after-delay", 13, tokens, 1),
        ],
        policy,
    )
    assert result.routing is not None and result.cache is not None
    assert result.routing[1].worker_id == ("a" if delay_us else "b")
    assert result.routing[2].worker_id == "b"
    assert policy.calls[2][1][1].cached_prompt_tokens == 4
    assert [item.reused_prompt_tokens for item in result.cache.requests] == [
        0,
        0 if delay_us else 4,
        4,
    ]


def test_routed_trace_matches_manual_replay_when_placements_are_identical() -> None:
    workers = [WorkerConfig(key, 2, LinearLatency(2, 2)) for key in ("a", "b")]
    # Both finish at 6 us after b receives an arrival on a's prefill boundary.
    requests = [Request("first", 0, (1, 2), 2), Request("second", 4, (1,), 1)]
    routed = simulate_routed(workers, requests, make_policy(PolicyName.ROUND_ROBIN))
    assert routed.routing is not None
    assigned = simulate(
        workers,
        [
            AssignedRequest(request, route.worker_id)
            for request, route in zip(requests, routed.routing, strict=True)
        ],
    )
    assert (routed.requests, routed.workers, routed.finished_at_us) == (
        assigned.requests,
        assigned.workers,
        assigned.finished_at_us,
    )


def test_policy_observes_explicit_cost_and_rejections_appear_in_routing_log() -> None:
    class CustomLatency:
        def iteration_us(self, *, prefill_tokens: int, decoding_sequences: int) -> int:
            return 1

    workers = [
        WorkerConfig(
            "a",
            1,
            CustomLatency(),
            cache=CacheConfig(1, 2),
            routing_cost=RoutingCost(2, 4),
        ),
        WorkerConfig("b", 1, CustomLatency()),
    ]
    arrivals = [Request("oversized", 2, (1, 2), 2)]
    policy = RecordingPolicy(LeastOutstanding())
    result = simulate_routed(workers, arrivals, policy)
    assert policy.calls[0][1][0].cost == RoutingCost(2, 4)
    assert policy.calls[0][1][1].cost == RoutingCost()
    assert result.routing == (RoutingDecision("oversized", 2, "a"),)
    assert result.cache is not None and len(result.cache.rejected_requests) == 1
    assert result.requests == ()

    bad_policy = RecordingPolicy(
        LeastOutstanding(), placements={"oversized": "missing"}
    )
    with pytest.raises(ValueError, match="routing policy chose unknown worker_id"):
        simulate_routed(workers, arrivals, bad_policy)


def test_request_output_hint_must_be_positive() -> None:
    with pytest.raises(ValueError, match="output_token_hint"):
        Request("invalid", 0, (1,), 1, output_token_hint=0)
