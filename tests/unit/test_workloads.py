from collections import Counter
from dataclasses import replace
from itertools import pairwise

import pytest

from kv_router.routing import LatencySLO
from kv_router.workloads import (
    ArrivalPattern,
    RequestClass,
    WorkloadConfig,
    generate_trace,
)


def test_seeded_arrival_modes_and_independent_payload_draws() -> None:
    config = WorkloadConfig(duration_us=100_000, arrival_rate_rps=1000)
    regular = generate_trace(config, seed=71)
    assert [item.arrival_us for item in regular.requests] == list(
        range(0, 100_000, 1000)
    )
    poisson_config = replace(config, arrival_pattern=ArrivalPattern.POISSON)
    poisson = generate_trace(poisson_config, seed=71)
    timestamps = [request.arrival_us for request in poisson.requests]
    assert timestamps == sorted(timestamps)
    assert 0 < timestamps[0] < timestamps[-1] < config.duration_us
    assert len({b - a for a, b in pairwise(timestamps)}) > 1
    assert poisson == generate_trace(poisson_config, seed=71)
    assert poisson.trace_id != generate_trace(poisson_config, seed=72).trace_id
    assert poisson.trace_id != regular.trace_id
    assert [item.prompt_tokens for item in regular.requests[:20]] == [
        item.prompt_tokens for item in poisson.requests[:20]
    ]


def test_burst_phases_can_suppress_quiet_arrivals() -> None:
    config = WorkloadConfig(
        duration_us=80_000,
        arrival_pattern=ArrivalPattern.BURSTY,
        arrival_rate_rps=2000,
        burst_phase_us=10_000,
        burstiness=1,
    )
    trace = generate_trace(config, seed=7)
    assert len(trace.requests) > 20
    assert all(item.arrival_us % 20_000 < 10_000 for item in trace.requests)


def test_zipf_shift_rotates_hot_prefixes_and_preserves_the_system_prompt() -> None:
    config = WorkloadConfig(
        duration_us=200_000,
        arrival_rate_rps=1000,
        system_prompt_tokens=2,
        popular_prefix_tokens=3,
        prefix_catalog_size=4,
        zipf_alpha=6,
        reuse_probability=1,
        continuation_probability=0,
        shift_at_us=100_000,
    )
    trace = generate_trace(config, seed=2)
    assert len({item.prompt_tokens[:2] for item in trace.requests}) == 1
    before, after = (
        Counter(
            item.prompt_tokens[2:5]
            for item in trace.requests
            if window(item.arrival_us)
        )
        for window in (lambda us: us < 100_000, lambda us: us >= 100_000)
    )
    ((early_prefix, early_count),) = before.most_common(1)
    ((late_prefix, late_count),) = after.most_common(1)
    assert early_prefix != late_prefix
    assert early_count > 90 and late_count > 90
    assert len({item.prompt_tokens[5] for item in trace.requests}) == len(
        trace.requests
    )

    cold = generate_trace(replace(config, reuse_probability=0), seed=2)
    assert len({item.prompt_tokens[2] for item in cold.requests}) == len(cold.requests)


def test_multi_turn_history_respects_class_length_hints_and_budgets() -> None:
    classes = (
        RequestClass("tight", 2, (4, 30), (1, 3), 5, LatencySLO(ttft_us=20)),
        RequestClass(
            "loose", 1, (8, 50), (2, 4), 6, LatencySLO(tpot_us=10, end_to_end_us=100)
        ),
    )
    config = WorkloadConfig(
        duration_us=100_000,
        arrival_rate_rps=1000,
        system_prompt_tokens=1,
        reuse_probability=0,
        continuation_probability=1,
        classes=classes,
    )
    trace = generate_trace(config, seed=9)
    settings = {item.name: item for item in classes}
    history = {}
    continuation_count = 0
    for entry in trace.entries:
        request = entry.request
        request_class = settings[entry.class_name]
        assert request.slo == request_class.slo
        assert request.output_token_hint == request_class.output_token_hint
        assert (
            request_class.prompt_tokens[0]
            <= len(request.prompt_tokens)
            <= request_class.prompt_tokens[1]
        )
        assert (
            request_class.output_tokens[0]
            <= request.output_token_count
            <= request_class.output_tokens[1]
        )
        if entry.turn > 1:
            parent = history[(entry.conversation_id, entry.turn - 1)]
            assert (
                request.prompt_tokens[: len(parent.prompt_tokens)]
                == parent.prompt_tokens
            )
            assert (
                len(request.prompt_tokens)
                > len(parent.prompt_tokens) + parent.output_token_count
            )
            continuation_count += 1
        history[entry.conversation_id, entry.turn] = request
    assert continuation_count > 0
    assert {entry.class_name for entry in trace.entries} == set(settings)


def test_trace_identity_is_content_addressed() -> None:
    trace = generate_trace(WorkloadConfig(duration_us=1000), seed=7)
    assert trace.trace_id == replace(trace, seed=8).trace_id
    (entry,) = trace.entries
    changed = replace(entry, request=replace(entry.request, output_token_hint=123))
    assert trace.trace_id != replace(trace, entries=(changed,)).trace_id


def test_invalid_workload_settings() -> None:
    with pytest.raises(ValueError, match="arrival_rate_rps"):
        WorkloadConfig(arrival_rate_rps=0)
    with pytest.raises(ValueError, match="after its prefix"):
        WorkloadConfig(system_prompt_tokens=100)
    with pytest.raises(ValueError, match="shift_at_us"):
        WorkloadConfig(duration_us=10, shift_at_us=10)
    with pytest.raises(ValueError, match="output_tokens"):
        RequestClass("invalid", output_tokens=(4, 2))
