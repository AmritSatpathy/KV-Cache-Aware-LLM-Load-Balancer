"""Generate immutable, policy-independent synthetic inference traces."""

import json
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from hashlib import sha256
from itertools import accumulate, count, islice
from random import Random

from ..routing import DEFAULT_OUTPUT_TOKEN_HINT, LatencySLO
from ..simulator import Request

_US_PER_SECOND = 1_000_000


class ArrivalPattern(StrEnum):
    UNIFORM = "uniform"
    POISSON = "poisson"
    BURSTY = "bursty"


@dataclass(frozen=True, slots=True)
class RequestClass:
    name: str
    weight: float = 1.0
    prompt_tokens: tuple[int, int] = (64, 128)
    output_tokens: tuple[int, int] = (4, 16)
    output_token_hint: int = DEFAULT_OUTPUT_TOKEN_HINT
    slo: LatencySLO | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("request class name must be nonempty")
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("request class weight must be finite and positive")
        for name, (lower, upper) in (
            ("prompt_tokens", self.prompt_tokens),
            ("output_tokens", self.output_tokens),
        ):
            if (
                type(lower) is not int
                or type(upper) is not int
                or not 1 <= lower <= upper
            ):
                raise ValueError(
                    f"{name} requires integer bounds 1 <= minimum <= maximum"
                )
        if type(self.output_token_hint) is not int or self.output_token_hint < 1:
            raise ValueError("output_token_hint must be a positive integer")


@dataclass(frozen=True, slots=True)
class WorkloadConfig:
    duration_us: int = 160_000
    arrival_rate_rps: float = 750
    arrival_pattern: ArrivalPattern = ArrivalPattern.UNIFORM
    burst_phase_us: int = 10_000
    burstiness: float = 0.8
    system_prompt_tokens: int = 16
    popular_prefix_tokens: int = 24
    prefix_catalog_size: int = 32
    zipf_alpha: float = 1.2
    reuse_probability: float = 0.7
    continuation_probability: float = 0.25
    conversation_pool_size: int = 16
    shift_at_us: int | None = None
    classes: tuple[RequestClass, ...] = (RequestClass("default"),)

    def __post_init__(self) -> None:
        ArrivalPattern(self.arrival_pattern)
        for name, value, minimum in (
            ("duration_us", self.duration_us, 1),
            ("burst_phase_us", self.burst_phase_us, 1),
            ("system_prompt_tokens", self.system_prompt_tokens, 0),
            ("popular_prefix_tokens", self.popular_prefix_tokens, 0),
            ("prefix_catalog_size", self.prefix_catalog_size, 1),
            ("conversation_pool_size", self.conversation_pool_size, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not math.isfinite(self.arrival_rate_rps) or self.arrival_rate_rps <= 0:
            raise ValueError("arrival_rate_rps must be finite and positive")
        if not math.isfinite(self.zipf_alpha) or self.zipf_alpha < 0:
            raise ValueError("zipf_alpha must be finite and nonnegative")
        for name, value in (
            ("burstiness", self.burstiness),
            ("reuse_probability", self.reuse_probability),
            ("continuation_probability", self.continuation_probability),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between zero and one")
        if self.shift_at_us is not None and (
            type(self.shift_at_us) is not int
            or not 0 <= self.shift_at_us < self.duration_us
        ):
            raise ValueError(
                "shift_at_us must be an integer inside the workload horizon"
            )
        if not self.classes or len({item.name for item in self.classes}) != len(
            self.classes
        ):
            raise ValueError("request classes must be nonempty and have distinct names")
        if not math.isfinite(sum(item.weight for item in self.classes)):
            raise ValueError("total request class weight must be finite")
        if self.reuse_probability and not self.popular_prefix_tokens:
            raise ValueError(
                "positive reuse_probability requires popular prefix tokens"
            )
        prefix_length = self.system_prompt_tokens
        if self.reuse_probability:
            prefix_length += self.popular_prefix_tokens
        if any(item.prompt_tokens[0] <= prefix_length for item in self.classes):
            raise ValueError(
                "each prompt must leave space for a unique token after its prefix"
            )


@dataclass(frozen=True, slots=True)
class TraceEntry:
    request: Request
    class_name: str = "default"
    conversation_id: int | None = None
    turn: int = 1


@dataclass(frozen=True, slots=True)
class WorkloadTrace:
    duration_us: int
    seed: int
    entries: tuple[TraceEntry, ...]
    trace_id: str = field(init=False)

    def __post_init__(self) -> None:
        if type(self.duration_us) is not int or self.duration_us < 1:
            raise ValueError("duration_us must be a positive integer")
        seen: set[str] = set()
        digest = sha256(f"{self.duration_us}\n".encode())
        for entry in self.entries:
            request = entry.request
            if request.request_id in seen or request.arrival_us >= self.duration_us:
                raise ValueError(
                    "trace requires unique request IDs and arrivals inside its horizon"
                )
            seen.add(request.request_id)
            digest.update(
                json.dumps(
                    asdict(entry), sort_keys=True, separators=(",", ":")
                ).encode()
            )
            digest.update(b"\n")
        object.__setattr__(self, "trace_id", digest.hexdigest())

    @property
    def requests(self) -> tuple[Request, ...]:
        return tuple(entry.request for entry in self.entries)


def _poisson_slots(start: int, end: int, rate_rps: float, rng: Random) -> Iterator[int]:
    if rate_rps == 0:
        return
    time_us = float(start)
    while True:
        time_us += rng.expovariate(rate_rps) * _US_PER_SECOND
        if time_us >= end:
            return
        yield int(time_us)


def _arrivals(config: WorkloadConfig, rng: Random) -> Iterator[int]:
    duration = config.duration_us
    rate = config.arrival_rate_rps
    match config.arrival_pattern:
        case ArrivalPattern.UNIFORM:
            for index in count():
                timestamp = index * _US_PER_SECOND / rate
                if timestamp >= duration:
                    return
                yield int(timestamp)
        case ArrivalPattern.POISSON:
            yield from _poisson_slots(0, duration, rate, rng)
        case ArrivalPattern.BURSTY:
            for index, start in enumerate(range(0, duration, config.burst_phase_us)):
                end = min(duration, start + config.burst_phase_us)
                multiplier = (
                    1 + config.burstiness if index % 2 == 0 else 1 - config.burstiness
                )
                yield from _poisson_slots(start, end, rate * multiplier, rng)


@dataclass(slots=True)
class _Conversation:
    conversation_id: int
    turn: int
    history: tuple[int, ...]


def generate_trace(config: WorkloadConfig, seed: int) -> WorkloadTrace:
    """Set arrivals, token IDs, lengths, hints, and SLOs before routing."""
    seeds = Random(seed)
    arrival_rng = Random(seeds.getrandbits(128))
    content_rng = Random(seeds.getrandbits(128))
    token_ids = count(1)
    system_prompt = tuple(islice(token_ids, config.system_prompt_tokens))
    catalog = tuple(
        tuple(islice(token_ids, config.popular_prefix_tokens))
        for _ in range(config.prefix_catalog_size)
    )
    ranks = range(config.prefix_catalog_size)
    prefix_weights = tuple(
        accumulate((rank + 1) ** (-config.zipf_alpha) for rank in ranks)
    )
    class_weights = tuple(accumulate(item.weight for item in config.classes))

    conversations: list[_Conversation] = []
    entries = []
    for index, arrival_us in enumerate(_arrivals(config, arrival_rng)):
        (request_class,) = content_rng.choices(
            config.classes, cum_weights=class_weights
        )
        prompt_length = content_rng.randint(*request_class.prompt_tokens)
        output_length = content_rng.randint(*request_class.output_tokens)

        conversation_id, turn, prefix = index, 1, system_prompt
        if conversations and content_rng.random() < config.continuation_probability:
            compatible = [
                i
                for i, session in enumerate(conversations)
                if len(session.history) < prompt_length
            ]
            if compatible:
                previous = conversations.pop(content_rng.choice(compatible))
                conversation_id, turn, prefix = (
                    previous.conversation_id,
                    previous.turn + 1,
                    previous.history,
                )

        if turn == 1 and content_rng.random() < config.reuse_probability:
            (rank,) = content_rng.choices(ranks, cum_weights=prefix_weights)
            if config.shift_at_us is not None and arrival_us >= config.shift_at_us:
                rank = (rank + len(catalog) // 2) % len(catalog)
            prefix += catalog[rank]

        prompt = prefix + tuple(islice(token_ids, prompt_length - len(prefix)))
        request = Request(
            f"request-{index}",
            arrival_us,
            prompt,
            output_length,
            output_token_hint=request_class.output_token_hint,
            slo=request_class.slo,
        )
        entries.append(TraceEntry(request, request_class.name, conversation_id, turn))

        if config.continuation_probability:
            history = prompt + tuple(islice(token_ids, output_length))
            conversations.append(_Conversation(conversation_id, turn, history))
            if len(conversations) > config.conversation_pool_size:
                conversations.pop(0)

    return WorkloadTrace(config.duration_us, seed, tuple(entries))
