"""Iteration latency models using integer microseconds."""

from dataclasses import dataclass
from typing import Protocol


class LatencyModel(Protocol):
    """Return a positive duration for a nonempty worker iteration."""

    def iteration_us(self, *, prefill_tokens: int, decoding_sequences: int) -> int:
        """Estimate time from uncached prompt tokens and decode-equivalent steps."""
        ...


@dataclass(frozen=True, slots=True)
class LinearLatency:
    """Add prefill and decode work to a fixed per-iteration cost."""

    prefill_us_per_token: int
    decode_us_per_token: int
    overhead_us: int = 0

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("prefill_us_per_token", self.prefill_us_per_token, 1),
            ("decode_us_per_token", self.decode_us_per_token, 1),
            ("overhead_us", self.overhead_us, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

    def iteration_us(self, *, prefill_tokens: int, decoding_sequences: int) -> int:
        return (
            self.overhead_us
            + prefill_tokens * self.prefill_us_per_token
            + decoding_sequences * self.decode_us_per_token
        )
