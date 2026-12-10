"""Measure one JSON completion and one SSE completion through a live gateway."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from time import perf_counter_ns

from httpx import Client, Response

from .models import CHAT_PATH, ChatMessage, ChatRequest


@dataclass(frozen=True, slots=True)
class JSONCompletion:
    worker: str | None
    model: str
    elapsed_ms: float
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class SSECompletion:
    worker: str | None
    model: str
    first_content_ms: float
    elapsed_ms: float
    content_events: int


@dataclass(frozen=True, slots=True)
class SmokeReport:
    requested_model: str
    max_output_tokens: int
    non_streaming: JSONCompletion
    streaming: SSECompletion


def _expect(response: Response, media_type: str) -> None:
    response.raise_for_status()
    if response.headers.get("content-type", "").split(";", 1)[0].strip() != media_type:
        raise ValueError(f"expected {media_type} from the gateway")


def _events(lines: Iterable[str]) -> Iterator[str]:
    fields: list[str] = []
    for line in lines:
        if line.startswith("data:"):
            fields.append(line[5:].removeprefix(" "))
        elif not line and fields:
            yield "\n".join(fields)
            fields.clear()


def run_smoke(client: Client, model: str, max_output_tokens: int = 32) -> SmokeReport:
    chat = ChatRequest(
        model=model,
        messages=(
            ChatMessage(role="user", content="Say hello in one short sentence."),
        ),
        max_completion_tokens=max_output_tokens,
    )
    payload = chat.model_dump(mode="json", exclude_none=True)
    started_ns = perf_counter_ns()
    response = client.post(CHAT_PATH, json=payload)
    elapsed_ms = (perf_counter_ns() - started_ns) / 1_000_000
    _expect(response, "application/json")
    body = response.json()
    try:
        text = body["choices"][0]["message"]["content"]
        answered_model = body["model"]
        prompt_tokens = body["usage"]["prompt_tokens"]
        completion_tokens = body["usage"]["completion_tokens"]
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("malformed JSON chat completion") from exc
    if (
        not isinstance(text, str)
        or not text
        or not isinstance(answered_model, str)
        or type(prompt_tokens) is not int
        or prompt_tokens < 0
        or type(completion_tokens) is not int
        or completion_tokens < 0
    ):
        raise ValueError("incomplete JSON chat completion")
    non_streaming = JSONCompletion(
        response.headers.get("x-kv-router-worker"),
        answered_model,
        elapsed_ms,
        prompt_tokens,
        completion_tokens,
    )

    started_ns = perf_counter_ns()
    first_content_ms: float | None = None
    done = False
    streamed_model = None
    content_events = 0
    with client.stream("POST", CHAT_PATH, json={**payload, "stream": True}) as response:
        _expect(response, "text/event-stream")
        worker = response.headers.get("x-kv-router-worker")
        for data in _events(response.iter_lines()):
            if data == "[DONE]":
                done = True
                continue
            try:
                event = json.loads(data)
                choices = event["choices"]
                delta = choices[0]["delta"] if choices else {}
                content = delta.get("content")
                event_model = event.get("model")
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                raise ValueError("malformed SSE chat completion event") from exc
            if isinstance(event_model, str):
                streamed_model = event_model
            if isinstance(content, str) and content:
                if first_content_ms is None:
                    first_content_ms = (perf_counter_ns() - started_ns) / 1_000_000
                content_events += 1
    if not done or first_content_ms is None or streamed_model is None:
        raise ValueError("incomplete SSE chat completion")
    streaming = SSECompletion(
        worker,
        streamed_model,
        first_content_ms,
        (perf_counter_ns() - started_ns) / 1_000_000,
        content_events,
    )
    return SmokeReport(model, max_output_tokens, non_streaming, streaming)
