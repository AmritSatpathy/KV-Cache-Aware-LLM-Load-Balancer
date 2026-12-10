"""Deterministic CPU chat worker with incremental SSE delivery."""

import json
import math
from collections.abc import AsyncIterator
from time import time
from uuid import uuid4

from anyio import sleep
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .models import CHAT_PATH, HEALTH_PATH, ChatRequest
from .proxy import error_response


def create_mock_app(
    worker_id: str = "mock-worker", *, model: str = "mock", token_delay_s: float = 0.01
) -> FastAPI:
    if not math.isfinite(token_delay_s) or token_delay_s < 0:
        raise ValueError("token_delay_s must be finite and nonnegative")
    worker = FastAPI(title=f"KV Router mock worker {worker_id}")
    worker.state.healthy = True
    tokens = ("Mock", " reply", " from", f" {worker_id}.")

    @worker.get(HEALTH_PATH)
    async def health(request: Request) -> JSONResponse:
        if not request.app.state.healthy:
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse({"status": "ok"})

    @worker.post(CHAT_PATH)
    async def chat(payload: ChatRequest) -> Response:
        if payload.model != model:
            return error_response(
                404, "model_not_found", "Model is not available on this worker."
            )
        pieces = tokens[: payload.output_token_hint]
        finish_reason = "length" if len(pieces) < len(tokens) else "stop"
        common = {
            "id": f"chatcmpl-{uuid4().hex}",
            "created": int(time()),
            "model": model,
        }

        if payload.stream:

            def event(delta: dict[str, str], reason: str | None = None) -> str:
                data = {
                    **common,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                }
                return f"data: {json.dumps(data)}\n\n"

            async def events() -> AsyncIterator[str]:
                yield event({"role": "assistant"})
                for piece in pieces:
                    await sleep(token_delay_s)
                    yield event({"content": piece})
                yield event({}, finish_reason)
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        await sleep(len(pieces) * token_delay_s)
        return JSONResponse(
            {
                **common,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(pieces)},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": payload.prompt_token_estimate,
                    "completion_tokens": len(pieces),
                    "total_tokens": payload.prompt_token_estimate + len(pieces),
                },
            }
        )

    return worker
