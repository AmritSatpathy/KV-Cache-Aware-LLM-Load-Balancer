import json

import pytest

pytest.importorskip("fastapi")

from httpx import Client, MockTransport, Request, Response

from kv_router.serving.smoke import run_smoke


@pytest.mark.parametrize("done", [True, False])
def test_smoke_logs_json_usage_and_sse_content_or_rejects_incomplete_stream(
    done: bool,
) -> None:
    calls: list[dict] = []

    def gateway(request: Request) -> Response:
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        calls.append(payload)
        assert payload["model"] == "local-chat"
        assert payload["max_completion_tokens"] == 8
        headers = {"X-KV-Router-Worker": "external"}
        if not payload["stream"]:
            return Response(
                200,
                headers=headers,
                json={
                    "model": "served-model",
                    "choices": [{"message": {"content": "Hello!"}}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 2},
                },
            )
        headers["Content-Type"] = "text/event-stream"
        sse = (
            ": comment\r\n\r\n"
            'data: {"model":"served-model","choices":[{"delta":{"role":"assistant"}}]}\r\n\r\n'
            'data: {"model":"served-model",\r\n'
            'data: "choices":[{"delta":{"content":"Hello"}}]}\r\n\r\n'
            'data: {"model":"served-model","choices":[{"delta":{"content":"!"}}]}\r\n\r\n'
        )
        return Response(
            200, headers=headers, content=sse + ("data: [DONE]\r\n\r\n" if done else "")
        )

    with Client(base_url="http://gateway", transport=MockTransport(gateway)) as client:
        if not done:
            with pytest.raises(ValueError, match="incomplete SSE"):
                run_smoke(client, "local-chat", 8)
            return
        outcome = run_smoke(client, "local-chat", 8)
    assert [item["stream"] for item in calls] == [False, True]
    assert outcome.non_streaming.worker == outcome.streaming.worker == "external"
    assert outcome.non_streaming.model == outcome.streaming.model == "served-model"
    assert outcome.non_streaming.prompt_tokens == 9
    assert (
        outcome.non_streaming.completion_tokens == outcome.streaming.content_events == 2
    )
    assert 0 <= outcome.streaming.first_content_ms <= outcome.streaming.elapsed_ms
