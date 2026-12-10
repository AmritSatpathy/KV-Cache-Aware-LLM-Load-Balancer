# 0008 Connect vLLM over its OpenAI-style HTTP endpoints

Accepted for M8 on 2026-12-10.

Run vLLM in its own environment. Use the router’s HTTP serving extra to connect to the server, retaining the existing worker registry, policy interface, streaming relay, and reservation cleanup. Check the upstream model list in addition to engine health so the gateway admits requests only when the configured served name is present. Keep the public request name independently configurable. See [vLLM's quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/) and [served model naming](https://docs.vllm.ai/en/stable/cli/serve/#--served-model-name).

Read declared backend keys from environment variables at gateway startup. Send backend bearer credentials to the configured worker's model and chat endpoints. Keep credential binding in startup configuration so a runtime worker registration cannot select process secrets. See [vLLM authentication scope](https://docs.vllm.ai/en/stable/usage/security/).

Use CPU contract tests for the wire behavior and the smoke command for client-observed timing through a running gateway. The SSE smoke waits for text content and a completion sentinel. Content events may group tokens. Provider token counts come from the JSON completion. Real backend calibration remains conditional on access to a compatible server.
