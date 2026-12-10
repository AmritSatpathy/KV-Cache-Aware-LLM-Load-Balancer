"""HTTP backend adapter for mock and externally managed vLLM workers."""

from dataclasses import dataclass, field
from os import getenv

from httpx import AsyncClient, Request

from .models import CHAT_PATH, HEALTH_PATH, ChatRequest, WorkerRegistration

MODELS_PATH = "/v1/models"


def load_api_key(worker: WorkerRegistration) -> str | None:
    """Read a credential referenced by trusted startup configuration."""
    if worker.api_key_env is None:
        return None
    value = getenv(worker.api_key_env)
    if not value or any(not 33 <= ord(char) <= 126 for char in value):
        raise ValueError(
            f"set {worker.api_key_env} to a nonempty bearer token for worker {worker.worker_id!r}"
        )
    return value


@dataclass(frozen=True, slots=True)
class OpenAIBackend:
    worker: WorkerRegistration
    api_key: str | None = field(default=None, repr=False)

    def _authorization(self) -> dict[str, str]:
        return (
            {"Authorization": f"Bearer {self.api_key}"}
            if self.api_key is not None
            else {}
        )

    async def healthy(self, client: AsyncClient) -> bool:
        health = await client.get(self.worker.origin + HEALTH_PATH)
        if not health.is_success:
            return False
        if self.worker.backend == "mock":
            return True

        response = await client.get(
            self.worker.origin + MODELS_PATH, headers=self._authorization()
        )
        if not response.is_success:
            return False
        try:
            body = response.json()
        except ValueError:
            return False
        models = body.get("data") if isinstance(body, dict) else None
        model = self.worker.served_model
        return isinstance(models, list) and any(
            isinstance(entry, dict) and entry.get("id") == model for entry in models
        )

    def build_chat_request(self, client: AsyncClient, chat: ChatRequest) -> Request:
        payload = chat.model_dump(mode="json", exclude_none=True)
        headers = self._authorization()
        if self.worker.backend == "vllm":
            payload["model"] = self.worker.served_model
            headers["Accept"] = (
                "text/event-stream" if chat.stream else "application/json"
            )
        return client.build_request(
            "POST", self.worker.origin + CHAT_PATH, json=payload, headers=headers
        )
