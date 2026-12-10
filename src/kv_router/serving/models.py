"""Settings and the text-only chat contract shared by gateway and mock workers."""

from typing import Annotated, Literal, Self

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictBool,
    field_validator,
    model_validator,
)

from ..routing import DEFAULT_OUTPUT_TOKEN_HINT, PolicyName

CHAT_PATH = "/v1/chat/completions"
HEALTH_PATH = "/health"

type PositiveCount = Annotated[int, Field(strict=True, gt=0)]
type ModelName = Annotated[str, Field(min_length=1)]
type WorkerID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
type EnvName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
type Seconds = Annotated[FiniteFloat, Field(gt=0)]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["developer", "system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: ModelName
    messages: Annotated[tuple[ChatMessage, ...], Field(min_length=1)]
    stream: StrictBool = False
    max_tokens: PositiveCount | None = None
    max_completion_tokens: PositiveCount | None = None

    @model_validator(mode="after")
    def one_token_limit(self) -> Self:
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("supply a single output token limit")
        return self

    @property
    def prompt_token_estimate(self) -> int:
        return sum(1 + len(message.content.split()) for message in self.messages)

    @property
    def output_token_hint(self) -> int:
        return (
            self.max_completion_tokens or self.max_tokens or DEFAULT_OUTPUT_TOKEN_HINT
        )


class WorkerRegistration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    worker_id: WorkerID
    base_url: AnyHttpUrl
    model: ModelName = "mock"
    max_in_flight: PositiveCount = 4
    prefill_us_per_token: PositiveCount = 1
    decode_us_per_token: PositiveCount = 1
    backend: Literal["mock", "vllm"] = "mock"
    upstream_model: ModelName | None = None
    api_key_env: EnvName | None = None

    @field_validator("base_url")
    @classmethod
    def validate_origin(cls, url: AnyHttpUrl) -> AnyHttpUrl:
        if (
            url.username is not None
            or url.password is not None
            or url.path not in (None, "/")
            or url.query is not None
            or url.fragment is not None
        ):
            raise ValueError("base_url must be an HTTP(S) origin")
        return url

    @model_validator(mode="after")
    def check_backend_settings(self) -> Self:
        if self.backend == "mock" and (
            self.upstream_model is not None or self.api_key_env is not None
        ):
            raise ValueError("upstream_model and api_key_env require the vllm backend")
        return self

    @property
    def origin(self) -> str:
        return str(self.base_url).rstrip("/")

    @property
    def served_model(self) -> str:
        return self.upstream_model or self.model


class ServingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workers: tuple[WorkerRegistration, ...] = ()
    policy: PolicyName = PolicyName.LEAST_OUTSTANDING
    routing_seed: int = 0
    health_interval_s: Seconds = 1.0
    health_timeout_s: Seconds = 0.5
    upstream_timeout_s: Seconds = 10.0
    nonstream_retries: Annotated[int, Field(strict=True, ge=0)] = 0

    @model_validator(mode="after")
    def unique_workers(self) -> Self:
        if len({worker.worker_id for worker in self.workers}) != len(self.workers):
            raise ValueError("worker IDs must be unique")
        return self


class WorkerStatus(BaseModel):
    worker_id: str
    model: str
    healthy: bool
    in_flight: int
    max_in_flight: int
