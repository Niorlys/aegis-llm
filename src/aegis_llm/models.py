"""Canonical types shared by the gateway components."""

from dataclasses import dataclass
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from aegis_llm.constants import (
    DeliveryMode,
    EnvVar,
    FinishReason,
    Operation,
    ProviderKind,
)

# Bounds the input cost of a request. English text averages about 4 characters
# per token.
MAX_PROMPT_CHARACTERS = 100_000
# OpenAI rejects lower limits.
MIN_OUTPUT_TOKENS = 16
DEFAULT_OUTPUT_TOKENS = 4_096
# Bounds the output cost of a request.
MAX_OUTPUT_TOKENS = 16_384

if not MIN_OUTPUT_TOKENS <= DEFAULT_OUTPUT_TOKENS <= MAX_OUTPUT_TOKENS:
    raise ValueError("The default output limit must be within the allowed range.")

# Which API keys each provider may receive. This keeps one provider's key from being
# sent to another. Add new key variables here.
_CREDENTIALS_BY_PROVIDER = {
    ProviderKind.OPENAI: frozenset({EnvVar.OPENAI_API_KEY}),
    ProviderKind.GEMINI: frozenset({EnvVar.GEMINI_API_KEY}),
}


@dataclass(frozen=True, slots=True)
class Capability:
    """An operation delivered in a particular way.

    Pairing them matters: streaming text generation does not imply streaming
    for any other operation.
    """

    operation: Operation
    delivery_mode: DeliveryMode


class OperationInput(BaseModel):
    """Base for operation-specific input. Rejects options it does not define."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation: ClassVar[Operation]


class TextGenerationInput(OperationInput):
    operation: ClassVar[Operation] = Operation.TEXT_GENERATION

    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARACTERS)
    # Includes any hidden reasoning, so a low limit can leave no visible text.
    max_output_tokens: int = Field(
        default=DEFAULT_OUTPUT_TOKENS, ge=MIN_OUTPUT_TOKENS, le=MAX_OUTPUT_TOKENS
    )


class OperationOutput(BaseModel):
    """Base for operation-specific output."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class TextGenerationOutput(OperationOutput):
    text: str
    finish_reason: FinishReason


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    """A request for a logical model alias, independent of any vendor."""

    model: str
    input: OperationInput
    delivery_mode: DeliveryMode = DeliveryMode.SINGLE

    @property
    def required_capability(self) -> Capability:
        return Capability(self.input.operation, self.delivery_mode)


@dataclass(frozen=True, slots=True)
class Usage:
    """Token counts. `None` means the provider did not report the count.

    Output tokens include hidden reasoning, which providers bill as output.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """A complete result. `usage` is `None` when the provider reported none."""

    output: OperationOutput
    usage: Usage | None = None


@dataclass(frozen=True, slots=True)
class TextDelta:
    """The next piece of generated text. Never empty."""

    text: str


@dataclass(frozen=True, slots=True)
class TextEnd:
    """The last event of a complete text stream."""

    finish_reason: FinishReason
    usage: Usage | None = None


# Extend this when another operation supports streaming.
type InferenceEvent = TextDelta | TextEnd


class Deployment(BaseModel):
    """Static description of one upstream model.

    Live clients and health state are kept elsewhere.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    provider: ProviderKind
    upstream_model: str = Field(min_length=1)
    # Base URL in the form the provider's SDK expects. None uses the
    # provider's public API.
    endpoint: HttpUrl | None = None
    # Names the variable that holds the credential, never the credential itself.
    credential: EnvVar
    capabilities: frozenset[Capability] = Field(min_length=1)
    # Lower numbers are tried first.
    priority: int = 0

    @model_validator(mode="after")
    def _check_credential(self) -> Self:
        if self.credential not in _CREDENTIALS_BY_PROVIDER[self.provider]:
            raise ValueError(f"{self.credential} is not an API key for {self.provider}")
        return self
