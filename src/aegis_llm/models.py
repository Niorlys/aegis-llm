"""Canonical types shared by the gateway components."""

from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from aegis_llm.constants import (
    DeliveryMode,
    EnvVar,
    FinishReason,
    Operation,
    ProviderKind,
)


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

    prompt: str = Field(min_length=1)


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
    """Token counts. `None` means the provider did not report the count."""

    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """A complete result. `usage` is `None` when the provider reported none."""

    output: OperationOutput
    usage: Usage | None = None


class Deployment(BaseModel):
    """Static description of one upstream model.

    Live clients and health state are kept elsewhere.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    provider: ProviderKind
    upstream_model: str = Field(min_length=1)
    # None uses the provider's default endpoint.
    endpoint: HttpUrl | None = None
    # Names the variable that holds the credential, never the credential itself.
    credential: EnvVar
    capabilities: frozenset[Capability] = Field(min_length=1)
    # Lower numbers are tried first.
    priority: int = 0
