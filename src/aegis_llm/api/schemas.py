"""Request and response bodies. Changing them can break clients."""

from pydantic import BaseModel, ConfigDict, Field

from aegis_llm.constants import ErrorKind, FinishReason, Operation
from aegis_llm.models import (
    DEFAULT_OUTPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MAX_PROMPT_CHARACTERS,
    MIN_OUTPUT_TOKENS,
)


class TextGenerationRequest(BaseModel):
    # Strict, so that the API accepts only the types it documents.
    model_config = ConfigDict(extra="forbid", strict=True)

    model: str = Field(
        description="An alias returned by `GET /v1/models`.", examples=["chat"]
    )
    prompt: str = Field(
        min_length=1,
        max_length=MAX_PROMPT_CHARACTERS,
        examples=["Write a haiku about the sea."],
    )
    max_output_tokens: int = Field(
        default=DEFAULT_OUTPUT_TOKENS,
        ge=MIN_OUTPUT_TOKENS,
        le=MAX_OUTPUT_TOKENS,
        description=(
            "Upper limit on generated tokens. It includes any hidden reasoning, so a"
            " low limit can leave no visible text."
        ),
    )


class TokenUsage(BaseModel):
    input_tokens: int | None = Field(examples=[12])
    output_tokens: int | None = Field(
        description="Includes any hidden reasoning.", examples=[48]
    )


class TextGenerationResponse(BaseModel):
    text: str = Field(examples=["Salt wind, endless blue"])
    finish_reason: FinishReason = Field(
        description=(
            "`stop`: complete. `length`: cut off by the token limit."
            " `refusal`: declined for safety reasons, possibly with no text."
        )
    )
    usage: TokenUsage | None = Field(
        description="Null when the provider did not report it."
    )


class Model(BaseModel):
    id: str = Field(description="The alias to send as `model`.", examples=["chat"])
    description: str = Field(examples=["General-purpose text generation"])
    operations: list[Operation]


class ModelList(BaseModel):
    models: list[Model]


class ErrorDetail(BaseModel):
    field: str | None = Field(
        description="The field at fault, or null for the body as a whole.",
        examples=["prompt"],
    )
    message: str = Field(examples=["Field required"])


class ErrorBody(BaseModel):
    code: ErrorKind = Field(description="Stable. Base your error handling on this.")
    message: str = Field(description="For people. The wording may change.")
    details: list[ErrorDetail] = Field(
        default=[], description="The problems found in an invalid request."
    )


class ErrorResponse(BaseModel):
    error: ErrorBody
