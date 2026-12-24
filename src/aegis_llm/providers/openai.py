"""Adapter for the OpenAI Responses API."""

from collections.abc import AsyncGenerator

import openai
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponseOutputMessage,
    ResponseRefusalDeltaEvent,
    ResponseTextDeltaEvent,
)

from aegis_llm.constants import ErrorKind, FinishReason
from aegis_llm.errors import GatewayError
from aegis_llm.models import (
    Deployment,
    InferenceEvent,
    InferenceRequest,
    InferenceResult,
    TextDelta,
    TextEnd,
    TextGenerationInput,
    Usage,
)
from aegis_llm.providers._failures import kind_for_status
from aegis_llm.providers._results import text_result, text_stream
from aegis_llm.providers.base import LLMProvider

# Set explicitly, because the SDK would otherwise accept one from the environment.
_DEFAULT_ENDPOINT = "https://api.openai.com/v1"

# Codes OpenAI uses when it declines a prompt for safety or policy reasons.
_REFUSAL_CODES = frozenset(
    {"invalid_prompt", "bio_policy", "misalignment_policy_violation"}
)
_KIND_BY_RESPONSE_ERROR_CODE = {
    "server_error": ErrorKind.UPSTREAM_UNAVAILABLE,
    "rate_limit_exceeded": ErrorKind.RATE_LIMITED,
}
_FINISH_BY_INCOMPLETE_REASON = {
    "max_output_tokens": FinishReason.LENGTH,
    "content_filter": FinishReason.REFUSAL,
}


class OpenAIProvider(LLMProvider):
    def __init__(self, deployment: Deployment, api_key: str) -> None:
        self._model = deployment.upstream_model
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=str(deployment.endpoint or _DEFAULT_ENDPOINT),
            # Otherwise OPENAI_CUSTOM_HEADERS could replace the deployment's key.
            default_headers={"Authorization": f"Bearer {api_key}"},
            # The gateway owns retries and time limits.
            max_retries=0,
            timeout=None,
        )

    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        if not isinstance(request.input, TextGenerationInput):
            raise GatewayError(ErrorKind.INTERNAL)
        try:
            response = await self._client.responses.create(
                model=self._model,
                input=request.input.prompt,
                max_output_tokens=request.input.max_output_tokens,
                # OpenAI otherwise keeps prompts and answers for later retrieval.
                store=False,
            )
        except openai.APIError as exc:
            if exc.code in _REFUSAL_CODES:
                return text_result("", FinishReason.REFUSAL)
            raise _to_error(exc) from exc
        end = _to_end(response)
        text = _refusal_text(response) or response.output_text
        return text_result(text, end.finish_reason, end.usage)

    def stream(self, request: InferenceRequest) -> AsyncGenerator[InferenceEvent]:
        return text_stream(self._events(request))

    async def _events(
        self, request: InferenceRequest
    ) -> AsyncGenerator[InferenceEvent]:
        if not isinstance(request.input, TextGenerationInput):
            raise GatewayError(ErrorKind.INTERNAL)
        try:
            stream = await self._client.responses.create(
                model=self._model,
                input=request.input.prompt,
                max_output_tokens=request.input.max_output_tokens,
                store=False,
                stream=True,
            )
            async with stream:
                async for event in stream:
                    match event:
                        case ResponseTextDeltaEvent() | ResponseRefusalDeltaEvent():
                            yield TextDelta(event.delta)
                        case (
                            ResponseCompletedEvent()
                            | ResponseIncompleteEvent()
                            | ResponseFailedEvent()
                        ):
                            yield _to_end(event.response)
                        case ResponseErrorEvent():
                            raise _coded_error(event.code)
        except openai.APIError as exc:
            if exc.code not in _REFUSAL_CODES:
                raise _to_error(exc) from exc
            yield TextEnd(FinishReason.REFUSAL)

    async def aclose(self) -> None:
        await self._client.close()


def _to_error(error: openai.APIError) -> GatewayError:
    match error:
        case openai.APIStatusError():
            return GatewayError(kind_for_status(error.status_code))
        case openai.APITimeoutError():
            return GatewayError(ErrorKind.TIMEOUT)
        case openai.APIConnectionError():
            return GatewayError(ErrorKind.CONNECTION)
        case _:
            # Reported within a stream that had started successfully.
            return _coded_error(error.code)


def _coded_error(code: str | None) -> GatewayError:
    return GatewayError(
        _KIND_BY_RESPONSE_ERROR_CODE.get(code or "", ErrorKind.INTERNAL)
    )


def _to_end(response: Response) -> TextEnd:
    """Describe how a response ended. Raise if generation failed."""
    usage = response.usage
    return TextEnd(
        _finish_reason(response),
        Usage(usage.input_tokens, usage.output_tokens) if usage else None,
    )


def _finish_reason(response: Response) -> FinishReason:
    if response.status == "failed":
        code = response.error.code if response.error else None
        if code in _REFUSAL_CODES:
            return FinishReason.REFUSAL
        raise _coded_error(code)
    if _refusal_text(response):
        return FinishReason.REFUSAL
    if response.status == "completed":
        return FinishReason.STOP
    details = response.incomplete_details
    reason = details.reason if details else None
    finish_reason = _FINISH_BY_INCOMPLETE_REASON.get(reason or "")
    if finish_reason is None:
        raise GatewayError(ErrorKind.UPSTREAM_UNAVAILABLE)
    return finish_reason


def _refusal_text(response: Response) -> str:
    return "".join(
        part.refusal
        for item in response.output
        if isinstance(item, ResponseOutputMessage)
        for part in item.content
        if part.type == "refusal"
    )
