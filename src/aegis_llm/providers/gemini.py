"""Adapter for the Gemini API."""

from collections.abc import AsyncGenerator, Iterator
from contextvars import ContextVar

import httpx2
from google import genai
from google.genai import errors, types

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
_DEFAULT_ENDPOINT = "https://generativelanguage.googleapis.com/"

# High enough that the gateway's own requests do not queue for a connection.
_MAX_CONNECTIONS = 1000
_MAX_IDLE_CONNECTIONS = 100

# Gemini reports an invalid API key as a bad request with this reason.
_INVALID_KEY_REASON = "API_KEY_INVALID"
# The account or project may not use the API, for example without billing.
_FAILED_PRECONDITION = "FAILED_PRECONDITION"

# Reasons not listed here mean that generation failed.
_FINISH_BY_REASON = {
    types.FinishReason.STOP: FinishReason.STOP,
    types.FinishReason.MAX_TOKENS: FinishReason.LENGTH,
    types.FinishReason.SAFETY: FinishReason.REFUSAL,
    types.FinishReason.BLOCKLIST: FinishReason.REFUSAL,
    types.FinishReason.PROHIBITED_CONTENT: FinishReason.REFUSAL,
    types.FinishReason.RECITATION: FinishReason.REFUSAL,
    types.FinishReason.SPII: FinishReason.REFUSAL,
}

# Results that count even without any text, so they must never cause a fallback.
_VALID_WITHOUT_TEXT = frozenset({FinishReason.REFUSAL, FinishReason.LENGTH})

# Collects the HTTP responses of a stream while it opens. The SDK does not close them
# when a stream is abandoned, and offers no way to reach them.
_opened_responses: ContextVar[list[httpx2.Response]] = ContextVar("opened_responses")


async def _remember_response(response: httpx2.Response) -> None:
    if (opened := _opened_responses.get(None)) is not None:
        opened.append(response)


class GeminiProvider(LLMProvider):
    def __init__(self, deployment: Deployment, api_key: str) -> None:
        self._model = deployment.upstream_model
        # Supplying the HTTP client stops the SDK from switching to aiohttp when
        # that is installed, which has different errors and retry behavior.
        self._http_client = httpx2.AsyncClient(
            # The gateway owns time limits.
            timeout=None,
            limits=httpx2.Limits(
                max_connections=_MAX_CONNECTIONS,
                max_keepalive_connections=_MAX_IDLE_CONNECTIONS,
            ),
            event_hooks={"response": [_remember_response]},
        )
        self._client = genai.Client(
            api_key=api_key,
            # Ignore environment variables that would select Vertex AI.
            vertexai=False,
            http_options=types.HttpOptions(
                base_url=str(deployment.endpoint or _DEFAULT_ENDPOINT),
                httpx_async_client=self._http_client,
                # The gateway owns retries. One attempt means no retry.
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        if not isinstance(request.input, TextGenerationInput):
            raise GatewayError(ErrorKind.INTERNAL)
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=request.input.prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=request.input.max_output_tokens
                ),
            )
        except (errors.APIError, httpx2.TransportError) as exc:
            raise GatewayError(_error_kind(exc)) from exc
        finish_reason = _finish_reason(response)
        if finish_reason is None:
            raise GatewayError(ErrorKind.UPSTREAM_UNAVAILABLE)
        return text_result(
            response.text or "", finish_reason, _to_usage(response.usage_metadata)
        )

    def stream(self, request: InferenceRequest) -> AsyncGenerator[InferenceEvent]:
        return text_stream(self._events(request))

    async def _events(
        self, request: InferenceRequest
    ) -> AsyncGenerator[InferenceEvent]:
        if not isinstance(request.input, TextGenerationInput):
            raise GatewayError(ErrorKind.INTERNAL)
        finish_reason: FinishReason | None = None
        usage: Usage | None = None
        opened: list[httpx2.Response] = []
        try:
            chunks = await self._client.aio.models.generate_content_stream(
                model=self._model,
                contents=request.input.prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=request.input.max_output_tokens
                ),
            )
            # The SDK sends the request when asked for the first chunk. Reset before
            # any `yield`, so that nothing stays behind in the caller's context.
            token = _opened_responses.set(opened)
            try:
                chunk = await anext(chunks, None)
            finally:
                _opened_responses.reset(token)
            while chunk:
                finish_reason = _finish_reason(chunk) or finish_reason
                # Counts are cumulative, so the last ones are the totals.
                usage = _to_usage(chunk.usage_metadata) or usage
                yield TextDelta(chunk.text or "")
                if finish_reason in _VALID_WITHOUT_TEXT:
                    # Settle it now. If the connection then stalled, waiting for its
                    # end could let another model replace this result.
                    break
                chunk = await anext(chunks, None)
        except (errors.APIError, httpx2.TransportError) as exc:
            raise GatewayError(_error_kind(exc)) from exc
        finally:
            for response in opened:
                await response.aclose()
        if finish_reason is None:
            raise GatewayError(ErrorKind.UPSTREAM_UNAVAILABLE)
        yield TextEnd(finish_reason, usage)

    async def aclose(self) -> None:
        await self._http_client.aclose()
        # The SDK also creates a synchronous client.
        self._client.close()


def _error_kind(error: errors.APIError | httpx2.TransportError) -> ErrorKind:
    if isinstance(error, httpx2.TimeoutException):
        return ErrorKind.TIMEOUT
    if isinstance(error, httpx2.TransportError):
        return ErrorKind.CONNECTION
    if _INVALID_KEY_REASON in _error_reasons(error.details):
        return ErrorKind.PROVIDER_AUTHENTICATION
    if error.status == _FAILED_PRECONDITION:
        return ErrorKind.MISCONFIGURED_DEPLOYMENT
    return kind_for_status(error.code)


def _error_reasons(body: object) -> Iterator[object]:
    """Yield the machine-readable reasons in a Google API error body."""
    match body:
        case {"error": {"details": [*details]}}:
            for detail in details:
                if isinstance(detail, dict):
                    yield detail.get("reason")


def _finish_reason(response: types.GenerateContentResponse) -> FinishReason | None:
    """Return why generation ended, or None if it did not end properly."""
    if response.candidates:
        reason = response.candidates[0].finish_reason
        return _FINISH_BY_REASON.get(reason) if reason else None
    if response.prompt_feedback and response.prompt_feedback.block_reason:
        return FinishReason.REFUSAL
    return None


def _to_usage(
    metadata: types.GenerateContentResponseUsageMetadata | None,
) -> Usage | None:
    if metadata is None:
        return None
    visible, reasoning = metadata.candidates_token_count, metadata.thoughts_token_count
    if visible is None and reasoning is None:
        output_tokens = None
    else:
        output_tokens = (visible or 0) + (reasoning or 0)
    return Usage(metadata.prompt_token_count, output_tokens)
