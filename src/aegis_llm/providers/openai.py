"""Adapter for the OpenAI Responses API."""

import openai
from openai.types.responses import Response, ResponseOutputMessage

from aegis_llm.constants import ErrorKind, FinishReason
from aegis_llm.errors import GatewayError
from aegis_llm.models import (
    Deployment,
    InferenceRequest,
    InferenceResult,
    TextGenerationInput,
    Usage,
)
from aegis_llm.providers._failures import kind_for_status, provider_failure
from aegis_llm.providers._results import text_result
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
            raise provider_failure(ErrorKind.INTERNAL)
        try:
            response = await self._client.responses.create(
                model=self._model,
                input=request.input.prompt,
                max_output_tokens=request.input.max_output_tokens,
                # OpenAI otherwise keeps prompts and answers for later retrieval.
                store=False,
            )
        except openai.APIStatusError as exc:
            if exc.code in _REFUSAL_CODES:
                return _refusal()
            raise provider_failure(kind_for_status(exc.status_code)) from exc
        except openai.APITimeoutError as exc:
            raise provider_failure(ErrorKind.TIMEOUT) from exc
        except openai.APIConnectionError as exc:
            raise provider_failure(ErrorKind.CONNECTION) from exc
        return _to_result(response)

    async def aclose(self) -> None:
        await self._client.close()


def _to_result(response: Response) -> InferenceResult:
    if response.status == "failed":
        code = response.error.code if response.error else None
        if code in _REFUSAL_CODES:
            return _refusal()
        raise _response_failure(code)

    refusals = [
        part.refusal
        for item in response.output
        if isinstance(item, ResponseOutputMessage)
        for part in item.content
        if part.type == "refusal"
    ]
    if refusals:
        text, finish_reason = "".join(refusals), FinishReason.REFUSAL
    else:
        text, finish_reason = response.output_text, _finish_reason(response)

    usage = response.usage
    return text_result(
        text,
        finish_reason,
        Usage(usage.input_tokens, usage.output_tokens) if usage else None,
    )


def _finish_reason(response: Response) -> FinishReason:
    if response.status == "completed":
        return FinishReason.STOP
    details = response.incomplete_details
    reason = details.reason if details else None
    finish_reason = _FINISH_BY_INCOMPLETE_REASON.get(reason or "")
    if finish_reason is None:
        raise provider_failure(ErrorKind.UPSTREAM_UNAVAILABLE)
    return finish_reason


def _response_failure(code: str | None) -> GatewayError:
    return provider_failure(
        _KIND_BY_RESPONSE_ERROR_CODE.get(code or "", ErrorKind.INTERNAL)
    )


def _refusal() -> InferenceResult:
    return text_result("", FinishReason.REFUSAL)
