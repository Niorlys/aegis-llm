"""Builds results under rules that apply to every vendor."""

from aegis_llm.constants import ErrorKind, FinishReason
from aegis_llm.models import InferenceResult, TextGenerationOutput, Usage
from aegis_llm.providers._failures import provider_failure


def text_result(
    text: str, finish_reason: FinishReason, usage: Usage | None = None
) -> InferenceResult:
    """Build a text generation result.

    A model that claims to have finished but produced no text has failed, so
    raise an error that allows fallback. Refusals and truncated answers may
    legitimately be empty.
    """
    if not text and finish_reason == FinishReason.STOP:
        raise provider_failure(ErrorKind.UPSTREAM_UNAVAILABLE)
    return InferenceResult(
        TextGenerationOutput(text=text, finish_reason=finish_reason), usage
    )
