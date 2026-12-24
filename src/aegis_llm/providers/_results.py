"""Builds results under rules that apply to every vendor."""

from collections.abc import AsyncGenerator
from contextlib import aclosing

from aegis_llm.constants import ErrorKind, FinishReason
from aegis_llm.errors import GatewayError
from aegis_llm.models import (
    InferenceEvent,
    InferenceResult,
    TextDelta,
    TextEnd,
    TextGenerationOutput,
    Usage,
)


def text_result(
    text: str, finish_reason: FinishReason, usage: Usage | None = None
) -> InferenceResult:
    """Build a text generation result.

    A model that claims to have finished but produced no text has failed, so
    raise an error that allows fallback. Refusals and truncated answers may
    legitimately be empty.
    """
    if not text and finish_reason == FinishReason.STOP:
        raise GatewayError(ErrorKind.UPSTREAM_UNAVAILABLE)
    return InferenceResult(
        TextGenerationOutput(text=text, finish_reason=finish_reason), usage
    )


async def text_stream(
    events: AsyncGenerator[InferenceEvent],
) -> AsyncGenerator[InferenceEvent]:
    """Apply the rules of `text_result` to a stream, and drop empty text."""
    has_text = False
    async with aclosing(events):
        async for event in events:
            match event:
                case TextDelta(text=""):
                    continue
                case TextDelta():
                    has_text = True
                case TextEnd(finish_reason=FinishReason.STOP) if not has_text:
                    raise GatewayError(ErrorKind.UPSTREAM_UNAVAILABLE)
            yield event
            if isinstance(event, TextEnd):
                return
    # The provider stopped without saying why, so the text may be cut off.
    raise GatewayError(ErrorKind.CONNECTION)
