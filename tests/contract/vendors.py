"""What differs between vendors, so that the contract tests can be shared."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import HttpUrl

from aegis_llm.constants import DeliveryMode, EnvVar, Operation, ProviderKind
from aegis_llm.models import Capability, Deployment
from aegis_llm.providers.base import LLMProvider
from aegis_llm.providers.gemini import GeminiProvider
from aegis_llm.providers.openai import OpenAIProvider

API_KEY = "fake-key"
UPSTREAM_MODEL = "fake-model"
INPUT_TOKENS = 7
VISIBLE_TOKENS = 5
REASONING_TOKENS = 3


def openai_body(
    text: str = "Hi",
    *,
    status: str = "completed",
    incomplete_reason: str | None = None,
    error_code: str | None = None,
    refusal: str | None = None,
) -> dict[str, Any]:
    content = (
        {"type": "refusal", "refusal": refusal}
        if refusal
        else {"type": "output_text", "text": text, "annotations": []}
    )
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": UPSTREAM_MODEL,
        "status": status,
        "error": {"code": error_code, "message": "secret"} if error_code else None,
        "incomplete_details": (
            {"reason": incomplete_reason} if incomplete_reason else None
        ),
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [content],
            }
        ],
        "usage": {
            "input_tokens": INPUT_TOKENS,
            "input_tokens_details": {"cached_tokens": 0},
            # OpenAI counts reasoning within the output.
            "output_tokens": VISIBLE_TOKENS + REASONING_TOKENS,
            "output_tokens_details": {"reasoning_tokens": REASONING_TOKENS},
            "total_tokens": INPUT_TOKENS + VISIBLE_TOKENS + REASONING_TOKENS,
        },
    }


def gemini_body(text: str = "Hi", *, finish_reason: str = "STOP") -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": finish_reason,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": INPUT_TOKENS,
            # Gemini counts reasoning separately.
            "candidatesTokenCount": VISIBLE_TOKENS,
            "thoughtsTokenCount": REASONING_TOKENS,
        },
    }


@dataclass(frozen=True)
class Vendor:
    kind: ProviderKind
    credential: EnvVar
    create: Callable[[Deployment, str], LLMProvider]
    base_path: str
    request_path: str
    # Where requests go when the deployment names no endpoint.
    default_host: str
    # Lets the vendor's SDK, but not Aegis, redirect requests.
    base_url_variable: str
    # The header that carries the API key, and its expected value.
    key_header: tuple[str, str]
    success: dict[str, Any]
    # Finished normally, but without any text.
    empty: dict[str, Any]
    # Reached the token limit before producing any text.
    truncated: dict[str, Any]
    refused: dict[str, Any]
    # Success without token counts.
    unmetered: dict[str, Any]
    sent_output_limit: Callable[[dict[str, Any]], object]

    def deployment(self, url: str | None) -> Deployment:
        return Deployment(
            id=self.kind,
            provider=self.kind,
            upstream_model=UPSTREAM_MODEL,
            endpoint=HttpUrl(url + self.base_path) if url else None,
            credential=self.credential,
            capabilities=frozenset(
                {Capability(Operation.TEXT_GENERATION, DeliveryMode.SINGLE)}
            ),
        )


OPENAI = Vendor(
    kind=ProviderKind.OPENAI,
    credential=EnvVar.OPENAI_API_KEY,
    create=OpenAIProvider,
    base_path="/v1",
    request_path="/v1/responses",
    default_host="api.openai.com",
    base_url_variable="OPENAI_BASE_URL",
    key_header=("authorization", f"Bearer {API_KEY}"),
    success=openai_body(),
    empty=openai_body(""),
    truncated=openai_body(
        "", status="incomplete", incomplete_reason="max_output_tokens"
    ),
    refused=openai_body(status="incomplete", incomplete_reason="content_filter"),
    unmetered=openai_body() | {"usage": None},
    sent_output_limit=lambda body: body["max_output_tokens"],
)
GEMINI = Vendor(
    kind=ProviderKind.GEMINI,
    credential=EnvVar.GEMINI_API_KEY,
    create=GeminiProvider,
    base_path="",
    request_path=f"/v1/models/{UPSTREAM_MODEL}:generateContent",
    default_host="generativelanguage.googleapis.com",
    base_url_variable="GOOGLE_GEMINI_BASE_URL",
    key_header=("x-goog-api-key", API_KEY),
    success=gemini_body(),
    empty=gemini_body(""),
    truncated=gemini_body("", finish_reason="MAX_TOKENS"),
    refused=gemini_body(finish_reason="SAFETY"),
    unmetered={"candidates": gemini_body()["candidates"]},
    sent_output_limit=lambda body: body["generationConfig"]["maxOutputTokens"],
)
