"""Smoke tests against the real APIs. They cost money, so they are opt-in.

Run them with: uv run --env-file .env pytest -m live
"""

import os

import pytest

from aegis_llm.config import GatewayConfig, Route
from aegis_llm.constants import (
    DeliveryMode,
    EnvVar,
    FinishReason,
    Operation,
    ProviderKind,
)
from aegis_llm.gateway import open_gateway
from aegis_llm.models import (
    Capability,
    Deployment,
    InferenceRequest,
    TextDelta,
    TextEnd,
    TextGenerationInput,
    TextGenerationOutput,
)

# Small, inexpensive models. Update them when the providers retire them.
OPENAI_MODEL = "gpt-6-luna"
GEMINI_MODEL = "gemini-3.8-flash"

PROMPT = TextGenerationInput(prompt="Reply with one short greeting.")

pytestmark = [
    pytest.mark.live,
    pytest.mark.parametrize(
        ("provider", "model", "credential"),
        [
            (ProviderKind.OPENAI, OPENAI_MODEL, EnvVar.OPENAI_API_KEY),
            (ProviderKind.GEMINI, GEMINI_MODEL, EnvVar.GEMINI_API_KEY),
        ],
    ),
]


def live_config(
    provider: ProviderKind, model: str, credential: EnvVar
) -> GatewayConfig:
    """Route "chat" to one real deployment. Skip the test without its API key."""
    if not os.environ.get(credential):
        pytest.skip(f"{credential} is not set")
    deployment = Deployment(
        id=provider,
        provider=provider,
        upstream_model=model,
        credential=credential,
        capabilities=frozenset(
            Capability(Operation.TEXT_GENERATION, mode) for mode in DeliveryMode
        ),
    )
    return GatewayConfig(
        deployments=(deployment,),
        routes={"chat": Route(description="Live test", deployments=(deployment.id,))},
    )


async def test_generates_text(
    provider: ProviderKind, model: str, credential: EnvVar
) -> None:
    async with open_gateway(live_config(provider, model, credential)) as gateway:
        result = await gateway.run(InferenceRequest("chat", PROMPT))

    assert isinstance(result.output, TextGenerationOutput)
    assert result.output.finish_reason == FinishReason.STOP
    assert result.output.text
    assert result.usage is not None


async def test_streams_text(
    provider: ProviderKind, model: str, credential: EnvVar
) -> None:
    request = InferenceRequest("chat", PROMPT, DeliveryMode.STREAM)
    async with (
        open_gateway(live_config(provider, model, credential)) as gateway,
        gateway.stream(request) as events,
    ):
        *deltas, end = [event async for event in events]

    assert deltas
    assert all(isinstance(event, TextDelta) for event in deltas)
    assert isinstance(end, TextEnd)
    assert end.finish_reason == FinishReason.STOP
    assert end.usage is not None
    assert end.usage.input_tokens
    assert end.usage.output_tokens
