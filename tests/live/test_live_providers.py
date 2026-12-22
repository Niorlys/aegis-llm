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
    TextGenerationInput,
    TextGenerationOutput,
)

# Small, inexpensive models. Update them when the providers retire them.
OPENAI_MODEL = "gpt-5.4-nano"
GEMINI_MODEL = "gemini-3.8-flash"

pytestmark = pytest.mark.live


@pytest.mark.parametrize(
    ("provider", "model", "credential"),
    [
        (ProviderKind.OPENAI, OPENAI_MODEL, EnvVar.OPENAI_API_KEY),
        (ProviderKind.GEMINI, GEMINI_MODEL, EnvVar.GEMINI_API_KEY),
    ],
)
async def test_generates_text(
    provider: ProviderKind, model: str, credential: EnvVar
) -> None:
    if not os.environ.get(credential):
        pytest.skip(f"{credential} is not set")
    deployment = Deployment(
        id=provider,
        provider=provider,
        upstream_model=model,
        credential=credential,
        capabilities=frozenset(
            {Capability(Operation.TEXT_GENERATION, DeliveryMode.SINGLE)}
        ),
    )
    config = GatewayConfig(
        deployments=(deployment,),
        routes={"chat": Route(description="Live test", deployments=(deployment.id,))},
    )
    prompt = TextGenerationInput(prompt="Reply with one short greeting.")

    async with open_gateway(config) as gateway:
        result = await gateway.run(InferenceRequest("chat", prompt))

    assert isinstance(result.output, TextGenerationOutput)
    assert result.output.finish_reason == FinishReason.STOP
    assert result.output.text
    assert result.usage is not None
