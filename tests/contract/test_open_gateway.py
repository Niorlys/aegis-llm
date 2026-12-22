"""The assembled gateway, with real SDK clients and local upstreams."""

import pytest

from aegis_llm.config import GatewayConfig
from aegis_llm.constants import EnvVar
from aegis_llm.gateway import open_gateway
from aegis_llm.models import InferenceRequest, TextGenerationInput, TextGenerationOutput
from upstream import serve
from vendors import API_KEY, GEMINI, OPENAI

ATTEMPT_TIMEOUT_SECONDS = 0.3
REQUEST = InferenceRequest("chat", TextGenerationInput(prompt="Hello"))


def config(openai_url: str, gemini_url: str) -> GatewayConfig:
    deployments = (OPENAI.deployment(openai_url), GEMINI.deployment(gemini_url))
    return GatewayConfig(
        deployments=deployments,
        routes={"chat": tuple(d.id for d in deployments)},
        attempt_timeout_seconds=ATTEMPT_TIMEOUT_SECONDS,
    )


async def test_openai_timeout_produces_one_gemini_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv(EnvVar.OPENAI_API_KEY, API_KEY)
    monkeypatch.setenv(EnvVar.GEMINI_API_KEY, API_KEY)
    async with serve() as openai, serve() as gemini:
        openai.hang = True
        gemini.body = GEMINI.success

        async with open_gateway(config(openai.url, gemini.url)) as gateway:
            result = await gateway.run(REQUEST)

        assert isinstance(result.output, TextGenerationOutput)
        assert result.output.text == "Hi"
        assert len(openai.requests) == 1
        assert len(gemini.requests) == 1


async def test_closes_every_client_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(EnvVar.OPENAI_API_KEY, API_KEY)
    monkeypatch.setenv(EnvVar.GEMINI_API_KEY, API_KEY)
    closed: list[str] = []
    for vendor in (OPENAI, GEMINI):
        original = vendor.create.aclose  # type: ignore[attr-defined]

        async def spy(self: object, original: object = original) -> None:
            closed.append(type(self).__name__)
            await original(self)  # type: ignore[operator]

        monkeypatch.setattr(vendor.create, "aclose", spy)

    async with open_gateway(config("http://127.0.0.1", "http://127.0.0.1")):
        assert closed == []

    assert sorted(closed) == ["GeminiProvider", "OpenAIProvider"]


async def test_refuses_to_start_without_every_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(EnvVar.OPENAI_API_KEY, API_KEY)
    monkeypatch.setenv(EnvVar.GEMINI_API_KEY, "")

    with pytest.raises(ValueError, match=EnvVar.GEMINI_API_KEY):
        async with open_gateway(config("http://127.0.0.1", "http://127.0.0.1")):
            pass
