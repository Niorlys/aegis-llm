"""The assembled gateway, with real SDK clients and local upstreams."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http import HTTPStatus

import httpx2
import pytest
import uvicorn
from fastapi import FastAPI

from aegis_llm.api.app import create_app
from aegis_llm.config import GatewayConfig, Route
from aegis_llm.constants import EnvVar
from aegis_llm.gateway import open_gateway
from aegis_llm.models import InferenceRequest, TextGenerationInput, TextGenerationOutput
from upstream import serve
from vendors import API_KEY, GEMINI, OPENAI

ATTEMPT_TIMEOUT_SECONDS = 0.3
# Generous for local servers.
PROMPT_SECONDS = 2.0
REQUEST = InferenceRequest("chat", TextGenerationInput(prompt="Hello"))
STREAM_BODY = {"model": "chat", "prompt": "Hello", "stream": True}


def generations_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/v1/text-generations"


def event_names(body: str) -> list[str]:
    """Return the names of the complete server-sent events in `body`."""
    events = body.split("\n\n")[:-1]
    return [event.split("\n")[0].removeprefix("event: ") for event in events]


def config(
    openai_url: str,
    gemini_url: str,
    attempt_timeout_seconds: float = ATTEMPT_TIMEOUT_SECONDS,
) -> GatewayConfig:
    deployments = (OPENAI.deployment(openai_url), GEMINI.deployment(gemini_url))
    return GatewayConfig(
        deployments=deployments,
        routes={
            "chat": Route(
                description="Fake", deployments=tuple(d.id for d in deployments)
            )
        },
        attempt_timeout_seconds=attempt_timeout_seconds,
        ttft_timeout_seconds=attempt_timeout_seconds,
    )


@asynccontextmanager
async def run_server(app: FastAPI) -> AsyncIterator[int]:
    """Serve the app over real connections, and yield the port."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None))
    serving = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 (uvicorn offers no event)
        await asyncio.sleep(0.01)
    try:
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        await serving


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


async def test_openai_timeout_produces_one_gemini_answer_over_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv(EnvVar.OPENAI_API_KEY, API_KEY)
    monkeypatch.setenv(EnvVar.GEMINI_API_KEY, API_KEY)
    async with serve() as openai, serve() as gemini:
        openai.hang = True
        gemini.body = GEMINI.success
        app = create_app(config(openai.url, gemini.url))

        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            response = await client.post(
                "/v1/text-generations", json={"model": "chat", "prompt": "Hello"}
            )

        assert response.status_code == HTTPStatus.OK
        assert response.json()["text"] == "Hi"
        assert len(openai.requests) == 1
        assert len(gemini.requests) == 1


@pytest.mark.parametrize(
    "body",
    [
        b'{"model": "chat", "prompt": "Hello"}',
        b'{"model": "chat", "prompt": "Hello", "stream": true}',
    ],
    ids=["single", "stream"],
)
async def test_client_disconnect_stops_the_provider_call_and_fallback(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv(EnvVar.OPENAI_API_KEY, API_KEY)
    monkeypatch.setenv(EnvVar.GEMINI_API_KEY, API_KEY)
    async with serve() as openai, serve() as gemini:
        openai.hang = True
        gemini.body = GEMINI.success
        # The attempt outlasts the test, so only the disconnect can end it.
        app = create_app(config(openai.url, gemini.url, PROMPT_SECONDS * 2))

        async with run_server(app) as port, asyncio.timeout(PROMPT_SECONDS):
            _, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(
                b"POST /v1/text-generations HTTP/1.1\r\nhost: test\r\n"
                b"content-type: application/json\r\n"
                b"content-length: %d\r\n\r\n%s" % (len(body), body)
            )
            await openai.received.wait()

            writer.close()

            await openai.client_left.wait()

        # The server has shut down, so no fallback can still be on its way.
        assert gemini.requests == []


async def test_stream_falls_back_before_the_first_event_over_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv(EnvVar.OPENAI_API_KEY, API_KEY)
    monkeypatch.setenv(EnvVar.GEMINI_API_KEY, API_KEY)
    async with serve() as openai, serve() as gemini:
        openai.hang = True
        gemini.events = [*GEMINI.stream_text, GEMINI.stream_stop]
        app = create_app(config(openai.url, gemini.url))

        async with run_server(app) as port, httpx2.AsyncClient() as client:
            response = await client.post(generations_url(port), json=STREAM_BODY)

        assert response.status_code == HTTPStatus.OK
        assert event_names(response.text) == ["delta", "delta", "end"]
        assert len(openai.requests) == len(gemini.requests) == 1


async def test_stream_interrupted_upstream_ends_with_an_error_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv(EnvVar.OPENAI_API_KEY, API_KEY)
    monkeypatch.setenv(EnvVar.GEMINI_API_KEY, API_KEY)
    async with serve() as openai, serve() as gemini:
        openai.events = OPENAI.stream_text
        openai.drop = True
        app = create_app(config(openai.url, gemini.url))

        async with run_server(app) as port, httpx2.AsyncClient() as client:
            response = await client.post(generations_url(port), json=STREAM_BODY)

        assert response.status_code == HTTPStatus.OK
        assert event_names(response.text) == ["delta", "delta", "error"]
        assert gemini.requests == []


async def test_client_disconnect_during_a_stream_stops_the_provider_call(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv(EnvVar.OPENAI_API_KEY, API_KEY)
    monkeypatch.setenv(EnvVar.GEMINI_API_KEY, API_KEY)
    async with serve() as openai, serve() as gemini:
        openai.events = OPENAI.stream_text
        openai.hang = True
        app = create_app(config(openai.url, gemini.url, PROMPT_SECONDS * 2))

        async with run_server(app) as port, asyncio.timeout(PROMPT_SECONDS):
            async with (
                httpx2.AsyncClient() as client,
                client.stream(
                    "POST", generations_url(port), json=STREAM_BODY
                ) as response,
            ):
                # The provider never finishes, so the text must arrive before the end.
                received = ""
                async for text in response.aiter_text():
                    received += text
                    if event_names(received) == ["delta", "delta"]:
                        break
                assert not openai.client_left.is_set()

            await openai.client_left.wait()

        assert gemini.requests == []
        # A client leaving is normal, not a server error.
        assert caplog.records == []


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
