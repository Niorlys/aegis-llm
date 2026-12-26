"""What the logs say about each request, and what they must never say."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from http import HTTPStatus
from typing import Any

import httpx2
import pytest
from fastapi.responses import StreamingResponse
from starlette.types import Message

from aegis_llm.api.app import create_app, get_gateway
from aegis_llm.constants import DeliveryMode, ErrorKind, FinishReason
from aegis_llm.errors import GatewayError
from aegis_llm.logs import JsonFormatter, configure_logging, request_id
from aegis_llm.models import InferenceRequest, TextDelta, TextEnd, TextGenerationInput
from aegis_llm.orchestrator import Orchestrator
from aegis_llm.providers.base import LLMProvider
from fakes import (
    CIRCUIT_FAILURE_THRESHOLD,
    CIRCUIT_PAUSE_SECONDS,
    MODEL,
    REQUEST,
    TEXT,
    TEXT_STREAM,
    FakeProvider,
    FakeStreamProvider,
    config,
    deployment,
    failure,
    gateway,
    gateway_of,
    hanging_provider,
    result,
)

STREAM_REQUEST = InferenceRequest(MODEL, REQUEST.input, DeliveryMode.STREAM)
type Logs = Callable[[], list[dict[str, Any]]]


@pytest.fixture
def logs(caplog: pytest.LogCaptureFixture) -> Iterator[Logs]:
    """Return the log lines so far, parsed from the format the server writes."""
    caplog.set_level(logging.INFO, "aegis_llm")
    original = caplog.handler.formatter
    caplog.handler.setFormatter(JsonFormatter())
    yield lambda: [json.loads(line) for line in caplog.text.splitlines()]
    caplog.handler.setFormatter(original)


def named(lines: list[dict[str, Any]], event: str) -> list[dict[str, Any]]:
    return [line for line in lines if line["event"] == event]


def streaming(provider: LLMProvider) -> Orchestrator:
    return gateway((deployment("d0", capabilities=[TEXT_STREAM]), provider))


def client_for(provider: LLMProvider) -> httpx2.AsyncClient:
    target = deployment("d0", capabilities=[TEXT, TEXT_STREAM])
    app = create_app(config(target))
    subject = gateway((target, provider))

    async def fake_gateway() -> Orchestrator:
        return subject

    app.dependency_overrides[get_gateway] = fake_gateway
    transport = httpx2.ASGITransport(app=app)
    return httpx2.AsyncClient(transport=transport, base_url="http://test")


async def test_describes_a_fallback(logs: Logs) -> None:
    subject = gateway_of(
        FakeProvider(failure(ErrorKind.RATE_LIMITED), delay_seconds=1),
        FakeProvider(result("Hi"), delay_seconds=2),
    )

    await subject.run(REQUEST)

    first, second, request = logs()
    assert first["event"] == second["event"] == "attempt"
    assert (first["deployment"], first["outcome"]) == ("d0", "rate_limited")
    assert (second["deployment"], second["outcome"]) == ("d1", "success")
    assert [first["duration_seconds"], second["duration_seconds"]] == [1, 2]
    assert (first["level"], second["level"]) == ("WARNING", "INFO")
    assert (
        request.items()
        >= {
            "event": "request",
            "level": "INFO",
            "model": MODEL,
            "operation": "text_generation",
            "delivery_mode": "single",
            "outcome": "success",
            "duration_seconds": 3,
            "ttft_seconds": None,
        }.items()
    )


async def test_measures_the_time_to_the_first_text(logs: Logs) -> None:
    provider = FakeStreamProvider(
        1, TextDelta("H"), 2, TextDelta("i"), TextEnd(FinishReason.STOP)
    )
    async with streaming(provider).stream(STREAM_REQUEST) as events:
        async for event in events:
            if isinstance(event, TextEnd):
                # Leaving late must not count as time the answer took.
                await asyncio.sleep(3)
                break

    for line in logs():
        assert line["outcome"] == "success"
        assert (line["ttft_seconds"], line["duration_seconds"]) == (1, 3)


async def test_reports_a_stream_that_breaks_midway(logs: Logs) -> None:
    provider = FakeStreamProvider(TextDelta("H"), failure(ErrorKind.CONNECTION))

    with pytest.raises(GatewayError):
        async with streaming(provider).stream(STREAM_REQUEST) as events:
            [event async for event in events]

    attempt, request = logs()
    assert attempt["outcome"] == request["outcome"] == "connection"
    assert request["level"] == "ERROR"
    # Text had arrived, so this was a partial answer.
    assert request["ttft_seconds"] == 0


async def test_reports_an_abandoned_request(logs: Logs) -> None:
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(1):
            await gateway_of(hanging_provider()).run(REQUEST)

    assert [line["outcome"] for line in logs()] == ["abandoned", "abandoned"]
    assert {line["level"] for line in logs()} == {"INFO"}


async def test_reports_changes_of_the_circuit(logs: Logs) -> None:
    broken = FakeProvider(failure(ErrorKind.CONNECTION))
    subject = gateway_of(broken, FakeProvider(result("Hi")))
    for _ in range(CIRCUIT_FAILURE_THRESHOLD + 1):
        await subject.run(REQUEST)
    broken._outcome = result("Hi")
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)
    await subject.run(REQUEST)

    [opened] = named(logs(), "circuit_opened")
    [skipped] = named(logs(), "attempt_skipped")
    [closed] = named(logs(), "circuit_closed")
    assert opened["deployment"] == skipped["deployment"] == closed["deployment"] == "d0"
    assert opened["level"] == "WARNING"


async def test_every_line_of_a_request_carries_the_id_the_client_got(
    logs: Logs,
) -> None:
    body = {"model": MODEL, "prompt": "Hello"}
    async with client_for(FakeProvider(result("Hi"))) as client:
        first = await client.post("/v1/text-generations", json=body)
        first_lines = logs()
        second = await client.post("/v1/text-generations", json=body)

    first_id = first.headers["x-request-id"]
    assert {line["request_id"] for line in first_lines} == {first_id}
    assert {line["request_id"] for line in logs()[len(first_lines) :]} == {
        second.headers["x-request-id"]
    }
    assert first_id != second.headers["x-request-id"]


async def test_streams_and_errors_have_a_request_id_too(logs: Logs) -> None:
    provider = FakeStreamProvider(TextEnd(FinishReason.STOP))
    body = {"model": MODEL, "prompt": "Hello", "stream": True}
    async with client_for(provider) as client:
        stream = await client.post("/v1/text-generations", json=body)
        invalid = await client.post("/v1/text-generations", json={})

    assert {line["request_id"] for line in logs()} == {stream.headers["x-request-id"]}
    assert invalid.status_code == HTTPStatus.UNPROCESSABLE_CONTENT
    assert invalid.headers["x-request-id"]


async def test_a_crash_is_logged_without_reaching_the_server(logs: Logs) -> None:
    app = create_app(config(deployment("d0")))

    class BrokenGateway:
        def run(self, _: InferenceRequest) -> None:
            raise RuntimeError("s3cret")

    async def broken_gateway() -> BrokenGateway:
        return BrokenGateway()

    app.dependency_overrides[get_gateway] = broken_gateway
    # The transport raises whatever escapes the app. A server would log its message.
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/text-generations", json={"model": MODEL, "prompt": "Hello"}
        )

    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert response.json()["error"]["code"] == "internal"
    [crash] = logs()
    assert crash["event"] == "crash"
    assert crash["cause"] == "RuntimeError"
    assert crash["location"].startswith("aegis_llm.api.app:")
    assert crash["request_id"] == response.headers["x-request-id"]


async def test_a_crash_midway_does_not_start_a_second_response(logs: Logs) -> None:
    app = create_app(config(deployment("d0")))

    @app.get("/broken")
    async def broken() -> StreamingResponse:
        async def chunks() -> AsyncIterator[bytes]:
            yield b"partial"
            raise RuntimeError("s3cret")

        return StreamingResponse(chunks())

    sent: list[Message] = []

    async def receive() -> Message:
        await asyncio.Event().wait()
        raise AssertionError

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/broken", "headers": []}
    await app(scope | {"query_string": b""}, receive, send)

    # Without a final chunk, the server closes the connection: a visible failure.
    assert [message["type"] for message in sent] == [
        "http.response.start",
        "http.response.body",
    ]
    assert sent[-1]["more_body"]
    assert [line["event"] for line in logs()] == ["crash"]


async def test_the_request_id_ends_with_the_request() -> None:
    async with client_for(FakeProvider(result("Hi"))) as client:
        # The transport runs the app in this task, so a leftover ID would show here.
        await client.get("/v1/models")

    assert request_id.get() is None


async def test_never_quotes_clients_or_providers(
    logs: Logs, caplog: pytest.LogCaptureFixture
) -> None:
    prompt = TextGenerationInput(prompt="s3cret prompt")
    subject = gateway_of(FakeProvider(result("s3cret answer")))
    await subject.run(InferenceRequest(MODEL, prompt))
    # A client may put anything in the model field, even its prompt.
    with pytest.raises(GatewayError):
        await subject.run(InferenceRequest("s3cret model", prompt))
    with pytest.raises(GatewayError):
        await gateway_of(FakeProvider(ValueError("s3cret cause"))).run(REQUEST)

    assert "s3cret" not in caplog.text
    unknown = [line for line in logs() if line["outcome"] == "unknown_model"]
    assert [(line["model"], line["level"]) for line in unknown] == [(None, "INFO")]
    assert "ValueError" in [line.get("cause") for line in logs()]


def test_configures_logging_only_once() -> None:
    logger = logging.getLogger("aegis_llm")
    handlers, level = logger.handlers[:], logger.level
    try:
        logger.handlers.clear()
        configure_logging()
        configure_logging()

        [handler] = logger.handlers
        assert isinstance(handler.formatter, JsonFormatter)
        assert logger.isEnabledFor(logging.INFO)
    finally:
        logger.handlers[:] = handlers
        logger.setLevel(level)
