import json
import re
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any

import httpx2
import pytest

from aegis_llm.api.app import create_app, create_app_from_environment, get_gateway
from aegis_llm.constants import EnvVar, ErrorKind, FinishReason
from aegis_llm.models import (
    MAX_PROMPT_CHARACTERS,
    Capability,
    InferenceResult,
    TextDelta,
    TextEnd,
    TextGenerationInput,
    TextGenerationOutput,
    Usage,
)
from aegis_llm.orchestrator import Orchestrator
from aegis_llm.providers.base import LLMProvider
from fakes import (
    MODEL,
    TEXT,
    TEXT_STREAM,
    FakeProvider,
    FakeStreamProvider,
    config,
    deployment,
    failure,
    gateway,
    hanging_provider,
    result,
)

GENERATIONS = "/v1/text-generations"
BODY = {"model": MODEL, "prompt": "Hello"}
STREAM_BODY = BODY | {"stream": True}


@asynccontextmanager
async def client_for(
    provider: LLMProvider, capabilities: Iterable[Capability] = (TEXT, TEXT_STREAM)
) -> AsyncIterator[httpx2.AsyncClient]:
    """An HTTP client for the API, with one fake deployment behind it."""
    target = deployment("secret-deployment", capabilities=capabilities)
    app = create_app(config(target))

    async def fake_gateway() -> Orchestrator:
        return gateway((target, provider))

    app.dependency_overrides[get_gateway] = fake_gateway
    # Return error responses, as a real server would, instead of raising.
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        yield client


async def test_generates_text() -> None:
    provider = FakeProvider(
        InferenceResult(
            TextGenerationOutput(text="Hi", finish_reason=FinishReason.STOP),
            Usage(input_tokens=3, output_tokens=None),
        )
    )
    async with client_for(provider) as client:
        response = await client.post(GENERATIONS, json=BODY | {"max_output_tokens": 50})

    assert response.status_code == HTTPStatus.OK
    assert response.json() == {
        "text": "Hi",
        "finish_reason": "stop",
        "usage": {"input_tokens": 3, "output_tokens": None},
    }
    assert [r.input for r in provider.requests] == [
        TextGenerationInput(prompt="Hello", max_output_tokens=50)
    ]


async def test_a_refusal_is_a_successful_response() -> None:
    async with client_for(FakeProvider(result("", FinishReason.REFUSAL))) as client:
        response = await client.post(GENERATIONS, json=BODY)

    assert response.status_code == HTTPStatus.OK
    assert response.json() == {"text": "", "finish_reason": "refusal", "usage": None}


async def test_lists_models_without_revealing_deployments() -> None:
    async with client_for(FakeProvider(result("unused"))) as client:
        response = await client.get("/v1/models")

    assert response.json() == {
        "models": [
            {
                "id": MODEL,
                "description": "Fake",
                "operations": ["text_generation"],
                "streaming_operations": ["text_generation"],
            }
        ]
    }


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"model": MODEL}, "prompt"),
        (BODY | {"prompt": "s3cret" * MAX_PROMPT_CHARACTERS}, "prompt"),
        (BODY | {"max_output_tokens": 0}, "max_output_tokens"),
        (BODY | {"max_output_tokens": "50"}, "max_output_tokens"),
        (BODY | {"stream": "true"}, "stream"),
        (BODY | {"temperature": 1}, "temperature"),
        ("not an object", None),
    ],
    ids=[
        "missing",
        "too long",
        "out of range",
        "wrong type",
        "wrong type for stream",
        "unknown option",
        "not an object",
    ],
)
async def test_rejects_an_invalid_body_without_calling_a_provider(
    body: object, field: str | None
) -> None:
    provider = FakeProvider(result("unreached"))
    async with client_for(provider) as client:
        response = await client.post(GENERATIONS, json=body)

    error = response.json()["error"]
    assert response.status_code == HTTPStatus.UNPROCESSABLE_CONTENT
    assert error["code"] == ErrorKind.INVALID_REQUEST
    assert [detail["field"] for detail in error["details"]] == [field]
    assert "s3cret" not in response.text
    assert provider.requests == []


@pytest.mark.parametrize("content", [b"{", b'{"prompt": "\xff"}'])
async def test_rejects_an_unreadable_body(content: bytes) -> None:
    async with client_for(FakeProvider(result("unreached"))) as client:
        response = await client.post(
            GENERATIONS, content=content, headers={"content-type": "application/json"}
        )

    assert response.status_code == HTTPStatus.UNPROCESSABLE_CONTENT
    assert response.json()["error"]["code"] == ErrorKind.INVALID_REQUEST


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/missing", HTTPStatus.NOT_FOUND),
        (GENERATIONS, HTTPStatus.METHOD_NOT_ALLOWED),
    ],
)
async def test_routing_errors_keep_the_error_format(path: str, status: int) -> None:
    async with client_for(FakeProvider(result("unreached"))) as client:
        response = await client.get(path)

    assert response.status_code == status
    assert response.json()["error"]["code"] == ErrorKind.INVALID_REQUEST
    assert ("allow" in response.headers) == (status == HTTPStatus.METHOD_NOT_ALLOWED)


@pytest.mark.parametrize(
    ("make_provider", "model", "kind", "status"),
    [
        (hanging_provider, "missing", ErrorKind.UNKNOWN_MODEL, 404),
        (hanging_provider, MODEL, ErrorKind.ALL_DEPLOYMENTS_FAILED, 503),
        *(
            (lambda kind=kind: FakeProvider(failure(kind)), MODEL, kind, status)
            for kind, status in [
                (ErrorKind.INVALID_REQUEST, 422),
                (ErrorKind.UNSUPPORTED_CAPABILITY, 422),
                (ErrorKind.INTERNAL, 500),
                (ErrorKind.PROVIDER_AUTHENTICATION, 500),
                (ErrorKind.MISCONFIGURED_DEPLOYMENT, 500),
                (ErrorKind.DEADLINE_EXCEEDED, 504),
            ]
        ),
    ],
)
async def test_errors_match_their_documented_examples(
    make_provider: Callable[[], LLMProvider], model: str, kind: ErrorKind, status: int
) -> None:
    async with client_for(make_provider()) as client:
        response = await client.post(GENERATIONS, json=BODY | {"model": model})
        schema = (await client.get("/openapi.json")).json()

    documented = schema["paths"][GENERATIONS]["post"]["responses"][str(status)]
    example: dict[str, Any] = documented["content"]["application/json"]["examples"][
        kind
    ]["value"]
    assert response.status_code == status
    assert response.json()["error"]["code"] == example["error"]["code"] == kind
    assert response.json()["error"]["message"] == example["error"]["message"]


async def test_logs_server_errors_without_quoting_the_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with client_for(FakeProvider(ValueError("s3cret"))) as client:
        response = await client.post(GENERATIONS, json=BODY)

    assert response.json()["error"]["code"] == ErrorKind.INTERNAL
    assert "ValueError" in caplog.text
    assert "s3cret" not in caplog.text + response.text


async def test_an_unexpected_exception_keeps_the_error_format() -> None:
    target = deployment("d")
    app = create_app(config(target))

    async def broken() -> None:
        raise RuntimeError("s3cret")

    app.dependency_overrides[get_gateway] = broken
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        response = await client.post(GENERATIONS, json=BODY)

    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert response.json()["error"]["code"] == ErrorKind.INTERNAL
    assert "s3cret" not in response.text


async def test_lists_each_delivery_mode_separately() -> None:
    async with client_for(FakeProvider(result("unused")), [TEXT]) as client:
        response = await client.get("/v1/models")

    model = response.json()["models"][0]
    assert model["operations"] == ["text_generation"]
    assert model["streaming_operations"] == []


async def test_streams_server_sent_events() -> None:
    provider = FakeStreamProvider(
        TextDelta("Hel\n"),
        TextDelta("lo"),
        TextEnd(FinishReason.STOP, Usage(input_tokens=3, output_tokens=None)),
    )
    async with client_for(provider) as client:
        response = await client.post(GENERATIONS, json=STREAM_BODY)

    assert response.status_code == HTTPStatus.OK
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == (
        'event: delta\ndata: {"text":"Hel\\n"}\n\n'
        'event: delta\ndata: {"text":"lo"}\n\n'
        'event: end\ndata: {"finish_reason":"stop",'
        '"usage":{"input_tokens":3,"output_tokens":null}}\n\n'
    )
    assert provider.closed


@pytest.mark.parametrize(
    ("kind", "expected", "status"),
    [
        (ErrorKind.CONNECTION, ErrorKind.ALL_DEPLOYMENTS_FAILED, 503),
        (ErrorKind.PROVIDER_AUTHENTICATION, ErrorKind.PROVIDER_AUTHENTICATION, 500),
    ],
)
async def test_a_failure_before_the_first_event_is_an_ordinary_error(
    kind: ErrorKind, expected: ErrorKind, status: int
) -> None:
    async with client_for(FakeStreamProvider(failure(kind))) as client:
        response = await client.post(GENERATIONS, json=STREAM_BODY)

    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["code"] == expected


async def test_rejects_a_stream_that_no_deployment_supports() -> None:
    provider = FakeStreamProvider(TextEnd(FinishReason.STOP))
    async with client_for(provider, [TEXT]) as client:
        response = await client.post(GENERATIONS, json=STREAM_BODY)

    assert response.status_code == HTTPStatus.UNPROCESSABLE_CONTENT
    assert response.json()["error"]["code"] == ErrorKind.UNSUPPORTED_CAPABILITY
    assert provider.requests == []


async def test_a_failure_after_the_first_event_ends_with_one_error_event(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = FakeStreamProvider(TextDelta("Hel"), ValueError("s3cret"))
    async with client_for(provider) as client:
        response = await client.post(GENERATIONS, json=STREAM_BODY)

    assert response.status_code == HTTPStatus.OK
    assert response.text == (
        'event: delta\ndata: {"text":"Hel"}\n\n'
        'event: error\ndata: {"error":{"code":"internal",'
        '"message":"The gateway failed unexpectedly.","details":[]}}\n\n'
    )
    assert "ValueError" in caplog.text
    assert "s3cret" not in caplog.text


async def test_documents_the_stream() -> None:
    async with client_for(FakeProvider(result("unused"))) as client:
        schema = (await client.get("/openapi.json")).json()

    success = schema["paths"][GENERATIONS]["post"]["responses"]["200"]
    stream = success["content"]["text/event-stream"]
    names = [
        event["properties"]["event"]["const"] for event in stream["itemSchema"]["oneOf"]
    ]
    assert names == ["delta", "end", "error"]
    assert stream["examples"].keys() == {"complete", "interrupted"}
    # The ordinary response stays documented next to it.
    assert "schema" in success["content"]["application/json"]
    references = set(re.findall(r'"#/components/schemas/(\w+)"', json.dumps(schema)))
    assert references <= schema["components"]["schemas"].keys()


def test_starts_from_the_starter_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(EnvVar.AEGIS_CONFIG, raising=False)

    assert create_app_from_environment().title == "Aegis LLM"
