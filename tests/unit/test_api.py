from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any

import httpx2
import pytest

from aegis_llm.api.app import create_app, create_app_from_environment, get_gateway
from aegis_llm.constants import EnvVar, ErrorKind, FinishReason
from aegis_llm.models import (
    MAX_PROMPT_CHARACTERS,
    InferenceResult,
    TextGenerationInput,
    TextGenerationOutput,
    Usage,
)
from aegis_llm.orchestrator import Orchestrator
from aegis_llm.providers.base import LLMProvider
from fakes import (
    MODEL,
    TEXT_STREAM,
    FakeProvider,
    config,
    deployment,
    failure,
    gateway,
    hanging_provider,
    result,
)

GENERATIONS = "/v1/text-generations"
BODY = {"model": MODEL, "prompt": "Hello"}


@asynccontextmanager
async def client_for(provider: LLMProvider) -> AsyncIterator[httpx2.AsyncClient]:
    """An HTTP client for the API, with one fake deployment behind it."""
    target = deployment("secret-deployment")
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
            {"id": MODEL, "description": "Fake", "operations": ["text_generation"]}
        ]
    }


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"model": MODEL}, "prompt"),
        (BODY | {"prompt": "s3cret" * MAX_PROMPT_CHARACTERS}, "prompt"),
        (BODY | {"max_output_tokens": 0}, "max_output_tokens"),
        (BODY | {"max_output_tokens": "50"}, "max_output_tokens"),
        (BODY | {"temperature": 1}, "temperature"),
        ("not an object", None),
    ],
    ids=[
        "missing",
        "too long",
        "out of range",
        "wrong type",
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


async def test_does_not_advertise_streaming_before_it_works() -> None:
    app = create_app(config(deployment("d", capabilities=[TEXT_STREAM])))
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/v1/models")

    assert response.json()["models"][0]["operations"] == []


def test_starts_from_the_starter_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(EnvVar.AEGIS_CONFIG, raising=False)

    assert create_app_from_environment().title == "Aegis LLM"
