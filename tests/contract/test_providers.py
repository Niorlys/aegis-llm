"""Behavior that every adapter must share, checked through its real SDK."""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import aclosing
from contextvars import copy_context
from http import HTTPStatus
from typing import ClassVar, cast

import pytest

from aegis_llm.constants import DeliveryMode, ErrorKind, FinishReason, Operation
from aegis_llm.errors import GatewayError
from aegis_llm.models import (
    InferenceEvent,
    InferenceRequest,
    InferenceResult,
    OperationInput,
    TextDelta,
    TextEnd,
    TextGenerationInput,
    TextGenerationOutput,
    Usage,
)
from aegis_llm.providers.base import LLMProvider
from upstream import FakeUpstream, serve, serve_proxy
from vendors import (
    API_KEY,
    GEMINI,
    INPUT_TOKENS,
    OPENAI,
    REASONING_TOKENS,
    VISIBLE_TOKENS,
    Vendor,
    gemini_body,
    openai_body,
    openai_end_event,
    openai_text_event,
)

OUTPUT_LIMIT = 100
REQUEST = InferenceRequest(
    "chat", TextGenerationInput(prompt="Hello", max_output_tokens=OUTPUT_LIMIT)
)
STREAM_REQUEST = InferenceRequest("chat", REQUEST.input, DeliveryMode.STREAM)
# Generous for a local server, but far shorter than any hang.
PROMPT_SECONDS = 2.0


@pytest.fixture(params=[OPENAI, GEMINI], ids=lambda v: v.kind)
def vendor(request: pytest.FixtureRequest) -> Vendor:
    return cast(Vendor, request.param)


@pytest.fixture
async def upstream(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeUpstream]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    async with serve() as server:
        yield server


@pytest.fixture
async def provider(
    vendor: Vendor, upstream: FakeUpstream
) -> AsyncIterator[LLMProvider]:
    adapter = vendor.create(vendor.deployment(upstream.url), API_KEY)
    yield adapter
    await adapter.aclose()


async def failure_of(provider: LLMProvider) -> GatewayError:
    with pytest.raises(GatewayError) as caught:
        await provider.invoke(REQUEST)
    return caught.value


def output(result: InferenceResult) -> TextGenerationOutput:
    assert isinstance(result.output, TextGenerationOutput)
    return result.output


async def test_sends_one_request_and_normalizes_the_result(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.body = vendor.success

    result = await provider.invoke(REQUEST)

    assert result == InferenceResult(
        TextGenerationOutput(text="Hi", finish_reason=FinishReason.STOP),
        Usage(INPUT_TOKENS, VISIBLE_TOKENS + REASONING_TOKENS),
    )
    [sent] = upstream.requests
    header, value = vendor.key_header
    assert sent.path == vendor.request_path
    assert sent.headers[header] == value
    assert vendor.sent_output_limit(sent.body) == OUTPUT_LIMIT
    assert "Hello" in str(sent.body)


async def test_reports_truncation(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.body = vendor.truncated

    assert output(await provider.invoke(REQUEST)).finish_reason == FinishReason.LENGTH


async def test_returns_a_refusal_as_a_result(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.body = vendor.refused

    assert output(await provider.invoke(REQUEST)).finish_reason == FinishReason.REFUSAL


async def test_treats_a_finished_response_without_text_as_an_outage(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.body = vendor.empty

    assert (await failure_of(provider)).kind == ErrorKind.UPSTREAM_UNAVAILABLE


async def test_environment_cannot_redirect_the_default_endpoint(
    vendor: Vendor, upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream.body = vendor.success
    monkeypatch.setenv(vendor.base_url_variable, upstream.url)
    async with serve_proxy() as (proxy_url, requested_hosts):
        # The proxy stops the request before it can leave this machine.
        monkeypatch.delenv("https_proxy", raising=False)
        monkeypatch.setenv("HTTPS_PROXY", proxy_url)
        adapter = vendor.create(vendor.deployment(None), API_KEY)

        with contextlib.suppress(GatewayError):
            await adapter.invoke(REQUEST)

        await adapter.aclose()

    assert upstream.requests == []
    assert requested_hosts == [vendor.default_host]


async def test_keeps_missing_usage_unknown(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.body = vendor.unmetered

    assert (await provider.invoke(REQUEST)).usage is None


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (HTTPStatus.BAD_REQUEST, ErrorKind.INVALID_REQUEST),
        (HTTPStatus.UNAUTHORIZED, ErrorKind.PROVIDER_AUTHENTICATION),
        (HTTPStatus.FORBIDDEN, ErrorKind.PROVIDER_AUTHENTICATION),
        (HTTPStatus.NOT_FOUND, ErrorKind.MISCONFIGURED_DEPLOYMENT),
        (HTTPStatus.REQUEST_TIMEOUT, ErrorKind.TIMEOUT),
        (HTTPStatus.TOO_MANY_REQUESTS, ErrorKind.RATE_LIMITED),
        (HTTPStatus.IM_A_TEAPOT, ErrorKind.INTERNAL),
        (HTTPStatus.INTERNAL_SERVER_ERROR, ErrorKind.UPSTREAM_UNAVAILABLE),
        (HTTPStatus.SERVICE_UNAVAILABLE, ErrorKind.UPSTREAM_UNAVAILABLE),
    ],
)
async def test_maps_error_statuses_without_retrying_or_leaking(
    upstream: FakeUpstream, provider: LLMProvider, status: int, kind: ErrorKind
) -> None:
    upstream.status = status
    upstream.body = {"error": {"message": "secret", "status": "X", "code": status}}

    error = await failure_of(provider)

    assert error.kind == kind
    assert "secret" not in str(error)
    assert len(upstream.requests) == 1


async def test_maps_a_dropped_connection_without_retrying(
    upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.drop = True

    assert (await failure_of(provider)).kind == ErrorKind.CONNECTION
    assert len(upstream.requests) == 1


async def test_maps_an_unreachable_provider(vendor: Vendor) -> None:
    async with serve() as closed:
        pass
    adapter = vendor.create(vendor.deployment(closed.url), API_KEY)

    assert (await failure_of(adapter)).kind == ErrorKind.CONNECTION
    await adapter.aclose()


async def test_cancellation_promptly_closes_the_upstream_request(
    upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.hang = True
    task = asyncio.create_task(provider.invoke(REQUEST))
    async with asyncio.timeout(PROMPT_SECONDS):
        await upstream.received.wait()

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
        await upstream.client_left.wait()


async def test_refuses_an_operation_it_does_not_implement(
    upstream: FakeUpstream, provider: LLMProvider
) -> None:
    class OtherInput(OperationInput):
        operation: ClassVar[Operation] = Operation.TEXT_GENERATION

    with pytest.raises(GatewayError) as caught:
        await provider.invoke(InferenceRequest("chat", OtherInput()))

    assert caught.value.kind == ErrorKind.INTERNAL
    assert upstream.requests == []


async def collect(
    provider: LLMProvider,
) -> tuple[list[InferenceEvent], ErrorKind | None]:
    """Return the events received, and the kind of error that ended them."""
    events = []
    try:
        async for event in provider.stream(STREAM_REQUEST):
            events.append(event)
    except GatewayError as error:
        assert "secret" not in str(error)
        return events, error.kind
    return events, None


async def test_streams_text_from_one_request(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.events = [*vendor.stream_text, vendor.stream_stop]

    assert await collect(provider) == (
        [
            TextDelta("H"),
            TextDelta("i"),
            TextEnd(
                FinishReason.STOP,
                Usage(INPUT_TOKENS, VISIBLE_TOKENS + REASONING_TOKENS),
            ),
        ],
        None,
    )
    [sent] = upstream.requests
    assert sent.path == vendor.stream_path
    assert vendor.sent_output_limit(sent.body) == OUTPUT_LIMIT


async def test_streams_report_truncation(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.events = [vendor.stream_length]

    [end], error = await collect(provider)

    assert isinstance(end, TextEnd)
    assert end.finish_reason == FinishReason.LENGTH
    assert error is None


async def test_treats_a_finished_stream_without_text_as_an_outage(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.events = [vendor.stream_stop]

    assert await collect(provider) == ([], ErrorKind.UPSTREAM_UNAVAILABLE)


async def test_maps_a_stream_that_fails_to_open_without_retrying(
    upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.status = HTTPStatus.TOO_MANY_REQUESTS
    upstream.body = {"error": {"message": "secret", "status": "X", "code": 429}}

    assert await collect(provider) == ([], ErrorKind.RATE_LIMITED)
    assert len(upstream.requests) == 1


async def test_maps_an_error_reported_within_a_stream(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.events = [*vendor.stream_text, vendor.stream_error]

    assert await collect(provider) == (
        [TextDelta("H"), TextDelta("i")],
        ErrorKind.UPSTREAM_UNAVAILABLE,
    )


@pytest.mark.parametrize("drop", [True, False], ids=["dropped", "ended early"])
async def test_an_unfinished_stream_never_looks_complete(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider, drop: bool
) -> None:
    upstream.events = vendor.stream_text
    upstream.drop = drop

    events, error = await collect(provider)

    assert events == [TextDelta("H"), TextDelta("i")]
    assert error in {ErrorKind.CONNECTION, ErrorKind.UPSTREAM_UNAVAILABLE}
    assert len(upstream.requests) == 1


@pytest.mark.parametrize("reason", [FinishReason.REFUSAL, FinishReason.LENGTH])
async def test_an_empty_result_does_not_wait_for_the_connection_to_end(
    vendor: Vendor,
    upstream: FakeUpstream,
    provider: LLMProvider,
    reason: FinishReason,
) -> None:
    upstream.events = [
        vendor.stream_refusal
        if reason == FinishReason.REFUSAL
        else vendor.stream_length
    ]
    # Waiting would run into a time limit, and another model might then answer.
    upstream.hang = True

    async with asyncio.timeout(PROMPT_SECONDS):
        [end], error = await collect(provider)

    assert isinstance(end, TextEnd)
    assert end.finish_reason == reason
    assert error is None


async def test_a_stream_leaves_nothing_in_the_callers_context(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    before = dict(copy_context())
    upstream.events = [*vendor.stream_text, vendor.stream_stop]

    await collect(provider)

    assert dict(copy_context()) == before


async def test_closing_a_stream_midway_closes_the_upstream_request(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.events = vendor.stream_text
    upstream.hang = True

    async with asyncio.timeout(PROMPT_SECONDS):
        async with aclosing(provider.stream(STREAM_REQUEST)) as events:
            assert await anext(events) == TextDelta("H")

        await upstream.client_left.wait()


async def test_cancelling_a_stream_closes_the_upstream_request(
    vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
) -> None:
    upstream.events = vendor.stream_text
    upstream.hang = True
    task = asyncio.create_task(collect(provider))
    async with asyncio.timeout(PROMPT_SECONDS):
        await upstream.received.wait()

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
        await upstream.client_left.wait()


@pytest.mark.parametrize("vendor", [OPENAI], indirect=True)
class TestOpenAI:
    async def test_streams_the_text_of_a_model_refusal(
        self, upstream: FakeUpstream, provider: LLMProvider
    ) -> None:
        delta = openai_text_event("No.") | {"type": "response.refusal.delta"}
        upstream.events = [delta, openai_end_event(openai_body(refusal="No."))]

        [text, end], error = await collect(provider)

        assert text == TextDelta("No.")
        assert isinstance(end, TextEnd)
        assert end.finish_reason == FinishReason.REFUSAL
        assert error is None

    async def test_does_not_store_streamed_prompts_upstream(
        self, vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
    ) -> None:
        upstream.events = [*vendor.stream_text, vendor.stream_stop]

        await collect(provider)

        assert upstream.requests[0].body["store"] is False

    async def test_streams_a_flagged_prompt_as_a_refusal(
        self, upstream: FakeUpstream, provider: LLMProvider
    ) -> None:
        upstream.status = HTTPStatus.BAD_REQUEST
        upstream.body = {"error": {"code": "invalid_prompt", "message": "secret"}}

        assert await collect(provider) == ([TextEnd(FinishReason.REFUSAL)], None)

    async def test_does_not_store_prompts_upstream(
        self, vendor: Vendor, upstream: FakeUpstream, provider: LLMProvider
    ) -> None:
        upstream.body = vendor.success

        await provider.invoke(REQUEST)

        assert upstream.requests[0].body["store"] is False

    async def test_environment_cannot_replace_the_api_key(
        self, vendor: Vendor, upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer other")
        upstream.body = vendor.success
        adapter = vendor.create(vendor.deployment(upstream.url), API_KEY)

        await adapter.invoke(REQUEST)

        header, value = vendor.key_header
        assert upstream.requests[0].headers[header] == value
        await adapter.aclose()

    async def test_preserves_the_text_of_a_model_refusal(
        self, upstream: FakeUpstream, provider: LLMProvider
    ) -> None:
        upstream.body = openai_body(refusal="I can't help with that.")

        assert output(await provider.invoke(REQUEST)) == TextGenerationOutput(
            text="I can't help with that.", finish_reason=FinishReason.REFUSAL
        )

    @pytest.mark.parametrize("status", [HTTPStatus.OK, HTTPStatus.BAD_REQUEST])
    async def test_treats_a_flagged_prompt_as_a_refusal(
        self, upstream: FakeUpstream, provider: LLMProvider, status: int
    ) -> None:
        upstream.status = status
        upstream.body = (
            openai_body(status="failed", error_code="invalid_prompt")
            if status == HTTPStatus.OK
            else {"error": {"code": "invalid_prompt", "message": "secret"}}
        )

        result = output(await provider.invoke(REQUEST))

        assert result.finish_reason == FinishReason.REFUSAL

    @pytest.mark.parametrize(
        ("code", "kind"),
        [
            ("server_error", ErrorKind.UPSTREAM_UNAVAILABLE),
            ("rate_limit_exceeded", ErrorKind.RATE_LIMITED),
            ("something_new", ErrorKind.INTERNAL),
        ],
    )
    async def test_maps_failures_reported_inside_a_response(
        self, upstream: FakeUpstream, provider: LLMProvider, code: str, kind: ErrorKind
    ) -> None:
        upstream.body = openai_body(status="failed", error_code=code)

        assert (await failure_of(provider)).kind == kind


@pytest.mark.parametrize("vendor", [GEMINI], indirect=True)
class TestGemini:
    @pytest.mark.parametrize(
        ("error", "kind"),
        [
            (
                {
                    "status": "INVALID_ARGUMENT",
                    "details": [{"reason": "API_KEY_INVALID"}],
                },
                ErrorKind.PROVIDER_AUTHENTICATION,
            ),
            ({"status": "FAILED_PRECONDITION"}, ErrorKind.MISCONFIGURED_DEPLOYMENT),
        ],
    )
    async def test_recognizes_account_problems_reported_as_bad_requests(
        self,
        upstream: FakeUpstream,
        provider: LLMProvider,
        error: dict[str, object],
        kind: ErrorKind,
    ) -> None:
        upstream.status = HTTPStatus.BAD_REQUEST
        upstream.body = {"error": {"code": 400, "message": "secret", **error}}

        assert (await failure_of(provider)).kind == kind

    async def test_ignores_an_environment_that_selects_vertex_ai(
        self, vendor: Vendor, upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Read by the SDK, not by Aegis, so it does not belong in EnvVar.
        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
        upstream.body = vendor.success
        adapter = vendor.create(vendor.deployment(upstream.url), API_KEY)

        await adapter.invoke(REQUEST)

        assert upstream.requests[0].path == vendor.request_path
        await adapter.aclose()

    async def test_treats_a_blocked_prompt_as_a_refusal(
        self, upstream: FakeUpstream, provider: LLMProvider
    ) -> None:
        upstream.body = {"promptFeedback": {"blockReason": "SAFETY"}}

        result = output(await provider.invoke(REQUEST))

        assert result.finish_reason == FinishReason.REFUSAL

    @pytest.mark.parametrize("body", [{}, gemini_body(finish_reason="OTHER")])
    async def test_treats_an_unusable_response_as_an_outage(
        self, upstream: FakeUpstream, provider: LLMProvider, body: dict[str, object]
    ) -> None:
        upstream.body = body

        assert (await failure_of(provider)).kind == ErrorKind.UPSTREAM_UNAVAILABLE
