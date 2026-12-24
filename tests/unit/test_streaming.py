"""When a stream may fall back, and when it must not."""

import asyncio

import pytest

from aegis_llm.constants import DeliveryMode, ErrorKind, FinishReason
from aegis_llm.errors import GatewayError
from aegis_llm.models import InferenceEvent, InferenceRequest, TextDelta, TextEnd
from aegis_llm.orchestrator import Orchestrator
from fakes import (
    MODEL,
    REQUEST,
    REQUEST_TIMEOUT_SECONDS,
    TEXT,
    TEXT_STREAM,
    TTFT_TIMEOUT_SECONDS,
    FakeStreamProvider,
    deployment,
    failure,
    gateway,
)

STREAM_REQUEST = InferenceRequest(MODEL, REQUEST.input, DeliveryMode.STREAM)
FIRST, SECOND = TextDelta("Hel"), TextDelta("lo")
END = TextEnd(FinishReason.STOP)
FOREVER = REQUEST_TIMEOUT_SECONDS * 100


def streams(*providers: FakeStreamProvider) -> Orchestrator:
    return gateway(
        *(
            (deployment(f"d{i}", capabilities=[TEXT_STREAM]), provider)
            for i, provider in enumerate(providers)
        )
    )


async def collect(
    subject: Orchestrator,
) -> tuple[list[InferenceEvent], ErrorKind | None]:
    """Return the events received, and the kind of error that ended them."""
    events = []
    try:
        async with subject.stream(STREAM_REQUEST) as stream:
            async for event in stream:
                events.append(event)
    except GatewayError as error:
        return events, error.kind
    return events, None


def now() -> float:
    return asyncio.get_running_loop().time()


async def test_streams_from_the_first_deployment_only() -> None:
    first = FakeStreamProvider(FIRST, 1, SECOND, END)
    second = FakeStreamProvider(END)

    assert await collect(streams(first, second)) == ([FIRST, SECOND, END], None)

    assert first.requests == [STREAM_REQUEST]
    assert first.closed
    assert second.requests == []


async def test_delivers_each_event_as_soon_as_it_arrives() -> None:
    subject = streams(FakeStreamProvider(1, FIRST, 2, SECOND, END))

    async with subject.stream(STREAM_REQUEST) as events:
        times = [now() async for _ in events]

    assert times == pytest.approx([1, 3, 3])


async def test_failure_before_the_first_event_falls_back() -> None:
    first = FakeStreamProvider(failure(ErrorKind.CONNECTION))
    second = FakeStreamProvider(FIRST, END)

    assert await collect(streams(first, second)) == ([FIRST, END], None)


async def test_a_slow_first_event_falls_back_and_closes_the_stream() -> None:
    slow = FakeStreamProvider(FOREVER, FIRST)
    second = FakeStreamProvider(FIRST, END)

    assert await collect(streams(slow, second)) == ([FIRST, END], None)

    assert now() == pytest.approx(TTFT_TIMEOUT_SECONDS)
    assert slow.closed


@pytest.mark.parametrize(
    ("cause", "kind"),
    [
        (failure(ErrorKind.CONNECTION), ErrorKind.CONNECTION),
        (ValueError("bug"), ErrorKind.INTERNAL),
    ],
)
async def test_failure_after_the_first_event_never_falls_back(
    cause: Exception, kind: ErrorKind
) -> None:
    first = FakeStreamProvider(FIRST, cause)
    second = FakeStreamProvider(SECOND, END)

    assert await collect(streams(first, second)) == ([FIRST], kind)

    assert second.requests == []


async def test_only_the_deadline_limits_a_stream_that_has_started() -> None:
    pause = TTFT_TIMEOUT_SECONDS * 2
    first = FakeStreamProvider(FIRST, pause, SECOND, FOREVER, END)
    second = FakeStreamProvider(END)

    assert await collect(streams(first, second)) == (
        [FIRST, SECOND],
        ErrorKind.DEADLINE_EXCEEDED,
    )

    assert now() == pytest.approx(REQUEST_TIMEOUT_SECONDS)
    assert first.closed
    assert second.requests == []


async def test_a_terminal_failure_before_the_first_event_stops_routing() -> None:
    first = FakeStreamProvider(failure(ErrorKind.PROVIDER_AUTHENTICATION))
    second = FakeStreamProvider(FIRST, END)

    assert await collect(streams(first, second)) == (
        [],
        ErrorKind.PROVIDER_AUTHENTICATION,
    )

    assert second.requests == []


async def test_exhausted_candidates_return_a_stable_error() -> None:
    failing = [FakeStreamProvider(failure(ErrorKind.RATE_LIMITED)) for _ in range(2)]

    assert await collect(streams(*failing)) == ([], ErrorKind.ALL_DEPLOYMENTS_FAILED)


async def test_breaking_out_early_stops_the_upstream_stream() -> None:
    provider = FakeStreamProvider(FIRST, FOREVER, END)

    async with streams(provider).stream(STREAM_REQUEST) as events:
        async for _ in events:
            break

    # `events` is still referenced here, so garbage collection cannot have helped.
    assert provider.closed
    assert events is not None


@pytest.mark.parametrize("steps", [(FOREVER,), (FIRST, FOREVER)])
async def test_cancellation_stops_the_upstream_stream_and_routing(
    steps: tuple[float | TextDelta, ...],
) -> None:
    first, second = FakeStreamProvider(*steps), FakeStreamProvider(END)
    task = asyncio.create_task(collect(streams(first, second)))
    await asyncio.sleep(1)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert first.closed
    assert second.requests == []


async def test_a_slow_consumer_is_not_interrupted() -> None:
    received = []
    provider = FakeStreamProvider(FIRST, SECOND, END)
    async with streams(provider).stream(STREAM_REQUEST) as events:
        async for event in events:
            await asyncio.sleep(TTFT_TIMEOUT_SECONDS - 0.5)
            received.append(event)

    assert received == [FIRST, SECOND, END]


async def test_the_delivery_mode_must_match_the_method() -> None:
    subject = gateway(
        (deployment("d", capabilities=[TEXT, TEXT_STREAM]), FakeStreamProvider(END))
    )

    with pytest.raises(ValueError, match="stream"):
        subject.stream(REQUEST)
    with pytest.raises(ValueError, match="single"):
        await subject.run(STREAM_REQUEST)
