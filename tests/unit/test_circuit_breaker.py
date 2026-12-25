"""When a failing deployment is skipped, and when it is tried again."""

import asyncio
from collections.abc import AsyncGenerator

import pytest

from aegis_llm.constants import DeliveryMode, ErrorKind, FinishReason
from aegis_llm.errors import GatewayError
from aegis_llm.models import (
    InferenceEvent,
    InferenceRequest,
    InferenceResult,
    TextDelta,
    TextEnd,
)
from aegis_llm.orchestrator import Orchestrator
from fakes import (
    ATTEMPT_TIMEOUT_SECONDS,
    CIRCUIT_FAILURE_THRESHOLD,
    CIRCUIT_PAUSE_SECONDS,
    MODEL,
    REQUEST,
    TEXT,
    TEXT_STREAM,
    ClientlessProvider,
    deployment,
    failure,
    gateway,
    result,
)

STREAM_REQUEST = InferenceRequest(MODEL, REQUEST.input, DeliveryMode.STREAM)


class ChangingProvider(ClientlessProvider):
    """Its health can change between calls. Each call keeps what it started with."""

    def __init__(self, error: ErrorKind | None = None) -> None:
        self.error = error
        self.delay_seconds = 0.0
        self.calls = 0

    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        self.calls += 1
        error = self.error
        await asyncio.sleep(self.delay_seconds)
        if error:
            raise failure(error)
        return result("Hi")

    async def stream(self, request: InferenceRequest) -> AsyncGenerator[InferenceEvent]:
        """Fail only after some text, if at all."""
        self.calls += 1
        yield TextDelta("Hi")
        if self.error:
            raise failure(self.error)
        yield TextEnd(FinishReason.STOP)


def with_backup(first: ChangingProvider) -> tuple[Orchestrator, ChangingProvider]:
    backup = ChangingProvider()
    both = [TEXT, TEXT_STREAM]
    subject = gateway(
        (deployment("first", capabilities=both), first),
        (deployment("backup", capabilities=both), backup),
    )
    return subject, backup


async def run(subject: Orchestrator, times: int = 1) -> None:
    for _ in range(times):
        await subject.run(REQUEST)


async def opened(first: ChangingProvider) -> Orchestrator:
    """Return a gateway that has just stopped using `first`."""
    first.error = ErrorKind.UPSTREAM_UNAVAILABLE
    subject, _ = with_backup(first)
    await run(subject, CIRCUIT_FAILURE_THRESHOLD)
    first.calls = 0
    return subject


@pytest.mark.parametrize(
    "kind",
    [
        ErrorKind.TIMEOUT,
        ErrorKind.CONNECTION,
        ErrorKind.UPSTREAM_UNAVAILABLE,
        ErrorKind.RATE_LIMITED,
    ],
)
async def test_skips_a_deployment_after_repeated_temporary_failures(
    kind: ErrorKind,
) -> None:
    first = ChangingProvider(kind)
    subject, backup = with_backup(first)

    await run(subject, CIRCUIT_FAILURE_THRESHOLD + 2)

    assert first.calls == CIRCUIT_FAILURE_THRESHOLD
    # Every request was answered all the same.
    assert backup.calls == CIRCUIT_FAILURE_THRESHOLD + 2


async def test_an_outage_stops_costing_time_once_the_circuit_opens() -> None:
    first = ChangingProvider()
    first.delay_seconds = ATTEMPT_TIMEOUT_SECONDS * 2
    subject, _ = with_backup(first)
    await run(subject, CIRCUIT_FAILURE_THRESHOLD)
    before = asyncio.get_running_loop().time()

    await run(subject)

    assert asyncio.get_running_loop().time() == before


async def test_a_success_resets_the_count() -> None:
    first = ChangingProvider(ErrorKind.CONNECTION)
    subject, _ = with_backup(first)
    await run(subject, CIRCUIT_FAILURE_THRESHOLD - 1)
    first.error = None
    await run(subject)
    first.error = ErrorKind.CONNECTION
    first.calls = 0

    await run(subject, CIRCUIT_FAILURE_THRESHOLD + 1)

    assert first.calls == CIRCUIT_FAILURE_THRESHOLD


async def test_permanent_failures_do_not_count() -> None:
    first = ChangingProvider(ErrorKind.INVALID_REQUEST)
    subject, backup = with_backup(first)

    for _ in range(CIRCUIT_FAILURE_THRESHOLD + 1):
        with pytest.raises(GatewayError) as caught:
            await run(subject)
        assert caught.value.kind == ErrorKind.INVALID_REQUEST

    assert backup.calls == 0


async def test_abandoned_requests_do_not_count() -> None:
    first = ChangingProvider()
    first.delay_seconds = 1
    subject, _ = with_backup(first)
    for _ in range(CIRCUIT_FAILURE_THRESHOLD):
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.5):
                await run(subject)
    first.calls = 0

    await run(subject)

    assert first.calls == 1


async def test_a_recovered_deployment_is_used_again_after_the_pause() -> None:
    first = ChangingProvider()
    subject = await opened(first)
    first.error = None

    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS - 1)
    await run(subject)
    assert first.calls == 0

    await asyncio.sleep(1)
    await run(subject, 3)
    assert first.calls == 3  # noqa: PLR2004


async def test_a_failed_trial_starts_another_pause() -> None:
    first = ChangingProvider()
    subject = await opened(first)
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)

    await run(subject, 2)
    assert first.calls == 1

    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)
    await run(subject)
    assert first.calls == 2  # noqa: PLR2004


async def test_only_one_request_tries_a_paused_deployment() -> None:
    first = ChangingProvider()
    subject = await opened(first)
    first.error = None
    first.delay_seconds = 1
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)

    await asyncio.gather(run(subject), run(subject), run(subject))

    assert first.calls == 1


async def test_a_trial_that_outlasts_the_pause_stays_the_only_one() -> None:
    first = ChangingProvider()
    subject = await opened(first)
    first.error = None
    first.delay_seconds = CIRCUIT_PAUSE_SECONDS + 1
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)
    trial = asyncio.create_task(run(subject))
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)

    await run(subject)
    assert first.calls == 1

    # Its success still counts.
    await trial
    await run(subject)
    assert first.calls == 2  # noqa: PLR2004


async def test_an_abandoned_trial_lets_the_next_request_try() -> None:
    first = ChangingProvider()
    subject = await opened(first)
    first.error = None
    first.delay_seconds = 1
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.5):
            await run(subject)

    await run(subject, 2)

    assert first.calls == 3  # noqa: PLR2004


async def test_a_result_from_before_the_outage_does_not_end_the_pause() -> None:
    first = ChangingProvider()
    first.delay_seconds = 2
    subject, _ = with_backup(first)
    slow = asyncio.create_task(run(subject))
    await asyncio.sleep(1)
    first.delay_seconds = 0
    first.error = ErrorKind.CONNECTION
    await run(subject, CIRCUIT_FAILURE_THRESHOLD)
    await slow
    first.calls = 0

    await run(subject)

    assert first.calls == 0


async def test_streams_that_break_midway_count_as_failures() -> None:
    first = ChangingProvider(ErrorKind.CONNECTION)
    subject, backup = with_backup(first)
    for _ in range(CIRCUIT_FAILURE_THRESHOLD):
        with pytest.raises(GatewayError):
            async with subject.stream(STREAM_REQUEST) as events:
                [event async for event in events]
    assert backup.calls == 0

    async with subject.stream(STREAM_REQUEST) as events:
        received = [event async for event in events]

    assert received == [TextDelta("Hi"), TextEnd(FinishReason.STOP)]
    assert first.calls == CIRCUIT_FAILURE_THRESHOLD
    # The same deployment is skipped for single responses too.
    await run(subject)
    assert first.calls == CIRCUIT_FAILURE_THRESHOLD


async def test_a_streamed_trial_ends_with_the_first_text() -> None:
    first = ChangingProvider()
    subject = await opened(first)
    first.error = None
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)

    # A client that stops reading must not keep the deployment out of use.
    async with subject.stream(STREAM_REQUEST) as events:
        await anext(events)
        await run(subject)

    assert first.calls == 2  # noqa: PLR2004


async def test_a_streamed_trial_that_breaks_midway_starts_another_pause() -> None:
    first = ChangingProvider()
    subject = await opened(first)
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)

    with pytest.raises(GatewayError):
        async with subject.stream(STREAM_REQUEST) as events:
            [event async for event in events]
    await run(subject)

    assert first.calls == 1


async def test_a_stream_succeeds_even_if_the_consumer_leaves_at_its_end() -> None:
    first = ChangingProvider(ErrorKind.CONNECTION)
    subject, _ = with_backup(first)
    await run(subject, CIRCUIT_FAILURE_THRESHOLD - 1)
    first.error = None
    async with subject.stream(STREAM_REQUEST) as events:
        async for event in events:
            if isinstance(event, TextEnd):
                break
    first.error = ErrorKind.CONNECTION
    first.calls = 0

    await run(subject, 2)

    assert first.calls == 2  # noqa: PLR2004


async def test_fails_at_once_when_every_deployment_is_paused() -> None:
    only = ChangingProvider(ErrorKind.CONNECTION)
    subject = gateway((deployment("only"), only))

    for _ in range(CIRCUIT_FAILURE_THRESHOLD + 1):
        with pytest.raises(GatewayError) as caught:
            await run(subject)
        assert caught.value.kind == ErrorKind.ALL_DEPLOYMENTS_FAILED

    assert only.calls == CIRCUIT_FAILURE_THRESHOLD
