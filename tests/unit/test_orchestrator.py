import asyncio
from enum import StrEnum
from typing import ClassVar, cast

import pytest

from aegis_llm.constants import DeliveryMode, ErrorKind, FinishReason, Operation
from aegis_llm.errors import GatewayError
from aegis_llm.models import (
    Capability,
    InferenceRequest,
    InferenceResult,
    OperationInput,
)
from aegis_llm.providers.base import LLMProvider
from fakes import (
    ATTEMPT_TIMEOUT_SECONDS,
    MODEL,
    REQUEST,
    REQUEST_TIMEOUT_SECONDS,
    TEXT_STREAM,
    BlockingProvider,
    FakeProvider,
    StubbornProvider,
    deployment,
    failure,
    gateway,
    gateway_of,
    hanging_provider,
    result,
)


def now() -> float:
    return asyncio.get_running_loop().time()


async def test_success_uses_only_the_first_deployment() -> None:
    first, second = FakeProvider(result("first")), FakeProvider(result("second"))

    assert await gateway_of(first, second).run(REQUEST) == result("first")

    assert first.requests == [REQUEST]
    assert second.requests == []


@pytest.mark.parametrize(
    "kind",
    [
        ErrorKind.TIMEOUT,
        ErrorKind.CONNECTION,
        ErrorKind.UPSTREAM_UNAVAILABLE,
        ErrorKind.RATE_LIMITED,
    ],
)
async def test_temporary_failure_falls_back(kind: ErrorKind) -> None:
    first, second = FakeProvider(failure(kind)), FakeProvider(result("second"))

    assert await gateway_of(first, second).run(REQUEST) == result("second")

    assert len(first.requests) == 1
    assert len(second.requests) == 1


@pytest.mark.parametrize(
    "kind",
    [ErrorKind.AUTHENTICATION, ErrorKind.INVALID_REQUEST, ErrorKind.INTERNAL],
)
async def test_terminal_failure_stops_routing(kind: ErrorKind) -> None:
    first, second = FakeProvider(failure(kind)), FakeProvider(result("second"))

    with pytest.raises(GatewayError) as caught:
        await gateway_of(first, second).run(REQUEST)

    assert caught.value.kind == kind
    assert second.requests == []


async def test_safety_refusal_is_returned_without_fallback() -> None:
    refusal = result("", FinishReason.REFUSAL)
    second = FakeProvider(result("second"))

    assert await gateway_of(FakeProvider(refusal), second).run(REQUEST) == refusal

    assert second.requests == []


async def test_unmapped_exception_is_sanitized_and_stops_routing() -> None:
    bug = ValueError("secret-key")
    second = FakeProvider(result("second"))

    with pytest.raises(GatewayError) as caught:
        await gateway_of(FakeProvider(bug), second).run(REQUEST)

    assert caught.value.kind == ErrorKind.INTERNAL
    assert "secret-key" not in caught.value.message
    assert caught.value.__cause__ is bug
    assert second.requests == []


async def test_exhausted_candidates_return_a_stable_error() -> None:
    last = failure(ErrorKind.RATE_LIMITED)
    first = FakeProvider(failure(ErrorKind.CONNECTION))

    with pytest.raises(GatewayError) as caught:
        await gateway_of(first, FakeProvider(last)).run(REQUEST)

    assert caught.value.kind == ErrorKind.ALL_DEPLOYMENTS_FAILED
    assert caught.value.__cause__ is last


async def test_hung_provider_leaves_time_for_fallback() -> None:
    hung = hanging_provider()

    assert await gateway_of(hung, FakeProvider(result("second"))).run(
        REQUEST
    ) == result("second")

    assert now() == pytest.approx(ATTEMPT_TIMEOUT_SECONDS)
    assert hung.cancelled


async def test_deadline_cuts_an_attempt_short_and_stops_routing() -> None:
    # Two full attempts leave the third only part of its own time limit.
    providers = [hanging_provider() for _ in range(3)]
    unreached = FakeProvider(result("unreached"))

    with pytest.raises(GatewayError) as caught:
        await gateway_of(*providers, unreached).run(REQUEST)

    assert caught.value.kind == ErrorKind.DEADLINE_EXCEEDED
    assert now() == pytest.approx(REQUEST_TIMEOUT_SECONDS)
    assert all(provider.cancelled for provider in providers)
    assert unreached.requests == []


async def test_rejects_success_after_request_deadline() -> None:
    second = FakeProvider(result("second"))
    late = BlockingProvider(REQUEST_TIMEOUT_SECONDS + 1)

    with pytest.raises(GatewayError) as caught:
        await gateway_of(late, second).run(REQUEST)

    assert caught.value.kind == ErrorKind.DEADLINE_EXCEEDED
    assert second.requests == []


async def test_rejects_success_after_attempt_timeout() -> None:
    late = BlockingProvider(ATTEMPT_TIMEOUT_SECONDS + 1)
    second = FakeProvider(result("second"))

    assert await gateway_of(late, second).run(REQUEST) == result("second")


async def test_slow_cancellation_cleanup_exhausts_request_deadline() -> None:
    slow = StubbornProvider(REQUEST_TIMEOUT_SECONDS, suppress=False)

    with pytest.raises(GatewayError) as caught:
        await gateway_of(slow).run(REQUEST)

    assert caught.value.kind == ErrorKind.DEADLINE_EXCEEDED


async def test_provider_suppressing_timeout_cannot_return_success() -> None:
    stubborn = StubbornProvider(cleanup_seconds=0, suppress=True)
    second = FakeProvider(result("second"))

    assert await gateway_of(stubborn, second).run(REQUEST) == result("second")


async def test_concurrent_requests_have_independent_deadlines() -> None:
    subject = gateway_of(*(hanging_provider() for _ in range(3)))
    stagger_seconds = 3.0

    async def run_after(delay_seconds: float) -> float:
        await asyncio.sleep(delay_seconds)
        with pytest.raises(GatewayError) as caught:
            await subject.run(REQUEST)
        assert caught.value.kind == ErrorKind.DEADLINE_EXCEEDED
        return now()

    finished = await asyncio.gather(run_after(0), run_after(stagger_seconds))

    assert finished == pytest.approx(
        [REQUEST_TIMEOUT_SECONDS, REQUEST_TIMEOUT_SECONDS + stagger_seconds]
    )


async def test_adapter_error_during_timeout_still_counts_as_timeout() -> None:
    class RelabelsCancellation(LLMProvider):
        async def invoke(self, request: InferenceRequest) -> InferenceResult:
            try:
                await asyncio.sleep(REQUEST_TIMEOUT_SECONDS)
            except asyncio.CancelledError:
                raise failure(ErrorKind.AUTHENTICATION) from None
            raise AssertionError("The attempt should have timed out")

    second = FakeProvider(result("second"))

    assert await gateway_of(RelabelsCancellation(), second).run(REQUEST) == result(
        "second"
    )


async def test_client_cancellation_stops_the_upstream_call_and_routing() -> None:
    hung, second = hanging_provider(), FakeProvider(result("second"))
    task = asyncio.create_task(gateway_of(hung, second).run(REQUEST))
    await asyncio.sleep(1)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert hung.cancelled
    assert second.requests == []


@pytest.mark.parametrize(
    ("request_", "kind"),
    [
        (InferenceRequest("missing", REQUEST.input), ErrorKind.UNKNOWN_MODEL),
        (
            InferenceRequest(MODEL, REQUEST.input, DeliveryMode.STREAM),
            ErrorKind.UNSUPPORTED_CAPABILITY,
        ),
    ],
)
async def test_unroutable_request_makes_no_upstream_call(
    request_: InferenceRequest, kind: ErrorKind
) -> None:
    provider = FakeProvider(result("unreached"))
    # Even a deployment declared as streaming is refused until streaming ships.
    subject = gateway((deployment("d", capabilities=[TEXT_STREAM]), provider))

    with pytest.raises(GatewayError) as caught:
        await subject.run(request_)

    assert caught.value.kind == kind
    assert provider.requests == []


async def test_fallback_skips_deployments_without_the_operation() -> None:
    class SyntheticOperation(StrEnum):
        ECHO = "echo"

    # The core only compares operations, so one it has never seen must work.
    echo = cast(Operation, SyntheticOperation.ECHO)

    class EchoInput(OperationInput):
        operation: ClassVar[Operation] = echo
        payload: bytes

    can_echo = [Capability(echo, DeliveryMode.SINGLE)]
    first = FakeProvider(failure(ErrorKind.CONNECTION))
    text_only = FakeProvider(result("wrong"))
    last = FakeProvider(result("echoed"))
    subject = gateway(
        (deployment("first", capabilities=can_echo), first),
        (deployment("text-only"), text_only),
        (deployment("last", capabilities=can_echo), last),
    )
    request = InferenceRequest(MODEL, EchoInput(payload=b"opaque"))

    assert await subject.run(request) == result("echoed")

    assert first.requests == [request]
    assert text_only.requests == []
    assert last.requests == [request]
