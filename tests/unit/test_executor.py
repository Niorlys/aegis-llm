import asyncio
import time

import pytest

from aegis_llm.constants import ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.executor import Executor
from aegis_llm.providers.base import LLMProvider
from fakes import (
    ATTEMPT_TIMEOUT_SECONDS,
    CIRCUIT_FAILURE_THRESHOLD,
    CIRCUIT_PAUSE_SECONDS,
    REQUEST,
    TTFT_TIMEOUT_SECONDS,
    FakeProvider,
    deployment,
    failure,
    hanging_provider,
    result,
)


def executor_for(provider: LLMProvider) -> Executor:
    return Executor(
        {"d": provider},
        attempt_timeout_seconds=ATTEMPT_TIMEOUT_SECONDS,
        ttft_timeout_seconds=TTFT_TIMEOUT_SECONDS,
        circuit_failure_threshold=CIRCUIT_FAILURE_THRESHOLD,
        circuit_pause_seconds=CIRCUIT_PAUSE_SECONDS,
    )


async def test_does_not_call_the_provider_after_the_deadline() -> None:
    provider = FakeProvider(result("unreached"))
    executor = executor_for(provider)
    deadline = asyncio.get_running_loop().time()

    with pytest.raises(GatewayError) as caught:
        await executor.execute(deployment("d"), REQUEST, deadline)

    assert caught.value.kind == ErrorKind.DEADLINE_EXCEEDED
    assert provider.requests == []


async def test_an_expired_request_does_not_use_up_a_trial() -> None:
    loop = asyncio.get_running_loop()
    provider = FakeProvider(failure(ErrorKind.CONNECTION))
    executor = executor_for(provider)

    async def attempt(budget_seconds: float) -> ErrorKind:
        with pytest.raises(GatewayError) as caught:
            await executor.execute(
                deployment("d"), REQUEST, loop.time() + budget_seconds
            )
        return caught.value.kind

    for _ in range(CIRCUIT_FAILURE_THRESHOLD):
        await attempt(1)
    # Also while the deployment is paused, the deadline is the reason to report.
    assert await attempt(0) == ErrorKind.DEADLINE_EXCEEDED
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)
    assert await attempt(0) == ErrorKind.DEADLINE_EXCEEDED

    assert await attempt(1) == ErrorKind.CONNECTION


async def test_reports_the_deadline_when_it_ends_the_attempt() -> None:
    executor = executor_for(hanging_provider())
    deadline = asyncio.get_running_loop().time() + ATTEMPT_TIMEOUT_SECONDS / 2

    with pytest.raises(GatewayError) as caught:
        await executor.execute(deployment("d"), REQUEST, deadline)

    assert caught.value.kind == ErrorKind.DEADLINE_EXCEEDED
    assert asyncio.get_running_loop().time() == pytest.approx(deadline)


@pytest.mark.parametrize(
    ("budget_seconds", "kind"),
    [
        (ATTEMPT_TIMEOUT_SECONDS * 2, ErrorKind.TIMEOUT),
        (ATTEMPT_TIMEOUT_SECONDS / 2, ErrorKind.DEADLINE_EXCEEDED),
    ],
)
async def test_recognizes_timers_that_fire_marginally_early(
    budget_seconds: float, kind: ErrorKind
) -> None:
    loop = asyncio.get_running_loop()
    executor = executor_for(hanging_provider())
    limit = loop.time() + min(ATTEMPT_TIMEOUT_SECONDS, budget_seconds)
    # Waking just before the limit makes asyncio run the timeout early, because
    # it treats timers within the clock's resolution as due.
    resolution = time.get_clock_info("monotonic").resolution
    loop.call_at(limit - resolution / 2, lambda: None)

    with pytest.raises(GatewayError) as caught:
        await executor.execute(
            deployment("d"), REQUEST, deadline=loop.time() + budget_seconds
        )

    assert loop.time() < limit
    assert caught.value.kind == kind
