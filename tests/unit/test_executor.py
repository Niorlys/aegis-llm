import asyncio
import time

import pytest

from aegis_llm.constants import ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.executor import Executor
from aegis_llm.providers.base import LLMProvider
from fakes import (
    ATTEMPT_TIMEOUT_SECONDS,
    REQUEST,
    TTFT_TIMEOUT_SECONDS,
    FakeProvider,
    deployment,
    hanging_provider,
    result,
)


def executor_for(provider: LLMProvider) -> Executor:
    return Executor({"d": provider}, ATTEMPT_TIMEOUT_SECONDS, TTFT_TIMEOUT_SECONDS)


async def test_does_not_call_the_provider_after_the_deadline() -> None:
    provider = FakeProvider(result("unreached"))
    executor = executor_for(provider)
    deadline = asyncio.get_running_loop().time()

    with pytest.raises(GatewayError) as caught:
        await executor.execute(deployment("d"), REQUEST, deadline)

    assert caught.value.kind == ErrorKind.DEADLINE_EXCEEDED
    assert provider.requests == []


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
