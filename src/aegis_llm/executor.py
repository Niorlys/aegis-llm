"""Runs one bounded attempt against one deployment."""

import asyncio
import math
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing

from aegis_llm.constants import ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.models import (
    Deployment,
    InferenceEvent,
    InferenceRequest,
    InferenceResult,
)
from aegis_llm.providers.base import LLMProvider


class Executor:
    """Makes single attempts.

    A `deadline` is a time on the running event loop's monotonic clock. Every
    failure is raised as a `GatewayError`. Cancellation propagates unchanged.
    """

    def __init__(
        self,
        providers: Mapping[str, LLMProvider],
        attempt_timeout_seconds: float,
        ttft_timeout_seconds: float,
    ) -> None:
        """Take one adapter per deployment, keyed by deployment ID."""
        self._providers = providers
        self._attempt_timeout_seconds = attempt_timeout_seconds
        self._ttft_timeout_seconds = ttft_timeout_seconds

    async def execute(
        self, deployment: Deployment, request: InferenceRequest, deadline: float
    ) -> InferenceResult:
        """Call the deployment's adapter once, and return the complete result."""
        provider = self._providers[deployment.id]
        return await _bounded(
            lambda: provider.invoke(request), self._attempt_timeout_seconds, deadline
        )

    async def stream(
        self, deployment: Deployment, request: InferenceRequest, deadline: float
    ) -> AsyncGenerator[InferenceEvent]:
        """Call the deployment's adapter once, and yield at least one event."""
        limit_seconds = self._ttft_timeout_seconds
        async with aclosing(self._providers[deployment.id].stream(request)) as events:
            # Limit each step on its own. A timeout around a `yield` would also
            # interrupt the code that consumes the events.
            while event := await _bounded(
                lambda: anext(events, None), limit_seconds, deadline
            ):
                yield event
                # Only the deadline limits a stream that has started.
                limit_seconds = math.inf


async def _bounded[T](
    work: Callable[[], Awaitable[T]], limit_seconds: float, deadline: float
) -> T:
    """Run `work` within its own time limit and the request's deadline."""
    loop = asyncio.get_running_loop()
    started = loop.time()
    if started >= deadline:
        raise GatewayError(ErrorKind.DEADLINE_EXCEEDED)

    limit = started + limit_seconds
    scope = asyncio.timeout_at(min(limit, deadline))

    def overrun() -> GatewayError | None:
        """Return the error for an exceeded time limit, if there is one.

        Timeouts are cooperative: an adapter can block the event loop, clean up
        slowly or suppress cancellation. So check the clock as well as the scope,
        and give the request deadline precedence.
        """
        now = loop.time()
        # A timer may fire marginally early, before the clock reaches it.
        if now >= deadline or (scope.expired() and deadline <= limit):
            return GatewayError(ErrorKind.DEADLINE_EXCEEDED)
        if now >= limit or scope.expired():
            return GatewayError(ErrorKind.TIMEOUT)
        return None

    try:
        async with scope:
            result = await work()
    except Exception as exc:
        if late := overrun():
            raise late from exc
        if isinstance(exc, GatewayError):
            raise
        raise GatewayError(ErrorKind.INTERNAL) from exc
    if late := overrun():
        raise late
    return result
