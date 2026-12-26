"""Runs one bounded attempt against one deployment."""

import asyncio
import logging
import math
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractContextManager, aclosing, contextmanager

from aegis_llm.circuit_breaker import CircuitBreaker
from aegis_llm.constants import TEMPORARY_ERRORS, ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.logs import LogEvent, Measurement, log_event, measured
from aegis_llm.metrics import ATTEMPTS, ATTEMPTS_SKIPPED
from aegis_llm.models import (
    Deployment,
    InferenceEvent,
    InferenceRequest,
    InferenceResult,
    TextEnd,
)
from aegis_llm.providers.base import LLMProvider


class Executor:
    """Makes single attempts, and skips deployments that keep failing.

    A `deadline` is a time on the running event loop's monotonic clock. Every
    failure is raised as a `GatewayError`. Cancellation propagates unchanged.
    """

    def __init__(
        self,
        providers: Mapping[str, LLMProvider],
        *,
        attempt_timeout_seconds: float,
        ttft_timeout_seconds: float,
        circuit_failure_threshold: int,
        circuit_pause_seconds: float,
    ) -> None:
        """Take one adapter per deployment, keyed by deployment ID."""
        self._providers = providers
        self._attempt_timeout_seconds = attempt_timeout_seconds
        self._ttft_timeout_seconds = ttft_timeout_seconds
        self._breakers = {
            id_: CircuitBreaker(id_, circuit_failure_threshold, circuit_pause_seconds)
            for id_ in providers
        }

    async def execute(
        self, deployment: Deployment, request: InferenceRequest, deadline: float
    ) -> InferenceResult:
        """Call the deployment's adapter once, and return the complete result."""
        provider = self._providers[deployment.id]
        breaker = self._breakers[deployment.id]
        with (
            _guarded(breaker, deadline, deployment) as generation,
            _measured_attempt(deployment) as attempt,
        ):
            result = await _bounded(
                lambda: provider.invoke(request),
                self._attempt_timeout_seconds,
                deadline,
            )
            breaker.record_success(generation)
            attempt.succeed()
            return result

    async def stream(
        self, deployment: Deployment, request: InferenceRequest, deadline: float
    ) -> AsyncGenerator[InferenceEvent]:
        """Call the deployment's adapter once, and yield at least one event."""
        provider = self._providers[deployment.id]
        breaker = self._breakers[deployment.id]
        limit_seconds = self._ttft_timeout_seconds
        with (
            _guarded(breaker, deadline, deployment) as generation,
            _measured_attempt(deployment) as attempt,
        ):
            async with aclosing(provider.stream(request)) as events:
                # Limit each step on its own. A timeout around a `yield` would also
                # interrupt the code that consumes the events.
                while event := await _bounded(
                    lambda: anext(events, None), limit_seconds, deadline
                ):
                    # Record before the `yield`, because the consumer may be slow or
                    # never come back.
                    if isinstance(event, TextEnd):
                        breaker.record_success(generation)
                    else:
                        breaker.record_progress(generation)
                    attempt.observe(event)
                    yield event
                    # Only the deadline limits a stream that has started.
                    limit_seconds = math.inf


def _measured_attempt(deployment: Deployment) -> AbstractContextManager[Measurement]:
    return measured(
        LogEvent.ATTEMPT, logging.WARNING, ATTEMPTS, deployment=deployment.id
    )


@contextmanager
def _guarded(
    breaker: CircuitBreaker, deadline: float, deployment: Deployment
) -> Iterator[int]:
    """Yield the attempt's generation, or raise if it must not start.

    Temporary errors are recorded as failures. Other errors and cancellation say
    nothing about the deployment's health. The caller records success.
    """
    loop = asyncio.get_running_loop()
    now = loop.time()
    # Check this first, so that an expired request reports the right error.
    if now >= deadline:
        raise GatewayError(ErrorKind.DEADLINE_EXCEEDED)
    generation = breaker.start(now)
    if generation is None:
        log_event(LogEvent.ATTEMPT_SKIPPED, deployment=deployment.id)
        ATTEMPTS_SKIPPED.labels(deployment.id).inc()
        raise GatewayError(ErrorKind.UPSTREAM_UNAVAILABLE)
    try:
        yield generation
    except GatewayError as error:
        if error.kind in TEMPORARY_ERRORS:
            breaker.record_failure(generation, loop.time())
        raise
    finally:
        breaker.release(generation)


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
