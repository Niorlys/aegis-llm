"""Runs one bounded attempt against one deployment."""

import asyncio
from collections.abc import Mapping

from aegis_llm.constants import ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.models import Deployment, InferenceRequest, InferenceResult
from aegis_llm.providers.base import LLMProvider


class Executor:
    def __init__(
        self,
        providers: Mapping[str, LLMProvider],
        attempt_timeout_seconds: float,
    ) -> None:
        """Take one adapter per deployment, keyed by deployment ID."""
        self._providers = providers
        self._attempt_timeout_seconds = attempt_timeout_seconds

    async def execute(
        self, deployment: Deployment, request: InferenceRequest, deadline: float
    ) -> InferenceResult:
        """Call the deployment's adapter once.

        `deadline` is a time on the running event loop's monotonic clock. Every
        failure is raised as a `GatewayError`. Cancellation propagates unchanged.
        """
        loop = asyncio.get_running_loop()
        started = loop.time()
        if started >= deadline:
            raise _deadline_exceeded()

        attempt_end = started + self._attempt_timeout_seconds
        scope = asyncio.timeout_at(min(attempt_end, deadline))

        def overrun() -> GatewayError | None:
            """Return the error for an exceeded time limit, if there is one.

            Timeouts are cooperative: an adapter can block the event loop, clean
            up slowly or suppress cancellation. So check the clock as well as the
            scope, and give the request deadline precedence.
            """
            now = loop.time()
            # A timer may fire marginally early, before the clock reaches it.
            if now >= deadline or (scope.expired() and deadline <= attempt_end):
                return _deadline_exceeded()
            if now >= attempt_end or scope.expired():
                return GatewayError(
                    ErrorKind.TIMEOUT, "The provider took too long to respond."
                )
            return None

        try:
            async with scope:
                result = await self._providers[deployment.id].invoke(request)
        except Exception as exc:
            if late := overrun():
                raise late from exc
            if isinstance(exc, GatewayError):
                raise
            raise GatewayError(
                ErrorKind.INTERNAL, "The gateway failed unexpectedly."
            ) from exc
        if late := overrun():
            raise late
        return result


def _deadline_exceeded() -> GatewayError:
    return GatewayError(ErrorKind.DEADLINE_EXCEEDED, "The request ran out of time.")
