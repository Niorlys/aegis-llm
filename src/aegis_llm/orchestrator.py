"""Coordinates attempts and decides when to fall back."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import AbstractAsyncContextManager, aclosing

from aegis_llm.constants import DeliveryMode, ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.executor import Executor
from aegis_llm.models import InferenceEvent, InferenceRequest, InferenceResult
from aegis_llm.router import Router

# Failures of one deployment that another deployment may not share. Everything
# else stops routing.
_FALLBACK_KINDS = frozenset(
    {
        ErrorKind.TIMEOUT,
        ErrorKind.CONNECTION,
        ErrorKind.UPSTREAM_UNAVAILABLE,
        ErrorKind.RATE_LIMITED,
    }
)


class Orchestrator:
    def __init__(
        self, router: Router, executor: Executor, request_timeout_seconds: float
    ) -> None:
        self._router = router
        self._executor = executor
        self._request_timeout_seconds = request_timeout_seconds

    async def run(self, request: InferenceRequest) -> InferenceResult:
        """Return the first success, trying each candidate at most once."""
        _require_mode(request, DeliveryMode.SINGLE)
        deadline = self._deadline()
        last_error: GatewayError | None = None
        for deployment in self._router.select(request):
            try:
                return await self._executor.execute(deployment, request, deadline)
            except GatewayError as error:
                if error.kind not in _FALLBACK_KINDS:
                    raise
                last_error = error
        raise GatewayError(ErrorKind.ALL_DEPLOYMENTS_FAILED) from last_error

    def stream(
        self, request: InferenceRequest
    ) -> AbstractAsyncContextManager[AsyncIterator[InferenceEvent]]:
        """Stream the events of the first deployment that produces one.

        Use it as `async with gateway.stream(request) as events`. Leaving the block
        always ends the provider call, which `break` in a bare loop would not.

        The first event settles the choice. A later failure is raised, and never
        continued with another model's output.
        """
        _require_mode(request, DeliveryMode.STREAM)
        return aclosing(self._events(request))

    async def _events(
        self, request: InferenceRequest
    ) -> AsyncGenerator[InferenceEvent]:
        deadline = self._deadline()
        last_error: GatewayError | None = None
        for deployment in self._router.select(request):
            async with aclosing(
                self._executor.stream(deployment, request, deadline)
            ) as events:
                try:
                    first = await anext(events)
                except GatewayError as error:
                    if error.kind not in _FALLBACK_KINDS:
                        raise
                    last_error = error
                    continue
                yield first
                async for event in events:
                    yield event
                return
        raise GatewayError(ErrorKind.ALL_DEPLOYMENTS_FAILED) from last_error

    def _deadline(self) -> float:
        return asyncio.get_running_loop().time() + self._request_timeout_seconds


def _require_mode(request: InferenceRequest, mode: DeliveryMode) -> None:
    if request.delivery_mode != mode:
        raise ValueError(f"Expected a request with delivery mode {mode}")
