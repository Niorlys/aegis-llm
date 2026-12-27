"""Coordinates attempts and decides when to fall back."""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import AbstractAsyncContextManager, AbstractContextManager, aclosing

from aegis_llm.constants import TEMPORARY_ERRORS, DeliveryMode, ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.executor import Executor
from aegis_llm.logs import LogEvent, Measurement, measured
from aegis_llm.metrics import FALLBACKS, REQUESTS
from aegis_llm.models import InferenceEvent, InferenceRequest, InferenceResult, TextEnd
from aegis_llm.router import Router


class Orchestrator:
    def __init__(
        self, router: Router, executor: Executor, request_timeout_seconds: float
    ) -> None:
        self._router = router
        self._executor = executor
        self._request_timeout_seconds = request_timeout_seconds

    async def run(self, request: InferenceRequest) -> InferenceResult:
        """Return the first success, trying each candidate at most once."""
        _validate_mode(request, DeliveryMode.SINGLE)
        with self._measured(request) as measurement:
            deadline = self._deadline()
            last_error: GatewayError | None = None
            for deployment in self._router.select(request):
                try:
                    result = await self._executor.execute(deployment, request, deadline)
                except GatewayError as error:
                    if error.kind not in TEMPORARY_ERRORS:
                        raise
                    last_error = error
                else:
                    measurement.succeed()
                    if last_error:
                        FALLBACKS.labels(request.model).inc()
                    return result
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
        _validate_mode(request, DeliveryMode.STREAM)
        return aclosing(self._events(request))

    async def _events(
        self, request: InferenceRequest
    ) -> AsyncGenerator[InferenceEvent]:
        with self._measured(request) as measurement:
            deadline = self._deadline()
            last_error: GatewayError | None = None

            def observe(event: InferenceEvent) -> None:
                measurement.observe(event)
                # A backup that fails midway has not rescued the request.
                if last_error and isinstance(event, TextEnd):
                    FALLBACKS.labels(request.model).inc()

            for deployment in self._router.select(request):
                async with aclosing(
                    self._executor.stream(deployment, request, deadline)
                ) as events:
                    try:
                        first = await anext(events)
                    except GatewayError as error:
                        if error.kind not in TEMPORARY_ERRORS:
                            raise
                        last_error = error
                        continue
                    observe(first)
                    yield first
                    async for event in events:
                        observe(event)
                        yield event
                    return
            raise GatewayError(ErrorKind.ALL_DEPLOYMENTS_FAILED) from last_error

    def _measured(
        self, request: InferenceRequest
    ) -> AbstractContextManager[Measurement]:
        return measured(
            LogEvent.REQUEST,
            logging.ERROR,
            REQUESTS,
            # An unknown name is the client's own text, which could be anything.
            model=request.model if self._router.has_model(request.model) else None,
            operation=request.input.operation,
            delivery_mode=request.delivery_mode,
        )

    def _deadline(self) -> float:
        return asyncio.get_running_loop().time() + self._request_timeout_seconds


def _validate_mode(request: InferenceRequest, mode: DeliveryMode) -> None:
    if request.delivery_mode != mode:
        raise ValueError(f"Expected a request with delivery mode {mode}")
