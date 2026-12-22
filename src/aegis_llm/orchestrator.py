"""Coordinates attempts and decides when to fall back."""

import asyncio

from aegis_llm.constants import DeliveryMode, ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.executor import Executor
from aegis_llm.models import InferenceRequest, InferenceResult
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
        deadline = asyncio.get_running_loop().time() + self._request_timeout_seconds
        if request.delivery_mode != DeliveryMode.SINGLE:
            # Remove once streaming ships in milestone 2.
            raise GatewayError(
                ErrorKind.UNSUPPORTED_CAPABILITY, "Streaming is not available yet."
            )

        last_error: GatewayError | None = None
        for deployment in self._router.select(request):
            try:
                return await self._executor.execute(deployment, request, deadline)
            except GatewayError as error:
                if error.kind not in _FALLBACK_KINDS:
                    raise
                last_error = error
        raise GatewayError(
            ErrorKind.ALL_DEPLOYMENTS_FAILED,
            "No deployment for the requested model is currently available.",
        ) from last_error
