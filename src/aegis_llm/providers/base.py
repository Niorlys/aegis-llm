"""The contract every provider adapter implements."""

from abc import ABC, abstractmethod

from aegis_llm.models import InferenceRequest, InferenceResult


class LLMProvider(ABC):
    """An adapter bound to one deployment."""

    @abstractmethod
    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        """Make exactly one upstream request.

        Raise `GatewayError` for provider failures. Return a safety refusal as a
        normal result. Never block the event loop. On cancellation, clean up
        quickly and let it propagate, because the gateway waits for that to finish.
        """

    @abstractmethod
    async def aclose(self) -> None:
        """Release the client. The adapter cannot be used afterwards."""
