"""The contract every provider adapter implements."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator

from aegis_llm.models import InferenceEvent, InferenceRequest, InferenceResult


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
    def stream(self, request: InferenceRequest) -> AsyncGenerator[InferenceEvent]:
        """Make exactly one upstream request, and yield its output as it arrives.

        The rules of `invoke` apply. Yield only events that matter to the client,
        because the first one ends the chance to fall back. End with a terminal
        event, or raise. Closing the generator must end the upstream request.
        """

    @abstractmethod
    async def aclose(self) -> None:
        """Release the client. The adapter cannot be used afterwards."""
