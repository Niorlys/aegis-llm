"""Fake providers and builders shared by the tests."""

import asyncio
from collections.abc import AsyncGenerator, Iterable

from aegis_llm.config import GatewayConfig, Route
from aegis_llm.constants import (
    DeliveryMode,
    EnvVar,
    ErrorKind,
    FinishReason,
    Operation,
    ProviderKind,
)
from aegis_llm.errors import GatewayError
from aegis_llm.gateway import build_gateway
from aegis_llm.models import (
    Capability,
    Deployment,
    InferenceEvent,
    InferenceRequest,
    InferenceResult,
    TextGenerationInput,
    TextGenerationOutput,
)
from aegis_llm.orchestrator import Orchestrator
from aegis_llm.providers.base import LLMProvider
from virtual_time import VirtualTimeLoop

MODEL = "chat"
REQUEST_TIMEOUT_SECONDS = 10.0
ATTEMPT_TIMEOUT_SECONDS = 4.0
TTFT_TIMEOUT_SECONDS = 3.0
CIRCUIT_FAILURE_THRESHOLD = 3
# Shorter than an attempt, so that a trial can outlast it.
CIRCUIT_PAUSE_SECONDS = 2.0

TEXT = Capability(Operation.TEXT_GENERATION, DeliveryMode.SINGLE)
TEXT_STREAM = Capability(Operation.TEXT_GENERATION, DeliveryMode.STREAM)
REQUEST = InferenceRequest(MODEL, TextGenerationInput(prompt="Hello"))


def result(
    text: str, finish_reason: FinishReason = FinishReason.STOP
) -> InferenceResult:
    return InferenceResult(TextGenerationOutput(text=text, finish_reason=finish_reason))


def failure(kind: ErrorKind) -> GatewayError:
    return GatewayError(kind)


class ClientlessProvider(LLMProvider):
    """Base for fakes. They hold nothing to release, and need not stream."""

    def stream(self, request: InferenceRequest) -> AsyncGenerator[InferenceEvent]:
        raise NotImplementedError

    async def aclose(self) -> None:
        pass


class FakeProvider(ClientlessProvider):
    """Waits, then returns or raises `outcome`. Records what happened."""

    def __init__(
        self, outcome: InferenceResult | Exception, delay_seconds: float = 0
    ) -> None:
        self._outcome = outcome
        self._delay_seconds = delay_seconds
        self.requests: list[InferenceRequest] = []
        self.cancelled = False

    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        self.requests.append(request)
        try:
            await asyncio.sleep(self._delay_seconds)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


class FakeStreamProvider(ClientlessProvider):
    """Plays its steps: waits for a number, raises an error, yields an event."""

    def __init__(self, *steps: float | Exception | InferenceEvent) -> None:
        self._steps = steps
        self.requests: list[InferenceRequest] = []
        self.closed = False

    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        raise NotImplementedError

    async def stream(self, request: InferenceRequest) -> AsyncGenerator[InferenceEvent]:
        self.requests.append(request)
        try:
            for step in self._steps:
                match step:
                    case Exception():
                        raise step
                    case int() | float():
                        await asyncio.sleep(step)
                    case _:
                        yield step
        finally:
            self.closed = True


class BlockingProvider(ClientlessProvider):
    """Blocks the event loop, so no timeout can interrupt it, then succeeds."""

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds

    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        loop = asyncio.get_running_loop()
        assert isinstance(loop, VirtualTimeLoop)
        loop.advance(self._seconds)
        return result("late")


class StubbornProvider(ClientlessProvider):
    """Takes `cleanup_seconds` to react to cancellation, then may suppress it."""

    def __init__(self, cleanup_seconds: float, *, suppress: bool) -> None:
        self._cleanup_seconds = cleanup_seconds
        self._suppress = suppress

    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        try:
            await asyncio.sleep(REQUEST_TIMEOUT_SECONDS * 100)
        except asyncio.CancelledError:
            await asyncio.sleep(self._cleanup_seconds)
            if not self._suppress:
                raise
        return result("late")


def hanging_provider() -> FakeProvider:
    """A provider that never answers within any test's time limits."""
    return FakeProvider(result("too late"), delay_seconds=REQUEST_TIMEOUT_SECONDS * 100)


def deployment(
    id_: str, *, priority: int = 0, capabilities: Iterable[Capability] = (TEXT,)
) -> Deployment:
    return Deployment(
        id=id_,
        provider=ProviderKind.OPENAI,
        upstream_model="fake-model",
        credential=EnvVar.OPENAI_API_KEY,
        capabilities=frozenset(capabilities),
        priority=priority,
    )


def config(*deployments: Deployment) -> GatewayConfig:
    """Route `MODEL` to the deployments, in the order given."""
    return GatewayConfig(
        deployments=deployments,
        routes={
            MODEL: Route(
                description="Fake", deployments=tuple(d.id for d in deployments)
            )
        },
        request_timeout_seconds=REQUEST_TIMEOUT_SECONDS,
        attempt_timeout_seconds=ATTEMPT_TIMEOUT_SECONDS,
        ttft_timeout_seconds=TTFT_TIMEOUT_SECONDS,
        circuit_failure_threshold=CIRCUIT_FAILURE_THRESHOLD,
        circuit_pause_seconds=CIRCUIT_PAUSE_SECONDS,
    )


def gateway(*pairs: tuple[Deployment, LLMProvider]) -> Orchestrator:
    return build_gateway(config(*(d for d, _ in pairs)), {d.id: p for d, p in pairs})


def gateway_of(*providers: LLMProvider) -> Orchestrator:
    """Try the providers in the order given."""
    return gateway(*((deployment(f"d{i}"), p) for i, p in enumerate(providers)))
