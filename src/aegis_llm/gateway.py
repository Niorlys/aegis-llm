"""Assembles the gateway from its configuration and adapters."""

import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager

from aegis_llm.config import GatewayConfig
from aegis_llm.constants import ProviderKind
from aegis_llm.executor import Executor
from aegis_llm.models import Deployment
from aegis_llm.orchestrator import Orchestrator
from aegis_llm.providers.base import LLMProvider
from aegis_llm.providers.gemini import GeminiProvider
from aegis_llm.providers.openai import OpenAIProvider
from aegis_llm.router import Router

# Builds an adapter from a deployment and its API key.
_FACTORIES: dict[ProviderKind, Callable[[Deployment, str], LLMProvider]] = {
    ProviderKind.OPENAI: OpenAIProvider,
    ProviderKind.GEMINI: GeminiProvider,
}


def build_gateway(
    config: GatewayConfig, providers: Mapping[str, LLMProvider]
) -> Orchestrator:
    """Connect the components. `providers` is keyed by deployment ID.

    Raise `ValueError` if a configured deployment has no adapter, so the mistake
    surfaces at startup instead of during a request.
    """
    if missing := {d.id for d in config.deployments} - providers.keys():
        raise ValueError(f"Deployments without a provider adapter: {sorted(missing)}")
    return Orchestrator(
        Router(config),
        Executor(
            providers,
            attempt_timeout_seconds=config.attempt_timeout_seconds,
            ttft_timeout_seconds=config.ttft_timeout_seconds,
            circuit_failure_threshold=config.circuit_failure_threshold,
            circuit_pause_seconds=config.circuit_pause_seconds,
        ),
        config.request_timeout_seconds,
    )


@asynccontextmanager
async def open_gateway(config: GatewayConfig) -> AsyncIterator[Orchestrator]:
    """Create the real adapters, and close their clients on exit.

    Read API keys from the environment once. Raise `ValueError` if any is unset
    or empty.
    """
    api_keys = {
        name: os.environ.get(name, "")
        for name in sorted({d.credential for d in config.deployments})
    }
    if missing := [str(name) for name, key in api_keys.items() if not key]:
        raise ValueError(f"Environment variables without a value: {missing}")

    async with AsyncExitStack() as stack:
        providers: dict[str, LLMProvider] = {}
        for deployment in config.deployments:
            provider = _FACTORIES[deployment.provider](
                deployment, api_keys[deployment.credential]
            )
            stack.push_async_callback(provider.aclose)
            providers[deployment.id] = provider
        yield build_gateway(config, providers)
