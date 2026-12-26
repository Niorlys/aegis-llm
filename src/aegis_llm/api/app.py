"""The FastAPI application."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, cast

from fastapi import Depends, FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from aegis_llm.api.disconnects import cancel_on_disconnect
from aegis_llm.api.errors import (
    CrashMiddleware,
    error_responses,
    install_error_handlers,
)
from aegis_llm.api.request_ids import RequestIdMiddleware
from aegis_llm.api.schemas import (
    Model,
    ModelList,
    TextGenerationRequest,
    TextGenerationResponse,
    TokenUsage,
)
from aegis_llm.api.streams import EventStreamResponse, stream_responses
from aegis_llm.config import DEFAULT_CONFIG_PATH, GatewayConfig, Route, load_config
from aegis_llm.constants import DeliveryMode, EnvVar, Operation
from aegis_llm.gateway import open_gateway
from aegis_llm.logs import configure_logging
from aegis_llm.models import (
    InferenceRequest,
    TextGenerationInput,
    TextGenerationOutput,
)
from aegis_llm.orchestrator import Orchestrator


async def get_gateway(request: Request) -> Orchestrator:
    # Async, because FastAPI would run a plain function in a separate thread.
    return cast(Orchestrator, request.app.state.gateway)


def create_app(config: GatewayConfig) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_gateway(config) as gateway:
            app.state.gateway = gateway
            yield

    app = FastAPI(
        title="Aegis LLM",
        description="One API for several LLM providers, with automatic fallback.",
        version=version("aegis-llm"),
        lifespan=lifespan,
    )
    install_error_handlers(app)
    # The last one added is the outermost, so crashes are logged with a request ID.
    app.add_middleware(CrashMiddleware)
    app.add_middleware(RequestIdMiddleware)
    models = _list_models(config)

    # For operators, so it is not part of the documented API. Not async, so FastAPI
    # uses a separate thread: building a long page would hold up other requests.
    @app.get("/metrics", include_in_schema=False)
    def show_metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models", summary="List the available models")
    async def list_models() -> ModelList:
        return models

    @app.post(
        "/v1/text-generations",
        summary="Generate text",
        response_model=TextGenerationResponse,
        responses=stream_responses() | error_responses(),
    )
    async def generate_text(
        request: Request,
        body: TextGenerationRequest,
        gateway: Annotated[Orchestrator, Depends(get_gateway)],
    ) -> TextGenerationResponse | EventStreamResponse:
        inference = InferenceRequest(
            body.model,
            TextGenerationInput(
                prompt=body.prompt, max_output_tokens=body.max_output_tokens
            ),
            DeliveryMode.STREAM if body.stream else DeliveryMode.SINGLE,
        )
        if body.stream:
            return EventStreamResponse(gateway.stream(inference))
        result = await cancel_on_disconnect(request, gateway.run(inference))
        if not isinstance(result.output, TextGenerationOutput):
            raise TypeError("Expected the output of a text generation")
        return TextGenerationResponse(
            text=result.output.text,
            finish_reason=result.output.finish_reason,
            usage=TokenUsage.of(result.usage),
        )

    return app


def create_app_from_environment() -> FastAPI:
    """Entry point for the server. Reads the file named by AEGIS_CONFIG."""
    configure_logging()
    path = os.environ.get(EnvVar.AEGIS_CONFIG, DEFAULT_CONFIG_PATH)
    return create_app(load_config(Path(path)))


def _list_models(config: GatewayConfig) -> ModelList:
    """Describe the routes without revealing their deployments."""
    capabilities = {d.id: d.capabilities for d in config.deployments}

    def operations(route: Route, mode: DeliveryMode) -> list[Operation]:
        return sorted(
            {
                capability.operation
                for id_ in route.deployments
                for capability in capabilities[id_]
                if capability.delivery_mode == mode
            }
        )

    return ModelList(
        models=[
            Model(
                id=alias,
                description=route.description,
                operations=operations(route, DeliveryMode.SINGLE),
                streaming_operations=operations(route, DeliveryMode.STREAM),
            )
            for alias, route in config.routes.items()
        ]
    )
