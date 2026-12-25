"""Gateway configuration, validated once at startup."""

import tomllib
from collections import Counter
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aegis_llm.models import Deployment

# Relative to the working directory.
DEFAULT_CONFIG_PATH = "aegis.toml"
# Time budget for a whole request, across every attempt.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
# Time limit for one attempt. Leaves room for a full second attempt.
DEFAULT_ATTEMPT_TIMEOUT_SECONDS = 25.0
# Time to first token: how long a stream may take to produce its first text. Models
# that reason first can need most of it.
DEFAULT_TTFT_TIMEOUT_SECONDS = 20.0
# How many temporary failures in a row pause a deployment, and for how long.
DEFAULT_CIRCUIT_FAILURE_THRESHOLD = 5
DEFAULT_CIRCUIT_PAUSE_SECONDS = 30.0

if DEFAULT_ATTEMPT_TIMEOUT_SECONDS >= DEFAULT_REQUEST_TIMEOUT_SECONDS:
    raise ValueError("The default attempt timeout must be shorter than the request's.")
if DEFAULT_TTFT_TIMEOUT_SECONDS > DEFAULT_ATTEMPT_TIMEOUT_SECONDS:
    raise ValueError("The default TTFT timeout must fit within an attempt.")

_Seconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]


def _duplicates(ids: tuple[str, ...]) -> list[str]:
    return [id_ for id_, count in Counter(ids).items() if count > 1]


class Route(BaseModel):
    """What a public model alias means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Clients see this when they list the models.
    description: str = Field(min_length=1)
    # IDs of the deployments approved to serve the alias.
    deployments: tuple[str, ...] = Field(min_length=1)


class GatewayConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    deployments: tuple[Deployment, ...] = Field(min_length=1)
    # Keyed by public model alias.
    routes: dict[str, Route] = Field(min_length=1)
    request_timeout_seconds: _Seconds = DEFAULT_REQUEST_TIMEOUT_SECONDS
    attempt_timeout_seconds: _Seconds = DEFAULT_ATTEMPT_TIMEOUT_SECONDS
    # Replaces the attempt timeout for streams. Once text has arrived, only the
    # request timeout applies.
    ttft_timeout_seconds: _Seconds = DEFAULT_TTFT_TIMEOUT_SECONDS
    circuit_failure_threshold: int = Field(
        default=DEFAULT_CIRCUIT_FAILURE_THRESHOLD, ge=1
    )
    circuit_pause_seconds: _Seconds = DEFAULT_CIRCUIT_PAUSE_SECONDS

    @model_validator(mode="after")
    def _check_timeouts(self) -> Self:
        if self.attempt_timeout_seconds >= self.request_timeout_seconds:
            raise ValueError(
                "attempt_timeout_seconds must be shorter than request_timeout_seconds"
            )
        if self.ttft_timeout_seconds > self.attempt_timeout_seconds:
            raise ValueError(
                "ttft_timeout_seconds must not exceed attempt_timeout_seconds"
            )
        return self

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        ids = tuple(deployment.id for deployment in self.deployments)
        if repeated := _duplicates(ids):
            raise ValueError(f"Duplicate deployment IDs: {repeated}")
        for alias, route in self.routes.items():
            if unknown := set(route.deployments) - set(ids):
                raise ValueError(
                    f"Route {alias!r} has unknown deployments: {sorted(unknown)}"
                )
            if repeated := _duplicates(route.deployments):
                raise ValueError(f"Route {alias!r} repeats deployments: {repeated}")
        return self


def load_config(path: Path) -> GatewayConfig:
    """Read and validate a TOML configuration file."""
    return GatewayConfig.model_validate(tomllib.loads(path.read_text("utf-8")))
