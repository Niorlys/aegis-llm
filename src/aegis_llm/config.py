"""Gateway configuration, validated once at startup."""

from collections import Counter
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aegis_llm.models import Deployment

# Time budget for a whole request, across every attempt.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
# Time limit for one attempt. Leaves room for a full second attempt.
DEFAULT_ATTEMPT_TIMEOUT_SECONDS = 25.0

if DEFAULT_ATTEMPT_TIMEOUT_SECONDS >= DEFAULT_REQUEST_TIMEOUT_SECONDS:
    raise ValueError("The default attempt timeout must be shorter than the request's.")

_TimeoutSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
_Route = Annotated[tuple[str, ...], Field(min_length=1)]


def _duplicates(ids: tuple[str, ...]) -> list[str]:
    return [id_ for id_, count in Counter(ids).items() if count > 1]


class GatewayConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    deployments: tuple[Deployment, ...] = Field(min_length=1)
    # Maps each public model alias to the IDs of its approved deployments.
    routes: dict[str, _Route] = Field(min_length=1)
    request_timeout_seconds: _TimeoutSeconds = DEFAULT_REQUEST_TIMEOUT_SECONDS
    attempt_timeout_seconds: _TimeoutSeconds = DEFAULT_ATTEMPT_TIMEOUT_SECONDS

    @model_validator(mode="after")
    def _check_timeouts(self) -> Self:
        if self.attempt_timeout_seconds >= self.request_timeout_seconds:
            raise ValueError(
                "attempt_timeout_seconds must be shorter than request_timeout_seconds"
            )
        return self

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        ids = tuple(deployment.id for deployment in self.deployments)
        if repeated := _duplicates(ids):
            raise ValueError(f"Duplicate deployment IDs: {repeated}")
        for alias, route in self.routes.items():
            if unknown := set(route) - set(ids):
                raise ValueError(
                    f"Route {alias!r} has unknown deployments: {sorted(unknown)}"
                )
            if repeated := _duplicates(route):
                raise ValueError(f"Route {alias!r} repeats deployments: {repeated}")
        return self
