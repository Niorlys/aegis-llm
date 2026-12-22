"""Chooses which deployments may serve a request, and in what order."""

from aegis_llm.config import GatewayConfig
from aegis_llm.constants import ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.models import Deployment, InferenceRequest


class Router:
    def __init__(self, config: GatewayConfig) -> None:
        by_id = {deployment.id: deployment for deployment in config.deployments}
        # Sorting is stable, so the order within a route breaks priority ties.
        self._routes = {
            alias: tuple(sorted((by_id[id_] for id_ in ids), key=lambda d: d.priority))
            for alias, ids in config.routes.items()
        }

    def select(self, request: InferenceRequest) -> tuple[Deployment, ...]:
        """Return at least one compatible deployment, best first."""
        route = self._routes.get(request.model)
        if route is None:
            raise GatewayError(
                ErrorKind.UNKNOWN_MODEL, "The requested model is not configured."
            )
        required = request.required_capability
        candidates = tuple(d for d in route if required in d.capabilities)
        if not candidates:
            raise GatewayError(
                ErrorKind.UNSUPPORTED_CAPABILITY,
                "The requested model does not support this operation"
                " and delivery mode.",
            )
        return candidates
