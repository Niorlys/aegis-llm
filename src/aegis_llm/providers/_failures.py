"""Maps upstream failures that look alike across vendors to gateway errors."""

from http import HTTPStatus

from aegis_llm.constants import ErrorKind
from aegis_llm.errors import GatewayError

# Safe to show to clients: fixed text, never taken from the provider.
_MESSAGES = {
    ErrorKind.INVALID_REQUEST: "The provider rejected the request as invalid.",
    ErrorKind.TIMEOUT: "The provider took too long to respond.",
    ErrorKind.CONNECTION: "The provider could not be reached.",
    ErrorKind.UPSTREAM_UNAVAILABLE: "The provider is temporarily unavailable.",
    ErrorKind.RATE_LIMITED: "The provider is limiting requests.",
    ErrorKind.AUTHENTICATION: "The gateway's provider credentials were rejected.",
    ErrorKind.MISCONFIGURED_DEPLOYMENT: "The gateway's deployment is misconfigured.",
    ErrorKind.INTERNAL: "The gateway failed unexpectedly.",
}

_KIND_BY_STATUS: dict[int, ErrorKind] = {
    HTTPStatus.BAD_REQUEST: ErrorKind.INVALID_REQUEST,
    HTTPStatus.UNAUTHORIZED: ErrorKind.AUTHENTICATION,
    HTTPStatus.FORBIDDEN: ErrorKind.AUTHENTICATION,
    HTTPStatus.NOT_FOUND: ErrorKind.MISCONFIGURED_DEPLOYMENT,
    HTTPStatus.REQUEST_TIMEOUT: ErrorKind.TIMEOUT,
    HTTPStatus.CONFLICT: ErrorKind.UPSTREAM_UNAVAILABLE,
    HTTPStatus.CONTENT_TOO_LARGE: ErrorKind.INVALID_REQUEST,
    HTTPStatus.UNPROCESSABLE_CONTENT: ErrorKind.INVALID_REQUEST,
    HTTPStatus.TOO_MANY_REQUESTS: ErrorKind.RATE_LIMITED,
}


def provider_failure(kind: ErrorKind) -> GatewayError:
    return GatewayError(kind, _MESSAGES[kind])


def kind_for_status(status: int) -> ErrorKind:
    if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        return ErrorKind.UPSTREAM_UNAVAILABLE
    return _KIND_BY_STATUS.get(status, ErrorKind.INTERNAL)
