"""Maps upstream HTTP statuses, which mean the same for every vendor."""

from http import HTTPStatus

from aegis_llm.constants import ErrorKind

_KIND_BY_STATUS: dict[int, ErrorKind] = {
    HTTPStatus.BAD_REQUEST: ErrorKind.INVALID_REQUEST,
    HTTPStatus.UNAUTHORIZED: ErrorKind.PROVIDER_AUTHENTICATION,
    HTTPStatus.FORBIDDEN: ErrorKind.PROVIDER_AUTHENTICATION,
    HTTPStatus.NOT_FOUND: ErrorKind.MISCONFIGURED_DEPLOYMENT,
    HTTPStatus.REQUEST_TIMEOUT: ErrorKind.TIMEOUT,
    HTTPStatus.CONFLICT: ErrorKind.UPSTREAM_UNAVAILABLE,
    HTTPStatus.CONTENT_TOO_LARGE: ErrorKind.INVALID_REQUEST,
    HTTPStatus.UNPROCESSABLE_CONTENT: ErrorKind.INVALID_REQUEST,
    HTTPStatus.TOO_MANY_REQUESTS: ErrorKind.RATE_LIMITED,
}


def kind_for_status(status: int) -> ErrorKind:
    if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        return ErrorKind.UPSTREAM_UNAVAILABLE
    return _KIND_BY_STATUS.get(status, ErrorKind.INTERNAL)
