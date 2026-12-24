"""Turns failures into HTTP responses, and documents them in the OpenAPI schema."""

import logging
from collections.abc import Sequence
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from aegis_llm.api.schemas import ErrorBody, ErrorDetail, ErrorResponse
from aegis_llm.constants import ErrorKind
from aegis_llm.errors import MESSAGES, GatewayError

_logger = logging.getLogger(__name__)

# Failures of a single attempt are absent, because the orchestrator turns them into
# ALL_DEPLOYMENTS_FAILED. Problems with the gateway's own credentials or settings are
# server errors: a 401 would wrongly blame the client.
_STATUS_BY_KIND = {
    ErrorKind.UNKNOWN_MODEL: HTTPStatus.NOT_FOUND,
    ErrorKind.INVALID_REQUEST: HTTPStatus.UNPROCESSABLE_CONTENT,
    ErrorKind.UNSUPPORTED_CAPABILITY: HTTPStatus.UNPROCESSABLE_CONTENT,
    ErrorKind.INTERNAL: HTTPStatus.INTERNAL_SERVER_ERROR,
    ErrorKind.PROVIDER_AUTHENTICATION: HTTPStatus.INTERNAL_SERVER_ERROR,
    ErrorKind.MISCONFIGURED_DEPLOYMENT: HTTPStatus.INTERNAL_SERVER_ERROR,
    ErrorKind.ALL_DEPLOYMENTS_FAILED: HTTPStatus.SERVICE_UNAVAILABLE,
    ErrorKind.DEADLINE_EXCEEDED: HTTPStatus.GATEWAY_TIMEOUT,
}
_EXAMPLE_DETAILS = {
    ErrorKind.INVALID_REQUEST: [ErrorDetail(field="prompt", message="Field required")]
}


def error_response(
    kind: ErrorKind, details: Sequence[ErrorDetail] = ()
) -> ErrorResponse:
    error = ErrorBody(code=kind, message=MESSAGES[kind], details=list(details))
    return ErrorResponse(error=error)


def log_failure(error: GatewayError) -> None:
    # Only the cause's type: its text may quote a prompt or a credential.
    cause = type(error.__cause__).__name__ if error.__cause__ else "none"
    _logger.error("Request failed: %s (cause: %s)", error.kind, cause)


def _body(kind: ErrorKind, details: Sequence[ErrorDetail] = ()) -> dict[str, Any]:
    return error_response(kind, details).model_dump(mode="json")


def _respond(kind: ErrorKind, details: Sequence[ErrorDetail] = ()) -> JSONResponse:
    return JSONResponse(_body(kind, details), _STATUS_BY_KIND[kind])


def error_responses() -> dict[int | str, dict[str, Any]]:
    """Describe every error, with a named example of each, for a route."""
    responses: dict[int | str, dict[str, Any]] = {}
    for kind, status in _STATUS_BY_KIND.items():
        response = responses.setdefault(
            status.value,
            {
                "model": ErrorResponse,
                "description": status.phrase,
                "content": {"application/json": {"examples": {}}},
            },
        )
        response["content"]["application/json"]["examples"][kind.value] = {
            "value": _body(kind, _EXAMPLE_DETAILS.get(kind, ()))
        }
    return responses


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    async def handle_gateway_error(_: Request, error: GatewayError) -> JSONResponse:
        if _STATUS_BY_KIND[error.kind].is_server_error:
            log_failure(error)
        return _respond(error.kind)

    @app.exception_handler(RequestValidationError)
    async def handle_invalid_request(
        _: Request, error: RequestValidationError
    ) -> JSONResponse:
        # Leaves out the rejected input, which Pydantic would otherwise echo.
        details = [
            ErrorDetail(
                field=".".join(p for p in problem["loc"][1:] if isinstance(p, str))
                or None,
                message=problem["msg"],
            )
            for problem in error.errors()
        ]
        return _respond(ErrorKind.INVALID_REQUEST, details)

    @app.exception_handler(HTTPException)
    async def handle_http_error(_: Request, error: HTTPException) -> JSONResponse:
        """Handle unknown paths, wrong methods and unreadable bodies."""
        status = error.status_code
        if status == HTTPStatus.BAD_REQUEST:
            # FastAPI's status for a body that is not text. Match malformed JSON.
            status = HTTPStatus.UNPROCESSABLE_CONTENT
        details = [ErrorDetail(field=None, message=error.detail)]
        return JSONResponse(
            _body(ErrorKind.INVALID_REQUEST, details), status, error.headers
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, error: Exception) -> JSONResponse:
        # Starlette re-raises the exception afterwards, so the server logs it.
        return _respond(ErrorKind.INTERNAL)
