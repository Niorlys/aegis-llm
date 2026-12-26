"""Turns failures into HTTP responses, and documents them in the OpenAPI schema."""

from collections.abc import Sequence
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from aegis_llm.api.schemas import ErrorBody, ErrorDetail, ErrorResponse
from aegis_llm.constants import ErrorKind
from aegis_llm.errors import MESSAGES, GatewayError
from aegis_llm.logs import log_crash
from aegis_llm.metrics import CRASHES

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


class CrashMiddleware:
    """Logs and answers unexpected exceptions, and lets none of them escape.

    An exception handler would not do: Starlette re-raises the exception afterwards,
    and the server then logs its message, which may hold private data.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        started = False

        async def watched_send(message: Message) -> None:
            nonlocal started
            started = True
            await send(message)

        try:
            await self._app(scope, receive, watched_send)
        except Exception as error:
            log_crash(error)
            CRASHES.inc()
            # Otherwise the server closes the connection of the unfinished response.
            if not started:
                await _respond(ErrorKind.INTERNAL)(scope, receive, send)
