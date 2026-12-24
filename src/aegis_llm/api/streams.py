"""Delivers results as server-sent events, and documents them in the OpenAPI schema."""

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, suppress
from enum import StrEnum
from http import HTTPStatus
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import Response
from fastapi.sse import format_sse_event
from pydantic import BaseModel
from starlette.types import Receive, Scope, Send

from aegis_llm.api.disconnects import cancel_on_disconnect
from aegis_llm.api.errors import error_response, log_failure
from aegis_llm.api.schemas import (
    ErrorResponse,
    TextDeltaData,
    TextEndData,
    TokenUsage,
)
from aegis_llm.constants import ErrorKind, FinishReason
from aegis_llm.errors import GatewayError
from aegis_llm.models import InferenceEvent, TextDelta, TextEnd

_MEDIA_TYPE = "text/event-stream"


class _EventName(StrEnum):
    """The type of a server-sent event. The values are part of the public API."""

    # The next piece of text
    DELTA = "delta"
    # The model stopped, for the reason given
    END = "end"
    # The answer was interrupted
    ERROR = "error"


_DATA_BY_EVENT: dict[_EventName, type[BaseModel]] = {
    _EventName.DELTA: TextDeltaData,
    _EventName.END: TextEndData,
    _EventName.ERROR: ErrorResponse,
}


class EventStreamResponse(Response):
    """Sends gateway events to the client as they arrive.

    Nothing is sent before the first event, so an earlier failure propagates and
    becomes an ordinary error response. A later one becomes the last event.

    The response opens and closes the stream itself, so the provider call cannot
    outlive it.
    """

    media_type = _MEDIA_TYPE

    def __init__(
        self, stream: AbstractAsyncContextManager[AsyncIterator[InferenceEvent]]
    ) -> None:
        # Ask proxies not to hold events back. The second header is for nginx.
        super().__init__(
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )
        # The length is unknown until the stream ends.
        del self.headers["content-length"]
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Raised only when the client has left, so there is nobody to answer.
        with suppress(HTTPException):
            await cancel_on_disconnect(Request(scope, receive), self._deliver(send))

    async def _deliver(self, send: Send) -> None:
        started = False
        try:
            async with self._stream as events:
                async for event in events:
                    if not started:
                        started = True
                        await send(
                            {
                                "type": "http.response.start",
                                "status": self.status_code,
                                "headers": self.raw_headers,
                            }
                        )
                    await _send_chunk(send, _encode(event))
        except GatewayError as error:
            if not started:
                raise
            log_failure(error)
            await _send_chunk(send, _encode_error(error.kind))
        await send({"type": "http.response.body", "body": b"", "more_body": False})


async def _send_chunk(send: Send, chunk: bytes) -> None:
    await send({"type": "http.response.body", "body": chunk, "more_body": True})


def _encode(event: InferenceEvent) -> bytes:
    match event:
        case TextDelta():
            return _format(_EventName.DELTA, TextDeltaData(text=event.text))
        case TextEnd():
            data = TextEndData(
                finish_reason=event.finish_reason,
                usage=TokenUsage.of(event.usage),
            )
            return _format(_EventName.END, data)


def _encode_error(kind: ErrorKind) -> bytes:
    return _format(_EventName.ERROR, error_response(kind))


def _format(name: _EventName, data: BaseModel) -> bytes:
    return format_sse_event(event=name, data_str=data.model_dump_json())


def stream_responses() -> dict[int | str, dict[str, Any]]:
    """Describe the stream, with examples, for a route that can also return JSON."""
    delta = _encode(TextDelta("Salt wind, "))
    complete = [
        delta,
        _encode(TextDelta("endless blue")),
        _encode(TextEnd(FinishReason.STOP)),
    ]
    interrupted = [delta, _encode_error(ErrorKind.CONNECTION)]
    return {
        HTTPStatus.OK.value: {
            "description": (
                "The complete answer as JSON or, if `stream` is true, server-sent"
                " events: any number of `delta` events, then exactly one `end` or"
                " `error`. Without `end`, treat the text as partial."
            ),
            "content": {
                _MEDIA_TYPE: {
                    # Describes one event. FastAPI documents its own streams this way.
                    "itemSchema": {
                        "oneOf": [
                            _event_schema(name, data)
                            for name, data in _DATA_BY_EVENT.items()
                        ]
                    },
                    "examples": {
                        "complete": {"value": b"".join(complete).decode()},
                        "interrupted": {"value": b"".join(interrupted).decode()},
                    },
                }
            },
        }
    }


def _event_schema(name: _EventName, data: type[BaseModel]) -> dict[str, Any]:
    schema = data.model_json_schema(ref_template="#/components/schemas/{model}")
    # The ordinary responses of the route already define the same components.
    schema.pop("$defs", None)
    return {
        "type": "object",
        "properties": {
            "event": {"type": "string", "const": name.value},
            "data": {
                "type": "string",
                "contentMediaType": "application/json",
                "contentSchema": schema,
            },
        },
        "required": ["event", "data"],
    }
