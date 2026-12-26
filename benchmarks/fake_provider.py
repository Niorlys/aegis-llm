"""A local stand-in for OpenAI that always takes the same time to answer."""

import asyncio
import json
from collections.abc import AsyncIterator
from time import perf_counter
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

PIECES = ["word "] * 20
# Before the answer or, in a stream, before the first piece of text.
THINKING_SECONDS = 0.1
SECONDS_BETWEEN_PIECES = 0.002

# Sleeping may end this late, and later on a quiet machine than on a busy one.
_SLEEP_ERROR_SECONDS = 0.003

app = FastAPI()


async def _wait_until(time: float) -> None:
    """Sleep most of the time, then watch the clock, which is exact."""
    await asyncio.sleep(time - perf_counter() - _SLEEP_ERROR_SECONDS)
    while perf_counter() < time:  # noqa: ASYNC110 - an event would be late too
        await asyncio.sleep(0)


def openai_response(status: str, text: str) -> dict[str, Any]:
    content = {"type": "output_text", "text": text, "annotations": []}
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [content],
    }
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "fake-model",
        "status": status,
        "output": [message],
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": len(PIECES),
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 10 + len(PIECES),
        },
    }


def _event(type_: str, number: int, **data: Any) -> str:
    body = {"type": type_, "sequence_number": number, **data}
    return f"event: {type_}\ndata: {json.dumps(body)}\n\n"


async def _events(started: float) -> AsyncIterator[str]:
    yield _event("response.created", 0, response=openai_response("in_progress", ""))
    first_text = started + THINKING_SECONDS
    for number, piece in enumerate(PIECES):
        await _wait_until(first_text + number * SECONDS_BETWEEN_PIECES)
        yield _event(
            "response.output_text.delta",
            number + 1,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            delta=piece,
            logprobs=[],
        )
    yield _event(
        "response.completed",
        len(PIECES) + 1,
        response=openai_response("completed", "".join(PIECES)),
    )


@app.post("/v1/responses")
async def respond(request: Request) -> Response:
    started = perf_counter()
    if (await request.json()).get("stream"):
        return StreamingResponse(_events(started), media_type="text/event-stream")
    await _wait_until(started + THINKING_SECONDS)
    return JSONResponse(openai_response("completed", "".join(PIECES)))
