"""Stops work that nobody is waiting for."""

import asyncio
from collections.abc import Coroutine
from typing import Any

from fastapi import HTTPException, Request

# Nobody receives this status. It follows a convention from nginx.
_CLIENT_CLOSED_REQUEST = 499


async def cancel_on_disconnect[T](request: Request, work: Coroutine[Any, Any, T]) -> T:
    """Return the result of `work`, but cancel it if the client leaves first.

    The request body must have been read already.
    """
    working = asyncio.create_task(work)
    watching = asyncio.create_task(_wait_for_disconnect(request))
    try:
        await asyncio.wait({working, watching}, return_when=asyncio.FIRST_COMPLETED)
        if working.done():
            return working.result()
        raise HTTPException(_CLIENT_CLOSED_REQUEST)
    finally:
        # Also reached when the server cancels this request.
        working.cancel()
        watching.cancel()
        await asyncio.gather(working, watching, return_exceptions=True)


async def _wait_for_disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
