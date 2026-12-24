"""A local HTTP server that stands in for a provider."""

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any


@dataclass
class Received:
    """One request as the provider saw it. Header names are lowercase."""

    path: str
    headers: dict[str, str]
    body: dict[str, Any]


@dataclass
class FakeUpstream:
    """Answers every request the same way, and records what it received."""

    url: str = ""
    status: int = HTTPStatus.OK
    body: dict[str, Any] = field(default_factory=dict)
    # Sent as server-sent events in place of `body`, if any.
    events: list[dict[str, Any]] = field(default_factory=list)
    # Close the connection without answering, or without finishing the events.
    drop: bool = False
    # Never answer, or never finish the events.
    hang: bool = False
    requests: list[Received] = field(default_factory=list)
    received: asyncio.Event = field(default_factory=asyncio.Event)
    client_left: asyncio.Event = field(default_factory=asyncio.Event)

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode().split("\r\n")
            headers = {
                name.lower(): value
                for name, value in (line.split(": ", 1) for line in head[1:] if line)
            }
            body = await reader.readexactly(int(headers["content-length"]))
            self.requests.append(
                Received(head[0].split(" ")[1], headers, json.loads(body))
            )
            self.received.set()
            if self.events:
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"content-type: text/event-stream\r\n"
                    b"transfer-encoding: chunked\r\n\r\n"
                )
                for event in self.events:
                    line = f"data: {json.dumps(event)}\n\n".encode()
                    writer.write(b"%x\r\n%s\r\n" % (len(line), line))
                await writer.drain()
            if self.hang:
                # Returns once the client closes the connection. Leaving with
                # unread data resets it instead.
                with contextlib.suppress(ConnectionError):
                    await reader.read()
                self.client_left.set()
            elif self.events and not self.drop:
                writer.write(b"0\r\n\r\n")
                await writer.drain()
            elif not self.drop:
                content = json.dumps(self.body).encode()
                writer.write(
                    f"HTTP/1.1 {int(self.status)} Fake\r\n"
                    "content-type: application/json\r\n"
                    f"content-length: {len(content)}\r\n"
                    "connection: close\r\n\r\n".encode()
                    + content
                )
                await writer.drain()
        finally:
            writer.close()


@asynccontextmanager
async def serve_proxy() -> AsyncIterator[tuple[str, list[str]]]:
    """Yield a proxy's URL and the hosts it was asked for. Refuses every tunnel."""
    hosts: list[str] = []

    async def refuse(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        # The first line looks like "CONNECT example.com:443 HTTP/1.1".
        target = (await reader.readuntil(b"\r\n\r\n")).decode().split(" ")[1]
        hosts.append(target.removesuffix(":443"))
        writer.close()

    server = await asyncio.start_server(refuse, "127.0.0.1", 0)
    host, port = server.sockets[0].getsockname()
    async with server:
        yield f"http://{host}:{port}", hosts


@asynccontextmanager
async def serve() -> AsyncIterator[FakeUpstream]:
    upstream = FakeUpstream()
    server = await asyncio.start_server(upstream._handle, "127.0.0.1", 0)
    host, port = server.sockets[0].getsockname()
    upstream.url = f"http://{host}:{port}"
    try:
        yield upstream
    finally:
        server.close()
        server.close_clients()
        await server.wait_closed()
