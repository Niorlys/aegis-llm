"""Measures the delay that Aegis adds to a provider call. Makes no paid calls.

The same HTTP client calls a fake provider directly and through the gateway, in turns.
Client, gateway and provider are separate processes on this machine.
"""

import asyncio
import os
import socket
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from typing import Any

import httpx2

from fake_provider import PIECES

# Calls started per second, and how many to measure at each rate.
CALLS_BY_RATE = {10: 48, 50: 200, 200: 600}
# Direct and gateway calls alternate this often, so that both see the same noise.
ROUNDS = 4
STARTUP_SECONDS = 20
PROMPT = "Write a haiku about the sea."
TEXT = "".join(PIECES)

CONFIG = """
[routes.chat]
description = "Benchmark"
deployments = ["fake"]

[[deployments]]
id = "fake"
provider = "openai"
endpoint = "{url}/v1"
upstream_model = "fake-model"
credential = "OPENAI_API_KEY"
capabilities = [
  {{ operation = "text_generation", delivery_mode = "single" }},
  {{ operation = "text_generation", delivery_mode = "stream" }},
]
"""


@dataclass(frozen=True)
class Target:
    """Where to send a call, and how to recognise the parts of a streamed answer."""

    url: str
    body: dict[str, Any]
    delta: str
    end: str


@dataclass(frozen=True)
class Timing:
    total: float
    first_text: float


async def call_single(client: httpx2.AsyncClient, target: Target) -> Timing:
    started = perf_counter()
    response = await client.post(target.url, json=target.body)
    total = perf_counter() - started
    response.raise_for_status()
    if TEXT not in response.text:
        raise RuntimeError(f"Unexpected answer from {target.url}")
    return Timing(total, total)


async def call_stream(client: httpx2.AsyncClient, target: Target) -> Timing:
    started = perf_counter()
    first_text = 0.0
    names = []
    body = target.body | {"stream": True}
    async with client.stream("POST", target.url, json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith("event: "):
                names.append(line.removeprefix("event: "))
                if not first_text and names[-1] == target.delta:
                    first_text = perf_counter() - started
    total = perf_counter() - started
    if names.count(target.delta) != len(PIECES) or names[-1] != target.end:
        raise RuntimeError(f"Unexpected stream from {target.url}")
    return Timing(total, first_text)


async def measure(
    target: Target, *, stream: bool, rate: int, calls: int
) -> list[Timing]:
    """Start calls at an even rate, whether or not earlier ones have ended.

    Callers that wait for their answer would fall into step and queue in the client.
    """
    call = call_stream if stream else call_single
    limits = httpx2.Limits(max_connections=None, max_keepalive_connections=None)

    async def call_after(delay: float) -> Timing:
        await asyncio.sleep(delay)
        return await call(client, target)

    # Proxy settings of this machine must not affect the result.
    async with httpx2.AsyncClient(limits=limits, trust_env=False, timeout=30) as client:
        # Opens the connections, here and in the gateway. Not measured.
        await asyncio.gather(*(call(client, target) for _ in range(rate // 4)))
        return await asyncio.gather(*(call_after(n / rate) for n in range(calls)))


def row(name: str, rate: int, direct: list[float], gateway: list[float]) -> str:
    def p95(values: list[float]) -> float:
        return quantiles(values, n=20)[-1]

    cells = [
        f"{1000 * value:.1f}"
        for value in (
            median(direct),
            median(gateway),
            median(gateway) - median(direct),
            p95(gateway) - p95(direct),
        )
    ]
    return " | ".join(["", name, str(rate), *cells, ""]).strip()


async def compare(direct: Target, gateway: Target) -> None:
    print(
        "Milliseconds. Medians, except for the last column.\n\n"
        "| Measured | Calls per second | Direct | Aegis | Added | Added (p95) |\n"
        "| --- | --- | --- | --- | --- | --- |"
    )
    for rate, calls in CALLS_BY_RATE.items():
        for stream in (False, True):
            theirs: list[Timing] = []
            ours: list[Timing] = []
            for _ in range(ROUNDS):
                for target, timings in ((direct, theirs), (gateway, ours)):
                    timings += await measure(
                        target, stream=stream, rate=rate, calls=calls // ROUNDS
                    )
            name = "Whole stream" if stream else "Complete answer"
            if stream:
                first = [[t.first_text for t in side] for side in (theirs, ours)]
                print(row("First text of a stream", rate, *first))
            total = [[t.total for t in side] for side in (theirs, ours)]
            print(row(name, rate, *total), flush=True)


@contextmanager
def server(app: str, log: Path, *options: str, **env: str) -> Iterator[str]:
    """Run an app with Uvicorn on a free port, and yield its URL."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "uvicorn", app, "--port", str(port), *options]
    with log.open("w") as output:
        process = subprocess.Popen(
            command, env=os.environ | env, stdout=output, stderr=output
        )
        try:
            _wait_until_ready(process, port, log)
            yield f"http://127.0.0.1:{port}"
        finally:
            process.terminate()
            process.wait()


def _wait_until_ready(process: subprocess.Popen[bytes], port: int, log: Path) -> None:
    started = perf_counter()
    while process.poll() is None and perf_counter() - started < STARTUP_SECONDS:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
        except OSError:
            continue
        return
    raise RuntimeError(f"The server did not start:\n{log.read_text()}")


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        files = Path(folder)
        config = files / "aegis.toml"
        here = str(Path(__file__).parent)
        with server(
            "fake_provider:app", files / "provider.log", "--app-dir", here
        ) as provider_url:
            config.write_text(CONFIG.format(url=provider_url))
            with server(
                "aegis_llm.api.app:create_app_from_environment",
                files / "gateway.log",
                "--factory",
                AEGIS_CONFIG=str(config),
                # Not a real key. The configuration names only the fake provider.
                OPENAI_API_KEY="fake",
                NO_PROXY="127.0.0.1",
            ) as gateway_url:
                direct = Target(
                    f"{provider_url}/v1/responses",
                    {"model": "fake-model", "input": PROMPT, "store": False},
                    delta="response.output_text.delta",
                    end="response.completed",
                )
                gateway = Target(
                    f"{gateway_url}/v1/text-generations",
                    {"model": "chat", "prompt": PROMPT},
                    delta="delta",
                    end="end",
                )
                asyncio.run(compare(direct, gateway))


if __name__ == "__main__":
    main()
