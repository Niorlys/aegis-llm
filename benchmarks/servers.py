"""Starts the gateway and fake providers as separate local processes."""

import os
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

STARTUP_SECONDS = 20


@contextmanager
def server(app: str, log: Path, *options: str, **env: str) -> Iterator[str]:
    """Run an app with Uvicorn on a free port, and yield its URL."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    here = str(Path(__file__).parent)
    command = [sys.executable, "-m", "uvicorn", app, "--port", str(port)]
    # The state of a server lives in its process, so there must be only one. Without
    # this option, the variable WEB_CONCURRENCY could start more.
    command += ["--workers", "1", "--app-dir", here, *options]
    # Proxy settings of this machine must not affect local calls.
    env = {**os.environ, "NO_PROXY": "127.0.0.1", **env}
    with log.open("w") as output:
        process = subprocess.Popen(command, env=env, stdout=output, stderr=output)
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
