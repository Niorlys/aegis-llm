"""Shows Aegis surviving an outage of its main provider. Makes no paid calls.

A fake OpenAI stops answering and later recovers, while a fake Gemini stays healthy.
Every step checks its own result, so the demo fails if Aegis behaves differently.
"""

import json
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import httpx2
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from fake_provider import openai_response
from servers import server

# Shorter than the defaults, to keep the demo short.
ATTEMPT_TIMEOUT_SECONDS = 1
FAILURES_UNTIL_PAUSE = 3
PAUSE_SECONDS = 3

CONFIG = f"""
attempt_timeout_seconds = {ATTEMPT_TIMEOUT_SECONDS}
ttft_timeout_seconds = {ATTEMPT_TIMEOUT_SECONDS}
circuit_failure_threshold = {FAILURES_UNTIL_PAUSE}
circuit_pause_seconds = {PAUSE_SECONDS}

[routes.chat]
description = "Outage demo"
deployments = ["openai", "gemini"]

[[deployments]]
id = "openai"
provider = "openai"
endpoint = "PROVIDER_URL/v1"
upstream_model = "fake-model"
credential = "OPENAI_API_KEY"
capabilities = [{{ operation = "text_generation", delivery_mode = "single" }}]
priority = 0

[[deployments]]
id = "gemini"
provider = "gemini"
endpoint = "PROVIDER_URL"
upstream_model = "fake-model"
credential = "GEMINI_API_KEY"
capabilities = [{{ operation = "text_generation", delivery_mode = "single" }}]
priority = 1
"""

DEPLOYMENTS = ("openai", "gemini")

# Plays both providers. Runs in a process of its own.
provider = FastAPI()
provider.state.openai_works = True


@provider.put("/openai-works")
async def switch_openai(request: Request) -> None:
    provider.state.openai_works = await request.json()


@provider.post("/v1/responses")
async def openai(request: Request) -> Response:
    await request.body()
    if not provider.state.openai_works:
        # Say nothing until the caller gives up.
        while (await request.receive())["type"] != "http.disconnect":
            pass
    return JSONResponse(openai_response("completed", "Hello from OpenAI"))


@provider.post("/v1/models/fake-model:generateContent")
async def gemini() -> Response:
    content = {"role": "model", "parts": [{"text": "Hello from Gemini"}]}
    return JSONResponse({"candidates": [{"content": content, "finishReason": "STOP"}]})


def _series(name: str, **labels: str) -> str:
    """Name one line of the metrics page, as the page writes it."""
    pairs = ",".join(f'{label}="{value}"' for label, value in labels.items())
    return f"{name}{{{pairs}}}"


class Demo:
    def __init__(self, provider_url: str, gateway_url: str, log: Path) -> None:
        self._provider_url = provider_url
        self._gateway_url = gateway_url
        self._log = log
        self._calls = 0
        # What the metrics page should show in the end.
        self._expected = Counter(
            {_series("aegis_circuit_open", deployment=id_): 0 for id_ in DEPLOYMENTS}
        )

    def run(self) -> None:
        print("\n1. Both providers work")
        self._call("OpenAI", openai="success")
        self._call("OpenAI", openai="success")

        print("\n2. OpenAI stops answering, so each call waits before falling back")
        self._switch_openai(works=False)
        for _ in range(FAILURES_UNTIL_PAUSE):
            self._call("Gemini", openai="timeout")

        print(f"\n3. After {FAILURES_UNTIL_PAUSE} failures, Aegis stops asking OpenAI")
        for _ in range(3):
            self._call("Gemini", openai="skipped")

        print(f"\n4. OpenAI recovers, and its {PAUSE_SECONDS}-second pause ends")
        self._switch_openai(works=True)
        sleep(PAUSE_SECONDS)
        self._call("OpenAI", openai="success")
        self._call("OpenAI", openai="success")

        print(f"\nAll {self._calls} calls were answered. The gateway's metrics agree:")
        self._check_metrics()

    def _switch_openai(self, *, works: bool) -> None:
        url = f"{self._provider_url}/openai-works"
        httpx2.put(url, json=works, trust_env=False).raise_for_status()

    def _call(self, answered_by: str, *, openai: str) -> None:
        """Ask for text. Check who answered, and what became of the OpenAI attempt."""
        started = perf_counter()
        response = httpx2.post(
            f"{self._gateway_url}/v1/text-generations",
            json={"model": "chat", "prompt": "Say hello."},
            trust_env=False,
        )
        seconds = perf_counter() - started
        response.raise_for_status()
        text = response.json()["text"]
        outcome = self._openai_outcome(response.headers["X-Request-ID"])
        self._calls += 1
        print(f"   Call {self._calls:2}: {seconds:.2f} s  {text}  (OpenAI: {outcome})")
        if (text, outcome) != (f"Hello from {answered_by}", openai):
            raise RuntimeError(f"Expected {answered_by}, with OpenAI: {openai}")
        self._expect(openai, fell_back=answered_by == "Gemini")

    def _expect(self, openai: str, *, fell_back: bool) -> None:
        attempts = "aegis_attempt_duration_seconds_count"
        if openai == "skipped":
            series = _series("aegis_attempts_skipped_total", deployment="openai")
        else:
            series = _series(attempts, deployment="openai", outcome=openai)
        self._expected[series] += 1
        if fell_back:
            backup = _series(attempts, deployment="gemini", outcome="success")
            self._expected[backup] += 1
            self._expected[_series("aegis_fallbacks_total", model="chat")] += 1

    def _openai_outcome(self, request_id: str) -> str:
        """Look the request up in the gateway's log, as an operator would."""
        for line in self._log.read_text().splitlines():
            # Uvicorn's own lines are not JSON.
            entry: dict[str, Any] = json.loads(line) if line.startswith("{") else {}
            if (entry.get("request_id"), entry.get("deployment")) == (
                request_id,
                "openai",
            ):
                if entry["event"] == "attempt":
                    return str(entry["outcome"])
                if entry["event"] == "attempt_skipped":
                    return "skipped"
        raise RuntimeError("The log does not mention OpenAI")

    def _check_metrics(self) -> None:
        response = httpx2.get(f"{self._gateway_url}/metrics", trust_env=False)
        response.raise_for_status()
        names = tuple({series.split("{")[0] for series in self._expected})
        shown = [line for line in response.text.splitlines() if line.startswith(names)]
        for line in shown:
            print(f"   {line}")
        expected = [f"{series} {count:.1f}" for series, count in self._expected.items()]
        if sorted(shown) != sorted(expected):
            raise RuntimeError(f"Expected these metrics: {sorted(expected)}")


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        files = Path(folder)
        config = files / "aegis.toml"
        log = files / "gateway.log"
        with server("outage_demo:provider", files / "provider.log") as provider_url:
            config.write_text(CONFIG.replace("PROVIDER_URL", provider_url))
            with server(
                "aegis_llm.api.app:create_app_from_environment",
                log,
                "--factory",
                AEGIS_CONFIG=str(config),
                # Not real keys. The configuration names only the fake providers.
                OPENAI_API_KEY="fake",
                GEMINI_API_KEY="fake",
            ) as gateway_url:
                Demo(provider_url, gateway_url, log).run()


if __name__ == "__main__":
    main()
