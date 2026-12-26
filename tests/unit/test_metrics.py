"""What the metrics page counts and times."""

import asyncio
import threading
from collections.abc import Iterator
from contextlib import suppress

import httpx2
import pytest
from fastapi import FastAPI
from prometheus_client import REGISTRY

from aegis_llm import metrics
from aegis_llm.api.app import create_app, get_gateway
from aegis_llm.constants import DeliveryMode, ErrorKind, FinishReason
from aegis_llm.errors import GatewayError
from aegis_llm.models import Deployment, InferenceRequest, TextDelta, TextEnd
from aegis_llm.orchestrator import Orchestrator
from fakes import (
    CIRCUIT_FAILURE_THRESHOLD,
    CIRCUIT_PAUSE_SECONDS,
    MODEL,
    REQUEST,
    TEXT_STREAM,
    FakeProvider,
    FakeStreamProvider,
    config,
    deployment,
    failure,
    gateway,
    gateway_of,
    result,
)

REQUEST_LABELS = {
    "model": MODEL,
    "operation": "text_generation",
    "delivery_mode": "single",
}
BACKUP_SECONDS = 2
STREAM_REQUEST = InferenceRequest(MODEL, REQUEST.input, DeliveryMode.STREAM)


@pytest.fixture(autouse=True)
def fresh_metrics() -> Iterator[None]:
    """Forget what other tests recorded, because metrics belong to the process."""
    for metric in (
        metrics.REQUESTS.duration,
        metrics.REQUESTS.ttft,
        metrics.ATTEMPTS.duration,
        metrics.ATTEMPTS.ttft,
        metrics.ATTEMPTS_SKIPPED,
        metrics.FALLBACKS,
        metrics.CIRCUIT_OPEN,
    ):
        metric.clear()
    yield


def value(name: str, **labels: str) -> float | None:
    return REGISTRY.get_sample_value(name, labels)


async def test_counts_and_times_a_fallback() -> None:
    subject = gateway_of(
        FakeProvider(failure(ErrorKind.RATE_LIMITED), delay_seconds=1),
        FakeProvider(result("Hi"), delay_seconds=BACKUP_SECONDS),
    )

    await subject.run(REQUEST)

    attempts = "aegis_attempt_duration_seconds_sum"
    assert value(attempts, deployment="d0", outcome="rate_limited") == 1
    assert value(attempts, deployment="d1", outcome="success") == BACKUP_SECONDS
    request = REQUEST_LABELS | {"outcome": "success"}
    assert value("aegis_request_duration_seconds_count", **request) == 1
    assert value("aegis_request_duration_seconds_sum", **request) == 1 + BACKUP_SECONDS
    assert value("aegis_fallbacks_total", model=MODEL) == 1


async def test_counts_no_fallback_without_an_answer_from_a_backup() -> None:
    await gateway_of(FakeProvider(result("Hi"))).run(REQUEST)
    broken = FakeProvider(failure(ErrorKind.CONNECTION))
    with pytest.raises(GatewayError):
        await gateway_of(broken, broken).run(REQUEST)

    assert value("aegis_fallbacks_total", model=MODEL) is None


async def test_times_the_first_text_of_a_stream() -> None:
    def stream_deployment(id_: str) -> Deployment:
        return deployment(id_, capabilities=[TEXT_STREAM])

    subject = gateway(
        (stream_deployment("d0"), FakeStreamProvider(failure(ErrorKind.CONNECTION))),
        (
            stream_deployment("d1"),
            FakeStreamProvider(1, TextDelta("H"), 2, TextEnd(FinishReason.STOP)),
        ),
    )
    async with subject.stream(STREAM_REQUEST) as events:
        [event async for event in events]

    labels = REQUEST_LABELS | {"delivery_mode": "stream"}
    assert value("aegis_request_ttft_seconds_sum", **labels) == 1
    assert value("aegis_attempt_ttft_seconds_sum", deployment="d1") == 1
    # An attempt without any text must not count as an instant one.
    assert value("aegis_attempt_ttft_seconds_count", deployment="d0") is None
    assert value("aegis_fallbacks_total", model=MODEL) == 1


@pytest.mark.parametrize(
    ("last", "fallbacks"),
    [(TextEnd(FinishReason.STOP), 1), (failure(ErrorKind.CONNECTION), None)],
)
async def test_counts_a_streamed_fallback_only_if_the_backup_finishes(
    last: TextEnd | GatewayError, fallbacks: int | None
) -> None:
    first, backup = (
        deployment(id_, capabilities=[TEXT_STREAM]) for id_ in ("d0", "d1")
    )
    subject = gateway(
        (first, FakeStreamProvider(failure(ErrorKind.CONNECTION))),
        (backup, FakeStreamProvider(TextDelta("H"), last)),
    )
    with suppress(GatewayError):
        async with subject.stream(STREAM_REQUEST) as events:
            async for event in events:
                if isinstance(event, TextEnd):
                    # The answer is complete, even if the consumer stops here.
                    break

    assert value("aegis_fallbacks_total", model=MODEL) == fallbacks


async def test_shows_whether_a_circuit_is_open() -> None:
    broken = FakeProvider(failure(ErrorKind.CONNECTION))
    subject = gateway_of(broken, FakeProvider(result("Hi")))
    # Present from the start, so that a missing value always means a problem.
    assert value("aegis_circuit_open", deployment="d0") == 0

    for _ in range(CIRCUIT_FAILURE_THRESHOLD + 1):
        await subject.run(REQUEST)
    assert value("aegis_circuit_open", deployment="d0") == 1
    assert value("aegis_attempts_skipped_total", deployment="d0") == 1

    broken._outcome = result("Hi")
    await asyncio.sleep(CIRCUIT_PAUSE_SECONDS)
    await subject.run(REQUEST)
    assert value("aegis_circuit_open", deployment="d0") == 0


async def visit(app: FastAPI, *models: str) -> httpx2.Response:
    """Ask each model for text, then open the metrics page."""
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        for model in models:
            await client.post(
                "/v1/text-generations", json={"model": model, "prompt": "s3cret prompt"}
            )
        return await client.get("/metrics")


# The next two tests use a real event loop. Virtual time cannot wait for a thread.
def test_serves_the_metrics_without_client_text() -> None:
    app = create_app(config(deployment("d0")))
    subject = gateway_of(FakeProvider(result("s3cret answer")))

    async def fake_gateway() -> Orchestrator:
        return subject

    app.dependency_overrides[get_gateway] = fake_gateway

    response = asyncio.run(visit(app, MODEL, "s3cret model"))

    assert response.headers["content-type"].startswith("text/plain")
    assert 'outcome="success"' in response.text
    assert 'outcome="unknown_model"' in response.text
    assert "s3cret" not in response.text


def test_builds_the_page_without_blocking_other_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    threads: list[int] = []

    def generate() -> bytes:
        threads.append(threading.get_ident())
        return b""

    monkeypatch.setattr("aegis_llm.api.app.generate_latest", generate)

    asyncio.run(visit(create_app(config(deployment("d0")))))

    [thread] = threads
    assert thread != threading.get_ident()


async def test_counts_crashes() -> None:
    app = create_app(config(deployment("d0")))

    async def broken() -> None:
        raise RuntimeError

    app.dependency_overrides[get_gateway] = broken
    before = value("aegis_crashes_total")
    assert before is not None
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        await client.post(
            "/v1/text-generations", json={"model": MODEL, "prompt": "Hello"}
        )

    assert value("aegis_crashes_total") == before + 1
