"""Metrics in the Prometheus format: the measurements in the logs, added up.

Every combination of label values is stored separately, so labels must come from small,
fixed sets. Never use text from a client or provider.

The metrics belong to the process, not to one gateway.
"""

from dataclasses import dataclass

from prometheus_client import Counter, Gauge, Histogram

# Upper limits in seconds. They reach past the default time limit of a request.
_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 45, 60, 120)


@dataclass(frozen=True)
class Timings:
    """How long requests or attempts took. Each histogram also counts them."""

    duration: Histogram
    ttft: Histogram

    def record(
        self,
        labels: dict[str, str | None],
        outcome: str,
        duration_seconds: float,
        ttft_seconds: float | None,
    ) -> None:
        # Prometheus treats an empty label like a missing one.
        known = {name: value or "" for name, value in labels.items()}
        self.duration.labels(**known, outcome=outcome).observe(duration_seconds)
        if ttft_seconds is not None:
            self.ttft.labels(**known).observe(ttft_seconds)


def _timings(subject: str, labels: tuple[str, ...]) -> Timings:
    return Timings(
        Histogram(
            f"aegis_{subject}_duration_seconds",
            f"Time until the {subject} ended, by outcome.",
            (*labels, "outcome"),
            buckets=_BUCKETS,
        ),
        Histogram(
            f"aegis_{subject}_ttft_seconds",
            f"Time until the first text of a streamed {subject}.",
            labels,
            buckets=_BUCKETS,
        ),
    )


REQUESTS = _timings("request", ("model", "operation", "delivery_mode"))
ATTEMPTS = _timings("attempt", ("deployment",))
ATTEMPTS_SKIPPED = Counter(
    "aegis_attempts_skipped",
    "Attempts not made, because the deployment's circuit was open.",
    ("deployment",),
)
FALLBACKS = Counter(
    "aegis_fallbacks",
    "Requests completely answered by a backup, after an earlier deployment failed.",
    ("model",),
)
CIRCUIT_OPEN = Gauge(
    "aegis_circuit_open",
    "1 from the moment a deployment is paused until it answers again, otherwise 0.",
    ("deployment",),
)
CRASHES = Counter("aegis_crashes", "Failures of the HTTP API itself.")
