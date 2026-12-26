"""Remembers whether a deployment has been failing, so that requests can skip it."""

import logging

from aegis_llm.logs import LogEvent, log_event
from aegis_llm.metrics import CIRCUIT_OPEN


class CircuitBreaker:
    """Pauses one deployment after repeated temporary failures.

    When the pause ends, one attempt at a time may try the deployment. Its success ends
    the outage, and its failure starts another pause.

    Every attempt gets a generation number, which grows with each pause. Outcomes from
    an older generation are ignored, because they describe the time before the pause.

    Times come from the running event loop's monotonic clock. The state is in memory,
    so each server process has its own.
    """

    def __init__(
        self, deployment_id: str, failure_threshold: int, pause_seconds: float
    ) -> None:
        self._deployment_id = deployment_id
        self._failure_threshold = failure_threshold
        self._pause_seconds = pause_seconds
        self._failures_in_a_row = 0
        self._generation = 0
        self._paused_until = 0.0
        # Whether an attempt is finding out if the deployment has recovered.
        self._trying = False
        self._open_gauge = CIRCUIT_OPEN.labels(deployment_id)
        self._open_gauge.set(0)

    def start(self, now: float) -> int | None:
        """Return the generation of a new attempt, or None if it must not start.

        Call `release` when the attempt ends, whatever its outcome.
        """
        if self._failures_in_a_row >= self._failure_threshold:
            if self._trying or now < self._paused_until:
                return None
            self._trying = True
        return self._generation

    def record_progress(self, generation: int) -> None:
        """End a trial early, because the deployment has started to answer.

        One more failure before the next success starts another pause.
        """
        if generation == self._generation and self._trying:
            self._end_trial()
            self._failures_in_a_row = self._failure_threshold - 1

    def record_success(self, generation: int) -> None:
        if generation == self._generation:
            if self._trying:
                self._end_trial()
            self._failures_in_a_row = 0

    def record_failure(self, generation: int, now: float) -> None:
        if generation != self._generation:
            return
        self._failures_in_a_row += 1
        if self._failures_in_a_row >= self._failure_threshold:
            self._trying = False
            self._generation += 1
            self._paused_until = now + self._pause_seconds
            self._open_gauge.set(1)
            log_event(
                LogEvent.CIRCUIT_OPENED,
                logging.WARNING,
                deployment=self._deployment_id,
            )

    def release(self, generation: int) -> None:
        """Let another attempt try, if this one was a trial without an outcome."""
        if generation == self._generation:
            self._trying = False

    def _end_trial(self) -> None:
        """Note that the deployment works again."""
        self._trying = False
        self._open_gauge.set(0)
        log_event(LogEvent.CIRCUIT_CLOSED, deployment=self._deployment_id)
