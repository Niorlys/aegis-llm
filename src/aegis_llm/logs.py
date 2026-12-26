"""Structured logs: one JSON object per line, for every request and attempt.

Never log a prompt, an answer, a credential or a provider's message. Exceptions may
quote them, so log only their type.
"""

import asyncio
import json
import logging
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from enum import StrEnum

from aegis_llm.constants import ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.metrics import Timings
from aegis_llm.models import InferenceEvent, TextEnd

_logger = logging.getLogger("aegis_llm")

# Set by the HTTP API. None when the gateway is used without it.
request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

# The attribute of a log record that holds its fields.
_FIELDS = "aegis_fields"
_MILLISECOND_DIGITS = 3

# The client caused these, so they need no attention from an operator.
_CLIENT_ERRORS = frozenset(
    {
        ErrorKind.INVALID_REQUEST,
        ErrorKind.UNKNOWN_MODEL,
        ErrorKind.UNSUPPORTED_CAPABILITY,
    }
)


class LogEvent(StrEnum):
    """What a log line describes."""

    # A request ended, after any number of attempts
    REQUEST = "request"
    # A call to one deployment ended
    ATTEMPT = "attempt"
    # A deployment was not called, because it is paused
    ATTEMPT_SKIPPED = "attempt_skipped"
    # A deployment was paused after repeated failures
    CIRCUIT_OPENED = "circuit_opened"
    # A paused deployment answered again
    CIRCUIT_CLOSED = "circuit_closed"
    # The HTTP API failed outside the gateway, which is a defect
    CRASH = "crash"


class _Outcome(StrEnum):
    """How a request or attempt ended, if not with an `ErrorKind`."""

    # With a complete answer
    SUCCESS = "success"
    # Nobody was waiting for it anymore
    ABANDONED = "abandoned"


class Measurement:
    """Follows one request or attempt until it ends."""

    def __init__(self) -> None:
        self._clock = asyncio.get_running_loop().time
        self._started = self._clock()
        self._first_text: float | None = None
        self._ended: float | None = None
        self.outcome: _Outcome | ErrorKind = _Outcome.ABANDONED

    def observe(self, event: InferenceEvent) -> None:
        """Note a stream's event. Call it before passing the event on."""
        if isinstance(event, TextEnd):
            self.succeed()
        elif self._first_text is None:
            self._first_text = self._clock()

    def succeed(self) -> None:
        self.end(_Outcome.SUCCESS)

    def end(self, outcome: _Outcome | ErrorKind) -> None:
        self.outcome = outcome
        self._ended = self._clock()

    @property
    def duration_seconds(self) -> float:
        return self._since_start(self._clock() if self._ended is None else self._ended)

    @property
    def ttft_seconds(self) -> float | None:
        if self._first_text is None:
            return None
        return self._since_start(self._first_text)

    def _since_start(self, time: float) -> float:
        return round(time - self._started, _MILLISECOND_DIGITS)


@contextmanager
def measured(
    event: LogEvent, failure_level: int, timings: Timings, **fields: str | None
) -> Iterator[Measurement]:
    """Log how the block ended, and add it to `timings`, which has the same fields.

    The block itself reports success.
    """
    measurement = Measurement()
    cause: str | None = None
    try:
        yield measurement
    except GatewayError as error:
        measurement.end(error.kind)
        # Attempts log their own causes, so do not repeat them for the request.
        if error.__cause__ and not isinstance(error.__cause__, GatewayError):
            cause = type(error.__cause__).__name__
        raise
    finally:
        outcome = measurement.outcome
        failed = isinstance(outcome, ErrorKind) and outcome not in _CLIENT_ERRORS
        duration_seconds = measurement.duration_seconds
        ttft_seconds = measurement.ttft_seconds
        log_event(
            event,
            failure_level if failed else logging.INFO,
            **fields,
            outcome=outcome,
            cause=cause,
            duration_seconds=duration_seconds,
            ttft_seconds=ttft_seconds,
        )
        timings.record(fields, outcome, duration_seconds, ttft_seconds)


def log_event(
    event: LogEvent, level: int = logging.INFO, **fields: str | float | None
) -> None:
    fields = {"request_id": request_id.get(), **fields}
    _logger.log(level, event, extra={_FIELDS: fields})


def log_crash(error: Exception) -> None:
    """Log what failed and where, but not the message."""
    locations = [
        f"{module}:{line}"
        for frame, line in traceback.walk_tb(error.__traceback__)
        if (module := frame.f_globals.get("__name__", "")).startswith("aegis_llm.")
    ]
    log_event(
        LogEvent.CRASH,
        logging.ERROR,
        cause=type(error).__name__,
        # The innermost line of our own code, since libraries are rarely at fault.
        location=locations[-1] if locations else None,
    )


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
                "level": record.levelname,
                "event": record.getMessage(),
                **getattr(record, _FIELDS, {}),
            }
        )


def configure_logging() -> None:
    """Write the gateway's logs to standard error. Safe to call repeatedly."""
    if not _logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
