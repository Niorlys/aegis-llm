"""The error type that crosses component boundaries."""

from aegis_llm.constants import ErrorKind


class GatewayError(Exception):
    """A normalized failure.

    Clients may see `message`, so it must never contain credentials, prompts,
    generated text or raw provider responses. Chain the original exception with
    `raise ... from` to keep it available for debugging.
    """

    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
