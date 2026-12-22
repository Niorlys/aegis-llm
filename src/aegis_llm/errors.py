"""The error type that crosses component boundaries."""

from aegis_llm.constants import ErrorKind

# Clients see these messages, so they are fixed text that never quotes a prompt, a
# credential or a provider.
MESSAGES = {
    ErrorKind.INVALID_REQUEST: "The request is invalid.",
    ErrorKind.UNKNOWN_MODEL: "The requested model does not exist.",
    ErrorKind.UNSUPPORTED_CAPABILITY: (
        "The requested model does not support this operation."
    ),
    ErrorKind.TIMEOUT: "The provider took too long to respond.",
    ErrorKind.CONNECTION: "The provider could not be reached.",
    ErrorKind.UPSTREAM_UNAVAILABLE: "The provider is temporarily unavailable.",
    ErrorKind.RATE_LIMITED: "The provider is limiting requests.",
    ErrorKind.PROVIDER_AUTHENTICATION: (
        "The gateway's credentials were rejected by the provider."
    ),
    ErrorKind.MISCONFIGURED_DEPLOYMENT: "The gateway is misconfigured for this model.",
    ErrorKind.DEADLINE_EXCEEDED: "The request ran out of time.",
    ErrorKind.ALL_DEPLOYMENTS_FAILED: (
        "The requested model is temporarily unavailable. Try again later."
    ),
    ErrorKind.INTERNAL: "The gateway failed unexpectedly.",
}

if missing := set(ErrorKind) - MESSAGES.keys():
    raise ValueError(f"Error kinds without a message: {sorted(missing)}")


class GatewayError(Exception):
    """A normalized failure.

    Chain the original exception with `raise ... from` to keep it available for
    debugging.
    """

    def __init__(self, kind: ErrorKind) -> None:
        super().__init__(MESSAGES[kind])
        self.kind = kind
