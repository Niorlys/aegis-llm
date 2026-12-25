"""Constants and fixed sets shared by more than one module."""

from enum import StrEnum


class EnvVar(StrEnum):
    """Environment variables that Aegis reads."""

    # Path of the configuration file
    AEGIS_CONFIG = "AEGIS_CONFIG"
    # API key for OpenAI deployments
    OPENAI_API_KEY = "OPENAI_API_KEY"
    # API key for Gemini deployments
    GEMINI_API_KEY = "GEMINI_API_KEY"


class ProviderKind(StrEnum):
    """Vendors that have, or will have, an adapter."""

    # OpenAI API
    OPENAI = "openai"
    # Google Gemini API
    GEMINI = "gemini"


class Operation(StrEnum):
    """What a client asks a model to do."""

    # Turn a text prompt into generated text
    TEXT_GENERATION = "text_generation"


class DeliveryMode(StrEnum):
    """How the client receives the output."""

    # One complete result
    SINGLE = "single"
    # Incremental events
    STREAM = "stream"


class FinishReason(StrEnum):
    """Why text generation ended."""

    # The model finished on its own
    STOP = "stop"
    # The output reached a token limit
    LENGTH = "length"
    # The model or provider declined for safety reasons
    REFUSAL = "refusal"


class ErrorKind(StrEnum):
    """Gateway error categories, independent of any vendor.

    The values are part of the public API, so do not rename them.
    """

    # The request is malformed or was rejected as invalid upstream
    INVALID_REQUEST = "invalid_request"
    # No route exists for the requested model alias
    UNKNOWN_MODEL = "unknown_model"
    # The route exists, but no deployment can satisfy the request
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    # One attempt used up its own time limit
    TIMEOUT = "timeout"
    # The provider could not be reached or dropped the connection
    CONNECTION = "connection"
    # The provider reported a temporary outage
    UPSTREAM_UNAVAILABLE = "upstream_unavailable"
    # The provider is throttling this deployment
    RATE_LIMITED = "rate_limited"
    # The provider rejected the deployment's credentials or permissions
    PROVIDER_AUTHENTICATION = "provider_authentication"
    # The deployment names a model or endpoint that the provider rejects
    MISCONFIGURED_DEPLOYMENT = "misconfigured_deployment"
    # The time budget for the whole request ran out
    DEADLINE_EXCEEDED = "deadline_exceeded"
    # Every eligible deployment failed
    ALL_DEPLOYMENTS_FAILED = "all_deployments_failed"
    # A defect in Aegis, such as an exception an adapter did not map
    INTERNAL = "internal"


# Failures of one deployment that may soon pass, and that another deployment may not
# share. They allow fallback and count toward pausing the deployment. Everything else
# stops routing.
TEMPORARY_ERRORS = frozenset(
    {
        ErrorKind.TIMEOUT,
        ErrorKind.CONNECTION,
        ErrorKind.UPSTREAM_UNAVAILABLE,
        ErrorKind.RATE_LIMITED,
    }
)
