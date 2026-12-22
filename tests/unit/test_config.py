from typing import Any

import pytest
from pydantic import ValidationError

from aegis_llm.config import GatewayConfig
from aegis_llm.models import (
    MAX_OUTPUT_TOKENS,
    MAX_PROMPT_CHARACTERS,
    MIN_OUTPUT_TOKENS,
    TextGenerationInput,
)
from fakes import TEXT


def raw_config() -> dict[str, Any]:
    """Configuration as it would look after parsing a file."""
    return {
        "deployments": [
            {
                "id": "primary",
                "provider": "openai",
                "upstream_model": "fake-model",
                "credential": "OPENAI_API_KEY",
                "capabilities": [
                    {"operation": "text_generation", "delivery_mode": "single"}
                ],
            }
        ],
        "routes": {"chat": ["primary"]},
    }


def test_parses_plain_data() -> None:
    settings = GatewayConfig.model_validate(raw_config())

    assert settings.deployments[0].capabilities == {TEXT}
    assert settings.attempt_timeout_seconds < settings.request_timeout_seconds


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"routes": {"chat": ["missing"]}}, "unknown deployments"),
        ({"routes": {"chat": ["primary", "primary"]}}, "repeats deployments"),
        ({"routes": {"chat": []}}, "at least 1 item"),
        ({"deployments": raw_config()["deployments"] * 2}, "Duplicate deployment IDs"),
        (
            {"attempt_timeout_seconds": 5, "request_timeout_seconds": 5},
            "must be shorter",
        ),
        ({"attempt_timeout_seconds": 0}, "greater than 0"),
        ({"request_timeout_seconds": float("inf")}, "finite number"),
        ({"unknown_setting": True}, "Extra inputs are not permitted"),
    ],
)
def test_rejects_invalid_settings(override: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        GatewayConfig.model_validate(raw_config() | override)


@pytest.mark.parametrize(
    "options",
    [
        {"prompt": ""},
        {"prompt": "x" * (MAX_PROMPT_CHARACTERS + 1)},
        {"prompt": "Hi", "max_output_tokens": MIN_OUTPUT_TOKENS - 1},
        {"prompt": "Hi", "max_output_tokens": MAX_OUTPUT_TOKENS + 1},
        {"prompt": "Hi", "tools": []},
    ],
    ids=["empty", "long prompt", "low output", "high output", "unknown option"],
)
def test_text_input_rejects_values_outside_its_limits(
    options: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        TextGenerationInput.model_validate(options)
