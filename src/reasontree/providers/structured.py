"""Provider-neutral structured-output contract and compatibility helpers."""

from __future__ import annotations

from typing import Any

CANDIDATE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "state": {"type": "object"},
                    "action": {"type": "string"},
                    "summary": {"type": "string"},
                    "score": {"type": "number"},
                    "is_solution": {"type": "boolean"},
                },
                "required": ["state", "action", "summary", "score", "is_solution"],
            },
        }
    },
    "required": ["candidates"],
}


def schema_supported_mode(mode: str, *, supports_schema: bool | None, supports_json: bool | None) -> str:
    """Resolve a structured-output mode without upgrading unknown capabilities."""
    if mode not in {"auto", "schema", "json", "prompt"}:
        raise ValueError("structured_output must be auto, schema, json, or prompt")
    if mode != "auto":
        return mode
    if supports_schema is True:
        return "schema"
    if supports_json is True:
        return "json"
    return "prompt"


def is_format_rejection(status_code: int | None, body: str) -> bool:
    """Recognize explicit output-format/schema rejections only (never auth/rate failures)."""
    if status_code not in {400, 422}:
        return False
    text = body.lower()
    markers = (
        "response_format", "text.format", "json_schema", "json schema", "structured output",
        "output_config", "schema is not supported", "format is not supported",
    )
    return any(marker in text for marker in markers)


def is_sampling_parameter_rejection(status_code: int | None, body: str, parameter: str) -> bool:
    """Detect a model-specific rejection of an optional sampling field."""
    if status_code not in {400, 422} or not parameter or not parameter.replace("_", "").isalnum():
        return False
    text = body.lower()
    if parameter.lower() not in text:
        return False
    markers = ("unsupported", "not supported", "unknown parameter", "unrecognized", "does not support", "not allowed")
    return any(marker in text for marker in markers)
