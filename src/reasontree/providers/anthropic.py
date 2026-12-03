"""Native Anthropic Messages API adapter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from reasontree.models import Candidate, ProviderResponse, SearchNode
from reasontree.prompts import build_direct_messages, build_messages, parse_candidate_payload
from reasontree.providers.base import ProviderRequestError, parse_non_negative_int
from reasontree.providers.http import request_json, validate_api_base_url
from reasontree.providers.structured import (
    CANDIDATE_JSON_SCHEMA,
    is_format_rejection,
    is_sampling_parameter_rejection,
)
from reasontree.tasks.base import ReasoningTask


@dataclass(slots=True)
class AnthropicProvider:
    model_name: str
    api_key: str
    base_url: str = "https://api.anthropic.com"
    timeout_seconds: float = 90.0
    max_output_tokens: int = 1400
    structured_output: str = "auto"
    api_version: str = "2023-06-01"
    name: str = "anthropic"

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        validate_api_base_url(self.base_url, provider=self.name, has_api_key=bool(self.api_key))
        if not self.api_key:
            raise ValueError("Anthropic requires ANTHROPIC_API_KEY or REASONTREE_API_KEY")
        if not self.model_name.strip():
            raise ValueError("REASONTREE_MODEL must not be empty")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if isinstance(self.max_output_tokens, bool) or not isinstance(self.max_output_tokens, int) or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if self.structured_output not in {"auto", "schema", "json", "prompt"}:
            raise ValueError("structured_output must be auto, schema, json, or prompt")

    def propose(self, task: ReasoningTask, node: SearchNode, *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        return self._complete(
            build_messages(task, node, limit=limit, temperature=temperature, seed=seed),
            limit=limit, temperature=temperature, cancellation_token=cancellation_token,
        )

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        return self._complete(build_direct_messages(task), limit=1, temperature=temperature)

    def _complete(
        self, messages: list[dict[str, str]], *, limit: int,
        temperature: float = 0.0, cancellation_token: Any | None = None,
    ) -> ProviderResponse:
        system = "\n\n".join(item["content"] for item in messages if item["role"] == "system")
        user_messages = [{"role": "user" if item["role"] == "system" else item["role"], "content": item["content"]} for item in messages if item["role"] != "system"]
        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self.max_output_tokens,
            "system": system,
            "messages": user_messages,
        }
        temperature_forwarded = 0.0 <= temperature <= 1.0
        if temperature_forwarded:
            payload["temperature"] = temperature
        use_schema = self.structured_output in {"auto", "schema"}
        if use_schema:
            payload["output_config"] = {"format": {"type": "json_schema", "schema": CANDIDATE_JSON_SCHEMA}}
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": self.api_version,
        }
        body: dict[str, Any] | None = None
        temperature_downgraded = False
        schema_downgraded = False
        # A model may reject a sampling parameter independently of structured output.
        # Each recognized rejection removes one field; arbitrary 400s are never retried.
        for _ in range(3):
            try:
                body = request_json(
                    self.base_url + "/v1/messages", provider=self.name, payload=payload,
                    headers=headers, timeout_seconds=self.timeout_seconds,
                    cancellation_token=cancellation_token,
                )
                break
            except ProviderRequestError as exc:
                error_body = exc.response_excerpt or ""
                if "temperature" in payload and not temperature_downgraded and is_sampling_parameter_rejection(
                    exc.status_code, error_body, "temperature"
                ):
                    payload.pop("temperature", None)
                    temperature_forwarded = False
                    temperature_downgraded = True
                    continue
                if self.structured_output == "auto" and use_schema and not schema_downgraded and is_format_rejection(
                    exc.status_code, error_body
                ):
                    payload.pop("output_config", None)
                    schema_downgraded = True
                    continue
                raise
        if body is None:
            raise ProviderRequestError("Anthropic request failed after compatible-parameter retries", provider=self.name)
        blocks = body.get("content", [])
        text = "".join(item.get("text", "") for item in blocks if isinstance(item, dict) and item.get("type") == "text")
        if not text:
            raise ProviderRequestError("Anthropic response did not include a text content block", provider=self.name)
        candidates = [Candidate(**item) for item in parse_candidate_payload(text, limit=limit)]
        raw_usage = body.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        return ProviderResponse(
            candidates,
            output_tokens=parse_non_negative_int(usage.get("output_tokens")),
            input_tokens=parse_non_negative_int(usage.get("input_tokens")),
            raw_metadata={
                "provider": self.name, "model": self.model_name,
                "stop_reason": body.get("stop_reason"),
                "temperature_forwarded": temperature_forwarded,
                "seed_forwarded": False,
            },
        )
