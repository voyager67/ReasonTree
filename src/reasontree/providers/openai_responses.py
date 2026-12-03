"""Native OpenAI Responses API adapter (separate from Chat Completions)."""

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


def _extract_response_text(body: dict[str, Any]) -> str:
    direct = body.get("output_text")
    if isinstance(direct, str) and direct:
        return direct
    pieces: list[str] = []
    for item in body.get("output", []) if isinstance(body.get("output"), list) else []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for content in item.get("content", []) if isinstance(item.get("content"), list) else []:
            if isinstance(content, dict) and content.get("type") == "output_text" and isinstance(content.get("text"), str):
                pieces.append(content["text"])
            elif isinstance(content, dict) and content.get("type") == "refusal":
                raise ProviderRequestError("OpenAI Responses API returned a refusal", provider="openai-responses")
    if pieces:
        return "\n".join(pieces)
    raise ProviderRequestError("OpenAI Responses API response did not contain output text", provider="openai-responses")


@dataclass(slots=True)
class OpenAIResponsesProvider:
    """Native Responses API provider with schema/JSON/prompt compatibility modes."""

    base_url: str = "https://api.openai.com/v1"
    model_name: str = ""
    api_key: str = ""
    timeout_seconds: float = 90.0
    max_output_tokens: int = 1400
    structured_output: str = "auto"
    name: str = "openai-responses"

    def __post_init__(self) -> None:
        self.base_url = self.base_url.strip().rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if isinstance(self.max_output_tokens, bool) or not isinstance(self.max_output_tokens, int) or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        validate_api_base_url(self.base_url, provider=self.name, has_api_key=bool(self.api_key))
        if self.structured_output not in {"auto", "schema", "json", "prompt"}:
            raise ValueError("structured_output must be auto, schema, json, or prompt")

    @property
    def endpoint(self) -> str:
        return self.base_url if self.base_url.endswith("/responses") else self.base_url + "/responses"

    def propose(self, task: ReasoningTask, node: SearchNode, *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        return self._complete(build_messages(task, node, limit=limit, temperature=temperature, seed=seed), limit=limit, temperature=temperature, cancellation_token=cancellation_token)

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        return self._complete(build_direct_messages(task), limit=1, temperature=temperature)

    def _complete(self, messages: list[dict[str, str]], *, limit: int, temperature: float, cancellation_token: Any | None = None) -> ProviderResponse:
        instructions = "\n\n".join(item["content"] for item in messages if item["role"] == "system")
        input_items = [
            {
                "role": item["role"],
                "content": [{"type": "input_text", "text": item["content"]}],
            }
            for item in messages if item["role"] != "system"
        ]
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        mode = self.structured_output
        attempts = [mode]
        if mode == "auto":
            attempts = ["schema", "json", "prompt"]
        body: dict[str, Any] | None = None
        sampling_supported = True
        for index, output_mode in enumerate(attempts):
            payload: dict[str, Any] = {
                "model": self.model_name,
                "input": input_items,
                "max_output_tokens": self.max_output_tokens,
            }
            if sampling_supported:
                payload["temperature"] = temperature
            if instructions:
                payload["instructions"] = instructions
            if output_mode == "schema":
                payload["text"] = {"format": {
                    "type": "json_schema",
                    "name": "reasontree_candidates",
                    "strict": False,
                    "schema": CANDIDATE_JSON_SCHEMA,
                }}
            elif output_mode == "json":
                payload["text"] = {"format": {"type": "json_object"}}
            try:
                body = request_json(
                    self.endpoint, provider=self.name, payload=payload, headers=headers,
                    timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token,
                )
                break
            except ProviderRequestError as exc:
                error_body = exc.response_excerpt or ""
                if sampling_supported and is_sampling_parameter_rejection(exc.status_code, error_body, "temperature"):
                    sampling_supported = False
                    try:
                        body = request_json(
                            self.endpoint, provider=self.name, payload={key: value for key, value in payload.items() if key != "temperature"}, headers=headers,
                            timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token,
                        )
                    except ProviderRequestError as retry_exc:
                        retry_body = retry_exc.response_excerpt or ""
                        if mode == "auto" and index + 1 < len(attempts) and is_format_rejection(retry_exc.status_code, retry_body):
                            continue
                        raise
                    else:
                        break
                if mode != "auto" or index + 1 >= len(attempts) or not is_format_rejection(exc.status_code, error_body):
                    raise
        if body is None:
            raise ProviderRequestError("OpenAI Responses request failed without a response", provider=self.name)
        text = _extract_response_text(body)
        candidates = [Candidate(**item) for item in parse_candidate_payload(text, limit=limit)]
        raw_usage = body.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        return ProviderResponse(
            candidates,
            output_tokens=parse_non_negative_int(usage.get("output_tokens")),
            input_tokens=parse_non_negative_int(usage.get("input_tokens")),
            raw_metadata={"provider": self.name, "model": self.model_name, "response_id": body.get("id"), "status": body.get("status"), "temperature_forwarded": sampling_supported, "seed_forwarded": False},
        )
