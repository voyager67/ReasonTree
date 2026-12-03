"""Google Gemini Interactions API and legacy GenerateContent adapters."""

from __future__ import annotations

import math
import urllib.parse
from dataclasses import dataclass
from typing import Any

from reasontree.models import Candidate, ProviderResponse, SearchNode
from reasontree.prompts import build_direct_messages, build_messages, parse_candidate_payload
from reasontree.providers.base import ProviderRequestError, parse_non_negative_int
from reasontree.providers.http import request_json, validate_api_base_url
from reasontree.providers.structured import CANDIDATE_JSON_SCHEMA, is_format_rejection
from reasontree.tasks.base import ReasoningTask


def _extract_interactions_text(body: dict[str, Any]) -> str:
    if isinstance(body.get("output_text"), str):
        return body["output_text"]
    # Current Interactions responses expose steps; older previews used outputs.
    for step in reversed(body.get("steps", []) or body.get("outputs", [])):
        if not isinstance(step, dict):
            continue
        if isinstance(step.get("text"), str):
            return step["text"]
        for item in step.get("content", []) if isinstance(step.get("content", []), list) else []:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                return item["text"]
    raise ProviderRequestError("Gemini response did not contain model text output", provider="gemini")


@dataclass(slots=True)
class GeminiInteractionsProvider:
    model_name: str
    api_key: str
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_seconds: float = 90.0
    max_output_tokens: int = 1400
    structured_output: str = "auto"
    name: str = "gemini-interactions"

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        validate_api_base_url(self.base_url, provider=self.name, has_api_key=bool(self.api_key))
        if not self.api_key:
            raise ValueError("Gemini requires GEMINI_API_KEY, GOOGLE_API_KEY, or REASONTREE_API_KEY")
        if (
            not self.model_name.strip()
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
            or isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens < 1
        ):
            raise ValueError("model_name, timeout_seconds, and max_output_tokens must be valid")
        if self.structured_output not in {"auto", "schema", "json", "prompt"}:
            raise ValueError("structured_output must be auto, schema, json, or prompt")

    def propose(self, task: ReasoningTask, node: SearchNode, *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        return self._complete(build_messages(task, node, limit=limit, temperature=temperature, seed=seed), limit=limit, temperature=temperature, seed=seed, cancellation_token=cancellation_token)

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        return self._complete(build_direct_messages(task), limit=1, temperature=temperature, seed=seed)

    def _complete(self, messages: list[dict[str, str]], *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": user,
            "system_instruction": system,
            "generation_config": {"max_output_tokens": self.max_output_tokens, "seed": seed},
        }
        # Gemini 3-family models use their recommended default temperature; omit it.
        if not self.model_name.lower().startswith("gemini-3."):
            payload["generation_config"]["temperature"] = temperature
        if self.structured_output in {"auto", "schema"}:
            payload["response_format"] = {
                "type": "text", "mime_type": "application/json", "schema": CANDIDATE_JSON_SCHEMA
            }
        elif self.structured_output == "json":
            payload["response_format"] = {"type": "text", "mime_type": "application/json"}
        url = self.base_url + "/interactions"
        headers = {"Content-Type": "application/json", "Accept": "application/json", "x-goog-api-key": self.api_key}
        try:
            body = request_json(url, provider=self.name, payload=payload, headers=headers, timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token)
        except ProviderRequestError as exc:
            if self.structured_output != "auto" or "response_format" not in payload or not is_format_rejection(exc.status_code, exc.response_excerpt or ""):
                raise
            # First downgrade: JSON MIME mode without schema. Retry prompt-only only if
            # the provider explicitly rejects this reduced response-format request.
            payload["response_format"] = {"type": "text", "mime_type": "application/json"}
            try:
                body = request_json(url, provider=self.name, payload=payload, headers=headers, timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token)
            except ProviderRequestError as second:
                if not is_format_rejection(second.status_code, second.response_excerpt or ""):
                    raise
                payload.pop("response_format", None)
                body = request_json(url, provider=self.name, payload=payload, headers=headers, timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token)
        text = _extract_interactions_text(body)
        candidates = [Candidate(**item) for item in parse_candidate_payload(text, limit=limit)]
        raw_usage = body.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        raw_out = usage.get("output_tokens") if usage.get("output_tokens") is not None else usage.get("candidates_token_count")
        return ProviderResponse(candidates, output_tokens=parse_non_negative_int(raw_out), input_tokens=parse_non_negative_int(usage.get("input_tokens")), raw_metadata={"provider": self.name, "model": self.model_name, "interaction_id": body.get("id")})


@dataclass(slots=True)
class GeminiGenerateContentProvider:
    """Compatibility adapter for the Gemini GenerateContent API."""

    model_name: str
    api_key: str
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_seconds: float = 90.0
    max_output_tokens: int = 1400
    structured_output: str = "auto"
    name: str = "gemini-generate-content"

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        validate_api_base_url(self.base_url, provider=self.name, has_api_key=bool(self.api_key))
        if not self.api_key:
            raise ValueError("Gemini requires GEMINI_API_KEY, GOOGLE_API_KEY, or REASONTREE_API_KEY")
        if (
            not self.model_name.strip()
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
            or isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens < 1
        ):
            raise ValueError("model_name, timeout_seconds, and max_output_tokens must be valid")
        if self.structured_output not in {"auto", "schema", "json", "prompt"}:
            raise ValueError("structured_output must be auto, schema, json, or prompt")

    def propose(self, task: ReasoningTask, node: SearchNode, *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        return self._complete(build_messages(task, node, limit=limit, temperature=temperature, seed=seed), limit=limit, temperature=temperature, seed=seed, cancellation_token=cancellation_token)

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        return self._complete(build_direct_messages(task), limit=1, temperature=temperature, seed=seed)

    def _complete(self, messages: list[dict[str, str]], *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "user", "parts": [{"text": "\n\n".join(m["content"] for m in messages if m["role"] != "system")}]}]
        generation_config: dict[str, Any] = {"maxOutputTokens": self.max_output_tokens, "seed": seed}
        if not self.model_name.lower().startswith("gemini-3."):
            generation_config["temperature"] = temperature
        if self.structured_output in {"auto", "schema"}:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = CANDIDATE_JSON_SCHEMA
        elif self.structured_output == "json":
            generation_config["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents, "generationConfig": generation_config}
        # Google supports the x-goog-api-key header for native Gemini REST calls.
        # Keep credentials out of URLs, proxy access logs, and exception strings.
        url = self.base_url + "/models/" + urllib.parse.quote(self.model_name, safe="") + ":generateContent"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-goog-api-key": self.api_key,
        }
        try:
            body = request_json(url, provider=self.name, payload=payload, headers=headers, timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token)
        except ProviderRequestError as exc:
            if self.structured_output != "auto" or "responseSchema" not in generation_config or not is_format_rejection(exc.status_code, exc.response_excerpt or ""):
                raise
            generation_config.pop("responseSchema", None)
            try:
                body = request_json(url, provider=self.name, payload=payload, headers=headers, timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token)
            except ProviderRequestError as second:
                if not is_format_rejection(second.status_code, second.response_excerpt or ""):
                    raise
                generation_config.pop("responseMimeType", None)
                body = request_json(url, provider=self.name, payload=payload, headers=headers, timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token)
        try:
            text = "".join(part.get("text", "") for part in body["candidates"][0]["content"]["parts"] if isinstance(part, dict))
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderRequestError("Gemini GenerateContent response missing candidate text", provider=self.name) from exc
        candidates = [Candidate(**item) for item in parse_candidate_payload(text, limit=limit)]
        raw_usage = body.get("usageMetadata")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        return ProviderResponse(candidates, output_tokens=parse_non_negative_int(usage.get("candidatesTokenCount")), input_tokens=parse_non_negative_int(usage.get("promptTokenCount")), raw_metadata={"provider": self.name, "model": self.model_name})
