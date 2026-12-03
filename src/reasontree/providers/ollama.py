"""Native Ollama /api/chat adapter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from reasontree.models import Candidate, ProviderResponse, SearchNode
from reasontree.prompts import build_direct_messages, build_messages, parse_candidate_payload
from reasontree.providers.base import ProviderRequestError, parse_non_negative_int
from reasontree.providers.http import request_json, validate_api_base_url
from reasontree.providers.structured import CANDIDATE_JSON_SCHEMA, is_format_rejection
from reasontree.tasks.base import ReasoningTask


@dataclass(slots=True)
class OllamaProvider:
    base_url: str = "http://127.0.0.1:11434"
    model_name: str = "qwen2.5:7b"
    timeout_seconds: float = 120.0
    max_output_tokens: int = 1400
    structured_output: str = "auto"
    name: str = "ollama"

    def __post_init__(self) -> None:
        self.base_url = self.base_url.strip().rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        validate_api_base_url(self.base_url, provider=self.name, has_api_key=False)
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if isinstance(self.max_output_tokens, bool) or not isinstance(self.max_output_tokens, int) or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if self.structured_output not in {"auto", "schema", "json", "prompt"}:
            raise ValueError("structured_output must be auto, schema, json, or prompt")

    def propose(self, task: ReasoningTask, node: SearchNode, *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        return self._complete(build_messages(task, node, limit=limit, temperature=temperature, seed=seed), limit=limit, temperature=temperature, seed=seed, cancellation_token=cancellation_token)

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        return self._complete(build_direct_messages(task), limit=1, temperature=temperature, seed=seed)

    def _complete(self, messages: list[dict[str, str]], *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        mode = self.structured_output
        if mode == "auto":
            mode = "schema"
        attempts = [mode]
        if self.structured_output == "auto":
            attempts.extend(["json", "prompt"] if mode == "schema" else (["prompt"] if mode == "json" else []))
        body: dict[str, Any] | None = None
        for index, output_mode in enumerate(attempts):
            payload: dict[str, Any] = {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": self.max_output_tokens, "seed": seed},
            }
            if output_mode == "schema":
                payload["format"] = CANDIDATE_JSON_SCHEMA
            elif output_mode == "json":
                payload["format"] = "json"
            try:
                body = request_json(self.base_url + "/api/chat", provider=self.name, payload=payload, headers={"Content-Type": "application/json", "Accept": "application/json"}, timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token)
                break
            except ProviderRequestError as exc:
                if not (self.structured_output == "auto" and index + 1 < len(attempts) and is_format_rejection(exc.status_code, exc.response_excerpt or "")):
                    raise
        if body is None:
            raise ProviderRequestError("Ollama request failed without a response", provider=self.name)
        try:
            content = body["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ProviderRequestError("Ollama response did not contain message.content", provider=self.name) from exc
        if not isinstance(content, str):
            raise ProviderRequestError("Ollama response content was not text", provider=self.name)
        candidates = [Candidate(**item) for item in parse_candidate_payload(content, limit=limit)]
        return ProviderResponse(
            candidates,
            output_tokens=parse_non_negative_int(body.get("eval_count")),
            input_tokens=parse_non_negative_int(body.get("prompt_eval_count")),
            raw_metadata={"provider": self.name, "model": self.model_name, "done_reason": body.get("done_reason")},
        )
