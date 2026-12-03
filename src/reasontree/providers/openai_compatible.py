"""OpenAI-compatible Chat Completions adapter for hosted and local endpoints."""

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
class OpenAICompatibleProvider:
    base_url: str
    model_name: str
    api_key: str = ""
    timeout_seconds: float = 90.0
    max_output_tokens: int = 1400
    json_mode: bool = True
    structured_output: str = "auto"
    name: str = "openai-compatible"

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
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def propose(self, task: ReasoningTask, node: SearchNode, *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        return self._complete(build_messages(task, node, limit=limit, temperature=temperature, seed=seed), limit=limit, temperature=temperature, seed=seed, cancellation_token=cancellation_token)

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        return self._complete(build_direct_messages(task), limit=1, temperature=temperature, seed=seed)

    def _complete(self, messages: list[dict[str, str]], *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        mode = self.structured_output
        if mode == "auto":
            mode = "schema"
        headers = self._headers()

        def make_payload(output_mode: str) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "seed": seed,
                "max_tokens": self.max_output_tokens,
                "n": 1,
                "stream": False,
            }
            if output_mode == "schema":
                payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "reasontree_candidates", "strict": True, "schema": CANDIDATE_JSON_SCHEMA}}
            elif output_mode == "json":
                payload["response_format"] = {"type": "json_object"}
            return payload

        attempts = [mode]
        if self.structured_output == "auto":
            attempts.extend(["json", "prompt"] if mode == "schema" else (["prompt"] if mode == "json" else []))
        body: dict[str, Any] | None = None
        omitted_parameters: list[str] = []
        unsupported_sampling_parameters: set[str] = set()
        use_max_completion_tokens = False
        for index, output_mode in enumerate(attempts):
            payload = make_payload(output_mode)
            for parameter in unsupported_sampling_parameters:
                payload.pop(parameter, None)
            if use_max_completion_tokens and "max_tokens" in payload:
                payload["max_completion_tokens"] = payload.pop("max_tokens")
            for _ in range(4):
                try:
                    body = request_json(
                        self.endpoint, provider=self.name, payload=payload, headers=headers,
                        timeout_seconds=self.timeout_seconds, cancellation_token=cancellation_token,
                    )
                    break
                except ProviderRequestError as exc:
                    error_body = exc.response_excerpt or ""
                    downgraded = False
                    for optional_parameter in ("temperature", "seed"):
                        if optional_parameter in payload and is_sampling_parameter_rejection(
                            exc.status_code, error_body, optional_parameter
                        ):
                            payload.pop(optional_parameter, None)
                            unsupported_sampling_parameters.add(optional_parameter)
                            if optional_parameter not in omitted_parameters:
                                omitted_parameters.append(optional_parameter)
                            downgraded = True
                            break
                    if downgraded:
                        continue
                    if "max_tokens" in payload and is_sampling_parameter_rejection(
                        exc.status_code, error_body, "max_tokens"
                    ):
                        payload["max_completion_tokens"] = payload.pop("max_tokens")
                        use_max_completion_tokens = True
                        if "max_tokens->max_completion_tokens" not in omitted_parameters:
                            omitted_parameters.append("max_tokens->max_completion_tokens")
                        continue
                    if self.structured_output == "auto" and index + 1 < len(attempts) and is_format_rejection(
                        exc.status_code, error_body
                    ):
                        body = None
                        break
                    raise
            if body is not None:
                break
        if body is None:
            raise ProviderRequestError("OpenAI-compatible request failed without a response", provider=self.name)
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderRequestError("model response did not contain choices[0].message.content", provider=self.name) from exc
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str):
            raise ProviderRequestError("model response content was not text", provider=self.name)
        candidates = [Candidate(**item) for item in parse_candidate_payload(content, limit=limit)]
        raw_usage = body.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        raw_out = usage.get("completion_tokens") if usage.get("completion_tokens") is not None else usage.get("output_tokens")
        raw_in = usage.get("prompt_tokens") if usage.get("prompt_tokens") is not None else usage.get("input_tokens")
        return ProviderResponse(
            candidates,
            output_tokens=parse_non_negative_int(raw_out),
            input_tokens=parse_non_negative_int(raw_in),
            raw_metadata={"provider": self.name, "model": self.model_name, "finish_reason": body["choices"][0].get("finish_reason"), "omitted_parameters": omitted_parameters},
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers
