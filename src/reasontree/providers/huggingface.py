"""Hugging Face Inference Providers Router adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from reasontree.models import ProviderResponse, SearchNode
from reasontree.providers.openai_compatible import OpenAICompatibleProvider
from reasontree.tasks.base import ReasoningTask


@dataclass(slots=True)
class HuggingFaceRouterProvider:
    model_name: str
    api_key: str
    base_url: str = "https://router.huggingface.co/v1"
    timeout_seconds: float = 90.0
    max_output_tokens: int = 1400
    structured_output: str = "auto"
    name: str = "huggingface-router"
    _adapter: OpenAICompatibleProvider = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("Hugging Face Router requires HF_TOKEN or REASONTREE_API_KEY")
        self._adapter = OpenAICompatibleProvider(
            base_url=self.base_url,
            model_name=self.model_name,
            api_key=self.api_key,
            timeout_seconds=self.timeout_seconds,
            max_output_tokens=self.max_output_tokens,
            structured_output=self.structured_output,
            name=self.name,
        )

    def propose(self, task: ReasoningTask, node: SearchNode, *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None) -> ProviderResponse:
        return self._adapter.propose(task, node, limit=limit, temperature=temperature, seed=seed, cancellation_token=cancellation_token)

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        return self._adapter.answer(task, temperature=temperature, seed=seed)

    @property
    def endpoint(self) -> str:
        return self._adapter.endpoint
