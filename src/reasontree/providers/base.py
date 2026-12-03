"""Provider contracts, capability metadata, and normalized provider errors."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

from reasontree.cancellation import CancellationToken
from reasontree.models import ProviderResponse, SearchNode
from reasontree.tasks.base import ReasoningTask

StructuredMode = Literal["auto", "schema", "json", "prompt"]
CapabilityState = Literal["supported", "unsupported", "unknown"]


def parse_non_negative_int(value: Any) -> int | None:
    """Parse a finite, non-negative, non-boolean token count or return None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    parsed = int(value)
    return parsed if parsed >= 0 else None


class ProviderRequestError(RuntimeError):
    """Sanitized provider error with explicit retry/failover classification."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retryable: bool = False,
        response_excerpt: str | None = None,
        provider_attempts: int = 1,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.response_excerpt = response_excerpt
        self.provider_attempts = max(0, int(provider_attempts))
        retry_after: float | None = None
        if retry_after_seconds is not None:
            try:
                parsed_retry_after = float(retry_after_seconds)
            except (TypeError, ValueError, OverflowError):
                parsed_retry_after = math.nan
            if math.isfinite(parsed_retry_after) and parsed_retry_after >= 0:
                retry_after = parsed_retry_after
        self.retry_after_seconds = retry_after


@dataclass(slots=True)
class ProviderCapabilities:
    """Observed provider/model features. Unknown is never silently treated as supported."""

    provider: str
    model: str
    protocol: str
    chat: CapabilityState = "unknown"
    structured_json: CapabilityState = "unknown"
    json_schema: CapabilityState = "unknown"
    tool_calling: CapabilityState = "unknown"
    streaming: CapabilityState = "unknown"
    model_list_available: bool = False
    selected_model_available: bool | None = None
    context_length: int | None = None
    max_output_tokens: int | None = None
    model_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelProvider(Protocol):
    """Minimum contract required to run Tree-of-Thought search."""

    name: str
    model_name: str

    def propose(
        self,
        task: ReasoningTask,
        node: SearchNode,
        *,
        limit: int,
        temperature: float,
        seed: int,
    ) -> ProviderResponse: ...


class BenchmarkProvider(ModelProvider, Protocol):
    """Optional extension for paired direct-answer versus ToT evaluation."""

    def answer(
        self,
        task: ReasoningTask,
        *,
        temperature: float,
        seed: int,
    ) -> ProviderResponse: ...


class CancellableModelProvider(ModelProvider, Protocol):
    """Optional extension for providers that can stop an in-flight operation."""

    def propose(
        self,
        task: ReasoningTask,
        node: SearchNode,
        *,
        limit: int,
        temperature: float,
        seed: int,
        cancellation_token: CancellationToken | None = None,
    ) -> ProviderResponse: ...
