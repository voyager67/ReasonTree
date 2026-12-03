"""Explicit transient-failure failover across configured providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from reasontree.models import ProviderResponse, SearchNode
from reasontree.providers.base import ProviderRequestError
from reasontree.tasks.base import ReasoningTask


@dataclass(slots=True)
class FailoverProvider:
    providers: list[Any]
    name: str = "provider-failover"
    model_name: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.providers:
            raise ValueError("failover requires at least one provider")
        self.model_name = " -> ".join(str(getattr(item, "model_name", "unknown")) for item in self.providers)

    @property
    def supports_direct_answer(self) -> bool:
        return any(callable(getattr(provider, "answer", None)) for provider in self.providers)

    def propose(self, task: ReasoningTask, node: SearchNode, *, limit: int, temperature: float, seed: int, cancellation_token: Any | None = None, provider_call_budget: int | None = None) -> ProviderResponse:
        errors: list[str] = []
        if provider_call_budget is not None and int(provider_call_budget) < 1:
            raise ProviderRequestError(
                "Provider failover stopped because the provider-call budget is exhausted.",
                provider=self.name, retryable=False, provider_attempts=0,
            )
        allowed = len(self.providers) if provider_call_budget is None else min(len(self.providers), int(provider_call_budget))
        attempted: list[str] = []
        for index, provider in enumerate(self.providers[:allowed]):
            attempted.append(str(getattr(provider, "name", type(provider).__name__)))
            try:
                kwargs = {"limit": limit, "temperature": temperature, "seed": seed}
                if cancellation_token is not None:
                    import inspect
                    params = inspect.signature(provider.propose).parameters
                    if "cancellation_token" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                        kwargs["cancellation_token"] = cancellation_token
                response = provider.propose(task, node, **kwargs)
                response.raw_metadata = {
                    **response.raw_metadata,
                    "failover_provider": getattr(provider, "name", type(provider).__name__),
                    "failover_index": index,
                    "provider_attempts": len(attempted),
                    "provider_chain": attempted,
                }
                return response
            except ProviderRequestError as exc:
                errors.append(f"{exc.provider}: {exc}")
                if not exc.retryable or index == allowed - 1:
                    raise ProviderRequestError(
                        "Provider chain stopped: " + "; ".join(errors),
                        provider=self.name,
                        status_code=exc.status_code,
                        retryable=exc.retryable,
                        response_excerpt=exc.response_excerpt,
                        provider_attempts=len(attempted),
                        retry_after_seconds=exc.retry_after_seconds,
                    ) from exc
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled()
        if len(self.providers) > allowed:
            raise ProviderRequestError(
                "Provider failover stopped because the configured provider-call budget allows no additional attempts.",
                provider=self.name, retryable=False, provider_attempts=len(attempted),
            )
        raise RuntimeError("Provider chain exhausted without a result")

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        errors: list[str] = []
        attempted: list[str] = []
        answer_providers = [provider for provider in self.providers if callable(getattr(provider, "answer", None))]
        if not answer_providers:
            raise ProviderRequestError(
                "No configured provider supports the direct-answer baseline.",
                provider=self.name, retryable=False, provider_attempts=0,
            )
        for index, provider in enumerate(answer_providers):
            attempted.append(str(getattr(provider, "name", type(provider).__name__)))
            try:
                response = provider.answer(task, temperature=temperature, seed=seed)
                response.raw_metadata = {
                    **response.raw_metadata,
                    "failover_provider": getattr(provider, "name", type(provider).__name__),
                    "failover_index": index,
                    "provider_attempts": len(attempted),
                    "provider_chain": attempted,
                }
                return response
            except ProviderRequestError as exc:
                errors.append(f"{exc.provider}: {exc}")
                if not exc.retryable or index == len(answer_providers) - 1:
                    raise ProviderRequestError(
                        "Direct-answer provider chain stopped: " + "; ".join(errors),
                        provider=self.name, status_code=exc.status_code, retryable=exc.retryable,
                        response_excerpt=exc.response_excerpt, provider_attempts=len(attempted),
                        retry_after_seconds=exc.retry_after_seconds,
                    ) from exc
        raise RuntimeError("No provider in fallback chain returned a direct answer: " + "; ".join(errors))
