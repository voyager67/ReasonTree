"""Typed data structures shared by the ReasonTree runtime."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Strategy = Literal["bfs", "dfs", "beam", "mcts"]
JsonObject = dict[str, Any]


@dataclass(slots=True)
class Candidate:
    """A proposed successor state returned by a model provider."""

    state: JsonObject
    action: str
    summary: str
    score: float
    is_solution: bool = False
    metadata: JsonObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.state, dict):
            raise TypeError("candidate state must be a JSON object")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise TypeError("candidate score must be a number")
        if not math.isfinite(float(self.score)):
            raise ValueError("candidate score must be finite")
        if not 0.0 <= float(self.score) <= 1.0:
            raise ValueError("candidate score must be between 0 and 1")
        if not isinstance(self.is_solution, bool):
            raise TypeError("candidate is_solution must be a boolean")
        if not isinstance(self.action, str) or not isinstance(self.summary, str):
            raise TypeError("candidate action and summary must be strings")
        if not isinstance(self.metadata, dict):
            raise TypeError("candidate metadata must be a JSON object")
        self.score = float(self.score)
        self.action = self.action.strip()[:200]
        self.summary = self.summary.strip()[:1000]
        self.is_solution = bool(self.is_solution)


@dataclass(slots=True)
class ProviderResponse:
    candidates: list[Candidate]
    output_tokens: int | None = None
    raw_metadata: JsonObject = field(default_factory=dict)
    input_tokens: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.candidates, list) or any(
            not isinstance(candidate, Candidate) for candidate in self.candidates
        ):
            raise TypeError("provider candidates must be a list of Candidate instances")
        if self.output_tokens is not None and (
            isinstance(self.output_tokens, bool)
            or not isinstance(self.output_tokens, int)
            or self.output_tokens < 0
        ):
            raise ValueError("output_tokens must be a non-negative integer or None")
        if self.input_tokens is not None and (
            isinstance(self.input_tokens, bool)
            or not isinstance(self.input_tokens, int)
            or self.input_tokens < 0
        ):
            raise ValueError("input_tokens must be a non-negative integer or None")
        if not isinstance(self.raw_metadata, dict):
            raise TypeError("raw_metadata must be a JSON object")


@dataclass(slots=True)
class SearchNode:
    id: str
    state: JsonObject
    parent_id: str | None
    action: str
    summary: str
    depth: int
    score: float
    terminal: bool = False
    verified: bool = False
    verification_note: str = ""
    children: list[str] = field(default_factory=list)
    visits: int = 0
    value_sum: float = 0.0
    value_max: float = 0.0
    expanded: bool = False

    def to_dict(self) -> JsonObject:
        return asdict(self)


@dataclass(slots=True)
class SearchConfig:
    strategy: Strategy = "beam"
    max_depth: int = 6
    max_nodes: int = 100
    branching_factor: int = 4
    beam_width: int = 4
    mcts_iterations: int = 50
    exploration_constant: float = 1.414
    temperature: float = 0.2
    random_seed: int = 42
    max_runtime_seconds: float = 120.0
    max_provider_calls: int = 1_000
    max_backtracks: int = 1_000
    mcts_rollout_depth: int = 3
    mcts_rollout_candidates: int = 3
    rollout_policy: Literal["best", "sample", "softmax"] = "best"
    value_estimator: Literal["task", "provider", "hybrid", "max"] = "hybrid"
    task_value_weight: float = 0.7
    backup_policy: Literal["mean", "max", "discounted_mean"] = "mean"
    discount_gamma: float = 0.95
    candidate_ranking: Literal["mmr", "score", "novelty"] = "mmr"
    diversity_mode: Literal["lexical", "structural", "combined"] = "combined"
    provider_max_retries: int = 2
    checkpoint_interval: int = 5
    stop_on_first_solution: bool = True
    provider_retry_backoff_seconds: float = 0.2
    adaptive_pruning: bool = True
    pruning_delta: float = 0.35
    diversity_weight: float = 0.15

    def __post_init__(self) -> None:
        if self.strategy not in {"bfs", "dfs", "beam", "mcts"}:
            raise ValueError("strategy must be one of: bfs, dfs, beam, mcts")
        for name in ("max_depth", "max_nodes", "branching_factor", "beam_width", "mcts_iterations", "random_seed", "max_provider_calls", "max_backtracks", "mcts_rollout_depth", "mcts_rollout_candidates", "checkpoint_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if name != "random_seed" and value < 1:
                raise ValueError(f"{name} must be >= 1")
        for name in ("exploration_constant", "temperature", "max_runtime_seconds", "pruning_delta", "diversity_weight", "provider_retry_backoff_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.exploration_constant < 0:
            raise ValueError("exploration_constant must be >= 0")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_runtime_seconds <= 0:
            raise ValueError("max_runtime_seconds must be > 0")
        if self.rollout_policy not in {"best", "sample", "softmax"}:
            raise ValueError("rollout_policy must be 'best', 'sample' or 'softmax'")
        if self.value_estimator not in {"task", "provider", "hybrid", "max"}:
            raise ValueError("unsupported value_estimator")
        if self.backup_policy not in {"mean", "max", "discounted_mean"}:
            raise ValueError("unsupported backup_policy")
        if self.candidate_ranking not in {"mmr", "score", "novelty"}:
            raise ValueError("unsupported candidate_ranking")
        if self.diversity_mode not in {"lexical", "structural", "combined"}:
            raise ValueError("unsupported diversity_mode")
        for name in ("task_value_weight", "discount_gamma"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if not isinstance(self.adaptive_pruning, bool):
            raise TypeError("adaptive_pruning must be a boolean")
        if not 0.0 <= self.pruning_delta <= 1.0:
            raise ValueError("pruning_delta must be finite and between 0 and 1")
        if not 0.0 <= self.diversity_weight <= 1.0:
            raise ValueError("diversity_weight must be finite and between 0 and 1")
        if isinstance(self.provider_max_retries, bool) or not isinstance(self.provider_max_retries, int) or not 0 <= self.provider_max_retries <= 5:
            raise ValueError("provider_max_retries must be an integer between 0 and 5")
        if not 0.0 <= self.provider_retry_backoff_seconds <= 10.0:
            raise ValueError("provider_retry_backoff_seconds must be between 0 and 10 seconds")
        if not isinstance(self.stop_on_first_solution, bool):
            raise TypeError("stop_on_first_solution must be a boolean")


@dataclass(slots=True)
class RunMetrics:
    duration_seconds: float = 0.0
    provider_calls: int = 0
    output_tokens: int = 0
    input_tokens: int = 0
    token_usage_observations: int = 0
    generated_nodes: int = 0
    tree_nodes: int = 1
    max_depth_reached: int = 0
    rejected_candidates: int = 0
    duplicate_candidates: int = 0
    pruned_candidates: int = 0
    backtracks: int = 0
    rollout_calls: int = 0
    rollout_steps: int = 0
    value_evaluations: int = 0
    provider_retries: int = 0
    provider_failures: int = 0
    cancellation_checks: int = 0
    checkpoint_writes: int = 0
    resumed_from_checkpoint: bool = False


@dataclass(slots=True)
class SolveResult:
    run_id: str
    status: Literal["solution_found", "budget_exhausted", "search_exhausted", "cancelled", "error"]
    found_solution: bool
    verification: Literal["verified", "model_reported", "not_found"]
    best_node_id: str
    solution_path: list[JsonObject]
    nodes: list[JsonObject]
    metrics: RunMetrics
    stop_reason: str
    task_name: str
    strategy: Strategy
    checkpoint_path: str | None = None

    def to_dict(self) -> JsonObject:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "found_solution": self.found_solution,
            "verification": self.verification,
            "best_node_id": self.best_node_id,
            "solution_path": self.solution_path,
            "nodes": self.nodes,
            "metrics": asdict(self.metrics),
            "stop_reason": self.stop_reason,
            "task_name": self.task_name,
            "strategy": self.strategy,
            "checkpoint_path": self.checkpoint_path,
        }
