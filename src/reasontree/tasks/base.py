"""Problem specifications and optional deterministic verifier contracts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from reasontree.models import JsonObject


class TaskVerifier(Protocol):
    """Optional deterministic checks for state transitions and terminal states."""

    def validate_transition(
        self, previous_state: JsonObject, next_state: JsonObject
    ) -> tuple[bool, str]: ...

    def is_goal(self, state: JsonObject) -> tuple[bool, str]: ...


@dataclass(slots=True)
class ReasoningTask:
    name: str
    objective: str
    initial_state: JsonObject
    success_criteria: str
    constraints: tuple[str, ...] = ()
    state_schema: str = "A JSON object containing the current working state and any answer fields."
    verifier: TaskVerifier | None = None
    metadata: JsonObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("name", "objective", "success_criteria"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not isinstance(self.initial_state, dict):
            raise TypeError("initial_state must be a JSON object")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a JSON object")
        if not isinstance(self.constraints, tuple) or any(
            not isinstance(item, str) for item in self.constraints
        ):
            raise TypeError("constraints must be a tuple of strings")
        if not isinstance(self.state_schema, str) or not self.state_schema.strip():
            raise ValueError("state_schema must be a non-empty string")
        try:
            json.dumps(self.initial_state, allow_nan=False)
            json.dumps(self.metadata, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("initial_state and metadata must contain JSON-serializable values") from exc

    def validate_transition(self, previous: JsonObject, candidate: JsonObject) -> tuple[bool, str]:
        if self.verifier is None:
            return True, "No deterministic transition verifier configured."
        return self.verifier.validate_transition(previous, candidate)

    def goal_status(self, state: JsonObject) -> tuple[bool, str]:
        if self.verifier is None:
            return False, "No deterministic goal verifier configured."
        return self.verifier.is_goal(state)

    def evaluate_state(self, state: JsonObject, *, fallback: float = 0.0) -> float:
        """Return a verifier-owned heuristic in [0, 1], or the provider fallback.

        This value is a search utility, not a probability or a correctness guarantee.
        """
        if self.verifier is None:
            return fallback
        evaluator = getattr(self.verifier, "evaluate_state", None)
        return evaluator(state) if callable(evaluator) else fallback

    def canonical_state(self, state: JsonObject) -> JsonObject:
        """Return a stable representation used for transposition-table deduplication."""
        if self.verifier is None:
            return state
        canonicalizer = getattr(self.verifier, "canonicalize_state", None)
        return canonicalizer(state) if callable(canonicalizer) else state

    @classmethod
    def from_question(
        cls,
        question: str,
        *,
        name: str = "Custom reasoning task",
        goal: str = "Produce a correct, concise, evidence-supported answer.",
        constraints: tuple[str, ...] = (),
    ) -> ReasoningTask:
        return cls(
            name=name,
            objective=question,
            initial_state={"question": question, "working_state": [], "answer": None},
            success_criteria=goal,
            constraints=constraints,
            state_schema=(
                "A JSON object. Preserve prior useful state, append one concise reasoning "
                "milestone to working_state, and set answer only when ready."
            ),
        )
