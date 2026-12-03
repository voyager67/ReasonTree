"""Construct built-in and explicitly installed domain plugin tasks."""

from __future__ import annotations

from typing import Any

from reasontree.tasks.base import ReasoningTask
from reasontree.tasks.code import PythonCodeTask
from reasontree.tasks.game24 import Game24Task
from reasontree.tasks.logic import PropositionalLogicTask
from reasontree.tasks.math_reasoning import AlgebraicIdentityTask, ArithmeticTask, LinearSystemTask
from reasontree.tasks.numbrix import NumbrixTask
from reasontree.tasks.plugins import discover_domain_plugins, list_domain_plugins, resolve_domain
from reasontree.tasks.sandboxed_python import SandboxedPythonTask
from reasontree.tasks.scientific import ScientificEvidenceTask
from reasontree.tasks.sudoku import SudokuTask

_BUILTINS = {
    "game24": lambda p: Game24Task.create(p.get("numbers", (2, 8, 8, 14))),
    "sudoku": lambda p: SudokuTask.create(p["grid"], require_unique=p.get("require_unique", True)),
    "numbrix": lambda p: NumbrixTask.create(p["grid"]),
    "arithmetic": lambda p: ArithmeticTask.create(p["problem"], p["target"], variables=p.get("variables")),
    "algebraic_identity": lambda p: AlgebraicIdentityTask.create(p["left"], p["right"]),
    "linear_system": lambda p: LinearSystemTask.create(p["matrix"], p["rhs"]),
    "propositional_logic": lambda p: PropositionalLogicTask.create(p["premises"], p["conclusion"]),
    "python_code": lambda p: PythonCodeTask.create(p["problem"], p["test_cases"]),
    "sandboxed_python": lambda p: SandboxedPythonTask.create(
        p["problem"], test_cases=p.get("test_cases"), test_harness=p.get("test_harness"),
        entry_point=p.get("entry_point", "solve"), image=p.get("image", "python:3.12-slim"),
        wall_time_seconds=p.get("wall_time_seconds", 8.0), cpu_seconds=p.get("cpu_seconds", 3),
        memory_mb=p.get("memory_mb", 512), pids_limit=p.get("pids_limit", 32),
    ),
    "scientific_evidence": lambda p: ScientificEvidenceTask.create(p["question"], p["evidence"]),
}

_BUILTIN_DESCRIPTIONS = {
    "game24": "Exact-rational Game of 24 verifier",
    "sudoku": "Sudoku move, clue, completion and uniqueness verifier",
    "numbrix": "Numbrix path feasibility and completion verifier",
    "arithmetic": "Exact-rational arithmetic expression verifier",
    "algebraic_identity": "Exact polynomial identity verifier",
    "linear_system": "Exact linear-system verifier",
    "propositional_logic": "Exhaustive propositional entailment verifier",
    "python_code": "Restricted-AST Python algorithm verifier (not a general runtime)",
    "sandboxed_python": "Docker-isolated Python candidate execution with no network or host mounts",
    "scientific_evidence": "Evidence-reference and reproducible numerical check (not scientific truth)",
}


def create_domain_task(
    domain: str, payload: dict[str, Any], *, discover_plugins: bool = False
) -> ReasoningTask:
    """Create a verified task from a JSON-compatible payload.

    Third-party factories are trusted executable Python. They are only imported when
    ``discover_plugins=True`` is explicitly supplied.
    """
    if not isinstance(payload, dict):
        raise TypeError("domain payload must be a JSON object")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("domain must be a non-empty string")
    if domain in _BUILTINS:
        task = _BUILTINS[domain](payload)
    else:
        if discover_plugins:
            discover_domain_plugins()
        factory = resolve_domain(domain)
        if factory is None:
            supported = ", ".join(sorted((*_BUILTINS, *(item.name for item in list_domain_plugins()))))
            raise ValueError(f"unsupported domain '{domain}'. Supported domains: {supported}")
        task = factory(payload)
    if not isinstance(task, ReasoningTask):
        raise TypeError(f"domain factory '{domain}' did not return a ReasoningTask")
    return task


def list_domains(*, discover_plugins: bool = False) -> list[dict[str, Any]]:
    if discover_plugins:
        discover_domain_plugins()
    results = [
        {"id": name, "description": description, "kind": "builtin", "trusted_code": False}
        for name, description in sorted(_BUILTIN_DESCRIPTIONS.items())
    ]
    results.extend(
        {
            "id": plugin.name, "description": plugin.description,
            "kind": "plugin", "source": plugin.source, "trusted_code": True,
        }
        for plugin in list_domain_plugins()
    )
    return results
