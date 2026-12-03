"""Paired direct-answer baseline and bounded ToT benchmark runner."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from reasontree.engine import ReasoningEngine
from reasontree.models import SearchConfig
from reasontree.providers.base import ModelProvider
from reasontree.scoring import normalize_answer
from reasontree.tasks.base import ReasoningTask
from reasontree.tasks.factory import create_domain_task


def _reject_non_finite_json(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r} is not permitted")


def _answer(state: dict[str, Any], key: str) -> Any:
    value: Any = state
    for segment in key.split("."):
        if not isinstance(value, dict) or segment not in value:
            return None
        value = value[segment]
    return value


def _normalise(value: Any, mode: str = "exact_normalized") -> str:
    return normalize_answer(value, mode)


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a ReasonTree JSONL dataset before any provider calls."""
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    source = Path(path)
    try:
        handle = source.open("r", encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"could not read benchmark dataset: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, 1):
            if len(line.encode("utf-8")) > 2_000_000:
                raise ValueError(f"benchmark line {line_number} exceeds the 2 MB record limit")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                item = json.loads(line, parse_constant=_reject_non_finite_json)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"invalid JSONL at line {line_number}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"benchmark line {line_number} must contain a JSON object")
            required = {"id", "question", "goal", "expected_answer"}
            missing = required - item.keys()
            if missing:
                raise ValueError(f"line {line_number} missing fields: {', '.join(sorted(missing))}")
            if not isinstance(item["id"], str) or not item["id"].strip():
                raise ValueError(f"line {line_number}: id must be a non-empty string")
            if item["id"] in seen_ids:
                raise ValueError(f"line {line_number}: duplicate dataset id {item['id']!r}")
            seen_ids.add(item["id"])
            if not isinstance(item["question"], str) or not item["question"].strip():
                raise ValueError(f"line {line_number}: question must be a non-empty string")
            if not isinstance(item["goal"], str) or not item["goal"].strip():
                raise ValueError(f"line {line_number}: goal must be a non-empty string")
            if not isinstance(item.get("initial_state", {"question": item["question"]}), dict):
                raise ValueError(f"line {line_number}: initial_state must be a JSON object")
            constraints = item.get("constraints", [])
            if not isinstance(constraints, list) or any(not isinstance(value, str) for value in constraints):
                raise ValueError(f"line {line_number}: constraints must be a list of strings")
            if item.get("domain") is not None:
                if not isinstance(item["domain"], str) or not item["domain"].strip() or not isinstance(item.get("payload"), dict):
                    raise ValueError(f"line {line_number}: domain tasks require a non-empty string domain and object payload")
            scoring_method = item.get("scoring_method")
            if scoring_method not in {None, "exact_normalized", "math_normalized", "multiple_choice_letter", "verified_execution"}:
                raise ValueError(f"line {line_number}: unsupported scoring_method")
            if scoring_method == "verified_execution" and item.get("domain") != "sandboxed_python":
                raise ValueError(f"line {line_number}: verified_execution requires the sandboxed_python domain")
            try:
                json.dumps(item, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"line {line_number}: dataset record must contain finite JSON-compatible values") from exc
            items.append(item)
    if not items:
        raise ValueError("benchmark dataset is empty")
    return items


def run_benchmark(
    dataset: list[dict[str, Any]],
    provider: ModelProvider,
    config: SearchConfig,
) -> dict[str, Any]:
    baseline_correct = 0
    tot_correct = 0
    baseline_calls = 0
    baseline_input_tokens = 0
    baseline_tokens = 0
    baseline_seconds = 0.0
    tot_calls = 0
    tot_input_tokens = 0
    tot_tokens = 0
    tot_nodes = 0
    tot_seconds = 0.0
    records: list[dict[str, Any]] = []

    for item in dataset:
        if item.get("domain"):
            task = create_domain_task(str(item["domain"]), item["payload"], discover_plugins=False)
        else:
            task = ReasoningTask(
                name=str(item["id"]),
                objective=str(item["question"]),
                success_criteria=str(item["goal"]),
                initial_state=item.get("initial_state", {"question": item["question"]}),
                constraints=tuple(item.get("constraints", [])),
                state_schema=str(item.get("state_schema", "A JSON object containing a concise answer field.")),
            )
        answer_key = str(item.get("answer_key", "answer"))
        scoring_method = str(item.get("scoring_method") or "exact_normalized")
        expected = item["expected_answer"]

        answer_method = getattr(provider, "answer", None)
        if not callable(answer_method):
            raise TypeError(
                "benchmark provider must implement answer(task, temperature, seed) "
                "for the one-call direct baseline; solve only requires propose()"
            )
        started = time.perf_counter()
        direct = answer_method(task, temperature=config.temperature, seed=config.random_seed)
        elapsed = time.perf_counter() - started
        baseline_calls += 1
        baseline_seconds += elapsed
        baseline_input_tokens += direct.input_tokens or 0
        baseline_tokens += direct.output_tokens or 0
        direct_state = direct.candidates[0].state if direct.candidates else {}
        if scoring_method == "verified_execution":
            direct_verified, _ = task.goal_status(direct_state) if task.verifier is not None else (False, "")
            direct_answer = "VERIFIED" if direct_verified else "NOT_VERIFIED"
            direct_ok = bool(direct_verified)
        else:
            direct_answer = _answer(direct_state, answer_key)
            direct_ok = _normalise(direct_answer, scoring_method) == _normalise(expected, scoring_method)
        baseline_correct += int(direct_ok)

        engine = ReasoningEngine(provider, config=config)
        result = engine.solve(task)
        tot_calls += result.metrics.provider_calls
        tot_input_tokens += result.metrics.input_tokens
        tot_tokens += result.metrics.output_tokens
        tot_nodes += result.metrics.generated_nodes
        tot_seconds += result.metrics.duration_seconds
        final_state = result.solution_path[-1]["state"] if result.solution_path else {}
        if scoring_method == "verified_execution":
            tot_verified = bool(result.found_solution and result.verification == "verified")
            tot_answer = "VERIFIED" if tot_verified else "NOT_VERIFIED"
            tot_ok = tot_verified
        else:
            tot_answer = _answer(final_state, answer_key)
            tot_ok = _normalise(tot_answer, scoring_method) == _normalise(expected, scoring_method)
        tot_correct += int(tot_ok)
        records.append(
            {
                "id": item["id"],
                "expected_answer": expected,
                "direct_answer": direct_answer,
                "direct_correct": direct_ok,
                "tot_answer": tot_answer,
                "tot_correct": tot_ok,
                "tot_status": result.status,
                "tot_verification": result.verification,
                "tot_nodes": result.metrics.generated_nodes,
                "direct_seconds": elapsed,
                "tot_seconds": result.metrics.duration_seconds,
                "direct_provider_calls": 1,
                "direct_input_tokens": direct.input_tokens,
                "direct_output_tokens": direct.output_tokens,
                "tot_provider_calls": result.metrics.provider_calls,
                "tot_input_tokens": result.metrics.input_tokens,
                "tot_output_tokens": result.metrics.output_tokens,
            }
        )

    count = len(dataset)
    return {
        "dataset_size": count,
        "provider": provider.name,
        "model": provider.model_name,
        "strategy": config.strategy,
        "configuration": {
            "max_depth": config.max_depth,
            "max_nodes": config.max_nodes,
            "branching_factor": config.branching_factor,
            "beam_width": config.beam_width,
            "mcts_iterations": config.mcts_iterations,
            "temperature": config.temperature,
            "random_seed": config.random_seed,
        },
        "metrics": {
            "direct_exact_match_accuracy": baseline_correct / count,
            "tot_exact_match_accuracy": tot_correct / count,
            "accuracy_delta_percentage_points": (tot_correct - baseline_correct) * 100 / count,
            "direct_mean_latency_seconds": baseline_seconds / count,
            "tot_mean_latency_seconds": tot_seconds / count,
            "direct_provider_calls": baseline_calls,
            "tot_provider_calls": tot_calls,
            "direct_input_tokens": baseline_input_tokens,
            "direct_output_tokens": baseline_tokens,
            "tot_input_tokens": tot_input_tokens,
            "tot_output_tokens": tot_tokens,
            "tot_generated_nodes": tot_nodes,
            "tot_mean_generated_nodes_per_problem": tot_nodes / count,
        },
        "records": records,
        "limitations": [
            "Exact-match accuracy is only as meaningful as the dataset's answer key and normalization.",
            "Provider-reported scores and model-reported solution flags are not calibrated probabilities.",
            "Latency includes local model loading/runtime effects and is not a hardware-independent metric.",
            "This paired harness does not establish statistical significance; use larger datasets and repeated seeds.",
        ],
    }
