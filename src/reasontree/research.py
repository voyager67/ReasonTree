"""Reproducible, paired and budget-matched search-strategy experiments.

This module deliberately reports observations, not claims of causal or general
reasoning improvement. Statistical tests are paired at the problem/seed/repeat
unit and Holm-adjusted across the reported pairwise comparisons.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import statistics
import time
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from itertools import combinations
from typing import Any

from reasontree.engine import ReasoningEngine
from reasontree.models import ProviderResponse, SearchConfig
from reasontree.providers.base import ModelProvider
from reasontree.scoring import normalize_answer
from reasontree.tasks.base import ReasoningTask
from reasontree.tasks.factory import create_domain_task

_BUDGET_FIELDS = {
    "max_depth", "max_nodes", "branching_factor", "beam_width", "mcts_iterations",
    "max_runtime_seconds", "max_provider_calls", "max_backtracks", "checkpoint_interval",
    "mcts_rollout_depth", "mcts_rollout_candidates", "provider_max_retries",
    "provider_retry_backoff_seconds", "stop_on_first_solution",
}
_ABLATION_FIELDS = {
    "exploration_constant", "temperature", "rollout_policy", "value_estimator",
    "task_value_weight", "backup_policy", "discount_gamma", "candidate_ranking",
    "diversity_mode", "adaptive_pruning", "pruning_delta", "diversity_weight",
}


def _normalise(value: Any, mode: str = "exact_normalized") -> str:
    return normalize_answer(value, mode)


def _lookup(state: Any, key: str) -> Any:
    value = state
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _new_task(item: dict[str, Any], *, discover_plugins: bool) -> ReasoningTask:
    if item.get("domain"):
        payload = item.get("payload")
        if not isinstance(payload, dict):
            raise ValueError(f"dataset item {item.get('id')} has a domain but no object payload")
        return create_domain_task(str(item["domain"]), payload, discover_plugins=discover_plugins)
    question = str(item["question"])
    return ReasoningTask(
        name=str(item["id"]), objective=question,
        success_criteria=str(item["goal"]),
        initial_state=item.get("initial_state", {"question": question, "answer": None, "working_state": []}),
        constraints=tuple(item.get("constraints", [])),
        state_schema=str(item.get("state_schema", "A JSON object with a concise answer field.")),
    )


def _score(
    item: dict[str, Any], task: ReasoningTask, state: dict[str, Any], *, verified: bool
) -> tuple[bool, Any]:
    if item.get("scoring_method") == "verified_execution":
        return bool(verified), "VERIFIED" if verified else "NOT_VERIFIED"
    actual = _lookup(state, str(item.get("answer_key", "answer")))
    expected = item["expected_answer"]
    return _normalise(actual, str(item.get("scoring_method", "exact_normalized"))) == _normalise(
        expected, str(item.get("scoring_method", "exact_normalized"))
    ), actual


def _paired_permutation_p(values: list[float], *, seed: int, samples: int = 20_000) -> float:
    """Two-sided paired sign-flip test on per-problem mean accuracy differences.

    Repeated seeds are averaged within each problem before testing, avoiding the
    common pseudo-replication error of treating repeated runs as independent tasks.
    """
    if not values:
        return 1.0
    observed = abs(statistics.fmean(values))
    if all(value == 0 for value in values):
        return 1.0
    n = len(values)
    if n <= 20:
        total = 1 << n
        extreme = 0
        for mask in range(total):
            signed_sum = sum(value if (mask >> index) & 1 else -value for index, value in enumerate(values))
            if abs(signed_sum / n) >= observed - 1e-15:
                extreme += 1
        return extreme / total
    rng = random.Random(seed)
    extreme = 0
    for _ in range(samples):
        signed_mean = sum(value if rng.getrandbits(1) else -value for value in values) / n
        if abs(signed_mean) >= observed - 1e-15:
            extreme += 1
    # Add-one correction prevents a zero Monte Carlo p-value.
    return (extreme + 1) / (samples + 1)


def _holm(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running = 0.0
    for rank, original_index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[original_index])
        running = max(running, value)
        adjusted[original_index] = running
    return adjusted


def _bootstrap_mean_ci(values: list[float], *, seed: int, samples: int = 2000) -> list[float] | None:
    if not values:
        return None
    if len(values) == 1:
        return [values[0], values[0]]
    rng = random.Random(seed)
    count = len(values)
    means = [sum(values[rng.randrange(count)] for _ in range(count)) / count for _ in range(samples)]
    means.sort()
    return [means[int(0.025 * (samples - 1))], means[int(0.975 * (samples - 1))]]


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - index) + ordered[high] * (index - low)


def _hardware_metadata() -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor() or None,
    }
    try:
        from reasontree.providers.capabilities import inspect_hardware
        metadata["hardware"] = inspect_hardware().to_dict()
    except Exception as exc:  # diagnostics must not prevent an experiment
        metadata["hardware_error"] = type(exc).__name__
    return metadata


def _run_condition(
    item: dict[str, Any], provider: ModelProvider, config: SearchConfig, *, discover_plugins: bool
) -> dict[str, Any]:
    task = _new_task(item, discover_plugins=discover_plugins)
    started = time.perf_counter()
    try:
        engine = ReasoningEngine(provider, config=config)
        result = engine.solve(task)
        final_state = result.solution_path[-1]["state"] if result.solution_path else {}
        correct, actual = _score(
            item, task, final_state,
            verified=result.found_solution and result.verification == "verified",
        )
        return {
            "status": result.status,
            "correct": bool(correct),
            "actual": actual,
            "verification": result.verification,
            "found_solution": result.found_solution,
            "provider_calls": result.metrics.provider_calls,
            "input_tokens": result.metrics.input_tokens,
            "output_tokens": result.metrics.output_tokens,
            "token_usage_observations": result.metrics.token_usage_observations,
            "generated_nodes": result.metrics.generated_nodes,
            "max_depth_reached": result.metrics.max_depth_reached,
            "latency_seconds": time.perf_counter() - started,
            "provider_retries": result.metrics.provider_retries,
            "provider_failures": result.metrics.provider_failures,
            "stop_reason": result.stop_reason,
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "error", "correct": False, "actual": None,
            "verification": "not_found", "found_solution": False,
            "provider_calls": 0, "input_tokens": 0, "output_tokens": 0,
            "token_usage_observations": 0, "generated_nodes": 0,
            "max_depth_reached": 0, "latency_seconds": time.perf_counter() - started,
            "provider_retries": 0, "provider_failures": 1,
            "stop_reason": "condition_error", "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
        }


_DIRECT_IMMUTABLE_KEYS = (
    "givens", "target", "variables", "left", "right", "premises", "conclusion",
    "matrix", "rhs", "problem", "test_cases", "test_harness", "entry_point", "evidence",
)


def _direct_state_preserves_task(task: ReasoningTask, state: dict[str, Any]) -> bool:
    """Prevent a direct-answer candidate from altering immutable puzzle/verifier inputs."""
    if not isinstance(state, dict) or not state:
        return False
    for key in _DIRECT_IMMUTABLE_KEYS:
        if key in task.initial_state and state.get(key) != task.initial_state[key]:
            return False
    if task.metadata.get("domain") == "arithmetic" and isinstance(task.metadata.get("inputs"), list):
        remaining = state.get("remaining")
        if not isinstance(remaining, list) or len(remaining) != 1 or not isinstance(remaining[0], dict):
            return False
        expr = remaining[0].get("expression")
        if not isinstance(expr, str):
            return False
        import ast

        from reasontree.tasks.game24 import _safe_expression_value
        try:
            tree = ast.parse(expr, mode="eval")
            literals = sorted(
                node.value for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool)
            )
            if literals != sorted(task.metadata["inputs"]):
                return False
            if _safe_expression_value(expr) != 24:
                return False
        except (SyntaxError, ValueError, ZeroDivisionError):
            return False
    return True


def _attempt_count(value: Any, *, default: int = 1, minimum: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, parsed)


def _run_direct(
    item: dict[str, Any], provider: ModelProvider, *, temperature: float, seed: int,
    discover_plugins: bool,
) -> dict[str, Any]:
    task = _new_task(item, discover_plugins=discover_plugins)
    answer = getattr(provider, "answer", None)
    started = time.perf_counter()
    if not callable(answer):
        return {"status": "unsupported", "correct": False, "actual": None,
                "verification": "not_found", "found_solution": False,
                "provider_calls": 0, "input_tokens": 0, "output_tokens": 0,
                "token_usage_observations": 0, "generated_nodes": 0,
                "max_depth_reached": 0, "latency_seconds": 0.0,
                "provider_retries": 0, "provider_failures": 0,
                "stop_reason": "provider_has_no_answer_method", "error": None}
    try:
        response: ProviderResponse = answer(task, temperature=temperature, seed=seed)
    except Exception as exc:
        attempts = _attempt_count(getattr(exc, "provider_attempts", 1))
        return {
            "status": "error", "correct": False, "actual": None,
            "verification": "not_found", "found_solution": False,
            "provider_calls": attempts, "input_tokens": 0, "output_tokens": 0,
            "token_usage_observations": 0, "generated_nodes": 0,
            "max_depth_reached": 0, "latency_seconds": time.perf_counter() - started,
            "provider_retries": max(0, attempts - 1),
            "provider_failures": attempts, "stop_reason": "direct_answer_error",
            "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
        }

    attempts = _attempt_count(response.raw_metadata.get("provider_attempts", 1), minimum=1)
    input_tokens = response.input_tokens or 0
    output_tokens = response.output_tokens or 0
    token_observations = int(response.input_tokens is not None or response.output_tokens is not None)
    state: dict[str, Any] = {}
    try:
        state = response.candidates[0].state if response.candidates else {}
        if task.verifier is not None:
            if _direct_state_preserves_task(task, state):
                verified, _ = task.goal_status(state)
            else:
                verified = False
        else:
            verified = False
        correct, actual = _score(item, task, state, verified=verified)
    except Exception as exc:
        # A verifier/sandbox failure is an evaluation failure, not a provider
        # request failure. Retain the successful provider's usage in the report.
        return {
            "status": "error", "correct": False, "actual": None,
            "verification": "not_found", "found_solution": bool(state),
            "provider_calls": attempts, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "token_usage_observations": token_observations,
            "generated_nodes": 0, "max_depth_reached": 0,
            "latency_seconds": time.perf_counter() - started,
            "provider_retries": attempts - 1, "provider_failures": attempts - 1,
            "stop_reason": "direct_answer_verification_error",
            "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
        }
    return {
        "status": "completed", "correct": bool(correct), "actual": actual,
        "verification": "verified" if verified else ("model_reported" if state else "not_found"),
        "found_solution": bool(state), "provider_calls": attempts,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "token_usage_observations": token_observations, "generated_nodes": 0,
        "max_depth_reached": 0, "latency_seconds": time.perf_counter() - started,
        "provider_retries": attempts - 1, "provider_failures": attempts - 1,
        "stop_reason": "single_pass_answer", "error": None,
    }


def run_research_experiment(
    dataset: list[dict[str, Any]],
    provider: ModelProvider,
    config: SearchConfig,
    *,
    strategies: tuple[str, ...] = ("bfs", "dfs", "beam", "mcts"),
    seeds: tuple[int, ...] = (42, 43, 44),
    repetitions: int = 1,
    ablations: dict[str, dict[str, Any]] | None = None,
    include_direct_baseline: bool = True,
    master_seed: int = 2026,
    bootstrap_samples: int = 2000,
    discover_plugins: bool = False,
    dataset_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run matched multi-strategy experiments and paired statistical comparisons.

    Search budgets are locked across strategies and ablations. Ablations may alter
    only policy parameters; resource ceilings cannot be changed condition-by-condition.
    """
    experiment_started = time.perf_counter()
    experiment_started_at_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if dataset_provenance is not None:
        if not isinstance(dataset_provenance, dict):
            raise TypeError("dataset_provenance must be a JSON object")
        try:
            json.dumps(dataset_provenance, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("dataset_provenance must contain finite JSON-compatible values") from exc
    if not dataset:
        raise ValueError("dataset must not be empty")
    try:
        # Validate the complete dataset before the first model request. This also
        # catches NaN/Infinity, which Python's JSON decoder otherwise accepts.
        json.dumps(dataset, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("dataset must contain finite JSON-compatible values") from exc
    ids: list[str] = []
    for index, item in enumerate(dataset, 1):
        if not isinstance(item, dict):
            raise ValueError(f"dataset item {index} must be a JSON object")
        record_id = item.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"dataset item {index} must have a non-empty string id")
        ids.append(record_id)
        for field_name in ("question", "goal"):
            value = item.get(field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"dataset item {record_id!r} needs a non-empty {field_name}")
        if "expected_answer" not in item:
            raise ValueError(f"dataset item {record_id!r} is missing expected_answer")
        if not isinstance(item.get("initial_state", {"question": item["question"]}), dict):
            raise ValueError(f"dataset item {record_id!r} initial_state must be an object")
        constraints = item.get("constraints", [])
        if not isinstance(constraints, list) or any(not isinstance(value, str) for value in constraints):
            raise ValueError(f"dataset item {record_id!r} constraints must be a list of strings")
        scoring_method = item.get("scoring_method")
        if scoring_method not in {None, "exact_normalized", "math_normalized", "multiple_choice_letter", "verified_execution"}:
            raise ValueError(f"dataset item {record_id!r} uses unsupported scoring_method {scoring_method!r}")
        if scoring_method == "verified_execution" and item.get("domain") != "sandboxed_python":
            raise ValueError(f"dataset item {record_id!r}: verified_execution requires sandboxed_python")
        if item.get("domain") is not None:
            payload = item.get("payload")
            if not isinstance(item["domain"], str) or not item["domain"].strip() or not isinstance(payload, dict):
                raise ValueError(f"dataset item {record_id!r} requires a domain string and object payload")
            # Construct once during preflight to validate the domain payload and
            # plugin contract before incurring provider calls. The real run gets
            # a fresh task/verifier instance to prevent state/cache leakage.
            task = create_domain_task(item["domain"], payload, discover_plugins=discover_plugins)
            if task.verifier is None:
                raise ValueError(f"dataset item {record_id!r} domain has no verifier")
    if len(set(ids)) != len(ids):
        raise ValueError("dataset item IDs must be unique for paired analysis")
    if not strategies or any(item not in {"bfs", "dfs", "beam", "mcts"} for item in strategies):
        raise ValueError("strategies must be selected from bfs, dfs, beam and mcts")
    if len(set(strategies)) != len(strategies):
        raise ValueError("strategies must not contain duplicates")
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty tuple of integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique; use repetitions to repeat a seed intentionally")
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise ValueError("master_seed must be an integer")
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or not 1 <= repetitions <= 100:
        raise ValueError("repetitions must be between 1 and 100")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or not 100 <= bootstrap_samples <= 50_000:
        raise ValueError("bootstrap_samples must be between 100 and 50,000")

    ablations = ablations or {"default": {}}
    if "default" not in ablations:
        ablations = {"default": {}, **ablations}
    valid_config = {item.name for item in fields(SearchConfig)}
    conditions: list[tuple[str, str, str, dict[str, Any]]] = []
    for strategy in strategies:
        for ablation_name, overrides in sorted(ablations.items()):
            if not isinstance(overrides, dict):
                raise TypeError(f"ablation {ablation_name!r} must be a JSON object")
            forbidden = set(overrides) & _BUDGET_FIELDS
            unknown = set(overrides) - _ABLATION_FIELDS
            if forbidden:
                raise ValueError(f"ablations cannot change shared search budgets: {', '.join(sorted(forbidden))}")
            if unknown:
                raise ValueError(f"unsupported ablation fields: {', '.join(sorted(unknown))}; valid: {', '.join(sorted(_ABLATION_FIELDS & valid_config))}")
            # Construction here validates each ablation before any model call is made.
            replace(config, **{"strategy": strategy, **overrides})
            name = strategy if ablation_name == "default" else f"{strategy}:{ablation_name}"
            conditions.append((name, strategy, ablation_name, overrides))

    direct_capability = getattr(provider, "supports_direct_answer", None)
    direct_supported = (
        bool(direct_capability) if isinstance(direct_capability, bool)
        else callable(getattr(provider, "answer", None))
    )
    run_direct = bool(include_direct_baseline and direct_supported)
    condition_names = (["direct"] if run_direct else []) + [item[0] for item in conditions]
    observations: list[dict[str, Any]] = []
    schedule_rng = random.Random(master_seed)

    for item in dataset:
        for repeat in range(repetitions):
            for seed in seeds:
                schedule: list[tuple[str, str, str, dict[str, Any]]] = []
                if run_direct:
                    schedule.append(("direct", "direct", "default", {}))
                schedule.extend(conditions)
                schedule_rng.shuffle(schedule)
                for schedule_position, (condition_name, strategy, ablation_name, overrides) in enumerate(schedule):
                    if strategy == "direct":
                        metrics = _run_direct(
                            item, provider, temperature=config.temperature, seed=seed,
                            discover_plugins=discover_plugins,
                        )
                        selected_strategy = "direct"
                    else:
                        selected = replace(config, **{"strategy": strategy, "random_seed": seed, **overrides})
                        metrics = _run_condition(item, provider, selected, discover_plugins=discover_plugins)
                        selected_strategy = strategy
                    observations.append({
                        "id": str(item["id"]), "repeat": repeat, "seed": seed,
                        "schedule_position": schedule_position,
                        "condition": condition_name, "strategy": selected_strategy,
                        "ablation": ablation_name, **metrics,
                    })

    summary: dict[str, Any] = {}
    for condition in condition_names:
        rows = [row for row in observations if row["condition"] == condition]
        n = len(rows)
        by_problem: dict[str, list[float]] = {}
        for row in rows:
            by_problem.setdefault(row["id"], []).append(float(bool(row["correct"])))
        problem_means = {key: statistics.fmean(values) for key, values in by_problem.items()}
        latencies = [float(row["latency_seconds"]) for row in rows]
        summary[condition] = {
            "n_trials": n,
            "n_problems": len(problem_means),
            "accuracy": statistics.fmean(problem_means.values()) if problem_means else None,
            "accuracy_problem_cluster_bootstrap_95_ci": _bootstrap_mean_ci(
                list(problem_means.values()), seed=master_seed + len(summary), samples=bootstrap_samples
            ),
            "verified_rate": sum(row["verification"] == "verified" for row in rows) / n if n else None,
            "solution_rate": sum(bool(row["found_solution"]) for row in rows) / n if n else None,
            "error_rate": sum(row["status"] == "error" for row in rows) / n if n else None,
            "mean_latency_seconds": statistics.fmean(latencies) if latencies else None,
            "p50_latency_seconds": _percentile(latencies, 0.50),
            "p95_latency_seconds": _percentile(latencies, 0.95),
            "mean_provider_calls": statistics.fmean(row["provider_calls"] for row in rows) if rows else None,
            "mean_generated_nodes": statistics.fmean(row["generated_nodes"] for row in rows) if rows else None,
            "input_tokens_total": sum(row["input_tokens"] for row in rows),
            "output_tokens_total": sum(row["output_tokens"] for row in rows),
            "token_usage_coverage": sum(row["token_usage_observations"] > 0 for row in rows) / n if n else None,
            "provider_retries_total": sum(row["provider_retries"] for row in rows),
            "provider_failures_total": sum(row["provider_failures"] for row in rows),
            "stop_reasons": dict(sorted({reason: sum(row["stop_reason"] == reason for row in rows) for reason in {row["stop_reason"] for row in rows}}.items())),
        }

    # Pair trials by problem/seed/repetition, then average repeated runs within
    # each problem. Problems—not seeds—are the independent statistical units.
    lookup = {(row["id"], row["seed"], row["repeat"], row["condition"]): row for row in observations}
    task_units = sorted({row["id"] for row in observations})
    comparisons: list[dict[str, Any]] = []
    for left, right in combinations(condition_names, 2):
        per_problem_differences: list[float] = []
        paired_runs = 0
        excluded_error_trials = 0
        for problem_id in task_units:
            run_differences: list[float] = []
            for seed in seeds:
                for repeat in range(repetitions):
                    a = lookup.get((problem_id, seed, repeat, left))
                    b = lookup.get((problem_id, seed, repeat, right))
                    if a is not None and b is not None:
                        if a["status"] != "error" and b["status"] != "error":
                            run_differences.append(float(bool(a["correct"])) - float(bool(b["correct"])))
                        else:
                            excluded_error_trials += 1
            if run_differences:
                per_problem_differences.append(statistics.fmean(run_differences))
                paired_runs += len(run_differences)
        p_value = _paired_permutation_p(
            per_problem_differences, seed=master_seed + len(comparisons)
        )
        comparisons.append({
            "condition_a": left, "condition_b": right,
            "paired_problems": len(per_problem_differences), "paired_trials": paired_runs,
            "excluded_error_trials": excluded_error_trials,
            "mean_problem_accuracy_delta_a_minus_b": statistics.fmean(per_problem_differences) if per_problem_differences else None,
            "paired_problem_bootstrap_95_ci": _bootstrap_mean_ci(
                per_problem_differences, seed=master_seed + 10_000 + len(comparisons), samples=bootstrap_samples
            ),
            "paired_permutation_p_value": p_value,
        })
    adjusted = _holm([item["paired_permutation_p_value"] for item in comparisons])
    for item, corrected in zip(comparisons, adjusted, strict=True):
        item["holm_adjusted_p_value"] = corrected

    dataset_canonical = json.dumps(dataset, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    config_payload = asdict(config)
    from reasontree.prompts import DIRECT_SYSTEM_PROMPT, SYSTEM_PROMPT
    prompt_hashes = {
        "search_system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "direct_system_prompt_sha256": hashlib.sha256(DIRECT_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
    }
    # Prefer the imported module version: an unrelated globally installed wheel
    # can otherwise shadow the version of the source checkout actually running.
    try:
        from reasontree import __version__ as reasontree_version
    except Exception:
        try:
            from importlib.metadata import version as package_version
            reasontree_version = package_version("reasontree")
        except Exception:
            reasontree_version = "unknown"
    return {
        "schema_version": "1.1",
        "experiment": {
            "reasontree_version": reasontree_version,
            "started_at_utc": experiment_started_at_utc,
            "duration_seconds": time.perf_counter() - experiment_started,
            "provider": provider.name,
            "model": provider.model_name,
            "dataset_size": len(dataset),
            "dataset_sha256": hashlib.sha256(dataset_canonical.encode("utf-8")).hexdigest(),
            "dataset_hash_method": "SHA-256 of canonical sorted-key JSON for the converted records; this is not the original source-file hash.",
            "dataset_provenance": dataset_provenance or {"status": "not_provided"},
            "prompt_hashes": prompt_hashes,
            "prompt_hash_method": "SHA-256 of the exact system-prompt strings used by the direct and search conditions.",
            "strategies": list(strategies),
            "seeds": list(seeds),
            "repetitions": repetitions,
            "master_seed": master_seed,
            "condition_order": "randomized per item/repetition/seed using master_seed",
            "schedule_positions_recorded": True,
            "direct_baseline_included": run_direct,
            "direct_baseline_supported": direct_supported,
            "base_search_configuration": config_payload,
            "budget_matching": {key: config_payload[key] for key in sorted(_BUDGET_FIELDS)},
            "ablations": ablations,
            "hardware": _hardware_metadata(),
        },
        "summary": summary,
        "pairwise_comparisons": comparisons,
        "observations": observations,
        "statistical_methods": {
            "accuracy_interval": "problem-clustered percentile bootstrap interval, 95% confidence",
            "paired_difference_interval": f"paired percentile bootstrap, {bootstrap_samples} resamples, 95% interval",
            "paired_test": "two-sided paired sign-flip permutation test on per-problem mean accuracy differences; repeated seeds are averaged within problem",
            "multiple_testing": "Holm-Bonferroni step-down correction across all pairwise comparisons",
            "interpretation": "Statistical significance does not establish practical importance or generalization beyond this dataset/model/runtime.",
        },
        "limitations": [
            "Exact-match accuracy depends on dataset answer extraction and normalization; inspect records and failure cases.",
            "Model calls may be nondeterministic even when a seed is provided; record backend/model versions and rerun seeds.",
            "Input/output token totals are provider-reported; token_usage_coverage shows how often token metadata was available.",
            "Latency depends on hardware, model loading, provider queueing and randomized run order; report environment metadata.",
            "Only declared search budgets are locked across conditions; provider-side limits and vendor throttling may still vary.",
            "Problems are the independent units for paired inference; repeated seeds/repetitions are averaged within problem to avoid pseudo-replication.",
            "A significant p-value is not an accuracy guarantee and does not prove that a strategy is generally superior.",
        ],
    }
