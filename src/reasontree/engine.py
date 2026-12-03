"""Bounded, resumable Tree-of-Thought search with verifier-aware evaluation."""

from __future__ import annotations

import errno
import hashlib
import inspect
import json
import math
import random
import re
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError

from reasontree.cancellation import CancellationToken, SearchCancelled
from reasontree.models import (
    Candidate,
    ProviderResponse,
    RunMetrics,
    SearchConfig,
    SearchNode,
    SolveResult,
)
from reasontree.providers.base import ModelProvider
from reasontree.storage import save_json_atomic
from reasontree.tasks.base import ReasoningTask

EventCallback = Callable[[dict[str, Any]], None]
_CHECKPOINT_VERSION = 1


class CheckpointError(ValueError):
    """Raised when a checkpoint is invalid or incompatible with the requested run."""


class ReasoningEngine:
    """Execute bounded search over provider-proposed successor states.

    Search utility is explicitly separate from correctness: task verifiers determine
    terminal validity, while configurable estimators only guide exploration.
    """

    def __init__(
        self,
        provider: ModelProvider,
        *,
        config: SearchConfig | None = None,
        on_event: EventCallback | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.provider = provider
        self.config = config or SearchConfig()
        self.on_event = on_event
        self.checkpoint_path = Path(checkpoint_path).expanduser() if checkpoint_path else None
        self.nodes: dict[str, SearchNode] = {}
        self.metrics = RunMetrics()
        self._seen_states: set[str] = set()
        self._started = 0.0
        self._prior_duration = 0.0
        self._run_id = uuid.uuid4().hex[:12]
        self._budget_hit = False
        self._rng = random.Random(self.config.random_seed)
        self._cancellation_token = CancellationToken()
        self._task: ReasoningTask | None = None
        self._search_state: dict[str, Any] = {}
        self._checkpoint_pending = 0
        try:
            signature = inspect.signature(self.provider.propose)
            self._provider_accepts_token = (
                "cancellation_token" in signature.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
            )
        except (TypeError, ValueError):
            self._provider_accepts_token = False
        try:
            signature = inspect.signature(self.provider.propose)
            self._provider_accepts_call_budget = (
                "provider_call_budget" in signature.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
            )
        except (TypeError, ValueError):
            self._provider_accepts_call_budget = False

    def solve(
        self,
        task: ReasoningTask,
        *,
        cancellation_token: CancellationToken | None = None,
        resume_from: str | Path | dict[str, Any] | None = None,
    ) -> SolveResult:
        """Run a task, optionally resuming from a previous atomic checkpoint.

        ``cancellation_token`` is cooperative. Custom providers can support immediate
        in-flight cancellation by accepting a ``cancellation_token`` keyword argument.
        Otherwise cancellation is observed when the current provider call returns or times out.
        """
        self._task = task
        self._cancellation_token = cancellation_token or CancellationToken()
        self._started = time.perf_counter()
        self._budget_hit = False
        self._rng = random.Random(self.config.random_seed)

        if resume_from is not None:
            self._restore_checkpoint(task, resume_from)
            self.metrics.resumed_from_checkpoint = True
        else:
            self.nodes = {}
            self.metrics = RunMetrics()
            self._seen_states = set()
            self._prior_duration = 0.0
            self._run_id = uuid.uuid4().hex[:12]
            root_state = self._json_clone(task.initial_state)
            root_goal, root_note = task.goal_status(root_state)
            root = SearchNode(
                id="n0", state=root_state, parent_id=None, action="Initial state",
                summary="Starting point", depth=0,
                score=self._evaluate(task, root_state, 0.5),
                terminal=root_goal, verified=root_goal,
                verification_note=root_note,
            )
            self.nodes[root.id] = root
            self._seen_states.add(self._state_key(task, root.state))
            self._search_state = self._initial_search_state()

        self._emit("run_started", {
            "run_id": self._run_id, "task": task.name, "strategy": self.config.strategy,
            "resumed": self.metrics.resumed_from_checkpoint,
        })
        self._save_checkpoint(force=True)
        cancelled = False
        try:
            self._check_cancelled()
            if self.nodes["n0"].terminal:
                stop_reason = "Initial state already satisfies the verified goal."
            elif self.config.strategy == "bfs":
                stop_reason = self._run_bfs(task)
            elif self.config.strategy == "dfs":
                stop_reason = self._run_dfs(task)
            elif self.config.strategy == "beam":
                stop_reason = self._run_beam(task)
            else:
                stop_reason = self._run_mcts(task)
        except _BudgetReached as exc:
            stop_reason = str(exc)
            self._budget_hit = True
            self.metrics.duration_seconds = self._prior_duration + time.perf_counter() - self._started
            self.metrics.tree_nodes = len(self.nodes)
            self._save_checkpoint(force=True)
        except SearchCancelled as exc:
            cancelled = True
            stop_reason = str(exc)
            self.metrics.duration_seconds = self._prior_duration + time.perf_counter() - self._started
            self.metrics.tree_nodes = len(self.nodes)
            self._save_checkpoint(force=True)
            self._emit("run_cancelled", {"reason": stop_reason})
        except Exception as exc:
            self.metrics.duration_seconds = self._prior_duration + time.perf_counter() - self._started
            self.metrics.tree_nodes = len(self.nodes)
            self._save_checkpoint(force=True)
            self._emit("run_error", {"error_type": type(exc).__name__, "message": str(exc)})
            best = self._best_node()
            return SolveResult(
                run_id=self._run_id, status="error", found_solution=False,
                verification="not_found", best_node_id=best.id,
                solution_path=self._path(best.id), nodes=[node.to_dict() for node in self.nodes.values()],
                metrics=self.metrics, stop_reason=f"Search failed: {type(exc).__name__}: {exc}",
                task_name=task.name, strategy=self.config.strategy,
                checkpoint_path=str(self.checkpoint_path) if self.checkpoint_path else None,
            )

        self.metrics.duration_seconds = self._prior_duration + time.perf_counter() - self._started
        self.metrics.tree_nodes = len(self.nodes)
        goal_nodes = [node for node in self.nodes.values() if node.terminal]
        best = min(goal_nodes, key=lambda item: (not item.verified, item.depth, -item.score, item.id)) if goal_nodes else self._best_node()
        found = bool(goal_nodes)
        verification: Literal["verified", "model_reported", "not_found"] = (
            ("verified" if best.verified else "model_reported") if found else "not_found"
        )
        status: Literal["solution_found", "budget_exhausted", "search_exhausted", "cancelled", "error"] = (
            "solution_found" if found else (
                "cancelled" if cancelled else ("budget_exhausted" if self._budget_hit else "search_exhausted")
            )
        )
        self._save_checkpoint(force=True)
        self._emit("run_finished", {
            "status": status, "tree_nodes": len(self.nodes),
            "provider_calls": self.metrics.provider_calls,
            "backtracks": self.metrics.backtracks,
            "rollout_calls": self.metrics.rollout_calls,
        })
        return SolveResult(
            run_id=self._run_id, status=status, found_solution=found,
            verification=verification, best_node_id=best.id,
            solution_path=self._path(best.id), nodes=[node.to_dict() for node in self.nodes.values()],
            metrics=self.metrics, stop_reason=stop_reason, task_name=task.name,
            strategy=self.config.strategy,
            checkpoint_path=str(self.checkpoint_path) if self.checkpoint_path else None,
        )

    def _initial_search_state(self) -> dict[str, Any]:
        if self.config.strategy == "mcts":
            return {"iteration": 0}
        if self.config.strategy == "beam":
            return {"frontier": ["n0"]}
        return {"frontier": ["n0"]}

    def _run_bfs(self, task: ReasoningTask) -> str:
        queue: deque[str] = deque(self._search_state.get("frontier", ["n0"]))
        while queue:
            self._check_stop()
            node_id = queue.popleft()
            node = self.nodes[node_id]
            self._search_state = {"frontier": [node_id, *queue]}
            self._save_checkpoint()
            if node.terminal:
                if self.config.stop_on_first_solution:
                    return "BFS reached a terminal state; verifier status is recorded separately."
                self._search_state = {"frontier": list(queue)}
                self._save_checkpoint()
                continue
            if node.depth < self.config.max_depth:
                children = [self.nodes[item] for item in node.children] if node.expanded else self._expand(task, node)
                if self.config.stop_on_first_solution and any(child.terminal for child in children):
                    return "BFS reached a terminal state; verifier status is recorded separately."
                queue.extend(child.id for child in children if not child.terminal)
            self._search_state = {"frontier": list(queue)}
            self._save_checkpoint()
        if any(item.terminal for item in self.nodes.values()):
            return "BFS completed with one or more retained terminal states; verifier status is recorded separately."
        return "BFS frontier exhausted before a solution was found."

    def _run_dfs(self, task: ReasoningTask) -> str:
        stack = list(self._search_state.get("frontier", ["n0"]))
        while stack:
            self._check_stop()
            node_id = stack.pop()
            node = self.nodes[node_id]
            # Preserve LIFO order on checkpoint so resuming retries node_id first.
            self._search_state = {"frontier": [*stack, node_id]}
            self._save_checkpoint()
            if node.terminal:
                if self.config.stop_on_first_solution:
                    return "DFS reached a terminal state; verifier status is recorded separately."
                self._search_state = {"frontier": list(stack)}
                self._save_checkpoint()
                continue
            if node.depth >= self.config.max_depth:
                self._search_state = {"frontier": list(stack)}
                self._record_backtrack()
                continue
            children = [self.nodes[item] for item in node.children] if node.expanded else self._expand(task, node)
            if not children:
                self._search_state = {"frontier": list(stack)}
                self._record_backtrack()
                continue
            if self.config.stop_on_first_solution and any(child.terminal for child in children):
                ordered = sorted(children, key=lambda child: (child.score, child.id))
                stack.extend(child.id for child in ordered)
                self._search_state = {"frontier": list(stack)}
                return "DFS reached a terminal state; verifier status is recorded separately."
            # LIFO: push low-ranked non-terminal alternatives first so the best is explored first.
            ordered = sorted((child for child in children if not child.terminal), key=lambda child: (child.score, child.id))
            stack.extend(child.id for child in ordered)
            self._search_state = {"frontier": list(stack)}
            self._save_checkpoint()
        if any(item.terminal for item in self.nodes.values()):
            return "DFS completed with one or more retained terminal states; verifier status is recorded separately."
        return "DFS exhausted all retained alternatives."

    def _record_backtrack(self) -> None:
        self.metrics.backtracks += 1
        self._emit("backtrack", {"count": self.metrics.backtracks})
        if self.metrics.backtracks >= self.config.max_backtracks:
            self._budget_hit = True
            raise _BudgetReached("DFS reached the configured backtracking limit.")

    def _run_beam(self, task: ReasoningTask) -> str:
        frontier = [self.nodes[item] for item in self._search_state.get("frontier", ["n0"])]
        while frontier:
            self._check_stop()
            self._search_state = {"frontier": [node.id for node in frontier]}
            self._save_checkpoint()
            candidates: list[SearchNode] = []
            for node in frontier:
                self._check_stop()
                if node.terminal:
                    if self.config.stop_on_first_solution:
                        return "Beam search reached a terminal state; verifier status is recorded separately."
                    continue
                if node.depth < self.config.max_depth:
                    children = [self.nodes[item] for item in node.children] if node.expanded else self._expand(task, node)
                    candidates.extend(children)
                if self.config.stop_on_first_solution and any(item.terminal for item in candidates):
                    return "Beam search reached a terminal state; verifier status is recorded separately."
            expandable = [item for item in candidates if not item.terminal]
            frontier = self._rank_diverse(task, expandable)[: self.config.beam_width]
            self._search_state = {"frontier": [node.id for node in frontier]}
            self._save_checkpoint()
        if any(item.terminal for item in self.nodes.values()):
            return "Beam search completed with one or more retained terminal states; verifier status is recorded separately."
        return "Beam frontier exhausted before a solution was found."

    def _run_mcts(self, task: ReasoningTask) -> str:
        root = self.nodes["n0"]
        start_iteration = int(self._search_state.get("iteration", 0))
        for iteration in range(start_iteration, self.config.mcts_iterations):
            self._check_stop()
            self._search_state = {"iteration": iteration}
            self._save_checkpoint()
            node = root
            while node.expanded and node.children and node.depth < self.config.max_depth and not node.terminal:
                self._check_stop()
                node = self._select_ucb_child(node)
            if node.terminal:
                reward = 1.0 if node.verified else node.score
            else:
                created = self._expand(task, node) if node.depth < self.config.max_depth else []
                if created:
                    node = max(created, key=lambda child: (child.score, child.id))
                reward = self._rollout(task, node)
            distance = 0
            cursor: SearchNode | None = node
            while cursor is not None:
                cursor.visits += 1
                backed_up = (
                    reward * (self.config.discount_gamma ** distance)
                    if self.config.backup_policy == "discounted_mean" else reward
                )
                cursor.value_sum += backed_up
                cursor.value_max = max(cursor.value_max, backed_up)
                cursor = self.nodes.get(cursor.parent_id) if cursor.parent_id else None
                distance += 1
            self._search_state = {"iteration": iteration + 1}
            self._save_checkpoint()
            if self.config.stop_on_first_solution and any(item.terminal for item in self.nodes.values()):
                return "MCTS retained a terminal state in the search tree, including any rollout witness."
        if any(item.terminal for item in self.nodes.values()):
            return "MCTS completed its configured iterations with a retained terminal state."
        return "MCTS iteration budget completed without a verified/model-reported terminal state."

    def _rollout(self, task: ReasoningTask, start: SearchNode) -> float:
        """Run a bounded playout and retain a terminal witness within the shared node budget."""
        state = start.state
        depth = start.depth
        score = start.score
        seen = {self._state_key(task, state)}
        witness: list[tuple[Candidate, dict[str, Any], float, bool, bool, str]] = []
        if start.terminal:
            return 1.0 if start.verified else score
        for step in range(self.config.mcts_rollout_depth):
            self._check_stop()
            if depth >= self.config.max_depth:
                break
            limit = min(self.config.mcts_rollout_candidates, self.config.branching_factor)
            transient = SearchNode(
                id=f"rollout-{self.metrics.rollout_steps}-{step}", state=state, parent_id=None,
                action="Rollout state", summary="Transient MCTS rollout", depth=depth, score=score,
            )
            candidates = self._request_candidates(task, transient, limit=limit, rollout=True)
            if not candidates:
                break
            usable: list[tuple[Candidate, dict[str, Any], float, bool, bool, str]] = []
            for candidate in candidates:
                try:
                    candidate_state = self._json_clone(candidate.state)
                except (TypeError, ValueError):
                    self.metrics.rejected_candidates += 1
                    continue
                valid, note = task.validate_transition(state, candidate_state)
                if not valid:
                    self.metrics.rejected_candidates += 1
                    continue
                key = self._state_key(task, candidate_state)
                if key in seen or key in self._seen_states:
                    self.metrics.duplicate_candidates += 1
                    continue
                goal, goal_note = task.goal_status(candidate_state)
                value = self._evaluate(task, candidate_state, candidate.score)
                terminal = goal if task.verifier is not None else candidate.is_solution
                verified = bool(goal and task.verifier is not None)
                note = goal_note if task.verifier is not None else (
                    "Model marked this rollout candidate as a solution; no deterministic verifier is configured."
                    if terminal else note
                )
                usable.append((candidate, candidate_state, value, terminal, verified, note))
            if not usable:
                break
            chosen = self._choose_rollout_candidate(usable)
            candidate, state, score, terminal, verified, note = chosen
            self.metrics.rollout_steps += 1
            witness.append((candidate, state, score, terminal, verified, note))
            depth += 1
            seen.add(self._state_key(task, state))
            if terminal:
                self._materialize_rollout_witness(task, start, witness)
                return 1.0 if verified else max(score, 0.98)
        return max(0.0, min(1.0, score))

    def _choose_rollout_candidate(self, usable: list[tuple]) -> tuple:
        if self.config.rollout_policy == "best":
            return max(usable, key=lambda item: (item[3], item[2], item[0].score, item[0].action))
        if self.config.rollout_policy == "sample":
            return self._rng.choice(usable)
        # Numerically stable softmax sampling over estimated values.
        temperature = max(self.config.temperature, 0.05)
        baseline = max(item[2] for item in usable)
        weights = [math.exp((item[2] - baseline) / temperature) for item in usable]
        threshold = self._rng.random() * sum(weights)
        cumulative = 0.0
        for item, weight in zip(usable, weights, strict=True):
            cumulative += weight
            if cumulative >= threshold:
                return item
        return usable[-1]

    def _materialize_rollout_witness(
        self,
        task: ReasoningTask,
        start: SearchNode,
        witness: list[tuple[Candidate, dict[str, Any], float, bool, bool, str]],
    ) -> bool:
        remaining = self.config.max_nodes - self.metrics.generated_nodes
        if len(witness) > remaining:
            self._budget_hit = True
            self._emit("rollout_witness_rejected", {
                "parent_id": start.id, "required_nodes": len(witness), "remaining_nodes": remaining,
                "reason": "The node budget cannot retain the complete terminal witness path.",
            })
            return False
        parent = start
        for candidate, state, score, terminal, verified, note in witness:
            child_id = f"n{len(self.nodes)}"
            child = SearchNode(
                id=child_id, state=state, parent_id=parent.id, action=candidate.action,
                summary=candidate.summary, depth=parent.depth + 1, score=score,
                terminal=terminal, verified=verified, verification_note=note,
            )
            self.nodes[child_id] = child
            parent.children.append(child_id)
            self._seen_states.add(self._state_key(task, state))
            self.metrics.generated_nodes += 1
            self.metrics.max_depth_reached = max(self.metrics.max_depth_reached, child.depth)
            self._emit("node_created", {
                "node_id": child.id, "parent_id": parent.id, "depth": child.depth,
                "score": child.score, "terminal": child.terminal,
                "verified": child.verified, "source": "rollout_witness",
            })
            parent = child
        return True

    def _request_candidates(
        self, task: ReasoningTask, node: SearchNode, *, limit: int, rollout: bool = False
    ) -> list[Candidate]:
        last_error: Exception | None = None
        attempts_allowed = self.config.provider_max_retries + 1
        for attempt in range(attempts_allowed):
            self._check_cancelled()
            if self._budget_expired():
                return []
            if self.metrics.provider_calls >= self.config.max_provider_calls:
                self._budget_hit = True
                return []
            self.metrics.provider_calls += 1
            if rollout:
                self.metrics.rollout_calls += 1
            kwargs: dict[str, Any] = {
                "limit": limit,
                "temperature": self.config.temperature,
                "seed": self.config.random_seed + self.metrics.provider_calls,
            }
            if self._provider_accepts_token:
                kwargs["cancellation_token"] = self._cancellation_token
            if self._provider_accepts_call_budget:
                kwargs["provider_call_budget"] = max(1, self.config.max_provider_calls - self.metrics.provider_calls + 1)
            try:
                response: ProviderResponse = self.provider.propose(task, node, **kwargs)
                actual_attempts = response.raw_metadata.get("provider_attempts", 1)
                if isinstance(actual_attempts, int) and actual_attempts > 1:
                    self.metrics.provider_calls += actual_attempts - 1
                self._check_cancelled()
                if response.output_tokens is not None:
                    self.metrics.output_tokens += response.output_tokens
                if response.input_tokens is not None:
                    self.metrics.input_tokens += response.input_tokens
                if response.input_tokens is not None or response.output_tokens is not None:
                    self.metrics.token_usage_observations += 1
                return response.candidates[:limit]
            except SearchCancelled:
                raise
            except Exception as exc:
                attempted_calls = getattr(exc, "provider_attempts", 1)
                if isinstance(attempted_calls, int) and attempted_calls > 1:
                    self.metrics.provider_calls += attempted_calls - 1
                last_error = exc
                retryable = self._is_retryable_provider_error(exc)
                if not retryable or attempt >= self.config.provider_max_retries:
                    self.metrics.provider_failures += 1
                    self._emit("provider_failure", {
                        "attempt": attempt + 1, "retryable": retryable,
                        "error_type": type(exc).__name__, "message": str(exc)[:500],
                    })
                    raise
                if self.metrics.provider_calls >= self.config.max_provider_calls:
                    self._budget_hit = True
                    self.metrics.provider_failures += 1
                    return []
                self.metrics.provider_retries += 1
                delay = self.config.provider_retry_backoff_seconds * (2 ** attempt)
                retry_after = getattr(exc, "retry_after_seconds", None)
                if isinstance(retry_after, (int, float)) and math.isfinite(retry_after):
                    delay = max(delay, max(0.0, float(retry_after)))
                remaining_runtime = self.config.max_runtime_seconds - (time.perf_counter() - self._started)
                if remaining_runtime <= 0:
                    self._budget_hit = True
                    return []
                delay = min(delay, remaining_runtime)
                self._emit("provider_retry", {
                    "attempt": attempt + 1, "delay_seconds": delay,
                    "retry_after_seconds": getattr(exc, "retry_after_seconds", None),
                    "error_type": type(exc).__name__, "message": str(exc)[:300],
                })
                if delay > 0 and self._cancellation_token.wait(delay):
                    self._check_cancelled()
                if self._budget_expired():
                    return []
        if last_error is None:
            raise RuntimeError("provider candidate request loop exited without result or error")
        raise last_error

    @staticmethod
    def _is_retryable_provider_error(exc: Exception) -> bool:
        """Retry only errors that are plausibly transient, not arbitrary OS failures."""
        if isinstance(exc, HTTPError):
            return exc.code == 429 or 500 <= exc.code <= 599
        if isinstance(exc, URLError):
            reason = exc.reason
            if isinstance(reason, Exception):
                return ReasoningEngine._is_retryable_provider_error(reason)
            message = str(reason).lower()
            return any(term in message for term in (
                "timed out", "timeout", "temporarily unavailable", "connection reset",
                "connection refused", "network is unreachable", "name or service not known",
            ))
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        if isinstance(exc, OSError):
            return exc.errno in {
                errno.EAGAIN, errno.EINTR, errno.ECONNRESET, errno.ECONNREFUSED,
                errno.ECONNABORTED, errno.ETIMEDOUT, errno.EHOSTUNREACH, errno.ENETUNREACH,
            }
        if getattr(exc, "retryable", False) is True:
            return True
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int) and (status_code == 429 or 500 <= status_code <= 599):
            return True
        message = str(exc).lower()
        return any(term in message for term in (
            "timed out", "timeout", "temporarily unavailable", "service unavailable",
            "connection reset", "connection refused", "connection aborted", "http 429",
            "http 500", "http 502", "http 503", "http 504", "rate limit",
            "too many requests",
        ))

    def _expand(self, task: ReasoningTask, node: SearchNode) -> list[SearchNode]:
        if node.expanded or node.depth >= self.config.max_depth or self._budget_expired():
            return []
        remaining = self.config.max_nodes - self.metrics.generated_nodes
        if remaining <= 0:
            self._budget_hit = True
            return []
        candidates = self._request_candidates(task, node, limit=min(self.config.branching_factor, remaining))
        node.expanded = True
        prepared: list[tuple[Candidate, dict[str, Any], str, bool, bool, str, float, set[str]]] = []
        pending_keys: set[str] = set()
        for candidate in candidates:
            try:
                state = self._json_clone(candidate.state)
            except (TypeError, ValueError) as exc:
                self.metrics.rejected_candidates += 1
                self._emit("candidate_rejected", {"parent_id": node.id, "reason": f"Candidate state is not valid JSON: {exc}"})
                continue
            valid, note = task.validate_transition(node.state, state)
            if not valid:
                self.metrics.rejected_candidates += 1
                self._emit("candidate_rejected", {"parent_id": node.id, "reason": note})
                continue
            key = self._state_key(task, state)
            if key in self._seen_states or key in pending_keys:
                self.metrics.duplicate_candidates += 1
                continue
            pending_keys.add(key)
            goal, goal_note = task.goal_status(state)
            verified = goal and task.verifier is not None
            terminal = goal if task.verifier is not None else candidate.is_solution
            verification_note = goal_note if task.verifier is not None else (
                "Model marked this candidate as a solution; no deterministic verifier is configured."
                if terminal else note
            )
            score = self._evaluate(task, state, candidate.score)
            features = self._candidate_features(candidate, state)
            prepared.append((candidate, state, key, terminal, verified, verification_note, score, features))
        if self.config.adaptive_pruning and len(prepared) > 1:
            best_score = max(item[6] for item in prepared)
            kept = [item for item in prepared if item[3] or item[6] >= best_score - self.config.pruning_delta]
            self.metrics.pruned_candidates += len(prepared) - len(kept)
            prepared = kept or [max(prepared, key=lambda item: item[6])]
        prepared = self._rank_prepared(prepared)
        created: list[SearchNode] = []
        for candidate, state, key, terminal, verified, note, score, _features in prepared:
            if self.metrics.generated_nodes >= self.config.max_nodes:
                self._budget_hit = True
                break
            self._seen_states.add(key)
            child_id = f"n{len(self.nodes)}"
            child = SearchNode(
                id=child_id, state=state, parent_id=node.id, action=candidate.action,
                summary=candidate.summary, depth=node.depth + 1, score=score,
                terminal=terminal, verified=verified, verification_note=note,
            )
            self.nodes[child_id] = child
            node.children.append(child_id)
            created.append(child)
            self.metrics.generated_nodes += 1
            self.metrics.max_depth_reached = max(self.metrics.max_depth_reached, child.depth)
            self._emit("node_created", {
                "node_id": child.id, "parent_id": node.id, "depth": child.depth,
                "score": child.score, "terminal": child.terminal,
                "verified": child.verified,
            })
        return created

    def _evaluate(self, task: ReasoningTask, state: dict[str, Any], provider_score: float) -> float:
        self.metrics.value_evaluations += 1
        provider_value = self._clamp(provider_score, fallback=0.5)
        evaluator = getattr(task.verifier, "evaluate_state", None) if task.verifier is not None else None
        task_value = provider_value
        if callable(evaluator):
            try:
                task_value = self._clamp(evaluator(state), fallback=provider_value)
            except Exception as exc:
                self._emit("evaluator_error", {"error_type": type(exc).__name__, "message": str(exc)[:500]})
        policy = self.config.value_estimator
        if policy == "provider" or not callable(evaluator):
            value = provider_value
        elif policy == "task":
            value = task_value
        elif policy == "max":
            value = max(task_value, provider_value)
        else:
            weight = self.config.task_value_weight
            value = weight * task_value + (1.0 - weight) * provider_value
        return self._clamp(value, fallback=provider_value)

    @staticmethod
    def _clamp(value: Any, *, fallback: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return max(0.0, min(1.0, float(fallback)))
        return max(0.0, min(1.0, float(value)))

    def _candidate_features(self, candidate: Candidate, state: dict[str, Any]) -> set[str]:
        lexical: set[str] = set()
        if self.config.diversity_mode in {"lexical", "combined"}:
            lexical = set(re.findall(r"[a-z0-9_]{2,}", f"{candidate.action} {candidate.summary}".lower()))
        structural: set[str] = set()
        if self.config.diversity_mode in {"structural", "combined"}:
            def walk(value: Any, path: str = "root") -> None:
                if isinstance(value, dict):
                    for key, child in sorted(value.items()):
                        walk(child, f"{path}.{key}")
                elif isinstance(value, list):
                    structural.add(f"{path}:list:{len(value)}")
                    for index, child in enumerate(value[:100]):
                        walk(child, f"{path}[{index}]")
                elif value is None or isinstance(value, (str, int, float, bool)):
                    structural.add(f"{path}:{type(value).__name__}")
                    structural.add(f"{path}:value:{value!r}")
                    if isinstance(value, str):
                        structural.update(f"{path}:token:{token}" for token in re.findall(r"[a-z0-9_]{2,}", value.lower()))
            walk(state)
        if self.config.diversity_mode == "lexical":
            return lexical
        if self.config.diversity_mode == "structural":
            return structural
        return lexical | structural

    def _rank_prepared(self, items: list[tuple]) -> list[tuple]:
        if len(items) < 2 or self.config.candidate_ranking == "score":
            return sorted(items, key=lambda item: (item[6], item[0].action), reverse=True)
        remaining = list(items)
        selected: list[tuple] = []
        selected_features: list[set[str]] = []
        while remaining:
            def rank(item: tuple) -> tuple[float, float, str]:
                features = item[7]
                novelty = 1.0 - max((self._jaccard(features, prior) for prior in selected_features), default=0.0)
                if self.config.candidate_ranking == "novelty":
                    utility = novelty
                else:
                    utility = item[6] - self.config.diversity_weight * (1.0 - novelty)
                if item[3]:
                    utility += 2.0  # Never rank a terminal candidate below a non-terminal one.
                return utility, item[6], item[0].action
            chosen = max(remaining, key=rank)
            remaining.remove(chosen)
            selected.append(chosen)
            selected_features.append(chosen[7])
        return selected

    def _rank_diverse(self, task: ReasoningTask, candidates: list[SearchNode]) -> list[SearchNode]:
        if not candidates:
            return []
        if self.config.candidate_ranking == "score":
            return sorted(candidates, key=lambda node: (node.terminal, node.score, node.id), reverse=True)
        precomputed = [
            (node, self._candidate_features(Candidate({}, node.action, node.summary, node.score), node.state))
            for node in candidates
        ]
        remaining = list(precomputed)
        selected: list[SearchNode] = []
        selected_features: list[set[str]] = []
        while remaining:
            def rank(entry: tuple[SearchNode, set[str]]) -> tuple[float, float, str]:
                node, features = entry
                novelty = 1.0 - max((self._jaccard(features, prior) for prior in selected_features), default=0.0)
                if self.config.candidate_ranking == "novelty":
                    utility = novelty
                else:
                    utility = node.score - self.config.diversity_weight * (1.0 - novelty)
                if node.terminal:
                    utility += 2.0
                return utility, node.score, node.id
            chosen_entry = max(remaining, key=rank)
            remaining.remove(chosen_entry)
            selected.append(chosen_entry[0])
            selected_features.append(chosen_entry[1])
        return selected

    @staticmethod
    def _jaccard(left: set[str], right: set[str]) -> float:
        union = left | right
        return len(left & right) / len(union) if union else 0.0

    def _select_ucb_child(self, parent: SearchNode) -> SearchNode:
        log_parent = math.log(max(parent.visits, 1) + 1)

        def ucb(child: SearchNode) -> float:
            if child.visits == 0:
                return float("inf")
            if self.config.backup_policy == "max":
                exploitation = child.value_max
            else:
                exploitation = child.value_sum / child.visits
            exploration = self.config.exploration_constant * math.sqrt(log_parent / child.visits)
            return exploitation + exploration

        return max((self.nodes[item] for item in parent.children), key=lambda child: (ucb(child), child.id))

    def _task_fingerprint(self, task: ReasoningTask) -> str:
        verifier_type = None if task.verifier is None else (
            task.verifier.__class__.__module__ + "." + task.verifier.__class__.__qualname__
        )
        payload = {
            "name": task.name, "objective": task.objective,
            "initial_state": task.initial_state, "success_criteria": task.success_criteria,
            "constraints": list(task.constraints), "state_schema": task.state_schema,
            "metadata": task.metadata, "verifier_type": verifier_type,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _semantic_config(self) -> dict[str, Any]:
        names = (
            "strategy", "branching_factor", "beam_width",
            "exploration_constant", "temperature", "random_seed", "mcts_rollout_depth",
            "mcts_rollout_candidates", "rollout_policy", "value_estimator", "task_value_weight",
            "backup_policy", "discount_gamma", "candidate_ranking", "diversity_mode",
            "adaptive_pruning", "pruning_delta", "diversity_weight", "stop_on_first_solution",
        )
        return {name: getattr(self.config, name) for name in names}

    @staticmethod
    def _serialize_rng_state(state: tuple[Any, ...]) -> list[Any]:
        version, internal, gauss_next = state
        return [int(version), list(internal), gauss_next]

    @staticmethod
    def _deserialize_rng_state(raw: Any) -> tuple[Any, ...] | None:
        if not isinstance(raw, list) or len(raw) != 3:
            return None
        version, internal, gauss_next = raw
        if not isinstance(version, int) or isinstance(version, bool):
            return None
        if not isinstance(internal, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in internal):
            return None
        if gauss_next is not None and (isinstance(gauss_next, bool) or not isinstance(gauss_next, (int, float))):
            return None
        return (version, tuple(internal), gauss_next)

    def _checkpoint_payload(self) -> dict[str, Any]:
        if self._task is None:
            raise RuntimeError("cannot serialize checkpoint without an active task")
        return {
            "checkpoint_version": _CHECKPOINT_VERSION,
            "run_id": self._run_id,
            "task_fingerprint": self._task_fingerprint(self._task),
            "provider": {"name": self.provider.name, "model_name": self.provider.model_name},
            "semantic_config": self._semantic_config(),
            "limits": {
                "max_nodes": self.config.max_nodes,
                "max_provider_calls": self.config.max_provider_calls,
                "max_backtracks": self.config.max_backtracks,
                "max_depth": self.config.max_depth,
                "mcts_iterations": self.config.mcts_iterations,
                "checkpoint_interval": self.config.checkpoint_interval,
            },
            "search_state": self._search_state,
            "rng_state": self._serialize_rng_state(self._rng.getstate()),
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "seen_states": sorted(self._seen_states),
            "metrics": self._metrics_dict(),
            "saved_at_unix": time.time(),
        }

    def _metrics_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self.metrics)

    def _save_checkpoint(self, *, force: bool = False) -> None:
        if self.checkpoint_path is None or self._task is None or not self.nodes:
            return
        self._checkpoint_pending += 1
        if not force and self._checkpoint_pending < self.config.checkpoint_interval:
            return
        self.metrics.checkpoint_writes += 1
        save_json_atomic(self.checkpoint_path, self._checkpoint_payload())
        self._checkpoint_pending = 0
        self._emit("checkpoint_saved", {"path": str(self.checkpoint_path)})

    def _restore_checkpoint(self, task: ReasoningTask, source: str | Path | dict[str, Any]) -> None:
        if isinstance(source, dict):
            payload = source
        else:
            checkpoint_file = Path(source).expanduser()
            payload = json.loads(checkpoint_file.read_text(encoding="utf-8"))
            if self.checkpoint_path is None:
                self.checkpoint_path = checkpoint_file
        if not isinstance(payload, dict) or payload.get("checkpoint_version") != _CHECKPOINT_VERSION:
            raise CheckpointError("Unsupported or malformed checkpoint version.")
        if payload.get("task_fingerprint") != self._task_fingerprint(task):
            raise CheckpointError("Checkpoint belongs to a different task or verifier.")
        provider_meta = payload.get("provider", {})
        if provider_meta != {"name": self.provider.name, "model_name": self.provider.model_name}:
            raise CheckpointError("Checkpoint provider/model does not match the active provider.")
        if payload.get("semantic_config") != self._semantic_config():
            raise CheckpointError("Search strategy or semantic controls differ from the checkpoint.")
        old_limits = payload.get("limits", {})
        for name in ("max_nodes", "max_provider_calls", "max_backtracks", "max_depth", "mcts_iterations"):
            if getattr(self.config, name) < int(old_limits.get(name, 0)):
                raise CheckpointError(f"Resumed {name} cannot be lower than the checkpoint limit.")
        raw_nodes = payload.get("nodes")
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise CheckpointError("Checkpoint has no search nodes.")
        restored_nodes: dict[str, SearchNode] = {}
        for item in raw_nodes:
            if not isinstance(item, dict):
                raise CheckpointError("Checkpoint node entry must be an object.")
            try:
                node = SearchNode(**item)
            except (TypeError, ValueError) as exc:
                raise CheckpointError(f"Malformed checkpoint node: {exc}") from exc
            if not isinstance(node.id, str) or not node.id:
                raise CheckpointError("Checkpoint node is missing a valid id.")
            restored_nodes[node.id] = node
        if "n0" not in restored_nodes:
            raise CheckpointError("Checkpoint does not contain a root node.")
        if restored_nodes["n0"].parent_id is not None:
            raise CheckpointError("Checkpoint root node must not have a parent.")
        for node in restored_nodes.values():
            if node.parent_id is not None and node.parent_id not in restored_nodes:
                raise CheckpointError(f"Checkpoint node {node.id!r} references missing parent {node.parent_id!r}.")
            if not isinstance(node.children, list) or any(child_id not in restored_nodes for child_id in node.children):
                raise CheckpointError(f"Checkpoint node {node.id!r} references a missing child.")
            seen_ancestors: set[str] = {node.id}
            ancestor_id = node.parent_id
            while ancestor_id is not None:
                if ancestor_id in seen_ancestors:
                    raise CheckpointError(f"Checkpoint node {node.id!r} has a parent cycle.")
                seen_ancestors.add(ancestor_id)
                ancestor_id = restored_nodes[ancestor_id].parent_id
        raw_metrics = payload.get("metrics", {})
        if not isinstance(raw_metrics, dict):
            raise CheckpointError("Checkpoint metrics must be a JSON object.")
        try:
            restored_metrics = RunMetrics(**raw_metrics)
        except (TypeError, ValueError) as exc:
            raise CheckpointError(f"Malformed checkpoint metrics: {exc}") from exc
        raw_search_state = payload.get("search_state")
        if raw_search_state is None:
            search_state = self._initial_search_state()
        elif not isinstance(raw_search_state, dict):
            raise CheckpointError("Checkpoint search_state must be a JSON object.")
        else:
            search_state = dict(raw_search_state)
        if self.config.strategy == "mcts":
            iteration = search_state.get("iteration", 0)
            if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
                raise CheckpointError("Checkpoint MCTS iteration must be a non-negative integer.")
        else:
            frontier = search_state.get("frontier", ["n0"])
            if not isinstance(frontier, list) or any(not isinstance(nid, str) or nid not in restored_nodes for nid in frontier):
                raise CheckpointError("Checkpoint frontier references unknown search nodes.")
        raw_seen = payload.get("seen_states", [])
        if not isinstance(raw_seen, list) or any(not isinstance(item, str) for item in raw_seen):
            raise CheckpointError("Checkpoint seen_states must be a list of strings.")
        raw_rng_state = payload.get("rng_state")
        if raw_rng_state is not None:
            deserialized_rng = self._deserialize_rng_state(raw_rng_state)
            if deserialized_rng is None:
                raise CheckpointError("Checkpoint rng_state is malformed.")
            try:
                self._rng.setstate(deserialized_rng)
            except (TypeError, ValueError) as exc:
                raise CheckpointError(f"Checkpoint rng_state could not be restored: {exc}") from exc
        self.nodes = restored_nodes
        self.metrics = restored_metrics
        self.metrics.resumed_from_checkpoint = True
        self._seen_states = set(raw_seen)
        self._run_id = str(payload.get("run_id") or uuid.uuid4().hex[:12])
        self._search_state = search_state
        self._prior_duration = self.metrics.duration_seconds
        self._emit("checkpoint_restored", {"run_id": self._run_id, "nodes": len(self.nodes)})

    def _best_node(self) -> SearchNode:
        return max(self.nodes.values(), key=lambda item: (item.verified, item.score, -item.depth, item.visits, item.id))

    def _path(self, node_id: str) -> list[dict[str, Any]]:
        result: list[SearchNode] = []
        seen: set[str] = set()
        cursor = self.nodes[node_id]
        while True:
            if cursor.id in seen:
                raise CheckpointError(f"Cycle detected while reconstructing path from {node_id!r}.")
            seen.add(cursor.id)
            result.append(cursor)
            if cursor.parent_id is None:
                break
            cursor = self.nodes[cursor.parent_id]
        result.reverse()
        return [{
            "id": node.id, "depth": node.depth, "action": node.action,
            "summary": node.summary, "state": node.state, "score": node.score,
            "verified": node.verified, "verification_note": node.verification_note,
        } for node in result]

    @staticmethod
    def _json_clone(value: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        cloned = json.loads(encoded)
        if not isinstance(cloned, dict):
            raise ValueError("state must serialize to a JSON object")
        return cloned

    @staticmethod
    def _state_key(task: ReasoningTask, state: dict[str, Any]) -> str:
        canonical = task.canonical_state(state)
        encoded = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _budget_expired(self) -> bool:
        if self.metrics.generated_nodes >= self.config.max_nodes:
            self._budget_hit = True
            return True
        if self.metrics.provider_calls >= self.config.max_provider_calls:
            self._budget_hit = True
            return True
        if time.perf_counter() - self._started >= self.config.max_runtime_seconds:
            self._budget_hit = True
            return True
        return False

    def _check_cancelled(self) -> None:
        self.metrics.cancellation_checks += 1
        self._cancellation_token.raise_if_cancelled()

    def _check_stop(self) -> None:
        self._check_cancelled()
        if self._budget_expired():
            raise _BudgetReached("A configured search budget was reached.")

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event({"event": event, "timestamp": time.time(), **payload})


class _BudgetReached(Exception):
    """Internal non-error control-flow signal for exhausted search budgets."""
