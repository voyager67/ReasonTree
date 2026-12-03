"""Reasoning task whose candidate code is executed in an OS-level sandbox."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import OrderedDict
from typing import Any

from reasontree.tasks.base import ReasoningTask
from reasontree.tasks.sandbox import DockerSandboxRunner, SandboxLimits


def _validate_fixture_tree(value: Any, *, max_depth: int = 16, max_nodes: int = 20_000) -> None:
    """Reject pathological JSON fixtures before serialization or container launch."""
    visited = 0

    def visit(item: Any, depth: int) -> None:
        nonlocal visited
        visited += 1
        if visited > max_nodes:
            raise ValueError("test fixtures exceed the maximum JSON node count")
        if depth > max_depth:
            raise ValueError("test fixtures exceed the maximum JSON nesting depth")
        if item is None or isinstance(item, (bool, str, int, float)):
            if isinstance(item, str) and len(item.encode("utf-8")) > 64_000:
                raise ValueError("a test fixture string exceeds 64 KB")
            if isinstance(item, int) and not isinstance(item, bool) and item.bit_length() > 4096:
                raise ValueError("a test fixture integer exceeds 4096 bits")
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError("test fixture floats must be finite")
            return
        if isinstance(item, list):
            if len(item) > 10_000:
                raise ValueError("a test fixture list exceeds 10,000 items")
            for child in item:
                visit(child, depth + 1)
            return
        if isinstance(item, dict):
            if len(item) > 10_000 or any(not isinstance(key, str) for key in item):
                raise ValueError("test fixture objects must have bounded string keys")
            for key, child in item.items():
                visit(key, depth + 1)
                visit(child, depth + 1)
            return
        raise ValueError(f"unsupported test fixture value type: {type(item).__name__}")

    visit(value, 0)


class SandboxedPythonVerifier:
    def __init__(
        self,
        *,
        test_cases: list[dict[str, Any]] | None,
        test_harness: str | None,
        entry_point: str,
        limits: SandboxLimits,
    ) -> None:
        self.test_cases = test_cases
        self.test_harness = test_harness
        self.entry_point = entry_point
        self.runner = DockerSandboxRunner(limits)
        self._result_cache: OrderedDict[str, tuple[bool, str]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_size = 128

    def _verify(self, source: Any) -> tuple[bool, str]:
        if not isinstance(source, str) or not source.strip():
            return False, "No candidate source submitted."
        cache_key = hashlib.sha256(source.encode("utf-8")).hexdigest()
        with self._cache_lock:
            cached = self._result_cache.get(cache_key)
            if cached is not None:
                self._result_cache.move_to_end(cache_key)
                return cached
        result = self.runner.run(
            source,
            entry_point=self.entry_point,
            test_cases=self.test_cases,
            test_harness=self.test_harness,
        )
        checked = (bool(result["ok"]), str(result.get("detail", "Sandbox completed.")))
        with self._cache_lock:
            self._result_cache[cache_key] = checked
            self._result_cache.move_to_end(cache_key)
            while len(self._result_cache) > self._cache_size:
                self._result_cache.popitem(last=False)
        return checked

    def validate_transition(self, previous: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        immutable_fields = ("problem", "test_cases", "test_harness", "entry_point")
        if any(previous.get(field) != next_state.get(field) for field in immutable_fields):
            return False, "Problem statement, entry point and test definitions are immutable."
        if previous.get("source") is not None:
            return False, "A submitted solution cannot be replaced in the same reasoning trajectory."
        return self._verify(next_state.get("source"))

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        return self._verify(state.get("source"))

    def evaluate_state(self, state: dict[str, Any]) -> float:
        return 1.0 if self.is_goal(state)[0] else 0.0


class SandboxedPythonTask(ReasoningTask):
    @classmethod
    def create(
        cls,
        problem: str,
        *,
        test_cases: list[dict[str, Any]] | None = None,
        test_harness: str | None = None,
        entry_point: str = "solve",
        image: str = "python:3.12-slim",
        wall_time_seconds: float = 8.0,
        cpu_seconds: int = 3,
        memory_mb: int = 512,
        pids_limit: int = 32,
    ) -> SandboxedPythonTask:
        from reasontree.tasks.sandbox import SandboxLimits

        if not isinstance(problem, str) or not problem.strip() or len(problem) > 10_000:
            raise ValueError("problem must be a non-empty string of at most 10,000 characters")
        if (test_cases is None) == (test_harness is None):
            raise ValueError("provide exactly one of test_cases or test_harness")
        if test_harness is not None and (not isinstance(test_harness, str) or len(test_harness) > 128_000):
            raise ValueError("test_harness must be at most 128,000 characters")
        if test_cases is not None:
            if not isinstance(test_cases, list) or not 1 <= len(test_cases) <= 500:
                raise ValueError("provide between 1 and 500 test cases")
            _validate_fixture_tree(test_cases)
            try:
                encoded = json.dumps(test_cases, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError("test cases must be JSON-compatible and finite") from exc
            if len(encoded.encode("utf-8")) > 512_000:
                raise ValueError("test cases exceed the 512 KB input budget")
            for index, case in enumerate(test_cases):
                if not isinstance(case, dict) or set(case) != {"args", "expected"} or not isinstance(case["args"], list):
                    raise ValueError(f"test case {index + 1} must contain exactly args:list and expected")
                if len(case["args"]) > 32:
                    raise ValueError(f"test case {index + 1} may contain at most 32 arguments")
        if not isinstance(entry_point, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", entry_point) or entry_point.startswith("__"):
            raise ValueError("entry_point must be an ASCII non-dunder Python identifier")
        limits = SandboxLimits(
            image=image,
            wall_time_seconds=wall_time_seconds,
            cpu_seconds=cpu_seconds,
            memory_mb=memory_mb,
            pids_limit=pids_limit,
        )
        state = {
            "problem": problem,
            "test_cases": test_cases,
            "test_harness": test_harness,
            "entry_point": entry_point,
            "source": None,
        }
        verifier = SandboxedPythonVerifier(
            test_cases=test_cases, test_harness=test_harness,
            entry_point=entry_point, limits=limits,
        )
        return cls(
            name="OS-sandboxed Python code reasoning",
            objective=problem,
            initial_state=state,
            success_criteria="Submit source code that passes all test cases inside the isolated execution sandbox.",
            constraints=(
                "Candidate source is executed in a network-disabled container with a read-only root filesystem.",
                "The sandbox has bounded CPU, memory, process count, runtime and output.",
                "No host files, API credentials, Docker socket or project directory are mounted into the sandbox.",
                "The configured container image must already exist locally; ReasonTree never pulls it automatically.",
            ),
            state_schema="{problem:string, test_cases?:[{args,expected}], test_harness?:string, entry_point:string, source:null|string}",
            verifier=verifier,
            metadata={
                "domain": "sandboxed-python",
                "runtime": "docker-os-sandbox",
                "image": image,
                "network": "disabled",
                "verified_execution": True,
            },
        )
