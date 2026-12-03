"""Provider-neutral prompt construction."""

from __future__ import annotations

import json
from typing import Any

from reasontree.models import SearchNode
from reasontree.tasks.base import ReasoningTask

SYSTEM_PROMPT = """You are a bounded search-node generator inside a Tree-of-Thought solver.
Generate several genuinely distinct, useful successor states for the supplied task.
Return ONLY valid JSON. Do not use Markdown fences or add text outside the JSON object.
Do not reveal private hidden chain-of-thought. The `summary` field must be a short,
user-facing explanation of the action and its observable justification, not a transcript
of internal deliberation. Do not claim verification that has not been performed.

Required JSON shape:
{
  "candidates": [
    {
      "state": {"...": "complete successor state as a JSON object"},
      "action": "short action label",
      "summary": "one or two concise user-facing sentences",
      "score": 0.0,
      "is_solution": false
    }
  ]
}

`score` is your heuristic estimate of promise in [0, 1], not a probability or a verified
measure of correctness. `is_solution` is only a proposal; deterministic verification, when
available, takes precedence. Each state must be a complete next state, not a patch. Avoid
repeating equivalent candidates. Return no more than the requested number of candidates."""


def build_messages(
    task: ReasoningTask,
    node: SearchNode,
    *,
    limit: int,
    temperature: float,
    seed: int,
) -> list[dict[str, str]]:
    payload: dict[str, Any] = {
        "task_name": task.name,
        "objective": task.objective,
        "success_criteria": task.success_criteria,
        "constraints": list(task.constraints),
        "state_schema": task.state_schema,
        "current_state": node.state,
        "depth": node.depth,
        "candidate_limit": limit,
        "temperature": temperature,
        "random_seed": seed,
    }
    if task.verifier is not None:
        payload["verification"] = (
            "A deterministic task verifier will validate each proposed transition and goal. "
            "Only produce legal successor states."
        )
    user = (
        "Expand this node into distinct successor states. The state must satisfy the task's "
        "state schema and preserve all required information.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_candidate_payload(content: str, *, limit: int) -> list[dict[str, Any]]:
    """Parse strict JSON, with a narrow fallback for common fenced model responses."""
    import re

    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        payload = None
        first_object: Any = None
        pos = 0
        while True:
            start = text.find("{", pos)
            if start < 0:
                break
            try:
                candidate_obj, end = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                pos = start + 1
                continue
            if isinstance(candidate_obj, dict):
                if isinstance(candidate_obj.get("candidates"), list):
                    payload = candidate_obj
                    break
                if first_object is None:
                    first_object = candidate_obj
            pos = max(end, start + 1)
        if payload is None:
            payload = first_object
        if payload is None:
            raise ValueError("provider response did not contain a JSON object") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
        raise ValueError("provider JSON must contain a 'candidates' array")
    candidates: list[dict[str, Any]] = []
    for item in payload["candidates"][:limit]:
        if not isinstance(item, dict):
            continue
        state = item.get("state")
        if not isinstance(state, dict):
            continue
        try:
            score = float(item.get("score", 0.0))
        except (TypeError, ValueError):
            continue
        if isinstance(item.get("score", 0.0), bool) or not 0.0 <= score <= 1.0:
            continue
        solution_flag = item.get("is_solution", False)
        if not isinstance(solution_flag, bool):
            continue
        candidates.append(
            {
                "state": state,
                "action": str(item.get("action", "Continue"))[:200],
                "summary": str(item.get("summary", ""))[:1000],
                "score": score,
                "is_solution": solution_flag,
            }
        )
    return candidates

DIRECT_SYSTEM_PROMPT = """You are solving a task in a single direct-answer pass for an evaluation baseline.
Do not perform tree search and do not reveal private hidden chain-of-thought. Produce one
complete final state that follows the supplied state schema, preserving necessary input
facts and setting the answer field clearly. Return ONLY valid JSON, with exactly one
candidate in the documented schema. The score is a fixed output-format field, not a
confidence probability. Do not claim independent verification."""


def build_direct_messages(task: ReasoningTask) -> list[dict[str, str]]:
    payload: dict[str, Any] = {
        "task_name": task.name,
        "objective": task.objective,
        "success_criteria": task.success_criteria,
        "constraints": list(task.constraints),
        "state_schema": task.state_schema,
        "initial_state": task.initial_state,
    }
    user = (
        "Solve the task directly in one response. Return one complete final state in this "
        "JSON shape: {\"candidates\":[{\"state\":{...},\"action\":\"Direct answer\","
        "\"summary\":\"brief answer summary\",\"score\":1.0,\"is_solution\":true}]}.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    )
    return [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
