"""Offline examples for the built-in domain verifiers; no model/API required."""

from __future__ import annotations

from copy import deepcopy

from reasontree.tasks import (
    AlgebraicIdentityTask,
    ArithmeticTask,
    LinearSystemTask,
    PropositionalLogicTask,
    PythonCodeTask,
    ScientificEvidenceTask,
)


def accept(task, next_state: dict, previous_state: dict | None = None) -> None:
    valid, note = task.validate_transition(previous_state or task.initial_state, next_state)
    if not valid:
        raise RuntimeError(note)
    goal, note = task.goal_status(next_state)
    if not goal:
        raise RuntimeError(note)
    print(f"VERIFIED · {task.name}: {note}")


def main() -> None:
    arithmetic = ArithmeticTask.create("Calculate a target", 10, variables={"x": 2, "y": 3})
    state = deepcopy(arithmetic.initial_state)
    state["steps"] = [{"expression": "x * y", "result": 6}]
    valid, note = arithmetic.validate_transition(arithmetic.initial_state, state)
    if not valid:
        raise RuntimeError(note)
    previous_state = deepcopy(state)
    state["answer"] = "x * y + 4"
    accept(arithmetic, state, previous_state)

    identity = AlgebraicIdentityTask.create("(x + 2) * (x - 2)", "x**2 - 4")
    state = {**identity.initial_state, "answer": True}
    accept(identity, state)

    linear = LinearSystemTask.create([[2, 1], [1, -1]], [5, 1])
    state = {**linear.initial_state, "solution": ["2", "1"]}
    accept(linear, state)

    logic = PropositionalLogicTask.create(["A", "A or B"], "B")
    state = {**logic.initial_state, "answer": False, "counterexample": {"A": True, "B": False}}
    accept(logic, state)

    code = PythonCodeTask.create("Implement factorial", [
        {"args": [1], "expected": 1}, {"args": [5], "expected": 120},
    ])
    state = {**code.initial_state, "source": "def solve(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n"}
    accept(code, state)

    science = ScientificEvidenceTask.create("Calculate speed", [
        {"id": "measurement-1", "facts": {"distance_m": 100, "time_s": 20}},
    ])
    state = deepcopy(science.initial_state)
    state["claims"] = [{
        "text": "Average speed is 5 m/s.",
        "evidence_ids": ["measurement-1"],
        "calculations": [{"expression": "distance_m / time_s", "reported_value": 5}],
    }]
    accept(science, state)


if __name__ == "__main__":
    main()
