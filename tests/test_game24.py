from fractions import Fraction

from reasontree.models import SearchNode
from reasontree.tasks.game24 import (
    Game24Task,
    Game24Verifier,
    RuleBased24Provider,
    _safe_expression_value,
)


def test_exact_expression_evaluator_rejects_unsafe_syntax():
    assert _safe_expression_value("((2 + 8) * 3)") == Fraction(30)
    for expression in ("__import__('os').system('echo bad')", "x + 1", "1 / 0", "1 ** 3"):
        try:
            _safe_expression_value(expression)
        except ValueError:
            pass
        else:
            raise AssertionError(f"unsafe expression accepted: {expression}")


def test_game24_verifier_accepts_legal_transition():
    task = Game24Task.create((2, 8, 8, 14))
    state = task.initial_state
    next_state = {
        "remaining": [state["remaining"][2], state["remaining"][3], {
            "id": "n4", "value": "10", "expression": "(2 + 8)",
            "operation": {"left_id": "n0", "operator": "+", "right_id": "n1"},
        }],
        "next_id": 5,
    }
    valid, note = task.validate_transition(state, next_state)
    assert valid, note
    assert not task.goal_status(next_state)[0]


def test_game24_verifier_rejects_forged_value_and_illegal_transition():
    verifier = Game24Verifier()
    task = Game24Task.create((2, 8, 8, 14))
    state = task.initial_state
    forged = {
        "remaining": [state["remaining"][2], state["remaining"][3], {
            "id": "n4", "value": "999", "expression": "(2 + 8)",
            "operation": {"left_id": "n0", "operator": "+", "right_id": "n1"},
        }],
        "next_id": 5,
    }
    assert verifier.validate_transition(state, forged)[0] is False
    malformed = {"remaining": state["remaining"][:-1], "next_id": 5}
    assert verifier.validate_transition(state, malformed)[0] is False


def test_rule_based_provider_only_returns_valid_transitions():
    task = Game24Task.create()
    root = SearchNode("n0", task.initial_state, None, "root", "root", 0, 0.5)
    response = RuleBased24Provider().propose(task, root, limit=10, temperature=0, seed=1)
    assert response.candidates
    assert all(task.validate_transition(root.state, candidate.state)[0] for candidate in response.candidates)
