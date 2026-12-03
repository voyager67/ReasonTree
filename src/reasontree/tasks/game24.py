"""Exact Game-of-24 task and deterministic verifier used as a compact example domain."""

from __future__ import annotations

import ast
import itertools
from fractions import Fraction
from typing import Any

from reasontree.models import Candidate, ProviderResponse, SearchNode
from reasontree.tasks.base import ReasoningTask

_ALLOWED_OPERATORS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _safe_expression_value(expression: str) -> Fraction:
    """Evaluate a restricted arithmetic AST without eval(), names, or function calls."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid arithmetic expression") from exc

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("division by zero")
            return _ALLOWED_OPERATORS[type(node.op)](left, right)
        raise ValueError("expression contains an unsupported construct")

    return visit(tree)


class Game24Verifier:
    def validate_transition(self, previous_state: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        try:
            before = previous_state["remaining"]
            after = next_state["remaining"]
            if not isinstance(before, list) or not isinstance(after, list) or len(after) != len(before) - 1:
                return False, "A legal move must combine exactly two remaining values into one."
            expected_id = f"n{previous_state.get('next_id', 0)}"
            if next_state.get("next_id") != previous_state.get("next_id", 0) + 1:
                return False, "next_id must increase by exactly one."
            before_by_id = {item["id"]: item for item in before}
            after_by_id = {item["id"]: item for item in after}
            if len(before_by_id) != len(before) or len(after_by_id) != len(after):
                return False, "Every remaining item must have a unique id."
            new_ids = set(after_by_id) - set(before_by_id)
            removed_ids = set(before_by_id) - set(after_by_id)
            if len(new_ids) != 1 or len(removed_ids) != 2:
                return False, "A transition must remove two prior ids and add one new id."
            for item_id in set(before_by_id) & set(after_by_id):
                if before_by_id[item_id] != after_by_id[item_id]:
                    return False, "Unchanged values must be preserved exactly."
            new_id = new_ids.pop()
            if new_id != expected_id:
                return False, f"The newly created item id must be {expected_id}."
            new_item = after_by_id[new_id]
            operation = new_item["operation"]
            left_id, right_id, symbol = operation["left_id"], operation["right_id"], operation["operator"]
            if {left_id, right_id} != removed_ids or left_id == right_id:
                return False, "The new item must reference exactly the two removed values."
            if symbol not in {"+", "-", "*", "/"}:
                return False, "Unsupported arithmetic operator."
            left, right = before_by_id[left_id], before_by_id[right_id]
            left_value, right_value = Fraction(left["value"]), Fraction(right["value"])
            if symbol == "+":
                result = left_value + right_value
            elif symbol == "-":
                result = left_value - right_value
            elif symbol == "*":
                result = left_value * right_value
            else:
                if right_value == 0:
                    return False, "Division by zero is not allowed."
                result = left_value / right_value
            expected_expression = f"({left['expression']} {symbol} {right['expression']})"
            if new_item.get("expression") != expected_expression:
                return False, "Expression does not match the referenced operands and operator."
            if Fraction(new_item["value"]) != result:
                return False, "The new numeric value does not match the arithmetic operation."
            if _safe_expression_value(new_item["expression"]) != result:
                return False, "Expression evaluation does not match the stored value."
            return True, "Legal arithmetic transition verified exactly with rational numbers."
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            return False, f"Invalid Game-of-24 state: {exc}"

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        try:
            remaining = state["remaining"]
            solved = len(remaining) == 1 and Fraction(remaining[0]["value"]) == 24
            return solved, "Single remaining value equals 24 exactly." if solved else "Goal not reached."
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False, "Malformed Game-of-24 state."

    def evaluate_state(self, state: dict[str, Any]) -> float:
        try:
            remaining = state["remaining"]
            if len(remaining) == 1 and Fraction(remaining[0]["value"]) == 24:
                return 1.0
            distance = min(abs(float(Fraction(item["value"]) - 24)) for item in remaining)
            progress = 0.20 * (1.0 - len(remaining) / max(len(remaining) + state.get("next_id", 0), 1))
            return min(0.95, 0.15 + 0.60 / (1.0 + distance) + progress)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return 0.0


class Game24Task(ReasoningTask):
    @classmethod
    def create(cls, numbers: list[int] | tuple[int, ...] = (2, 8, 8, 14)) -> Game24Task:
        if len(numbers) < 2:
            raise ValueError("Game of 24 requires at least two input numbers")
        if any(not isinstance(n, int) or isinstance(n, bool) for n in numbers):
            raise ValueError("Game-of-24 inputs must be integers")
        state = {
            "remaining": [
                {"id": f"n{index}", "value": str(number), "expression": str(number)}
                for index, number in enumerate(numbers)
            ],
            "next_id": len(numbers),
        }
        return cls(
            name="Game of 24",
            objective=f"Combine {', '.join(map(str, numbers))} using +, -, *, and / to make exactly 24.",
            initial_state=state,
            success_criteria="One remaining value equals 24, with every input used exactly once.",
            constraints=(
                "Use each input number exactly once.",
                "Only +, -, *, and / are allowed.",
                "Division by zero is forbidden.",
                "Do not round intermediate values; use exact arithmetic.",
            ),
            state_schema=(
                "{remaining: [{id, value, expression, operation?}], next_id: integer}. "
                "A successor combines exactly two entries. The new entry's operation is "
                "{left_id, operator, right_id}; its expression is '(left_expression op right_expression)'."
            ),
            verifier=Game24Verifier(),
            metadata={"domain": "arithmetic", "inputs": list(numbers), "verification": "exact-rational"},
        )


class RuleBased24Provider:
    """Deterministic offline provider for smoke tests and visual examples, not LLM inference."""

    name = "rule-based-demo"
    model_name = "exact-arithmetic-enumerator"

    def answer(self, task: ReasoningTask, *, temperature: float, seed: int) -> ProviderResponse:
        raise NotImplementedError("The deterministic Game-of-24 demo is not an LLM direct-answer baseline.")

    def propose(
        self,
        task: ReasoningTask,
        node: SearchNode,
        *,
        limit: int,
        temperature: float,
        seed: int,
    ) -> ProviderResponse:
        if not isinstance(task.verifier, Game24Verifier):
            raise TypeError("RuleBased24Provider only supports Game24Task")
        items = node.state["remaining"]
        generated: list[Candidate] = []
        for left_index, right_index in itertools.combinations(range(len(items)), 2):
            left, right = items[left_index], items[right_index]
            left_value, right_value = Fraction(left["value"]), Fraction(right["value"])
            operations: list[tuple[dict[str, Any], str, dict[str, Any], Fraction]] = [
                (left, "+", right, left_value + right_value),
                (left, "-", right, left_value - right_value),
                (right, "-", left, right_value - left_value),
                (left, "*", right, left_value * right_value),
            ]
            if right_value != 0:
                operations.append((left, "/", right, left_value / right_value))
            if left_value != 0:
                operations.append((right, "/", left, right_value / left_value))
            for op_left, symbol, op_right, value in operations:
                expression = f"({op_left['expression']} {symbol} {op_right['expression']})"
                new_item = {
                    "id": f"n{node.state['next_id']}",
                    "value": _fraction_text(value),
                    "expression": expression,
                    "operation": {
                        "left_id": op_left["id"],
                        "operator": symbol,
                        "right_id": op_right["id"],
                    },
                }
                remaining = [
                    item for index, item in enumerate(items)
                    if index not in {left_index, right_index}
                ] + [new_item]
                next_state = {"remaining": remaining, "next_id": node.state["next_id"] + 1}
                is_goal, _ = task.goal_status(next_state)
                distance = min(abs(float(Fraction(item["value"])) - 24.0) for item in remaining)
                score = 1.0 if is_goal else 0.15 + 0.55 / (1.0 + distance)
                generated.append(
                    Candidate(
                        state=next_state,
                        action=f"{op_left['expression']} {symbol} {op_right['expression']}",
                        summary=f"Combine two values; {expression} evaluates exactly to {_fraction_text(value)}.",
                        score=min(score, 1.0),
                        is_solution=is_goal,
                        metadata={"source": "deterministic-example-generator"},
                    )
                )
        # Retain a stable, score-ordered list so example runs are repeatable.
        generated.sort(key=lambda candidate: (-candidate.score, candidate.action, str(candidate.state)))
        return ProviderResponse(candidates=generated[:limit], output_tokens=None)
