"""Truth-table-verified propositional entailment tasks."""

from __future__ import annotations

import ast
import itertools
from typing import Any

from reasontree.tasks.base import ReasoningTask


def _variables(expressions: tuple[str, ...]) -> list[str]:
    names: set[str] = set()
    for expression in expressions:
        if not isinstance(expression, str) or len(expression) > 4_000:
            raise ValueError("logical expressions must be strings of at most 4,000 characters")
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"invalid logical expression: {exc.msg}") from exc
        if sum(1 for _ in ast.walk(tree)) > 200:
            raise ValueError("logical expression is too complex")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id.startswith("_"):
                    raise ValueError("private names are not allowed")
                names.add(node.id)
            elif not isinstance(node, (ast.Expression, ast.Load, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Name, ast.Constant)):
                raise ValueError(f"unsupported logical syntax: {type(node).__name__}")
            elif isinstance(node, ast.Constant) and not isinstance(node.value, bool):
                raise ValueError("only Boolean constants are allowed")
    return sorted(names)


def _evaluate_boolean(expression: str | ast.Expression, assignment: dict[str, bool]) -> bool:
    tree = ast.parse(expression, mode="eval") if isinstance(expression, str) else expression

    def visit(node: ast.AST) -> bool:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            return assignment[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not visit(node.operand)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            values = [visit(item) for item in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        raise ValueError("unsupported Boolean expression")

    return visit(tree)


def _entails(premises: tuple[str, ...], conclusion: str) -> tuple[bool, dict[str, bool] | None]:
    variables = _variables(premises + (conclusion,))
    if len(variables) > 16:
        raise ValueError("truth-table verifier is limited to 16 propositional variables")
    premise_trees = tuple(ast.parse(item, mode="eval") for item in premises)
    conclusion_tree = ast.parse(conclusion, mode="eval")
    for bits in itertools.product((False, True), repeat=len(variables)):
        assignment = dict(zip(variables, bits, strict=True))
        if all(_evaluate_boolean(item, assignment) for item in premise_trees) and not _evaluate_boolean(conclusion_tree, assignment):
            return False, assignment
    return True, None


class PropositionalLogicVerifier:
    def __init__(self, premises: tuple[str, ...], conclusion: str) -> None:
        self.premises = premises
        self.conclusion = conclusion
        self.variables = tuple(_variables(premises + (conclusion,)))
        self._premise_trees = tuple(ast.parse(item, mode="eval") for item in premises)
        self._conclusion_tree = ast.parse(conclusion, mode="eval")
        self.expected, self.witness = _entails(premises, conclusion)

    def _is_valid_counterexample(self, candidate: Any) -> bool:
        if not isinstance(candidate, dict):
            return False
        if set(candidate.keys()) != set(self.variables):
            return False
        if any(not isinstance(value, bool) for value in candidate.values()):
            return False
        return all(
            _evaluate_boolean(tree, candidate) for tree in self._premise_trees
        ) and not _evaluate_boolean(self._conclusion_tree, candidate)

    def validate_transition(self, previous: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        try:
            if previous.get("answer") is not None:
                return False, "A completed logic result is immutable."
            if previous["premises"] != next_state["premises"] or previous["conclusion"] != next_state["conclusion"]:
                return False, "Premises and conclusion are immutable."
            if not isinstance(next_state.get("answer"), bool):
                return False, "Submit one Boolean entailment answer."
            entails, witness = self.expected, self.witness
            if tuple(previous["premises"]) != self.premises or previous["conclusion"] != self.conclusion:
                return False, "Task definition does not match the verifier configuration."
            if next_state["answer"] is not entails:
                return False, "The proposed entailment answer disagrees with exhaustive truth-table verification."
            if witness is not None and not self._is_valid_counterexample(next_state.get("counterexample")):
                return False, "A non-entailment answer must include a verified counterexample assignment."
            if witness is None and next_state.get("counterexample") not in (None, {}):
                return False, "An entailed conclusion cannot include a counterexample."
            return True, "Propositional entailment verified by exhaustive truth-table evaluation."
        except (KeyError, TypeError, ValueError, SyntaxError) as exc:
            return False, f"Invalid logic state: {exc}"

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        try:
            if tuple(state["premises"]) != self.premises or state["conclusion"] != self.conclusion:
                return False, "Task definition does not match the verifier configuration."
            entails, witness = self.expected, self.witness
            answer = state.get("answer")
            counterexample = state.get("counterexample")
            counterexample_ok = (
                counterexample in (None, {})
                if witness is None
                else self._is_valid_counterexample(counterexample)
            )
            solved = isinstance(answer, bool) and answer is entails and counterexample_ok
            return solved, "Entailment result verified exhaustively." if solved else "Awaiting a verified entailment result."
        except (KeyError, TypeError, ValueError, SyntaxError):
            return False, "Malformed propositional logic task."

    def evaluate_state(self, state: dict[str, Any]) -> float:
        return 1.0 if self.is_goal(state)[0] else 0.1


class PropositionalLogicTask(ReasoningTask):
    @classmethod
    def create(cls, premises: list[str] | tuple[str, ...], conclusion: str) -> PropositionalLogicTask:
        if not isinstance(premises, (list, tuple)) or len(premises) < 1 or len(premises) > 50:
            raise ValueError("premises must be a list or tuple containing 1 to 50 expressions")
        if not isinstance(conclusion, str) or not conclusion.strip():
            raise ValueError("conclusion must be a non-empty Boolean expression")
        if any(not isinstance(item, str) for item in premises):
            raise ValueError("every premise must be a string Boolean expression")
        checked = tuple(item.strip() for item in premises)
        if any(not item for item in checked):
            raise ValueError("premises must not contain empty expressions")
        _variables(checked + (conclusion,))
        state = {"premises": list(checked), "conclusion": conclusion.strip(), "answer": None, "counterexample": None}
        return cls(
            name="Propositional entailment", objective=f"Determine whether {checked} entails {conclusion}.",
            initial_state=state, success_criteria="Return the correct entailment result with a counterexample when it does not hold.",
            constraints=("Use propositional variables, and/or/not, and Boolean constants only.", "Do not change the supplied premises or conclusion."),
            state_schema="{premises:[string], conclusion:string, answer:null|boolean, counterexample:null|{variable:boolean}}.",
            verifier=PropositionalLogicVerifier(checked, conclusion.strip()), metadata={"domain": "formal-logic", "verification": "exhaustive-truth-table"},
        )
