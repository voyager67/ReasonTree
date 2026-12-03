"""Deterministically verified arithmetic-expression reasoning tasks."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from reasontree.tasks._safeexpr import evaluate_arithmetic, numeric_value
from reasontree.tasks.base import ReasoningTask


class ArithmeticVerifier:
    def validate_transition(self, previous: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        try:
            if previous.get("answer") is not None:
                return False, "A completed arithmetic answer is immutable."
            for field in ("problem", "variables", "target"):
                if previous[field] != next_state[field]:
                    return False, f"The {field} field is immutable."
            old_steps, new_steps = previous["steps"], next_state["steps"]
            if not isinstance(old_steps, list) or not isinstance(new_steps, list) or len(new_steps) not in {len(old_steps), len(old_steps) + 1}:
                return False, "A transition may append at most one verified calculation step."
            if new_steps[:len(old_steps)] != old_steps:
                return False, "Previously verified calculation steps must be preserved."
            for step in new_steps[len(old_steps):]:
                if not isinstance(step, dict) or not {"expression", "result"} <= set(step):
                    return False, "Each step requires expression and result fields."
                actual = evaluate_arithmetic(step["expression"], previous["variables"])
                if actual != numeric_value(step["result"]):
                    return False, f"Calculation mismatch: {step['expression']} does not equal {step['result']}."
            answer = next_state.get("answer")
            if answer is not None:
                if evaluate_arithmetic(str(answer), previous["variables"]) != numeric_value(previous["target"]):
                    return False, "Final answer does not equal the exact target."
                if len(new_steps) != len(old_steps):
                    return False, "Submit the final answer separately after calculation steps."
            return True, "Arithmetic transition verified exactly with rational arithmetic."
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            return False, f"Invalid arithmetic state: {exc}"

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        try:
            answer = state.get("answer")
            solved = answer is not None and evaluate_arithmetic(str(answer), state["variables"]) == numeric_value(state["target"])
            return solved, "Final expression equals the target exactly." if solved else "Target not reached."
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False, "Malformed arithmetic task state."

    def evaluate_state(self, state: dict[str, Any]) -> float:
        steps = state.get("steps", [])
        answer = state.get("answer")
        return min(0.95, 0.15 + 0.12 * len(steps)) if answer is None else (1.0 if self.is_goal(state)[0] else 0.0)


class ArithmeticTask(ReasoningTask):
    @classmethod
    def create(
        cls,
        problem: str,
        target: int | float | str,
        *,
        variables: dict[str, int | float | str] | None = None,
    ) -> ArithmeticTask:
        if variables is not None and not isinstance(variables, dict):
            raise ValueError("variables must be a mapping of identifier names to numeric values")
        if variables is not None and (len(variables) > 32 or any(not isinstance(key, str) for key in variables)):
            raise ValueError("variables must contain at most 32 string-named entries")
        checked_variables = {key: str(numeric_value(value)) for key, value in (variables or {}).items()}
        if not all(key.isidentifier() and not key.startswith("_") for key in checked_variables):
            raise ValueError("variable names must be public Python-style identifiers")
        checked_target = str(numeric_value(target))
        state: dict[str, Any] = {"problem": problem, "variables": checked_variables, "target": checked_target, "steps": [], "answer": None}
        return cls(
            name="Verified arithmetic reasoning", objective=problem,
            initial_state=state,
            success_criteria=f"Produce a final expression equal to {checked_target} exactly.",
            constraints=("Use only +, -, *, /, ** and %.", "All calculations are checked exactly; do not round intermediates.", "Append calculations one at a time and preserve prior verified steps."),
            state_schema="{problem, variables, target, steps:[{expression,result}], answer:null|string}. Use exact arithmetic expressions.",
            verifier=ArithmeticVerifier(), metadata={"domain": "mathematics", "verification": "exact-rational-expression"},
        )


def _polynomial(expression: str) -> dict[tuple[tuple[str, int], ...], Fraction]:
    """Expand a bounded multivariate polynomial into exact rational monomials."""
    import ast

    if not isinstance(expression, str) or not expression.strip() or len(expression) > 500:
        raise ValueError("polynomial expression must be a non-empty string of at most 500 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid polynomial expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 150:
        raise ValueError("polynomial expression is too complex")

    def clean(poly: dict[tuple[tuple[str, int], ...], Fraction]) -> dict[tuple[tuple[str, int], ...], Fraction]:
        return {monomial: coefficient for monomial, coefficient in poly.items() if coefficient}

    def add(left: dict, right: dict, sign: int = 1) -> dict:
        result = dict(left)
        for monomial, coefficient in right.items():
            result[monomial] = result.get(monomial, Fraction(0)) + sign * coefficient
        cleaned = clean(result)
        if len(cleaned) > 2_000:
            raise ValueError("polynomial expansion exceeds 2,000 terms")
        if any(c.numerator.bit_length() > 4096 or c.denominator.bit_length() > 4096 for c in cleaned.values()):
            raise ValueError("polynomial coefficient exceeds the supported size budget")
        return cleaned

    def multiply(left: dict, right: dict) -> dict:
        result: dict[tuple[tuple[str, int], ...], Fraction] = {}
        for lmon, lcoef in left.items():
            for rmon, rcoef in right.items():
                powers: dict[str, int] = dict(lmon)
                for name, power in rmon:
                    powers[name] = powers.get(name, 0) + power
                if any(power > 16 for power in powers.values()):
                    raise ValueError("polynomial degree exceeds the supported limit of 16")
                monomial = tuple(sorted((name, power) for name, power in powers.items() if power))
                result[monomial] = result.get(monomial, Fraction(0)) + lcoef * rcoef
        if len(result) > 2_000:
            raise ValueError("polynomial expansion exceeds 2,000 terms")
        if any(coefficient.numerator.bit_length() > 4096 or coefficient.denominator.bit_length() > 4096 for coefficient in result.values()):
            raise ValueError("polynomial coefficient exceeds the supported size budget")
        return clean(result)

    def visit(node: ast.AST) -> dict:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return {(): numeric_value(node.value)}
        if isinstance(node, ast.Name) and not node.id.startswith("_"):
            return {((node.id, 1),): Fraction(1)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else {key: -coefficient for key, coefficient in value.items()}
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return add(left, right)
            if isinstance(node.op, ast.Sub):
                return add(left, right, -1)
            if isinstance(node.op, ast.Mult):
                return multiply(left, right)
            if isinstance(node.op, ast.Div) and set(right) <= {()} and right.get((), 0) != 0:
                divisor = right[()]
                divided = {key: value / divisor for key, value in left.items()}
                if any(c.numerator.bit_length() > 4096 or c.denominator.bit_length() > 4096 for c in divided.values()):
                    raise ValueError("polynomial coefficient exceeds the supported size budget")
                return divided
            if isinstance(node.op, ast.Pow) and set(right) <= {()}:
                exponent = right.get((), Fraction(0))
                if exponent.denominator != 1 or not 0 <= exponent.numerator <= 8:
                    raise ValueError("polynomial exponents must be integers from 0 to 8")
                result = {(): Fraction(1)}
                for _ in range(exponent.numerator):
                    result = multiply(result, left)
                return result
        raise ValueError(f"unsupported polynomial construct: {type(node).__name__}")

    return visit(tree)


class AlgebraicIdentityVerifier:
    def validate_transition(self, previous: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        try:
            if previous["left"] != next_state["left"] or previous["right"] != next_state["right"]:
                return False, "The expressions being compared are immutable."
            if previous.get("answer") is not None or not isinstance(next_state.get("answer"), bool):
                return False, "Submit one Boolean identity result."
            expected = _polynomial(previous["left"]) == _polynomial(previous["right"])
            return (True, "Polynomial identity proved by exact symbolic expansion.") if next_state["answer"] is expected else (False, "The proposed identity result is incorrect.")
        except (KeyError, TypeError, ValueError, SyntaxError) as exc:
            return False, f"Identity verification failed: {exc}"

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        try:
            answer = state.get("answer")
            expected = _polynomial(state["left"]) == _polynomial(state["right"])
            solved = isinstance(answer, bool) and answer is expected
            return solved, "Identity result checked exactly." if solved else "Awaiting a correct identity result."
        except (KeyError, TypeError, ValueError, SyntaxError):
            return False, "Malformed polynomial identity task."

    def evaluate_state(self, state: dict[str, Any]) -> float:
        return 1.0 if self.is_goal(state)[0] else 0.1


class AlgebraicIdentityTask(ReasoningTask):
    @classmethod
    def create(cls, left: str, right: str) -> AlgebraicIdentityTask:
        # Parse eagerly so malformed or unsupported expressions fail at task construction.
        _polynomial(left)
        _polynomial(right)
        return cls(
            name="Exact polynomial identity", objective=f"Determine whether {left} and {right} are identical polynomials.",
            initial_state={"left": left, "right": right, "answer": None},
            success_criteria="Return the exact polynomial-identity result.",
            constraints=("Use polynomial arithmetic over rational coefficients.", "Supported operations are +, -, *, division by a non-zero constant, and integer powers 0 through 8.", "This verifier proves polynomial identities, not arbitrary equations involving transcendental functions."),
            state_schema="{left:string, right:string, answer:null|boolean}.",
            verifier=AlgebraicIdentityVerifier(), metadata={"domain": "symbolic-mathematics", "verification": "exact-polynomial-expansion"},
        )


def _unique_linear_solution(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    rows, columns = len(matrix), len(matrix[0])
    augmented = [matrix[index][:] + [rhs[index]] for index in range(rows)]
    pivot_row = 0
    pivots: list[int] = []
    for column in range(columns):
        pivot = next((row for row in range(pivot_row, rows) if augmented[row][column] != 0), None)
        if pivot is None:
            continue
        augmented[pivot_row], augmented[pivot] = augmented[pivot], augmented[pivot_row]
        divisor = augmented[pivot_row][column]
        augmented[pivot_row] = [value / divisor for value in augmented[pivot_row]]
        for row in range(rows):
            if row == pivot_row:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [a - factor * b for a, b in zip(augmented[row], augmented[pivot_row], strict=True)]
        pivots.append(column)
        pivot_row += 1
        if pivot_row == rows:
            break
    for aug_row in augmented:
        if all(value == 0 for value in aug_row[:-1]) and aug_row[-1] != 0:
            raise ValueError("linear system is inconsistent")
    if len(pivots) != columns:
        raise ValueError("linear system does not have a unique solution")
    solution = [Fraction(0)] * columns
    for row, column in enumerate(pivots):
        solution[column] = augmented[row][-1]
    return solution


class LinearSystemVerifier:
    def __init__(self, matrix: list[list[str]], rhs: list[str]) -> None:
        self.matrix = [[numeric_value(value) for value in row] for row in matrix]
        self.rhs = [numeric_value(value) for value in rhs]
        self.expected = _unique_linear_solution(self.matrix, self.rhs)

    def validate_transition(self, previous: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        try:
            if previous["matrix"] != next_state["matrix"] or previous["rhs"] != next_state["rhs"]:
                return False, "The system coefficients are immutable."
            if previous.get("solution") is not None:
                return False, "A submitted linear-system solution is immutable."
            solution = next_state.get("solution")
            if not isinstance(solution, list) or len(solution) != len(self.expected):
                return False, "Solution vector has the wrong dimension."
            values = [numeric_value(value) for value in solution]
            valid = all(sum(coefficient * value for coefficient, value in zip(row, values, strict=True)) == result for row, result in zip(self.matrix, self.rhs, strict=True))
            if not valid or values != self.expected:
                return False, "The proposed vector does not satisfy the unique linear system exactly."
            return True, "Unique linear-system solution verified exactly."
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            return False, f"Linear-system verification failed: {exc}"

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        try:
            solution = state.get("solution")
            valid = isinstance(solution, list) and [numeric_value(value) for value in solution] == self.expected
            return valid, "Linear-system solution verified exactly." if valid else "Awaiting a correct solution vector."
        except (TypeError, ValueError):
            return False, "Malformed linear-system solution."

    def evaluate_state(self, state: dict[str, Any]) -> float:
        return 1.0 if self.is_goal(state)[0] else 0.1


class LinearSystemTask(ReasoningTask):
    @classmethod
    def create(cls, matrix: list[list[int | float | str]], rhs: list[int | float | str]) -> LinearSystemTask:
        if (
            not isinstance(matrix, list)
            or not isinstance(rhs, list)
            or not matrix
            or len(matrix) != len(rhs)
            or any(not isinstance(row, list) for row in matrix)
            or not matrix[0]
            or any(len(row) != len(matrix[0]) for row in matrix)
        ):
            raise ValueError("matrix and rhs dimensions are inconsistent")
        if len(matrix) > 64 or len(matrix[0]) > 32:
            raise ValueError("linear systems are limited to 64 equations and 32 variables")
        checked_matrix = [[str(numeric_value(value)) for value in row] for row in matrix]
        checked_rhs = [str(numeric_value(value)) for value in rhs]
        verifier = LinearSystemVerifier(checked_matrix, checked_rhs)
        return cls(
            name="Exact linear-system solving", objective="Solve the supplied linear system exactly.",
            initial_state={"matrix": checked_matrix, "rhs": checked_rhs, "solution": None},
            success_criteria="Return the unique exact solution vector.",
            constraints=("Use exact rational values; do not round.", "The supplied system is required to have a unique solution.", "Submit one solution value per variable."),
            state_schema="{matrix:list[list rational string], rhs:list[rational string], solution:null|list[rational string]}.",
            verifier=verifier, metadata={"domain": "linear-algebra", "verification": "exact-gauss-jordan"},
        )
