"""Small, bounded arithmetic-expression interpreter (no eval/exec or attribute access)."""

from __future__ import annotations

import ast
import math
import re
from fractions import Fraction
from typing import Any

_SCI_EXP = re.compile(r"[eE]([+-]?\d+)")

_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
    ast.Mod: lambda a, b: a % b,
}
_UNARY = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}


def numeric_value(value: Any) -> Fraction:
    if isinstance(value, bool):
        raise ValueError("boolean values are not numeric inputs")
    if isinstance(value, Fraction):
        result = value
    elif isinstance(value, int):
        if value.bit_length() > 4096:
            raise ValueError("integer input exceeds the 4,096-bit numeric budget")
        result = Fraction(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("floating-point inputs must be finite")
        result = Fraction(str(value))
    elif isinstance(value, str):
        if len(value) > 512:
            raise ValueError("numeric strings must not exceed 512 characters")
        for match in _SCI_EXP.finditer(value):
            if abs(int(match.group(1))) > 1200:
                raise ValueError("numeric exponent exceeds the 4,096-bit rational budget")
        result = Fraction(value)
    else:
        raise ValueError(f"unsupported numeric value: {type(value).__name__}")
    if result.numerator.bit_length() > 4096 or result.denominator.bit_length() > 4096:
        raise ValueError("numeric value exceeds the 4,096-bit rational budget")
    return result


def evaluate_arithmetic(expression: str, variables: dict[str, Any] | None = None) -> Fraction:
    """Evaluate arithmetic over exact fractions with strict syntax and complexity limits."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 500:
        raise ValueError("expression must be a non-empty string of at most 500 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid arithmetic expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("expression is too complex")
    env = {key: numeric_value(value) for key, value in (variables or {}).items()}

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return numeric_value(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"unknown variable: {node.id}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("division by zero")
            if isinstance(node.op, ast.Pow):
                if right.denominator != 1 or abs(right.numerator) > 12:
                    raise ValueError("exponents must be integers between -12 and 12")
                if left == 0 and right < 0:
                    raise ValueError("division by zero")
            if isinstance(node.op, ast.Mod) and (left.denominator != 1 or right.denominator != 1 or right == 0):
                raise ValueError("modulo requires integer operands and non-zero divisor")
            result = _BINARY[type(node.op)](left, right)
            if result.numerator.bit_length() > 4096 or result.denominator.bit_length() > 4096:
                raise ValueError("arithmetic result exceeds the configured size limit")
            return result
        raise ValueError(f"unsupported expression construct: {type(node).__name__}")

    return visit(tree)
