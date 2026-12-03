"""Conservative, dependency-free answer normalization for benchmark scoring."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

_BOXED = re.compile(r"\\boxed\s*\{")
_FRACTION = re.compile(
    r"([+-]?)\s*\\(?:[dt]?frac)\s*\{\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\}"
    r"\s*\{\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\}"
)
_RATIONAL = re.compile(r"^[+-]?\d+\s*/\s*[+-]?\d+$")


def _unwrap_box(text: str) -> str:
    matches = list(_BOXED.finditer(text))
    if not matches:
        return text
    match = matches[-1]
    start = match.end()
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index].strip()
    return text


def _numeric_fraction(value: Any) -> Fraction | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        try:
            decimal = Decimal(str(value))
        except InvalidOperation:
            return None
        return Fraction(decimal) if decimal.is_finite() else None
    if not isinstance(value, str):
        return None

    text = _unwrap_box(value.strip())
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("$", "").replace(",", "").strip()
    if text.endswith("."):
        text = text[:-1].strip()

    fraction_match = _FRACTION.fullmatch(text)
    if fraction_match:
        try:
            sign = -1 if fraction_match.group(1) == "-" else 1
            numerator = Fraction(Decimal(fraction_match.group(2)))
            denominator = Fraction(Decimal(fraction_match.group(3)))
            return (sign * numerator) / denominator if denominator else None
        except (InvalidOperation, ZeroDivisionError):
            return None
    if _RATIONAL.fullmatch(text):
        try:
            numerator_text, denominator_text = text.split("/", 1)
            denom_int = int(denominator_text.strip())
            return Fraction(int(numerator_text.strip()), denom_int) if denom_int else None
        except (ValueError, ZeroDivisionError):
            return None
    try:
        decimal = Decimal(text)
    except InvalidOperation:
        return None
    return Fraction(decimal) if decimal.is_finite() else None


def normalize_answer(value: Any, mode: str = "exact_normalized") -> str:
    """Normalize scalar formatting without claiming general symbolic equivalence.

    Numeric strings, decimals, simple rational forms and simple LaTeX fractions
    compare exactly. Other strings receive whitespace/case normalization only.
    """
    if mode not in {"exact_normalized", "math_normalized", "multiple_choice_letter"}:
        raise ValueError(f"unsupported scoring mode: {mode}")
    if mode != "multiple_choice_letter":
        rational = _numeric_fraction(value)
        if rational is not None:
            if rational.denominator == 1:
                return str(rational.numerator)
            return f"{rational.numerator}/{rational.denominator}"
    if isinstance(value, bool):
        text = "true" if value else "false"
    else:
        text = str(value)
    text = " ".join(text.strip().casefold().split())
    if mode in {"math_normalized", "exact_normalized"}:
        text = _unwrap_box(text)
        text = text.replace("$", "").replace("\\left", "").replace("\\right", "")
        text = text.strip().rstrip(".").strip()
    elif mode == "multiple_choice_letter":
        text = text.strip("() .")
    return text
