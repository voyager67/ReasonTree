"""Restricted Python-function verifier using an AST interpreter, never eval/exec.

This deliberately supports a safe, deterministic subset rather than arbitrary Python.
It is suitable for algorithm exercises and code-reasoning checks, not as a general
untrusted-code execution service.
"""

from __future__ import annotations

import ast
import json
import math
from typing import Any

from reasontree.tasks.base import ReasoningTask


class _ReturnValue(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _StepLimit(Exception):
    pass


class RestrictedPythonInterpreter:
    _binary = {
        ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a ** b,
    }
    _compare = {
        ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
        ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
        ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
    }
    _builtins = {
        "abs": abs, "all": all, "any": any, "len": len,
        "max": max, "min": min, "round": round, "sorted": sorted,
        "sum": sum, "range": range,
    }

    def __init__(self, *, max_steps: int = 50_000, max_loop_iterations: int = 10_000) -> None:
        self.max_steps = max_steps
        self.max_loop_iterations = max_loop_iterations
        self.steps = 0

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise _StepLimit("program exceeded the interpreter step budget")

    @classmethod
    def _binary_result(cls, operation: type[ast.operator], left: Any, right: Any) -> Any:
        if operation is ast.Add and isinstance(left, (str, list, tuple)) and isinstance(right, type(left)):
            if len(left) + len(right) > (50_000 if isinstance(left, str) else 10_000):
                raise ValueError("sequence concatenation exceeds the output budget")
        if operation is ast.Mult:
            sequence, multiplier = (left, right) if isinstance(left, (str, list, tuple)) else (right, left)
            if isinstance(sequence, (str, list, tuple)) and isinstance(multiplier, int) and not isinstance(multiplier, bool):
                limit = 50_000 if isinstance(sequence, str) else 10_000
                if max(0, multiplier) * len(sequence) > limit:
                    raise ValueError("sequence repetition exceeds the output budget")
        if operation is ast.Pow:
            if isinstance(right, bool) or not isinstance(right, int) or abs(right) > 12:
                raise ValueError("exponent must be an integer between -12 and 12")
            if isinstance(left, (int, float)) and not isinstance(left, bool) and left == 0 and right < 0:
                raise ValueError("division by zero")
        result = cls._binary[operation](left, right)
        if isinstance(result, int) and not isinstance(result, bool) and result.bit_length() > 16_384:
            raise ValueError("integer result exceeds the 16,384-bit runtime budget")
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("numeric result must be finite")
        return result

    def run(self, source: str, args: list[Any]) -> Any:
        if not isinstance(source, str) or len(source) > 12_000:
            raise ValueError("source must be at most 12,000 characters")
        try:
            module = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            raise ValueError(f"syntax error: {exc.msg}") from exc
        if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
            raise ValueError("source must define exactly one synchronous function")
        function = module.body[0]
        if function.name != "solve" or function.decorator_list or function.returns is not None:
            raise ValueError("define one undecorated function named solve without annotations")
        signature = function.args
        if signature.vararg or signature.kwarg or signature.kwonlyargs or signature.defaults or signature.posonlyargs:
            raise ValueError("solve must use simple positional arguments without defaults or variadic parameters")
        if len(signature.args) != len(args):
            raise ValueError(f"solve expects {len(signature.args)} arguments, received {len(args)}")
        self._validate_tree(module)
        env: dict[str, Any] = {arg.arg: value for arg, value in zip(signature.args, args, strict=True)}
        self.steps = 0
        try:
            for statement in function.body:
                self._statement(statement, env)
        except _ReturnValue as result:
            self._validate_output(result.value)
            return result.value
        raise ValueError("solve must return a value")

    def _validate_tree(self, module: ast.Module) -> None:
        allowed = (
            ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
            ast.Assign, ast.AugAssign, ast.If, ast.For, ast.Expr,
            ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple,
            ast.Dict, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
            ast.IfExp, ast.Subscript, ast.Slice, ast.Call,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
            ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
            ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
        )
        nodes = list(ast.walk(module))
        if len(nodes) > 1_000:
            raise ValueError("source AST is too large")
        for node in nodes:
            if not isinstance(node, allowed):
                raise ValueError(f"unsupported Python syntax: {type(node).__name__}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in self._builtins or node.keywords:
                    raise ValueError("only positional calls to approved pure built-ins are allowed")
            if isinstance(node, ast.Attribute):
                raise ValueError("attribute access is not allowed")
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                raise ValueError("dunder names are not allowed")
            if isinstance(node, ast.arg) and node.arg.startswith("__"):
                raise ValueError("dunder parameter names are not allowed")
            if isinstance(node, ast.For) and node.orelse:
                raise ValueError("for-else is not supported")

    def _expression(self, node: ast.AST, env: dict[str, Any]) -> Any:
        self._tick()
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, bool, str, type(None))):
                raise ValueError("unsupported literal")
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ValueError("numeric literals must be finite")
            if isinstance(node.value, int) and not isinstance(node.value, bool) and node.value.bit_length() > 16_384:
                raise ValueError("integer literal exceeds the 16,384-bit runtime budget")
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in self._builtins:
                return self._builtins[node.id]
            raise ValueError(f"unknown variable: {node.id}")
        if isinstance(node, ast.List):
            return [self._expression(item, env) for item in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._expression(item, env) for item in node.elts)
        if isinstance(node, ast.Dict):
            built: dict[Any, Any] = {}
            for k, v in zip(node.keys, node.values, strict=True):
                if k is None:
                    raise ValueError("dict unpacking is not supported")
                built[self._expression(k, env)] = self._expression(v, env)
            return built
        if isinstance(node, ast.BinOp) and type(node.op) in self._binary:
            left, right = self._expression(node.left, env), self._expression(node.right, env)
            return self._binary_result(type(node.op), left, right)
        if isinstance(node, ast.UnaryOp):
            value = self._expression(node.operand, env)
            if isinstance(node.op, ast.UAdd):
                return +value
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.Not):
                return not value
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                bool_val: Any = True
                for item in node.values:
                    bool_val = self._expression(item, env)
                    if not bool_val:
                        return bool_val
                return bool_val
            bool_val = False
            for item in node.values:
                bool_val = self._expression(item, env)
                if bool_val:
                    return bool_val
            return bool_val
        if isinstance(node, ast.Compare):
            left = self._expression(node.left, env)
            for operation, comparator in zip(node.ops, node.comparators, strict=True):
                right = self._expression(comparator, env)
                if type(operation) not in self._compare or not self._compare[type(operation)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self._expression(node.body if self._expression(node.test, env) else node.orelse, env)
        if isinstance(node, ast.Subscript):
            value = self._expression(node.value, env)
            if isinstance(node.slice, ast.Slice):
                lower = self._expression(node.slice.lower, env) if node.slice.lower else None
                upper = self._expression(node.slice.upper, env) if node.slice.upper else None
                step = self._expression(node.slice.step, env) if node.slice.step else None
                return value[slice(lower, upper, step)]
            return value[self._expression(node.slice, env)]
        if isinstance(node, ast.Call):
            function = self._expression(node.func, env)
            arguments = [self._expression(item, env) for item in node.args]
            if function is range:
                result = range(*arguments)
                if len(result) > self.max_loop_iterations:
                    raise ValueError("range exceeds the loop iteration budget")
                return result
            return function(*arguments)
        raise ValueError(f"unsupported expression: {type(node).__name__}")

    def _statement(self, node: ast.stmt, env: dict[str, Any]) -> None:
        self._tick()
        if isinstance(node, ast.Return):
            raise _ReturnValue(self._expression(node.value, env) if node.value else None)
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise ValueError("only simple variable assignment is supported")
            env[node.targets[0].id] = self._expression(node.value, env)
            return
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            if node.target.id not in env:
                raise ValueError(f"unknown variable: {node.target.id}")
            current = env[node.target.id]
            value = self._expression(node.value, env)
            operation = type(node.op)
            if operation not in self._binary:
                raise ValueError("unsupported augmented assignment")
            env[node.target.id] = self._binary_result(operation, current, value)
            return
        if isinstance(node, ast.If):
            body = node.body if self._expression(node.test, env) else node.orelse
            for child in body:
                self._statement(child, env)
            return
        if isinstance(node, ast.For):
            if not isinstance(node.target, ast.Name):
                raise ValueError("for-loop target must be a variable")
            values = self._expression(node.iter, env)
            if not isinstance(values, range):
                raise ValueError("for loops must iterate over range()")
            if len(values) > self.max_loop_iterations:
                raise ValueError("for loop exceeds iteration budget")
            for value in values:
                env[node.target.id] = value
                for child in node.body:
                    self._statement(child, env)
            return
        if isinstance(node, ast.Expr):
            self._expression(node.value, env)
            return
        raise ValueError(f"unsupported statement: {type(node).__name__}")

    @staticmethod
    def _validate_output(value: Any, *, depth: int = 0, budget: list[int] | None = None) -> None:
        budget = budget if budget is not None else [0]
        budget[0] += 1
        if budget[0] > 20_000 or depth > 16:
            raise ValueError("function output exceeds the structure budget")
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, int):
            if value.bit_length() > 4096:
                raise ValueError("function output integer exceeds the size budget")
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("function output must not contain NaN or infinity")
            return
        if isinstance(value, str):
            if len(value) > 50_000:
                raise ValueError("function output string exceeds the size budget")
            return
        if isinstance(value, (list, tuple)) and len(value) <= 10_000:
            for item in value:
                RestrictedPythonInterpreter._validate_output(item, depth=depth + 1, budget=budget)
            return
        if isinstance(value, dict) and len(value) <= 10_000:
            for key, item in value.items():
                if not isinstance(key, str) or len(key) > 256:
                    raise ValueError("output dictionary keys must be short strings")
                RestrictedPythonInterpreter._validate_output(item, depth=depth + 1, budget=budget)
            return
        raise ValueError("function output must be a bounded JSON-like value")


class PythonCodeVerifier:
    def __init__(self, test_cases: list[dict[str, Any]]) -> None:
        self.test_cases = test_cases
        self._cache: dict[str, tuple[bool, str]] = {}

    def validate_transition(self, previous: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        try:
            if previous["problem"] != next_state["problem"] or previous["test_cases"] != next_state["test_cases"]:
                return False, "Problem statement and tests are immutable."
            if previous.get("source") is not None or not isinstance(next_state.get("source"), str):
                return False, "Submit one complete solve() function implementation."
            passed, detail = self._run_tests(next_state["source"])
            return (True, detail) if passed else (False, detail)
        except (KeyError, TypeError, ValueError, SyntaxError, ArithmeticError, IndexError) as exc:
            return False, f"Code verification failed: {exc}"

    def _run_tests(self, source: str) -> tuple[bool, str]:
        cached = self._cache.get(source)
        if cached is not None:
            return cached
        passed = 0
        total_steps = 0
        for index, case in enumerate(self.test_cases):
            interpreter = RestrictedPythonInterpreter(max_steps=25_000, max_loop_iterations=5_000)
            try:
                actual = interpreter.run(source, case["args"])
                total_steps += interpreter.steps
                if total_steps > 200_000:
                    return False, "Test suite exceeded the aggregate interpreter step budget."
            except Exception as exc:
                return False, f"Test case {index + 1} raised {type(exc).__name__}: {exc}"
            expected = case["expected"]
            if (isinstance(actual, bool) != isinstance(expected, bool)) or actual != expected:
                result = (False, f"Test case {index + 1} failed: expected {expected!r}, received {actual!r}.")
                if len(self._cache) < 128:
                    self._cache[source] = result
                return result
            passed += 1
        result = (True, f"All {passed} test cases passed in the restricted AST interpreter ({total_steps} steps).")
        if len(self._cache) < 128:
            self._cache[source] = result
        return result

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        source = state.get("source")
        if not isinstance(source, str):
            return False, "No code submitted."
        try:
            return self._run_tests(source)
        except Exception as exc:
            return False, f"Code verification failed: {exc}"

    def evaluate_state(self, state: dict[str, Any]) -> float:
        return 1.0 if self.is_goal(state)[0] else 0.0


class PythonCodeTask(ReasoningTask):
    @classmethod
    def create(cls, problem: str, test_cases: list[dict[str, Any]]) -> PythonCodeTask:
        if not isinstance(problem, str) or not problem.strip() or len(problem) > 5_000:
            raise ValueError("problem must be a non-empty string of at most 5,000 characters")
        if not isinstance(test_cases, list) or not test_cases or len(test_cases) > 200:
            raise ValueError("provide between 1 and 200 test cases")
        try:
            encoded = json.dumps(test_cases, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("test cases must contain JSON-compatible values") from exc
        if len(encoded.encode("utf-8")) > 256_000:
            raise ValueError("test-case data exceeds the 256 KB input budget")
        normalised_input = json.loads(encoded)
        normalised: list[dict[str, Any]] = []
        budget = [0]

        def validate_value(value: Any, *, depth: int = 0) -> None:
            budget[0] += 1
            if budget[0] > 20_000 or depth > 16:
                raise ValueError("test-case data exceeds the structure budget")
            if value is None or isinstance(value, bool):
                return
            if isinstance(value, int):
                if value.bit_length() > 4096:
                    raise ValueError("test-case integer exceeds the size budget")
                return
            if isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError("test-case numbers must be finite")
                return
            if isinstance(value, str):
                if len(value) > 50_000:
                    raise ValueError("test-case string exceeds the size budget")
                return
            if isinstance(value, list) and len(value) <= 10_000:
                for item in value:
                    validate_value(item, depth=depth + 1)
                return
            if isinstance(value, dict) and len(value) <= 10_000:
                for key, item in value.items():
                    if not isinstance(key, str) or len(key) > 256:
                        raise ValueError("test-case object keys must be short strings")
                    validate_value(item, depth=depth + 1)
                return
            raise ValueError("test cases must contain bounded JSON-like values")

        for case in normalised_input:
            if not isinstance(case, dict) or set(case) != {"args", "expected"} or not isinstance(case["args"], list):
                raise ValueError("each test case must contain exactly args:list and expected")
            if len(case["args"]) > 32:
                raise ValueError("a test case may contain at most 32 arguments")
            validate_value(case)
            normalised.append(case)
        verifier = PythonCodeVerifier(normalised)
        state = {"problem": problem, "test_cases": normalised, "source": None}
        return cls(
            name="Restricted Python code reasoning", objective=problem, initial_state=state,
            success_criteria="Provide a solve() implementation that passes every supplied test in the restricted interpreter.",
            constraints=("Define exactly one function named solve.", "No imports, file/network access, attributes, eval, exec, recursion, or arbitrary Python runtime features.", "Only the documented restricted AST subset and approved pure built-ins are available."),
            state_schema="{problem:string, test_cases:[{args,expected}], source:null|string}. source must define solve(*positional_args).",
            verifier=verifier, metadata={"domain": "code-reasoning", "runtime": "restricted-ast-interpreter", "arbitrary_python": False},
        )
