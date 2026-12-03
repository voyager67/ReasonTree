from copy import deepcopy

from reasontree.tasks import (
    ArithmeticTask,
    NumbrixTask,
    PropositionalLogicTask,
    PythonCodeTask,
    ScientificEvidenceTask,
    SudokuTask,
)

SUDOKU = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]

SUDOKU_SOLUTION = [
    [5, 3, 4, 6, 7, 8, 9, 1, 2],
    [6, 7, 2, 1, 9, 5, 3, 4, 8],
    [1, 9, 8, 3, 4, 2, 5, 6, 7],
    [8, 5, 9, 7, 6, 1, 4, 2, 3],
    [4, 2, 6, 8, 5, 3, 7, 9, 1],
    [7, 1, 3, 9, 2, 4, 8, 5, 6],
    [9, 6, 1, 5, 3, 7, 2, 8, 4],
    [2, 8, 7, 4, 1, 9, 6, 3, 5],
    [3, 4, 5, 2, 8, 6, 1, 7, 9],
]


def test_sudoku_checks_unique_puzzle_and_single_cell_moves():
    task = SudokuTask.create(SUDOKU)
    next_state = deepcopy(task.initial_state)
    next_state["grid"][0][2] = 4
    assert task.validate_transition(task.initial_state, next_state)[0]
    invalid = deepcopy(next_state)
    invalid["grid"][0][2] = 5
    assert not task.validate_transition(task.initial_state, invalid)[0]
    solved = {"grid": SUDOKU_SOLUTION, "givens": SUDOKU}
    assert task.goal_status(solved)[0]


def test_sudoku_rejects_non_unique_or_invalid_puzzles():
    empty = [[0] * 9 for _ in range(9)]
    try:
        SudokuTask.create(empty)
    except ValueError as exc:
        assert "exactly one solution" in str(exc)
    else:
        raise AssertionError("non-unique puzzle was accepted")


def test_numbrix_checks_partial_path_and_complete_terminal_grid():
    puzzle = [[1, 2, 3], [0, 0, 4], [7, 6, 5]]
    task = NumbrixTask.create(puzzle)
    state = deepcopy(task.initial_state)
    state["grid"][1][0] = 8
    assert task.validate_transition(task.initial_state, state)[0]
    solved = deepcopy(state)
    solved["grid"][1][1] = 9
    assert task.validate_transition(state, solved)[0]
    assert task.goal_status(solved)[0]
    impossible = deepcopy(task.initial_state)
    impossible["grid"][1][0] = 9
    assert not task.validate_transition(task.initial_state, impossible)[0]


def test_arithmetic_task_verifies_steps_and_final_answer_exactly():
    task = ArithmeticTask.create("Calculate a target from known values", 10, variables={"x": 2, "y": 3})
    step = deepcopy(task.initial_state)
    step["steps"] = [{"expression": "x * y", "result": 6}]
    assert task.validate_transition(task.initial_state, step)[0]
    final = deepcopy(step)
    final["answer"] = "x * y + 4"
    assert task.validate_transition(step, final)[0]
    assert task.goal_status(final)[0]
    bad = deepcopy(task.initial_state)
    bad["steps"] = [{"expression": "x * y", "result": 7}]
    assert not task.validate_transition(task.initial_state, bad)[0]


def test_arithmetic_interpreter_rejects_names_calls_and_huge_exponents():
    task = ArithmeticTask.create("Calculate", 4)
    verifier = task.verifier
    state = deepcopy(task.initial_state)
    state["steps"] = [{"expression": "__import__('os')", "result": 4}]
    assert not verifier.validate_transition(task.initial_state, state)[0]
    state["steps"] = [{"expression": "2 ** 100", "result": 4}]
    assert not verifier.validate_transition(task.initial_state, state)[0]


def test_propositional_logic_verifies_entailment_and_counterexample():
    task = PropositionalLogicTask.create(["A", "A or B"], "B")
    answer = deepcopy(task.initial_state)
    answer["answer"] = False
    answer["counterexample"] = {"A": True, "B": False}
    assert task.validate_transition(task.initial_state, answer)[0]
    assert task.goal_status(answer)[0]
    wrong = deepcopy(task.initial_state)
    wrong["answer"] = True
    assert not task.validate_transition(task.initial_state, wrong)[0]


def test_propositional_logic_proves_entailment_by_truth_table():
    task = PropositionalLogicTask.create(["A and (A or B)"], "A")
    answer = deepcopy(task.initial_state)
    answer["answer"] = True
    assert task.validate_transition(task.initial_state, answer)[0]
    assert task.goal_status(answer)[0]


def test_restricted_code_interpreter_passes_tests_without_exec():
    cases = [
        {"args": [1], "expected": 1},
        {"args": [5], "expected": 120},
        {"args": [7], "expected": 5040},
    ]
    task = PythonCodeTask.create("Implement factorial(n)", cases)
    candidate = deepcopy(task.initial_state)
    candidate["source"] = "def solve(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n"
    valid, note = task.validate_transition(task.initial_state, candidate)
    assert valid, note
    assert task.goal_status(candidate)[0]


def test_restricted_code_interpreter_blocks_imports_and_attributes():
    task = PythonCodeTask.create("Return input", [{"args": [3], "expected": 3}])
    candidate = deepcopy(task.initial_state)
    candidate["source"] = "import os\ndef solve(x):\n    return x\n"
    assert not task.validate_transition(task.initial_state, candidate)[0]
    candidate["source"] = "def solve(x):\n    return x.__class__\n"
    assert not task.validate_transition(task.initial_state, candidate)[0]


def test_scientific_claims_require_supplied_evidence_and_reproducible_calculations():
    task = ScientificEvidenceTask.create(
        "Estimate average speed from the supplied observations",
        [{"id": "study-1", "facts": {"distance_m": 100, "time_s": 20}, "description": "Recorded observation"}],
    )
    claim = {
        "text": "The measured average speed is 5 m/s.",
        "evidence_ids": ["study-1"],
        "calculations": [{"expression": "distance_m / time_s", "reported_value": 5, "absolute_tolerance": 0}],
    }
    candidate = deepcopy(task.initial_state)
    candidate["claims"] = [claim]
    assert task.validate_transition(task.initial_state, candidate)[0]
    assert task.goal_status(candidate)[0]
    unsupported = deepcopy(task.initial_state)
    unsupported["claims"] = [{"text": "A claim", "evidence_ids": ["missing-id"], "calculations": []}]
    assert not task.validate_transition(task.initial_state, unsupported)[0]
    wrong_math = deepcopy(task.initial_state)
    wrong_math["claims"] = [{**claim, "calculations": [{"expression": "distance_m / time_s", "reported_value": 99}]}]
    assert not task.validate_transition(task.initial_state, wrong_math)[0]


def test_algebraic_identity_is_checked_by_exact_symbolic_expansion():
    from reasontree.tasks import AlgebraicIdentityTask

    task = AlgebraicIdentityTask.create("(x + 2) * (x - 2)", "x**2 - 4")
    state = deepcopy(task.initial_state)
    state["answer"] = True
    assert task.validate_transition(task.initial_state, state)[0]
    assert task.goal_status(state)[0]
    false_task = AlgebraicIdentityTask.create("x * x", "x + x")
    false_answer = deepcopy(false_task.initial_state)
    false_answer["answer"] = False
    assert false_task.validate_transition(false_task.initial_state, false_answer)[0]


def test_algebraic_identity_rejects_unsupported_functions_and_variable_powers():
    from reasontree.tasks import AlgebraicIdentityTask

    for expression in ("sin(x)", "x ** y", "__import__('os')"):
        try:
            AlgebraicIdentityTask.create(expression, "x")
        except ValueError:
            pass
        else:
            raise AssertionError(f"unsupported expression accepted: {expression}")


def test_linear_system_is_solved_and_verified_with_exact_rationals():
    from reasontree.tasks import LinearSystemTask

    # 2x + y = 5; x - y = 1 => x = 2, y = 1
    task = LinearSystemTask.create([[2, 1], [1, -1]], [5, 1])
    state = deepcopy(task.initial_state)
    state["solution"] = ["2", "1"]
    assert task.validate_transition(task.initial_state, state)[0]
    assert task.goal_status(state)[0]
    wrong = deepcopy(task.initial_state)
    wrong["solution"] = ["3", "-1"]
    assert not task.validate_transition(task.initial_state, wrong)[0]


def test_linear_system_rejects_non_unique_and_inconsistent_inputs():
    from reasontree.tasks import LinearSystemTask

    for matrix, rhs in (([[1, 1], [2, 2]], [2, 4]), ([[1, 1], [1, 1]], [2, 3])):
        try:
            LinearSystemTask.create(matrix, rhs)
        except ValueError:
            pass
        else:
            raise AssertionError("non-unique or inconsistent system was accepted")


def test_numbrix_rejects_non_integer_cells_including_booleans():
    for bad in (False, "1", -1, 10):
        grid = [[1, 2], [3, bad]]
        try:
            NumbrixTask.create(grid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid Numbrix cell accepted: {bad!r}")


def test_domain_factory_loads_all_documented_domain_ids():
    import json
    from pathlib import Path

    from reasontree.tasks import create_domain_task

    payload_dir = Path(__file__).resolve().parents[1] / "examples" / "domain_payloads"
    for path in payload_dir.glob("*.json"):
        task = create_domain_task(path.stem, json.loads(path.read_text(encoding="utf-8")))
        assert task.name
        assert task.verifier is not None


def test_restricted_code_interpreter_bounds_fixture_size_and_nested_data():
    import pytest

    with pytest.raises(ValueError, match="256 KB"):
        PythonCodeTask.create("Echo input", [{"args": ["x" * 260_000], "expected": None}])

    deeply_nested = 0
    for _ in range(18):
        deeply_nested = [deeply_nested]
    with pytest.raises(ValueError, match="structure budget"):
        PythonCodeTask.create("Echo input", [{"args": [deeply_nested], "expected": None}])


def test_restricted_code_interpreter_rejects_unbounded_sequence_and_non_finite_output():
    task = PythonCodeTask.create("Return a bounded list", [{"args": [[1, 2]], "expected": [1, 2]}])
    candidate = deepcopy(task.initial_state)
    candidate["source"] = "def solve(values):\n    return values * 1000000\n"
    assert not task.validate_transition(task.initial_state, candidate)[0]

    candidate["source"] = "def solve(values):\n    return 1e309\n"
    assert not task.validate_transition(task.initial_state, candidate)[0]


def test_restricted_code_interpreter_rejects_non_finite_literal_even_inside_comparison():
    task = PythonCodeTask.create("Return a Boolean", [{"args": [], "expected": True}])
    candidate = deepcopy(task.initial_state)
    candidate["source"] = "def solve():\n    return 1e309 > 0\n"
    assert not task.validate_transition(task.initial_state, candidate)[0]


def test_exact_numeric_inputs_have_size_bounds_and_reject_non_finite_values():
    import pytest

    from reasontree.tasks._safeexpr import numeric_value

    with pytest.raises(ValueError, match="512 characters"):
        numeric_value("9" * 513)
    with pytest.raises(ValueError, match="finite"):
        numeric_value(float("inf"))
    with pytest.raises(ValueError, match="4,096-bit"):
        numeric_value(1 << 5000)


def test_propositional_logic_rejects_malformed_container_and_unbounded_inputs():
    import pytest

    with pytest.raises(ValueError, match="premises must be a list or tuple"):
        PropositionalLogicTask.create("A", "A")
    with pytest.raises(ValueError, match="every premise must be a string"):
        PropositionalLogicTask.create(["A", 3], "A")
    with pytest.raises(ValueError, match="4,000 characters"):
        PropositionalLogicTask.create(["A" * 4_001], "A")
