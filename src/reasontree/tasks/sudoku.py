"""9x9 Sudoku task with independent legality and solution verification."""

from __future__ import annotations

from typing import Any

from reasontree.tasks.base import ReasoningTask

_DIGITS = set(range(1, 10))


def _normalise_grid(grid: list[list[int]] | tuple[tuple[int, ...], ...] | str) -> list[list[int]]:
    if isinstance(grid, str):
        rows = [line.strip() for line in grid.splitlines() if line.strip()]
        if len(rows) == 1:
            compact = rows[0].replace("|", "").replace("+", "").replace("-", "").replace(" ", "")
            if len(compact) == 81:
                rows = [compact[index:index + 9] for index in range(0, 81, 9)]
        parsed = [[0 if char in ".0_" else int(char) for char in row if char not in "| +-"] for row in rows]
    else:
        parsed = [list(row) for row in grid]
    if len(parsed) != 9 or any(len(row) != 9 for row in parsed):
        raise ValueError("Sudoku grid must be exactly 9x9")
    for row in parsed:
        if any(isinstance(value, bool) or not isinstance(value, int) or value not in range(10) for value in row):
            raise ValueError("Sudoku cells must be integers from 0 to 9; 0 means empty")
    if not _valid_partial(parsed):
        raise ValueError("Sudoku givens contain a row, column, or box conflict")
    return parsed


def _valid_partial(grid: list[list[int]]) -> bool:
    for index in range(9):
        row = [value for value in grid[index] if value]
        column = [grid[row][index] for row in range(9) if grid[row][index]]
        if len(row) != len(set(row)) or len(column) != len(set(column)):
            return False
    for box_row in range(0, 9, 3):
        for box_col in range(0, 9, 3):
            values = [grid[r][c] for r in range(box_row, box_row + 3) for c in range(box_col, box_col + 3) if grid[r][c]]
            if len(values) != len(set(values)):
                return False
    return True


def _count_solutions(grid: list[list[int]], cap: int = 2, max_nodes: int = 250_000) -> int:
    working = [row[:] for row in grid]
    visited = 0

    def search() -> int:
        nonlocal visited
        visited += 1
        if visited > max_nodes:
            raise ValueError("Sudoku uniqueness check exceeded its 250,000-node verifier budget")
        best: tuple[int, int, set[int]] | None = None
        for row in range(9):
            for col in range(9):
                if working[row][col] == 0:
                    used = set(working[row]) | {working[r][col] for r in range(9)}
                    used |= {working[r][c] for r in range(row // 3 * 3, row // 3 * 3 + 3) for c in range(col // 3 * 3, col // 3 * 3 + 3)}
                    options = _DIGITS - used
                    if not options:
                        return 0
                    if best is None or len(options) < len(best[2]):
                        best = (row, col, options)
        if best is None:
            return 1
        row, col, options = best
        total = 0
        for value in sorted(options):
            working[row][col] = value
            total += search()
            if total >= cap:
                working[row][col] = 0
                return total
        working[row][col] = 0
        return total

    return search()


class SudokuVerifier:
    def validate_transition(self, previous: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        try:
            if previous["givens"] != next_state["givens"]:
                return False, "Original Sudoku clues are immutable."
            before, after = previous["grid"], next_state["grid"]
            if len(before) != 9 or len(after) != 9 or any(len(row) != 9 for row in after):
                return False, "Sudoku state must remain a 9x9 grid."
            changed = [(r, c) for r in range(9) for c in range(9) if before[r][c] != after[r][c]]
            if len(changed) != 1:
                return False, "Each transition must fill exactly one cell."
            row, col = changed[0]
            value = after[row][col]
            if before[row][col] != 0 or isinstance(value, bool) or not isinstance(value, int) or value not in _DIGITS:
                return False, "Only an empty cell may be filled with a digit from 1 to 9."
            if not _valid_partial(after):
                return False, "The move creates a duplicate in a row, column, or 3x3 box."
            return True, "Sudoku placement preserves all row, column, and box constraints."
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            return False, f"Invalid Sudoku state: {exc}"

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        try:
            grid = state["grid"]
            solved = (
                len(grid) == 9
                and all(
                    len(row) == 9
                    and all(isinstance(v, int) and not isinstance(v, bool) for v in row)
                    and set(row) == _DIGITS
                    for row in grid
                )
            )
            if solved:
                solved = all({grid[r][c] for r in range(9)} == _DIGITS for c in range(9))
            if solved:
                solved = all({grid[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)} == _DIGITS for br in (0, 3, 6) for bc in (0, 3, 6))
            if solved:
                solved = all(grid[r][c] == state["givens"][r][c] for r in range(9) for c in range(9) if state["givens"][r][c])
            return solved, "Complete Sudoku grid independently validated." if solved else "Sudoku is incomplete or violates constraints."
        except (KeyError, TypeError, ValueError, IndexError):
            return False, "Malformed Sudoku state."

    def evaluate_state(self, state: dict[str, Any]) -> float:
        try:
            grid = state["grid"]
            filled = sum(value != 0 for row in grid for value in row)
            return filled / 81.0 if _valid_partial(grid) else 0.0
        except (KeyError, TypeError, IndexError):
            return 0.0


class SudokuTask(ReasoningTask):
    @classmethod
    def create(cls, grid: list[list[int]] | tuple[tuple[int, ...], ...] | str, *, require_unique: bool = True) -> SudokuTask:
        if not isinstance(require_unique, bool):
            raise TypeError("require_unique must be a boolean")
        normalised = _normalise_grid(grid)
        if require_unique and _count_solutions(normalised) != 1:
            raise ValueError("Sudoku puzzle must have exactly one solution (or set require_unique=False)")
        state = {"grid": [row[:] for row in normalised], "givens": [row[:] for row in normalised]}
        return cls(
            name="Sudoku", objective="Complete the 9x9 Sudoku grid.", initial_state=state,
            success_criteria="Every row, column, and 3x3 box contains digits 1 through 9 exactly once.",
            constraints=("Fill one empty cell per transition.", "Never alter an original clue.", "No duplicate digit is allowed in any row, column, or box."),
            state_schema="{grid:9x9 integer matrix, givens: immutable 9x9 puzzle matrix}. Use 0 for empty cells.",
            verifier=SudokuVerifier(), metadata={"domain": "constraint-satisfaction", "puzzle": "sudoku", "unique_solution_checked": require_unique},
        )
