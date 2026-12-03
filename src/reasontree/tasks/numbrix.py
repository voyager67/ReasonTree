"""Numbrix path-puzzle task with partial-path feasibility and terminal checks."""

from __future__ import annotations

from typing import Any

from reasontree.tasks.base import ReasoningTask


def _grid(value: list[list[int]] | tuple[tuple[int, ...], ...]) -> list[list[int]]:
    grid = [list(row) for row in value]
    size = len(grid)
    if size < 2 or size > 25 or any(len(row) != size for row in grid):
        raise ValueError("Numbrix grid must be a square matrix with size between 2 and 25")
    maximum = size * size
    cells = [cell for row in grid for cell in row]
    if any(isinstance(cell, bool) or not isinstance(cell, int) or cell < 0 or cell > maximum for cell in cells):
        raise ValueError(f"Numbrix cells must be integers from 0 to {maximum}; 0 means empty")
    values = [cell for cell in cells if cell != 0]
    if len(values) != len(set(values)):
        raise ValueError("Numbrix clues must be unique")
    if not _partial_feasible(grid):
        raise ValueError("Numbrix clues already violate path continuity constraints")
    return grid


def _positions(grid: list[list[int]]) -> dict[int, tuple[int, int]]:
    return {value: (r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value}


def _partial_feasible(grid: list[list[int]]) -> bool:
    positions = _positions(grid)
    for value, point in positions.items():
        next_point = positions.get(value + 1)
        if next_point is not None and abs(point[0] - next_point[0]) + abs(point[1] - next_point[1]) != 1:
            return False
    ordered = sorted(positions.items())
    for (left_value, left), (right_value, right) in zip(ordered, ordered[1:], strict=False):
        gap = right_value - left_value
        distance = abs(left[0] - right[0]) + abs(left[1] - right[1])
        if distance > gap or (gap - distance) % 2:
            return False
    return True


class NumbrixVerifier:
    def validate_transition(self, previous: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        try:
            if previous["givens"] != next_state["givens"]:
                return False, "Original Numbrix clues are immutable."
            before, after = previous["grid"], next_state["grid"]
            size = len(before)
            if len(after) != size or any(len(row) != size for row in after):
                return False, "Numbrix grid dimensions cannot change."
            changed = [(r, c) for r in range(size) for c in range(size) if before[r][c] != after[r][c]]
            if len(changed) != 1:
                return False, "Each transition must fill exactly one empty cell."
            row, col = changed[0]
            value = after[row][col]
            if before[row][col] != 0 or isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= size * size:
                return False, "Fill one empty cell with an unused value in the puzzle range."
            flat = [cell for line in after for cell in line if cell]
            if len(flat) != len(set(flat)):
                return False, "Numbrix values must be unique."
            if not _partial_feasible(after):
                return False, "The placement makes consecutive-number path completion impossible."
            return True, "Numbrix placement preserves uniqueness and path feasibility."
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            return False, f"Invalid Numbrix state: {exc}"

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        try:
            grid = state["grid"]
            size = len(grid)
            if size < 2 or any(len(row) != size for row in grid):
                return False, "Numbrix path is incomplete or invalid."
            values = [cell for row in grid for cell in row]
            complete = (
                len(values) == size * size
                and all(isinstance(cell, int) and not isinstance(cell, bool) for cell in values)
                and set(values) == set(range(1, size * size + 1))
            )
            positions = _positions(grid)
            path = complete and all(
                abs(positions[value][0] - positions[value + 1][0]) + abs(positions[value][1] - positions[value + 1][1]) == 1
                for value in range(1, size * size)
            )
            givens_preserved = all(grid[r][c] == value for r, row in enumerate(state["givens"]) for c, value in enumerate(row) if value)
            solved = complete and path and givens_preserved
            return solved, "Complete Numbrix Hamiltonian path independently verified." if solved else "Numbrix path is incomplete or invalid."
        except (KeyError, TypeError, ValueError, IndexError):
            return False, "Malformed Numbrix state."

    def evaluate_state(self, state: dict[str, Any]) -> float:
        try:
            grid = state["grid"]
            if not grid:
                return 0.0
            filled = sum(value != 0 for row in grid for value in row)
            return filled / (len(grid) ** 2) if _partial_feasible(grid) else 0.0
        except (KeyError, TypeError, ZeroDivisionError, IndexError):
            return 0.0


class NumbrixTask(ReasoningTask):
    @classmethod
    def create(cls, grid: list[list[int]] | tuple[tuple[int, ...], ...]) -> NumbrixTask:
        normalised = _grid(grid)
        state = {"grid": [row[:] for row in normalised], "givens": [row[:] for row in normalised]}
        size = len(normalised)
        return cls(
            name="Numbrix", objective=f"Complete the {size}x{size} Numbrix path.", initial_state=state,
            success_criteria=f"Fill values 1 through {size * size} so each consecutive pair is orthogonally adjacent.",
            constraints=("Each transition fills exactly one empty cell.", "Every value from 1 through N² appears exactly once.", "Consecutive values must be orthogonally adjacent, not diagonal."),
            state_schema="{grid:NxN integer matrix, givens: immutable N x N clue matrix}. Use 0 for empty cells.",
            verifier=NumbrixVerifier(), metadata={"domain": "constraint-satisfaction", "puzzle": "numbrix", "size": size},
        )
