"""ReasonTree: a local-first Tree-of-Thought search workbench."""

from reasontree.cancellation import CancellationToken, SearchCancelled
from reasontree.engine import CheckpointError, ReasoningEngine
from reasontree.models import Candidate, SearchConfig, SolveResult
from reasontree.tasks import (
    AlgebraicIdentityTask,
    ArithmeticTask,
    Game24Task,
    LinearSystemTask,
    NumbrixTask,
    PropositionalLogicTask,
    PythonCodeTask,
    ReasoningTask,
    SandboxedPythonTask,
    ScientificEvidenceTask,
    SudokuTask,
)

__all__ = [
    "CancellationToken", "CheckpointError", "SearchCancelled",
    "AlgebraicIdentityTask", "ArithmeticTask", "Candidate", "Game24Task",
    "LinearSystemTask", "NumbrixTask",
    "PropositionalLogicTask", "PythonCodeTask", "ReasoningEngine",
    "ReasoningTask", "ScientificEvidenceTask", "SearchConfig",
    "SolveResult", "SudokuTask", "SandboxedPythonTask",
]
__version__ = "0.5.0"
