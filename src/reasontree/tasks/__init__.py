"""Built-in task domains and verifier contracts."""

from reasontree.tasks.base import ReasoningTask, TaskVerifier
from reasontree.tasks.code import PythonCodeTask, PythonCodeVerifier, RestrictedPythonInterpreter
from reasontree.tasks.factory import create_domain_task, list_domains
from reasontree.tasks.game24 import Game24Task, Game24Verifier, RuleBased24Provider
from reasontree.tasks.logic import PropositionalLogicTask, PropositionalLogicVerifier
from reasontree.tasks.math_reasoning import (
    AlgebraicIdentityTask,
    AlgebraicIdentityVerifier,
    ArithmeticTask,
    ArithmeticVerifier,
    LinearSystemTask,
    LinearSystemVerifier,
)
from reasontree.tasks.numbrix import NumbrixTask, NumbrixVerifier
from reasontree.tasks.plugins import DomainPluginInfo, discover_domain_plugins, register_domain
from reasontree.tasks.sandbox import (
    DockerSandboxRunner,
    SandboxExecutionError,
    SandboxLimits,
    SandboxUnavailableError,
)
from reasontree.tasks.sandboxed_python import SandboxedPythonTask, SandboxedPythonVerifier
from reasontree.tasks.scientific import ScientificEvidenceTask, ScientificEvidenceVerifier
from reasontree.tasks.sudoku import SudokuTask, SudokuVerifier

__all__ = [
    "AlgebraicIdentityTask", "AlgebraicIdentityVerifier", "ArithmeticTask",
    "ArithmeticVerifier", "Game24Task", "Game24Verifier", "LinearSystemTask",
    "LinearSystemVerifier",
    "NumbrixTask", "NumbrixVerifier", "PropositionalLogicTask",
    "PropositionalLogicVerifier", "PythonCodeTask", "PythonCodeVerifier",
    "ReasoningTask", "RestrictedPythonInterpreter", "RuleBased24Provider",
    "DomainPluginInfo", "DockerSandboxRunner", "SandboxExecutionError", "SandboxLimits",
    "SandboxUnavailableError", "SandboxedPythonTask", "SandboxedPythonVerifier",
    "discover_domain_plugins", "list_domains", "register_domain",
    "ScientificEvidenceTask", "ScientificEvidenceVerifier", "SudokuTask",
    "SudokuVerifier", "TaskVerifier", "create_domain_task",
]
