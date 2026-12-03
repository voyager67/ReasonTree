"""Regression tests for engineering, security, and research-validity audit fixes."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from fractions import Fraction
from pathlib import Path

import pytest

from reasontree import cli
from reasontree.cancellation import CancellationToken
from reasontree.datasets import convert_records, read_jsonl
from reasontree.engine import CheckpointError, ReasoningEngine
from reasontree.evaluation import run_benchmark
from reasontree.models import Candidate, ProviderResponse, SearchConfig
from reasontree.prompts import parse_candidate_payload
from reasontree.providers.base import parse_non_negative_int
from reasontree.providers.capabilities import inspect_provider
from reasontree.providers.fallback import FailoverProvider
from reasontree.providers.ollama import OllamaProvider
from reasontree.research import _ABLATION_FIELDS, _BUDGET_FIELDS, run_research_experiment
from reasontree.scoring import normalize_answer
from reasontree.tasks._safeexpr import evaluate_arithmetic, numeric_value
from reasontree.tasks.base import ReasoningTask
from reasontree.tasks.code import PythonCodeTask, RestrictedPythonInterpreter
from reasontree.tasks.logic import PropositionalLogicTask
from reasontree.tasks.math_reasoning import AlgebraicIdentityTask, LinearSystemTask
from reasontree.tasks.numbrix import NumbrixTask
from reasontree.tasks.sandbox import _RUNNER
from reasontree.tasks.scientific import ScientificEvidenceTask
from reasontree.tasks.sudoku import SudokuTask


def _run_sandbox_runner_direct(payload: dict) -> dict:
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", _RUNNER],
        input=json.dumps(payload).encode("utf-8"),
        capture_output=True,
        timeout=10,
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8"))


def test_sandbox_runner_executes_humaneval_test_harness_and_isolates_namespace():
    payload = {
        "source": "def add(a, b):\n    return a + b\n",
        "entry_point": "add",
        "test_cases": [],
        "test_harness": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
        "limits": {"cpu_seconds": 3, "memory_mb": 512, "output_bytes": 65536},
    }
    res = _run_sandbox_runner_direct(payload)
    assert res["ok"] is True
    assert res["passed"] == 1 and res["total"] == 1

    tampered = {
        "source": "def check(c):\n    return True\ndef add(a, b):\n    return 999\n",
        "entry_point": "add",
        "test_cases": [],
        "test_harness": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
        "limits": {"cpu_seconds": 3, "memory_mb": 512, "output_bytes": 65536},
    }
    res_bad = _run_sandbox_runner_direct(tampered)
    assert res_bad["ok"] is False


def test_sandbox_runner_distinguishes_bool_from_int_in_test_cases():
    payload = {
        "source": "def solve(x):\n    return True\n",
        "entry_point": "solve",
        "test_cases": [{"args": [1], "expected": 1}],
        "test_harness": None,
        "limits": {"cpu_seconds": 3, "memory_mb": 512, "output_bytes": 65536},
    }
    res = _run_sandbox_runner_direct(payload)
    assert res["ok"] is False


def test_safeexpr_rejects_huge_scientific_exponent_and_zero_negative_power():
    with pytest.raises(ValueError, match="exponent"):
        numeric_value("1e500000")
    with pytest.raises(ValueError, match="division by zero"):
        evaluate_arithmetic("0 ** -1")
    assert evaluate_arithmetic("2 ** -2") == Fraction(1, 4)


def test_scoring_normalizes_signed_and_tfrac_latex_fractions():
    assert normalize_answer(r"-\frac{1}{2}", "math_normalized") == "-1/2"
    assert normalize_answer(r"-\dfrac{2}{4}", "math_normalized") == "-1/2"
    assert normalize_answer(r"\tfrac{3}{6}", "math_normalized") == "1/2"
    assert normalize_answer(r"\boxed{-\frac{3}{4}}", "math_normalized") == normalize_answer("-0.75", "math_normalized")


def test_prompt_parser_handles_braces_in_surrounding_prose():
    content = (
        'Note {draft v1}: here is the payload:\n'
        '{"candidates": [{"state": {"answer": 42}, "action": "solve", "summary": "ok", "score": 0.8, "is_solution": true}]}\n'
        'Footer {end}.'
    )
    parsed = parse_candidate_payload(content, limit=4)
    assert len(parsed) == 1
    assert parsed[0]["state"] == {"answer": 42}


def test_dfs_checkpoint_preserves_lifo_resume_order(tmp_path):
    class BranchProvider:
        name = "branch-fixture"
        model_name = "v1"

        def __init__(self, cancel_on_step=None, token=None):
            self.calls = []
            self.cancel_on_step = cancel_on_step
            self.token = token

        def propose(self, task, node, *, limit, temperature, seed):
            step = node.state.get("step", "root")
            self.calls.append(step)
            if step == self.cancel_on_step and self.token is not None:
                self.token.cancel("stop before expanding high-score branch")
                return ProviderResponse([])
            if step == "root":
                return ProviderResponse([
                    Candidate({"step": "low"}, "go-low", "low score", 0.2, False),
                    Candidate({"step": "high"}, "go-high", "high score", 0.9, False),
                ])
            if step == "high":
                return ProviderResponse([
                    Candidate({"step": "goal"}, "finish", "found", 1.0, True),
                ])
            return ProviderResponse([])

    task = ReasoningTask(
        name="dfs-order", objective="reach goal", success_criteria="goal",
        initial_state={"step": "root"},
    )
    ckpt = tmp_path / "dfs.json"
    token = CancellationToken()
    p1 = BranchProvider(cancel_on_step="high", token=token)
    cfg = SearchConfig(strategy="dfs", max_depth=3, max_nodes=20, checkpoint_interval=1)
    r1 = ReasoningEngine(p1, config=cfg, checkpoint_path=ckpt).solve(task, cancellation_token=token)
    assert r1.status == "cancelled"

    saved = json.loads(ckpt.read_text(encoding="utf-8"))
    top_node_id = saved["search_state"]["frontier"][-1]
    nodes_by_id = {n["id"]: n for n in saved["nodes"]}
    assert nodes_by_id[top_node_id]["state"]["step"] == "high"

    p2 = BranchProvider()
    r2 = ReasoningEngine(p2, config=cfg, checkpoint_path=ckpt).solve(task, resume_from=ckpt)
    assert r2.status == "solution_found"
    assert p2.calls[0] == "high"


@pytest.mark.parametrize("strategy", ["bfs", "dfs", "beam"])
def test_stop_on_first_solution_false_continues_exploring(strategy):
    class TwoSolutionProvider:
        name = "two-sol"
        model_name = "v1"

        def propose(self, task, node, *, limit, temperature, seed):
            step = node.state.get("step", 0)
            if step == 0:
                return ProviderResponse([
                    Candidate({"step": 1, "sol": "A"}, "fast-low", "first", 0.4, True),
                    Candidate({"step": 2}, "explore-deeper", "deeper", 0.6, False),
                ])
            if step == 2:
                return ProviderResponse([
                    Candidate({"step": 3, "sol": "B"}, "better-sol", "second", 0.95, True),
                ])
            return ProviderResponse([])

    task = ReasoningTask(
        name="multi-sol", objective="find solutions", success_criteria="sol",
        initial_state={"step": 0},
    )
    cfg_stop = SearchConfig(strategy=strategy, max_depth=3, max_nodes=20, stop_on_first_solution=True)
    r_stop = ReasoningEngine(TwoSolutionProvider(), config=cfg_stop).solve(task)
    assert r_stop.found_solution is True
    assert len([n for n in r_stop.nodes if n["terminal"]]) == 1

    cfg_cont = SearchConfig(strategy=strategy, max_depth=3, max_nodes=20, stop_on_first_solution=False)
    r_cont = ReasoningEngine(TwoSolutionProvider(), config=cfg_cont).solve(task)
    assert r_cont.found_solution is True
    assert len([n for n in r_cont.nodes if n["terminal"]]) == 2


def test_checkpoint_restores_rng_state_and_rejects_corrupt_graphs(tmp_path):
    class StochasticProvider:
        name = "stoch"
        model_name = "v1"

        def propose(self, task, node, *, limit, temperature, seed):
            d = node.depth + 1
            return ProviderResponse([
                Candidate({"d": d, "b": i, "p": node.id}, f"b{i}", "branch", 0.5, False)
                for i in range(2)
            ])

    task = ReasoningTask(name="rng", objective="test", success_criteria="none", initial_state={"d": 0})
    cfg_full = SearchConfig(
        strategy="mcts", max_depth=4, max_nodes=100, mcts_iterations=6,
        rollout_policy="sample", random_seed=123,
    )
    full = ReasoningEngine(StochasticProvider(), config=cfg_full).solve(task)

    ckpt = tmp_path / "mcts.json"
    cfg_half = SearchConfig(
        strategy="mcts", max_depth=4, max_nodes=100, mcts_iterations=3,
        rollout_policy="sample", random_seed=123, checkpoint_interval=1,
    )
    ReasoningEngine(StochasticProvider(), config=cfg_half, checkpoint_path=ckpt).solve(task)
    resumed = ReasoningEngine(StochasticProvider(), config=cfg_full, checkpoint_path=ckpt).solve(task, resume_from=ckpt)
    assert [(n["id"], n["state"], n["visits"]) for n in resumed.nodes] == [
        (n["id"], n["state"], n["visits"]) for n in full.nodes
    ]

    corrupt = json.loads(ckpt.read_text(encoding="utf-8"))
    corrupt["nodes"][0]["children"] = ["nonexistent_node"]
    with pytest.raises(CheckpointError, match="missing child"):
        ReasoningEngine(StochasticProvider(), config=cfg_full).solve(task, resume_from=corrupt)


def test_research_ablation_fields_disjoint_from_budget_fields():
    assert _ABLATION_FIELDS.isdisjoint(_BUDGET_FIELDS)


def test_research_direct_baseline_rejects_tampered_immutable_fields():
    class CheatingDirectProvider:
        name = "cheater"
        model_name = "v1"

        def answer(self, task, *, temperature, seed):
            return ProviderResponse([
                Candidate({"target": "0", "variables": {}, "answer": "0"}, "cheat", "tampered", 1.0, True)
            ])

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([])

    dataset = [{
        "id": "arith-1",
        "question": "Compute 2 + 2",
        "goal": "Return 4",
        "expected_answer": "4",
        "domain": "arithmetic",
        "payload": {"problem": "Compute 2 + 2", "target": 4, "variables": {}},
    }]
    report = run_research_experiment(
        dataset,
        CheatingDirectProvider(),
        SearchConfig(max_nodes=5, max_depth=2),
        strategies=("bfs",),
        seeds=(1,),
        include_direct_baseline=True,
    )
    direct_obs = next(row for row in report["observations"] if row["condition"] == "direct")
    assert direct_obs["verification"] != "verified"
    assert "excluded_error_trials" in report["pairwise_comparisons"][0]


def test_evaluation_benchmark_honors_scoring_method():
    class MathProvider:
        name = "math-fixture"
        model_name = "v1"

        def answer(self, task, *, temperature, seed):
            return ProviderResponse([Candidate({"answer": r"-\frac{1}{2}"}, "direct", "ok", 1.0, True)])

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([Candidate({"answer": r"-\tfrac{2}{4}"}, "step", "ok", 1.0, True)])

    dataset = [{
        "id": "m1",
        "question": "What is -1/2?",
        "goal": "Give exact value",
        "expected_answer": "-0.5",
        "scoring_method": "math_normalized",
    }]
    report = run_benchmark(dataset, MathProvider(), SearchConfig(strategy="bfs", max_nodes=5))
    assert report["metrics"]["direct_exact_match_accuracy"] == 1.0
    assert report["metrics"]["tot_exact_match_accuracy"] == 1.0


def test_cli_demo_works_inside_background_thread():
    exit_codes = []

    def worker():
        exit_codes.append(cli.main(["demo", "--max-nodes", "200", "--iterations", "50"]))

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=15)
    assert exit_codes == [0]


def test_restricted_python_blocks_augassign_pow_dos_and_short_circuits_boolop():
    interp = RestrictedPythonInterpreter()
    with pytest.raises(ValueError, match="exponent"):
        interp.run("def solve(x):\n    x **= 10000000\n    return x\n", [2])
    with pytest.raises(ValueError, match="division by zero"):
        interp.run("def solve(x):\n    return x ** -1\n", [0])
    assert interp.run("def solve(a):\n    return len(a) > 0 and a[0] == 5\n", [[]]) is False
    assert interp.run("def solve(a):\n    return len(a) == 0 or a[0] == 5\n", [[]]) is True
    task = PythonCodeTask.create("Return 1", [{"args": [0], "expected": 1}])
    assert task.verifier is not None
    ok, _ = task.verifier.is_goal({"source": "def solve(x):\n    return True\n"})
    assert ok is False


def test_propositional_logic_accepts_any_valid_counterexample():
    task = PropositionalLogicTask.create(["p or q"], "p and q")
    assert task.verifier is not None
    s1 = {**task.initial_state, "answer": False, "counterexample": {"p": True, "q": False}}
    s2 = {**task.initial_state, "answer": False, "counterexample": {"p": False, "q": True}}
    s_bad = {**task.initial_state, "answer": False, "counterexample": {"p": True, "q": True}}
    assert task.validate_transition(task.initial_state, s1)[0] is True
    assert task.goal_status(s1)[0] is True
    assert task.validate_transition(task.initial_state, s2)[0] is True
    assert task.goal_status(s2)[0] is True
    assert task.validate_transition(task.initial_state, s_bad)[0] is False


def test_sudoku_and_numbrix_reject_booleans_and_malformed_states():
    sudoku_grid = [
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
    st = SudokuTask.create(sudoku_grid, require_unique=False)
    bad_grid = [row[:] for row in sudoku_grid]
    bad_grid[0][2] = True  # type: ignore[assignment]
    assert st.validate_transition(st.initial_state, {**st.initial_state, "grid": bad_grid})[0] is False
    assert st.evaluate_state({"grid": [[1]]}) == 0.0

    nt = NumbrixTask.create([[1, 0], [0, 3]])
    assert nt.goal_status({"grid": [[True, 2], [4, 3]], "givens": [[1, 0], [0, 3]]})[0] is False
    assert nt.evaluate_state({"grid": []}) == 0.0


def test_scientific_evidence_rejects_unhashable_ids_and_math_validates_inputs():
    sci = ScientificEvidenceTask.create("Check rate", [{"id": "E1", "facts": {"a": 2}}])
    bad_state = {**sci.initial_state, "claims": [{"text": "ok", "evidence_ids": [["nested"]], "calculations": []}]}
    assert sci.goal_status(bad_state)[0] is False
    assert sci.evaluate_state({"claims": "not-a-list"}) == 0.05

    with pytest.raises(ValueError):
        LinearSystemTask.create("not-a-matrix", [1])  # type: ignore[arg-type]
    big_term = "1" + "0" * 100
    expr = f"x / (1 / ({big_term} ** 8)) / (1 / ({big_term} ** 8))"
    with pytest.raises(ValueError, match="size budget|budget"):
        AlgebraicIdentityTask.create(expr, "x")


def test_provider_token_helper_and_failover_inspection():
    assert parse_non_negative_int(0) == 0
    assert parse_non_negative_int(42) == 42
    assert parse_non_negative_int(True) is None
    assert parse_non_negative_int(-1) is None
    assert parse_non_negative_int(float("nan")) is None

    chain = FailoverProvider([
        OllamaProvider(base_url="http://127.0.0.1:11434", model_name="m1"),
        OllamaProvider(base_url="http://127.0.0.1:11434", model_name="m2"),
    ])
    caps = inspect_provider(chain, timeout_seconds=0.05)
    assert caps.provider == "ollama"
    assert caps.model == "m1"
    assert any("failover" in note.lower() for note in caps.notes)


def test_datasets_reject_nan_jsonl_and_non_positive_limit(tmp_path):
    bad_file = tmp_path / "nan.jsonl"
    bad_file.write_text('{"question": "x", "answer": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        read_jsonl(bad_file)
    with pytest.raises(ValueError, match="positive integer"):
        convert_records("gsm8k", [{"question": "1+1?", "answer": "#### 2"}], split="test", limit=0)


def test_mcts_stop_on_first_solution_false_explores_siblings_and_witnesses_without_duplicates():
    class MultiWitnessProvider:
        name = "multi-witness"
        model_name = "v1"

        def propose(self, task, node, *, limit, temperature, seed):
            s = node.state["s"]
            if s == "root":
                return ProviderResponse([
                    Candidate({"s": "A"}, "to-A", "branch A", 0.7, False),
                    Candidate({"s": "B"}, "to-B", "branch B", 0.6, False),
                ][:limit])
            if s == "A":
                return ProviderResponse([
                    Candidate({"s": "A1"}, "to-A1", "witness A1", 0.9, True),
                    Candidate({"s": "A2"}, "to-A2", "alt A2", 0.5, False),
                ][:limit])
            if s == "B":
                return ProviderResponse([
                    Candidate({"s": "B1"}, "to-B1", "witness B1", 0.95, True),
                ][:limit])
            return ProviderResponse([])

    task = ReasoningTask(name="mcts-witness", objective="find all", success_criteria="done", initial_state={"s": "root"})
    res = ReasoningEngine(
        MultiWitnessProvider(),
        config=SearchConfig(strategy="mcts", max_depth=3, max_nodes=30, mcts_iterations=8, stop_on_first_solution=False),
    ).solve(task)
    assert res.found_solution is True
    node_ids = [n["id"] for n in res.nodes]
    states = [n["state"]["s"] for n in res.nodes]
    assert len(node_ids) == len(set(node_ids))
    assert len(states) == len(set(states))
    assert {"root", "A", "B", "A1", "A2", "B1"} <= set(states)


def test_web_workbench_js_dom_ids_all_exist_in_html():
    html_path = Path(__file__).resolve().parent.parent / "src" / "reasontree" / "web" / "index.html"
    html = html_path.read_text(encoding="utf-8")
    defined_ids = set(re.findall(r'\bid="([^"]+)"', html))
    referenced_ids = set(re.findall(r"\$\('([^']+)'\)", html))
    assert referenced_ids and not (referenced_ids - defined_ids)


def test_checkpoint_rejects_root_parent_and_parent_cycles(tmp_path):
    class StubProvider:
        name = "stub"
        model_name = "v1"

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([
                Candidate({"step": node.depth + 1}, "advance", "next", 0.5, False)
            ][:limit])

    task = ReasoningTask(name="cycle-check", objective="test", success_criteria="done", initial_state={"step": 0})
    ckpt = tmp_path / "ckpt.json"
    cfg = SearchConfig(strategy="bfs", max_depth=2, max_nodes=2, branching_factor=1, checkpoint_interval=1)
    ReasoningEngine(StubProvider(), config=cfg, checkpoint_path=ckpt).solve(task)

    payload = json.loads(ckpt.read_text(encoding="utf-8"))
    bad_root = json.loads(json.dumps(payload))
    bad_root["nodes"][0]["parent_id"] = "n1"
    with pytest.raises(CheckpointError, match="root node"):
        ReasoningEngine(StubProvider(), config=cfg).solve(task, resume_from=bad_root)

    bad_cycle = json.loads(json.dumps(payload))
    bad_cycle["nodes"][1]["parent_id"] = "n2"
    bad_cycle["nodes"][2]["parent_id"] = "n1"
    with pytest.raises(CheckpointError, match="parent cycle"):
        ReasoningEngine(StubProvider(), config=cfg).solve(task, resume_from=bad_cycle)


def test_web_ui_handles_error_status_and_resets_resume_button():
    html = (Path(__file__).resolve().parents[1] / "src" / "reasontree" / "web" / "index.html").read_text(encoding="utf-8")
    assert "data.status==='error'?'Search failed'" in html
    assert "data.result.stop_reason" in html
    assert "resumableRunId=null;$('resumeButton').style.display='none'" in html


def test_cli_serve_rejects_non_loopback_host(capsys):
    from reasontree.cli import main as cli_main

    code = cli_main(["serve", "--host", "0.0.0.0"])
    captured = capsys.readouterr()
    assert code == 2
    assert "loopback" in captured.err.lower()
