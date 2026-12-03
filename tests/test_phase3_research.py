from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from reasontree.datasets import convert_file, convert_record, read_logiqa_text
from reasontree.models import Candidate, ProviderResponse, SearchConfig
from reasontree.research import _holm, _paired_permutation_p, run_research_experiment
from reasontree.tasks.base import ReasoningTask
from reasontree.tasks.factory import create_domain_task, list_domains
from reasontree.tasks.plugins import register_domain
from reasontree.tasks.sandbox import (
    DockerSandboxRunner,
    SandboxExecutionError,
    SandboxLimits,
    SandboxUnavailableError,
)


class FixtureProvider:
    name = "research-fixture"
    model_name = "fixture-v1"

    def answer(self, task, *, temperature, seed):
        return ProviderResponse(
            [Candidate({**task.initial_state, "answer": "42"}, "direct", "fixture", 0.9)],
            output_tokens=7, input_tokens=11,
        )

    def propose(self, task, node, *, limit, temperature, seed):
        return ProviderResponse(
            [Candidate({**node.state, "answer": "42"}, "finish", "fixture", 0.9, True)],
            output_tokens=13, input_tokens=17,
        )


def test_sandbox_limits_validate_resource_boundaries():
    limits = SandboxLimits(memory_mb=256, cpu_seconds=2, wall_time_seconds=5)
    assert limits.memory_mb == 256
    with pytest.raises(ValueError):
        SandboxLimits(memory_mb=8)
    with pytest.raises(ValueError):
        SandboxLimits(image="python:3.12;touch /tmp/unsafe")


def test_docker_sandbox_command_is_isolated_and_has_no_host_mounts():
    command = DockerSandboxRunner(SandboxLimits()).build_command("/usr/bin/docker")
    joined = " ".join(command)
    assert "--network=none" in joined
    assert "--read-only" in joined
    assert "--cap-drop=ALL" in joined
    assert "--security-opt=no-new-privileges" in joined
    assert "--pids-limit 32" in joined
    assert "--memory 512m" in joined
    assert "--pull=never" in joined
    assert "-v " not in joined and "--volume" not in joined
    assert "python -I -S -c" in joined


def test_docker_sandbox_fails_closed_if_runtime_missing(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    runner = DockerSandboxRunner()
    with pytest.raises(SandboxUnavailableError, match="Docker CLI is unavailable"):
        runner.run("def solve(x): return x", test_cases=[{"args": [1], "expected": 1}])


def test_sandboxed_python_domain_creation_and_payload_validation():
    task = create_domain_task("sandboxed_python", {
        "problem": "Return the sum.",
        "test_cases": [{"args": [1, 2], "expected": 3}],
    })
    assert task.metadata["runtime"] == "docker-os-sandbox"
    assert task.initial_state["entry_point"] == "solve"
    with pytest.raises(ValueError, match="exactly one"):
        create_domain_task("sandboxed_python", {"problem": "Bad", "test_cases": [], "test_harness": ""})


def test_domain_plugin_registry_registers_and_creates_task():
    name = "test_plugin_reasoning_domain"

    def factory(payload):
        return ReasoningTask(
            name="plugin-test", objective=payload["question"],
            success_criteria="done", initial_state={"answer": None},
        )

    register_domain(name, factory, description="Test plugin")
    task = create_domain_task(name, {"question": "hello"})
    assert task.name == "plugin-test"
    plugin = next(item for item in list_domains() if item["id"] == name)
    assert plugin["kind"] == "plugin" and plugin["trusted_code"] is True
    with pytest.raises(ValueError, match="already registered"):
        register_domain(name, factory)


def test_plugin_name_validation():
    with pytest.raises(ValueError):
        register_domain("Bad Name", lambda payload: ReasoningTask(
            name="x", objective="x", success_criteria="x", initial_state={}
        ))


def test_convert_gsm8k_original_answer_delimiter():
    converted = convert_record("gsm8k", {
        "question": "What is 6 times 7?",
        "answer": "Compute 6 * 7 = 42.\n#### 42",
    }, split="test", index=0)
    assert converted["expected_answer"] == "42"
    assert converted["scoring_method"] == "exact_normalized"


def test_convert_math_nested_boxed_answer():
    converted = convert_record("math", {
        "problem": "Simplify the expression.",
        "solution": r"Some working gives \boxed{\frac{1}{\{2+3\}}}",
        "level": "Level 2",
    }, split="test", index=0)
    assert converted["expected_answer"] == r"\frac{1}{\{2+3\}}"


def test_convert_logiqa_correct_option():
    converted = convert_record("logiqa", {
        "context": "Premises.", "query": "Which follows?",
        "options": ["A answer", "B answer", "C answer", "D answer"],
        "correct_option": 2,
    }, split="test", index=1)
    assert converted["expected_answer"] == "C"
    assert "(C) C answer" in converted["question"]


def test_convert_humaneval_to_sandbox_domain():
    converted = convert_record("humaneval", {
        "task_id": "HumanEval/0", "prompt": "Return x + 1.",
        "entry_point": "plus_one", "test": "def check(candidate):\n    assert candidate(1) == 2\n",
    }, split="test", index=0)
    assert converted["domain"] == "sandboxed_python"
    assert converted["scoring_method"] == "verified_execution"
    assert converted["payload"]["entry_point"] == "plus_one"


def test_clustered_paired_permutation_and_holm_helpers():
    assert _paired_permutation_p([0.0, 0.0], seed=1) == 1.0
    assert _paired_permutation_p([1.0, 1.0, 1.0, 1.0], seed=1) < 0.2
    adjusted = _holm([0.01, 0.04, 0.03])
    assert adjusted == [0.03, 0.06, 0.06]


def test_research_experiment_reports_paired_strategies_stats_and_tokens():
    dataset = [{
        "id": "sample-1", "question": "What is 6 * 7?", "goal": "answer 42",
        "expected_answer": 42, "initial_state": {"question": "What is 6 * 7?", "answer": None},
    }]
    report = run_research_experiment(
        dataset, FixtureProvider(), SearchConfig(max_depth=2, max_nodes=4, branching_factor=1),
        strategies=("bfs", "dfs", "beam", "mcts"), seeds=(7,), repetitions=1,
        bootstrap_samples=100, master_seed=99,
    )
    assert set(report["summary"]) == {"direct", "bfs", "dfs", "beam", "mcts"}
    assert report["summary"]["bfs"]["accuracy"] == 1.0
    assert report["summary"]["bfs"]["input_tokens_total"] == 17
    assert report["summary"]["bfs"]["output_tokens_total"] == 13
    assert report["summary"]["direct"]["input_tokens_total"] == 11
    assert len(report["pairwise_comparisons"]) == 10
    assert "holm_adjusted_p_value" in report["pairwise_comparisons"][0]
    assert "paired_problems" in report["pairwise_comparisons"][0]
    assert len(report["observations"]) == 5
    assert report["experiment"]["budget_matching"]["max_nodes"] == 4
    assert "mcts_rollout_depth" in report["experiment"]["budget_matching"]
    assert "provider_max_retries" in report["experiment"]["budget_matching"]
    assert len(report["experiment"]["dataset_sha256"]) == 64
    assert all(len(value) == 64 for value in report["experiment"]["prompt_hashes"].values())


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_nodes", 999),
        ("mcts_rollout_depth", 9),
        ("mcts_rollout_candidates", 9),
        ("provider_max_retries", 5),
        ("provider_retry_backoff_seconds", 9.0),
        ("stop_on_first_solution", False),
    ],
)
def test_research_experiment_locks_shared_budgets_in_ablations(field, value):
    dataset = [{"id": "x", "question": "Q", "goal": "G", "expected_answer": 42}]
    with pytest.raises(ValueError, match="shared search budgets"):
        run_research_experiment(
            dataset, FixtureProvider(), SearchConfig(), strategies=("beam",), seeds=(1,),
            ablations={"unfair": {field: value}}, bootstrap_samples=100,
        )


def test_research_experiment_validates_policy_ablation_before_calls():
    dataset = [{"id": "x", "question": "Q", "goal": "G", "expected_answer": 42}]
    with pytest.raises(ValueError, match="unsupported ablation fields"):
        run_research_experiment(
            dataset, FixtureProvider(), SearchConfig(), strategies=("beam",), seeds=(1,),
            ablations={"typo": {"candidate_ranker": "mmr"}}, bootstrap_samples=100,
        )


def test_domain_plugins_cannot_shadow_builtin_domains():
    with pytest.raises(ValueError, match="conflicts with a built-in"):
        register_domain("sudoku", lambda payload: None)


def test_sandbox_fixture_tree_enforces_depth_and_finite_numbers():
    from reasontree.tasks.sandboxed_python import _validate_fixture_tree

    _validate_fixture_tree({"a": [1, 2, {"b": True}]})
    with pytest.raises(ValueError, match="nesting depth"):
        _validate_fixture_tree([[[[[[[[[[[[[[[[[0]]]]]]]]]]]]]]]]])
    with pytest.raises(ValueError, match="finite"):
        _validate_fixture_tree({"value": float("nan")})


def test_sandbox_verification_caches_identical_candidate_results(monkeypatch):
    task = create_domain_task("sandboxed_python", {
        "problem": "Return the sum.",
        "test_cases": [{"args": [[1, 2]], "expected": 3}],
    })
    verifier = task.verifier
    calls = []

    def fake_run(source, **kwargs):
        calls.append(source)
        return {"ok": True, "detail": "fixture passed"}

    monkeypatch.setattr(verifier.runner, "run", fake_run)
    candidate = {**task.initial_state, "source": "def solve(values): return sum(values)"}
    assert verifier.is_goal(candidate) == (True, "fixture passed")
    assert verifier.validate_transition(task.initial_state, candidate) == (True, "fixture passed")
    assert calls == [candidate["source"]]


def test_sandbox_runner_reads_valid_json_subprocess_result():
    import sys

    runner = DockerSandboxRunner(SandboxLimits(wall_time_seconds=5))
    result = runner._run_limited(
        [sys.executable, "-c", "import json,sys; sys.stdin.read(); print(json.dumps({'ok': True, 'passed': 2, 'total': 2}))"],
        b"payload",
    )
    assert result == {"ok": True, "passed": 2, "total": 2}


def test_sandbox_runner_enforces_wall_clock_timeout():
    import sys

    runner = DockerSandboxRunner(SandboxLimits(wall_time_seconds=0.2))
    with pytest.raises(SandboxExecutionError, match="wall-clock timeout"):
        runner._run_limited([sys.executable, "-c", "import time; time.sleep(3)"], b"")


def test_sandbox_runner_enforces_combined_output_limit():
    import sys

    runner = DockerSandboxRunner(SandboxLimits(wall_time_seconds=5, output_bytes=1024))
    with pytest.raises(SandboxExecutionError, match="output limit"):
        runner._run_limited([sys.executable, "-c", "print('x' * 4096)"], b"")


def test_research_experiment_schedule_repeats_with_same_master_seed():
    dataset = [
        {"id": "a", "question": "Q1", "goal": "G1", "expected_answer": 42},
        {"id": "b", "question": "Q2", "goal": "G2", "expected_answer": 42},
    ]
    config = SearchConfig(max_depth=1, max_nodes=2, branching_factor=1)
    first = run_research_experiment(
        dataset, FixtureProvider(), config, strategies=("bfs", "dfs", "beam"),
        seeds=(1,), repetitions=1, include_direct_baseline=True,
        bootstrap_samples=100, master_seed=33,
    )
    second = run_research_experiment(
        dataset, FixtureProvider(), config, strategies=("bfs", "dfs", "beam"),
        seeds=(1,), repetitions=1, include_direct_baseline=True,
        bootstrap_samples=100, master_seed=33,
    )
    schedule = [(r["id"], r["condition"]) for r in first["observations"]]
    assert schedule == [(r["id"], r["condition"]) for r in second["observations"]]
    assert first["experiment"]["condition_order"].startswith("randomized")


def test_dataset_converters_do_not_allow_unknown_format():
    with pytest.raises(ValueError, match="unsupported dataset format"):
        convert_record("unknown", {}, split="test", index=0)


def test_convert_file_writes_source_and_derived_hash_manifest(tmp_path):
    source = tmp_path / "gsm8k-source.jsonl"
    source.write_text(json.dumps({
        "question": "What is 6 times 7?", "answer": "#### 42"
    }) + "\n", encoding="utf-8")
    output = tmp_path / "derived" / "gsm8k-test.jsonl"
    convert_file(
        "gsm8k", source, output, split="test", source_url="https://github.com/openai/grade-school-math",
        source_revision="abc123", license_id="MIT",
    )
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["records_written"] == 1
    assert manifest["source_sha256"] and len(manifest["source_sha256"]) == 64
    assert manifest["derived_sha256"] and len(manifest["derived_sha256"]) == 64
    assert manifest["license_status"] == "operator-supplied-unverified"


def test_dataset_source_url_rejects_embedded_credentials_and_query(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"question": "Q", "answer": "#### 1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="credentials, query parameters"):
        convert_file("gsm8k", source, tmp_path / "out.jsonl", split="test", source_url="https://example.test/data?token=secret")
    assert not (tmp_path / "out.jsonl").exists()


def test_research_report_carries_operator_provenance_and_full_config():
    dataset = [{"id": "sample", "question": "Q", "goal": "G", "expected_answer": 42}]
    report = run_research_experiment(
        dataset, FixtureProvider(), SearchConfig(max_depth=2, max_nodes=4),
        strategies=("bfs",), seeds=(1,), include_direct_baseline=False,
        bootstrap_samples=100,
        dataset_provenance={"source_sha256": "a" * 64, "license_status": "operator-supplied-unverified"},
    )
    experiment = report["experiment"]
    assert experiment["dataset_provenance"]["source_sha256"] == "a" * 64
    assert experiment["base_search_configuration"]["max_nodes"] == 4
    from reasontree import __version__
    assert experiment["reasontree_version"] == __version__
    assert experiment["started_at_utc"].endswith("+00:00")


def _docker_image_is_available() -> bool:
    executable = shutil.which("docker")
    if not executable:
        return False
    try:
        result = subprocess.run(
            [executable, "image", "inspect", "python:3.12-slim"],
            capture_output=True, timeout=3, check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _docker_image_is_available(), reason="Docker and python:3.12-slim image are not both available")
def test_live_docker_sandbox_executes_candidate_when_runtime_is_available():
    result = DockerSandboxRunner(SandboxLimits()).run(
        "def solve(values):\n    return sum(values)\n",
        entry_point="solve",
        test_cases=[{"args": [[1, 2, 3]], "expected": 6}],
    )
    assert result["ok"] is True
    assert result["passed"] == 1
    assert result["total"] == 1


def test_original_logiqa_eight_line_text_parser(tmp_path):
    source = tmp_path / "Test.txt"
    source.write_text(
        "\nB\nContext text\nQuestion text?\nOption A\nOption B\nOption C\nOption D\n"
        "\n0\nSecond context\nSecond question?\nA1\nB1\nC1\nD1\n",
        encoding="utf-8",
    )
    records = read_logiqa_text(source)
    assert len(records) == 2
    assert records[0]["correct_option"] == "B"
    converted = convert_record("logiqa-text", records[0], split="test", index=0)
    assert converted["expected_answer"] == "B"
    assert "(B) Option B" in converted["question"]


def test_logiqa_text_converter_rejects_incomplete_records(tmp_path):
    source = tmp_path / "bad.txt"
    source.write_text("\nA\ncontext\nquestion\noption\n", encoding="utf-8")
    with pytest.raises(ValueError, match="complete 8-line records"):
        read_logiqa_text(source)


def test_research_rejects_non_finite_dataset_before_provider_calls():
    class CountingProvider(FixtureProvider):
        calls = 0

        def answer(self, task, *, temperature, seed):
            self.calls += 1
            return super().answer(task, temperature=temperature, seed=seed)

        def propose(self, task, node, *, limit, temperature, seed):
            self.calls += 1
            return super().propose(task, node, limit=limit, temperature=temperature, seed=seed)

    provider = CountingProvider()
    dataset = [{
        "id": "bad", "question": "Q", "goal": "G", "expected_answer": 42,
        "initial_state": {"bad": float("nan")},
    }]
    with pytest.raises(ValueError, match="finite JSON-compatible"):
        run_research_experiment(
            dataset, provider, SearchConfig(), strategies=("bfs",), seeds=(1,),
            bootstrap_samples=100,
        )
    assert provider.calls == 0


def test_research_records_randomized_schedule_positions():
    dataset = [{"id": "sample", "question": "Q", "goal": "G", "expected_answer": 42}]
    report = run_research_experiment(
        dataset, FixtureProvider(), SearchConfig(max_nodes=2, branching_factor=1),
        strategies=("bfs", "dfs", "beam", "mcts"), seeds=(1,),
        include_direct_baseline=False, bootstrap_samples=100, master_seed=17,
    )
    rows = report["observations"]
    assert sorted(row["schedule_position"] for row in rows) == list(range(4))
    assert report["experiment"]["schedule_positions_recorded"] is True


def test_research_direct_baseline_reports_physical_failover_attempts():
    class FailoverAnswerProvider(FixtureProvider):
        def answer(self, task, *, temperature, seed):
            return ProviderResponse(
                [Candidate({**task.initial_state, "answer": "42"}, "direct", "ok", 1.0, True)],
                input_tokens=2, output_tokens=3, raw_metadata={"provider_attempts": 3},
            )

    dataset = [{"id": "attempts", "question": "Q", "goal": "G", "expected_answer": 42}]
    report = run_research_experiment(
        dataset, FailoverAnswerProvider(), SearchConfig(max_depth=1, max_nodes=2, branching_factor=1),
        strategies=("bfs",), seeds=(1,), bootstrap_samples=100,
    )
    direct = report["summary"]["direct"]
    assert direct["mean_provider_calls"] == 3
    assert direct["provider_retries_total"] == 2
    assert direct["provider_failures_total"] == 2


def test_manifest_verifier_checks_license_metadata_consistency(tmp_path):
    from reasontree.datasets import load_and_verify_manifest

    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"question": "Q", "answer": "#### 1"}) + "\n", encoding="utf-8")
    output = tmp_path / "converted.jsonl"
    convert_file("gsm8k", source, output, split="test", license_id="MIT")
    manifest_path = output.with_suffix(".jsonl.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["license_status"] = "unknown-not-supplied"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="license status does not match"):
        load_and_verify_manifest(output, expected_records=1)


def test_docker_sandbox_records_container_id_and_builds_cleanup_command(tmp_path, monkeypatch):
    cidfile = tmp_path / "container.cid"
    cidfile.write_text("a" * 64, encoding="ascii")
    runner = DockerSandboxRunner(SandboxLimits())
    command = runner.build_command("/usr/bin/docker", cidfile=str(cidfile))
    assert command[command.index("--cidfile") + 1] == str(cidfile)
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr("reasontree.tasks.sandbox.subprocess.run", fake_run)
    runner._cleanup_container("/usr/bin/docker", str(cidfile))
    assert calls == [
        ["/usr/bin/docker", "kill", "a" * 64],
        ["/usr/bin/docker", "rm", "-f", "a" * 64],
    ]


def test_docker_sandbox_cleanup_ignores_invalid_container_ids(tmp_path, monkeypatch):
    cidfile = tmp_path / "container.cid"
    cidfile.write_text("not-a-container-id", encoding="ascii")
    calls = []
    monkeypatch.setattr("reasontree.tasks.sandbox.subprocess.run", lambda *args, **kwargs: calls.append(args))
    DockerSandboxRunner()._cleanup_container("/usr/bin/docker", str(cidfile))
    assert calls == []


def test_failover_provider_without_answer_adapter_is_not_a_direct_baseline():
    from reasontree.providers.fallback import FailoverProvider

    class ProposeOnlyProvider:
        name = "propose-only"
        model_name = "local-model"

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([
                Candidate({**node.state, "answer": "42"}, "finish", "ok", 1.0, True)
            ][:limit])

    provider = FailoverProvider([ProposeOnlyProvider()])
    assert provider.supports_direct_answer is False
    report = run_research_experiment(
        [{"id": "no-direct", "question": "Q", "goal": "G", "expected_answer": "42"}],
        provider, SearchConfig(max_depth=1, max_nodes=2, branching_factor=1),
        strategies=("bfs",), seeds=(1,), bootstrap_samples=100,
    )
    assert report["experiment"]["direct_baseline_supported"] is False
    assert report["experiment"]["direct_baseline_included"] is False


def test_research_direct_answer_error_counts_all_failed_attempts():
    from reasontree.providers.base import ProviderRequestError

    class FailingDirectProvider(FixtureProvider):
        def answer(self, task, *, temperature, seed):
            raise ProviderRequestError(
                "provider chain failed", provider="chain", retryable=False, provider_attempts=2,
            )

    dataset = [{"id": "direct-error", "question": "Q", "goal": "G", "expected_answer": "42"}]
    report = run_research_experiment(
        dataset, FailingDirectProvider(), SearchConfig(max_depth=1, max_nodes=2, branching_factor=1),
        strategies=("bfs",), seeds=(1,), bootstrap_samples=100,
    )
    direct = report["summary"]["direct"]
    assert direct["mean_provider_calls"] == 2
    assert direct["provider_retries_total"] == 1
    assert direct["provider_failures_total"] == 2
    assert direct["error_rate"] == 1.0
