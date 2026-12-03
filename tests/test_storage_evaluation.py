import json

from reasontree.evaluation import load_dataset
from reasontree.storage import save_json_atomic


def test_atomic_json_save(tmp_path):
    path = save_json_atomic(tmp_path / "nested" / "run.json", {"ok": True})
    assert json.loads(path.read_text()) == {"ok": True}
    assert list(path.parent.iterdir()) == [path]


def test_load_dataset_validates_required_fields(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id":"x","question":"Q?","goal":"answer","expected_answer":42}\n')
    data = load_dataset(path)
    assert data[0]["id"] == "x"


def test_load_dataset_rejects_missing_expected_answer(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id":"x","question":"Q?","goal":"answer"}\n')
    try:
        load_dataset(path)
    except ValueError as exc:
        assert "expected_answer" in str(exc)
    else:
        raise AssertionError("invalid benchmark record was accepted")


def test_benchmark_reports_paired_exact_match_metrics():
    from reasontree.evaluation import run_benchmark
    from reasontree.models import Candidate, ProviderResponse, SearchConfig

    class Provider:
        name = "fixture"
        model_name = "fixture-model"

        def answer(self, task, *, temperature, seed):
            return ProviderResponse([
                Candidate({"answer": 42}, "direct answer", "single-pass calculation", 1.0, True)
            ], output_tokens=5)

        def propose(self, task, node, *, limit, temperature, seed):
            return ProviderResponse([
                Candidate({"answer": 42}, "continue", "stepwise calculation", 0.9, True)
            ], output_tokens=5)

    report = run_benchmark([
        {"id": "one", "question": "What is the answer?", "goal": "Answer 42", "expected_answer": 42}
    ], Provider(), SearchConfig(max_depth=1, max_nodes=3, branching_factor=1))
    assert report["metrics"]["direct_exact_match_accuracy"] == 1.0
    assert report["metrics"]["tot_exact_match_accuracy"] == 1.0
    assert report["metrics"]["tot_provider_calls"] == 1


def test_load_dataset_accepts_domain_payload_and_scoring_mode(tmp_path):
    path = tmp_path / "domain.jsonl"
    row = {
        "id": "human-eval-0", "question": "implement function", "goal": "pass tests",
        "expected_answer": "VERIFIED", "domain": "sandboxed_python",
        "payload": {"problem": "x", "test_cases": [{"args": [1], "expected": 1}]},
        "scoring_method": "verified_execution",
    }
    path.write_text(json.dumps(row) + "\n")
    loaded = load_dataset(path)
    assert loaded[0]["domain"] == "sandboxed_python"


def test_load_dataset_rejects_non_finite_json_values(tmp_path):
    path = tmp_path / "non-finite.jsonl"
    path.write_text(
        '{"id":"x","question":"Q?","goal":"answer","expected_answer":NaN}\n',
        encoding="utf-8",
    )
    try:
        load_dataset(path)
    except ValueError as exc:
        assert "non-finite JSON number" in str(exc)
    else:
        raise AssertionError("non-finite benchmark data was accepted")


def test_load_dataset_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "duplicates.jsonl"
    row = {"id": "same", "question": "Q", "goal": "G", "expected_answer": 1}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    try:
        load_dataset(path)
    except ValueError as exc:
        assert "duplicate dataset id" in str(exc)
    else:
        raise AssertionError("duplicate IDs were accepted")


def test_load_dataset_rejects_non_finite_json_numbers(tmp_path):
    path = tmp_path / "nonfinite.jsonl"
    path.write_text('{"id":"x","question":"Q","goal":"G","expected_answer":NaN}\n')
    try:
        load_dataset(path)
    except ValueError as exc:
        assert "non-finite JSON number" in str(exc)
    else:
        raise AssertionError("non-finite JSON values were accepted")


def test_load_dataset_rejects_oversized_jsonl_record(tmp_path):
    path = tmp_path / "oversized.jsonl"
    path.write_text('{"id":"x","question":"' + ("x" * 2_000_000) + '","goal":"G","expected_answer":1}\n')
    try:
        load_dataset(path)
    except ValueError as exc:
        assert "2 MB record limit" in str(exc)
    else:
        raise AssertionError("oversized JSONL record was accepted")


def test_answer_normalizer_handles_scalar_numeric_and_simple_latex_forms():
    from reasontree.scoring import normalize_answer

    assert normalize_answer("42.0") == normalize_answer(42)
    assert normalize_answer(r"\boxed{\frac{1}{2}}", "math_normalized") == normalize_answer("0.5", "math_normalized")
    assert normalize_answer("1,000") == normalize_answer("1000")
    assert normalize_answer("(B).", "multiple_choice_letter") == "b"


def test_answer_normalizer_does_not_claim_general_symbolic_equivalence():
    from reasontree.scoring import normalize_answer

    assert normalize_answer("x = 1", "math_normalized") != normalize_answer("1", "math_normalized")
    assert normalize_answer(r"\sqrt{2}", "math_normalized") != normalize_answer("1.41421356", "math_normalized")
