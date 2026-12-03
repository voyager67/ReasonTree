from __future__ import annotations

import json

from reasontree import cli
from reasontree.datasets import convert_file
from reasontree.models import Candidate, ProviderResponse


class ResearchCLIProvider:
    name = "cli-test-provider"
    model_name = "cli-test-model"

    def answer(self, task, *, temperature, seed):
        return ProviderResponse([
            Candidate({**task.initial_state, "answer": "42"}, "direct", "fixture", 1.0, True)
        ], input_tokens=3, output_tokens=2)

    def propose(self, task, node, *, limit, temperature, seed):
        return ProviderResponse([
            Candidate({**node.state, "answer": "42"}, "finish", "fixture", 1.0, True)
        ][:limit], input_tokens=5, output_tokens=4)


def test_dataset_conversion_cli_writes_provenance_manifest(tmp_path, capsys):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"question": "6 times 7?", "answer": "#### 42"}) + "\n")
    output = tmp_path / "derived.jsonl"
    result = cli.main([
        "datasets", "convert", "gsm8k", str(source), str(output), "--split", "test",
        "--source-url", "https://github.com/openai/grade-school-math",
        "--source-revision", "deadbeef", "--license-id", "MIT",
    ])
    assert result == 0
    assert "manifest" in capsys.readouterr().out
    manifest = json.loads(output.with_suffix(".jsonl.manifest.json").read_text())
    assert manifest["source_revision"] == "deadbeef"
    assert manifest["declared_license"] == "MIT"


def test_research_cli_includes_conversion_provenance_in_report(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"question": "What is 6 times 7?", "answer": "#### 42"}) + "\n")
    dataset = tmp_path / "converted.jsonl"
    convert_file(
        "gsm8k", source, dataset, split="test", source_url="https://github.com/openai/grade-school-math",
        source_revision="release-or-commit", license_id="MIT",
    )
    monkeypatch.setattr(cli, "provider_from_env", lambda: ResearchCLIProvider())
    output = tmp_path / "research.json"
    code = cli.main([
        "research", str(dataset), "--output", str(output),
        "--strategies", "bfs", "--seeds", "7", "--repetitions", "1",
        "--bootstrap-samples", "100", "--max-depth", "2", "--max-nodes", "3",
        "--branching-factor", "1", "--max-provider-calls", "10",
    ])
    assert code == 0
    assert "Research report" in capsys.readouterr().out
    report = json.loads(output.read_text())
    provenance = report["experiment"]["dataset_provenance"]
    assert provenance["source_revision"] == "release-or-commit"
    assert provenance["license_status"] == "operator-supplied-unverified"
    assert provenance["derived_sha256_verified"] is True
    assert len(provenance["manifest_sha256"]) == 64
    assert len(report["experiment"]["dataset_sha256"]) == 64
    assert report["summary"]["bfs"]["accuracy"] == 1.0


def test_research_cli_rejects_stale_manifest_before_provider_creation(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"question": "What is 6 times 7?", "answer": "#### 42"}) + "\n")
    dataset = tmp_path / "converted.jsonl"
    convert_file("gsm8k", source, dataset, split="test")
    manifest_path = dataset.with_suffix(".jsonl.manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["derived_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))

    provider_created = False

    def provider_factory():
        nonlocal provider_created
        provider_created = True
        return ResearchCLIProvider()

    monkeypatch.setattr(cli, "provider_from_env", provider_factory)
    result = cli.main([
        "research", str(dataset), "--output", str(tmp_path / "report.json"),
        "--strategies", "bfs", "--seeds", "1", "--bootstrap-samples", "100",
    ])
    assert result == 2
    assert provider_created is False
    assert "derived_sha256 does not match" in capsys.readouterr().err


def test_research_cli_rejects_manifest_record_count_mismatch(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"question": "What is 6 times 7?", "answer": "#### 42"}) + "\n")
    dataset = tmp_path / "converted.jsonl"
    convert_file("gsm8k", source, dataset, split="test")
    manifest_path = dataset.with_suffix(".jsonl.manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["records_written"] = 2
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(cli, "provider_from_env", lambda: ResearchCLIProvider())

    result = cli.main([
        "research", str(dataset), "--output", str(tmp_path / "report.json"),
        "--strategies", "bfs", "--seeds", "1", "--bootstrap-samples", "100",
    ])
    assert result == 2
    assert "record count does not match" in capsys.readouterr().err


def test_research_cli_without_manifest_marks_provenance_missing(tmp_path, monkeypatch):
    dataset = tmp_path / "manual.jsonl"
    dataset.write_text(json.dumps({
        "id": "manual-1", "question": "What is 6 times 7?", "goal": "Return 42.",
        "expected_answer": "42",
    }) + "\n")
    monkeypatch.setattr(cli, "provider_from_env", lambda: ResearchCLIProvider())
    output = tmp_path / "report.json"
    code = cli.main([
        "research", str(dataset), "--output", str(output), "--strategies", "bfs",
        "--seeds", "1", "--bootstrap-samples", "100", "--max-depth", "2",
        "--max-nodes", "2", "--branching-factor", "1",
    ])
    assert code == 0
    report = json.loads(output.read_text())
    assert report["experiment"]["dataset_provenance"] == {"status": "not_provided"}


def test_research_cli_rejects_duplicate_ids_before_provider_creation(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "duplicates.jsonl"
    row = {
        "id": "duplicate", "question": "What is 6 times 7?", "goal": "Return 42.",
        "expected_answer": "42",
    }
    dataset.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    provider_created = False

    def provider_factory():
        nonlocal provider_created
        provider_created = True
        return ResearchCLIProvider()

    monkeypatch.setattr(cli, "provider_from_env", provider_factory)
    result = cli.main([
        "research", str(dataset), "--output", str(tmp_path / "report.json"),
        "--strategies", "bfs", "--seeds", "1", "--bootstrap-samples", "100",
    ])
    assert result == 2
    assert provider_created is False
    assert "duplicate dataset id" in capsys.readouterr().err


def test_research_cli_refuses_tampered_converted_dataset_before_provider_load(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"question": "Q", "answer": "#### 42"}) + "\n", encoding="utf-8")
    dataset = tmp_path / "converted.jsonl"
    convert_file("gsm8k", source, dataset, split="test")
    dataset.write_text(dataset.read_text(encoding="utf-8") + " ", encoding="utf-8")

    def unexpected_provider_load():
        raise AssertionError("provider must not be loaded for a tampered dataset")

    monkeypatch.setattr(cli, "provider_from_env", unexpected_provider_load)
    code = cli.main([
        "research", str(dataset), "--output", str(tmp_path / "report.json"),
        "--strategies", "bfs", "--seeds", "1", "--bootstrap-samples", "100",
    ])
    assert code == 2
    assert "derived_sha256 does not match" in capsys.readouterr().err
