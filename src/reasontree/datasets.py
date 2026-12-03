"""Offline converters from common reasoning datasets to ReasonTree JSONL.

The converters operate only on files the user already has. They never download,
redistribute, or silently select a dataset split.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from reasontree.storage import save_json_atomic

_FORMATS = {"gsm8k", "math", "logiqa", "logiqa-text", "humaneval"}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            record = json.loads(
                line,
                parse_constant=lambda bad: (_ for _ in ()).throw(ValueError(f"non-finite JSON number {bad!r}")),
            )
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"line {line_number} must contain a JSON object")
        rows.append(record)
    return rows


def _boxed_answer(solution: str) -> str:
    marker = r"\\boxed\s*\{"
    matches = list(re.finditer(marker, solution))
    if not matches:
        raise ValueError("MATH solution has no \\boxed{...} answer; supply an explicit answer field")
    start = matches[-1].end()
    depth = 1
    for index in range(start, len(solution)):
        char = solution[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return solution[start:index].strip()
    raise ValueError("MATH solution contains an unbalanced boxed answer")


def _choice_label(value: Any) -> str:
    if isinstance(value, bool):
        raise ValueError("LogiQA answer label must not be boolean")
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        index = int(value)
        if 0 <= index <= 3:
            return "ABCD"[index]
    label = str(value).strip().upper().strip("() .")
    if label in {"A", "B", "C", "D"}:
        return label
    raise ValueError(f"unsupported LogiQA correct-option label: {value!r}")


def read_logiqa_text(path: str | Path) -> list[dict[str, Any]]:
    """Parse the upstream LogiQA eight-line-per-record text format."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if not lines or len(lines) % 8 != 0:
        raise ValueError("LogiQA text input must contain complete 8-line records")
    records: list[dict[str, Any]] = []
    for offset in range(0, len(lines), 8):
        block = lines[offset:offset + 8]
        if block[0].strip():
            raise ValueError(f"LogiQA record {offset // 8 + 1} must begin with a blank line")
        if not block[1].strip() or not block[2].strip() or not block[3].strip():
            raise ValueError(f"LogiQA record {offset // 8 + 1} is missing its answer, context or question")
        if any(not option.strip() for option in block[4:8]):
            raise ValueError(f"LogiQA record {offset // 8 + 1} has an empty answer option")
        records.append({
            "id": f"logiqa-{offset // 8:06d}",
            "correct_option": block[1].strip(),
            "context": block[2].strip(),
            "query": block[3].strip(),
            "options": [item.strip() for item in block[4:8]],
        })
    return records


def convert_record(dataset: str, record: dict[str, Any], *, split: str, index: int) -> dict[str, Any]:
    dataset = dataset.lower()
    if dataset == "logiqa-text":
        dataset = "logiqa"
    if dataset not in _FORMATS:
        raise ValueError(f"unsupported dataset format {dataset!r}; choose from {', '.join(sorted(_FORMATS))}")
    record_id = str(record.get("id") or record.get("task_id") or f"{dataset}-{split}-{index:06d}")
    base = {
        "id": record_id,
        "split": split,
        "source_dataset": dataset,
        "source_record_id": record.get("task_id", record.get("id", index)),
    }
    if dataset == "gsm8k":
        question = record.get("question")
        raw_answer = record.get("answer")
        if not isinstance(question, str) or raw_answer is None:
            raise ValueError(f"GSM8K record {record_id} needs question and answer fields")
        if isinstance(raw_answer, (int, float)) and not isinstance(raw_answer, bool):
            answer = str(raw_answer)
        else:
            match = re.search(r"####\s*([^\n]+)", str(raw_answer))
            if not match:
                raise ValueError(f"GSM8K record {record_id} has no final #### answer delimiter")
            answer = match.group(1).strip().replace(",", "")
        return {
            **base, "question": question, "goal": "Solve the math word problem and return the final numeric answer.",
            "expected_answer": answer, "answer_key": "answer", "scoring_method": "exact_normalized",
        }
    if dataset == "math":
        question = record.get("problem") or record.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"MATH record {record_id} needs a non-empty problem field")
        math_answer: Any = record.get("answer")
        if math_answer is None:
            solution = record.get("solution")
            if not isinstance(solution, str):
                raise ValueError(f"MATH record {record_id} needs solution or answer")
            math_answer = _boxed_answer(solution)
        return {
            **base, "question": question, "goal": "Solve the competition mathematics problem and return its final answer.",
            "expected_answer": str(math_answer), "answer_key": "answer", "scoring_method": "math_normalized",
            "category": record.get("type"), "difficulty": record.get("level"),
        }
    if dataset == "logiqa":
        context = record.get("context")
        question = record.get("query") or record.get("question")
        options = record.get("options")
        label = record.get("correct_option", record.get("label"))
        if not isinstance(context, str) or not isinstance(question, str) or not isinstance(options, list) or len(options) != 4:
            raise ValueError(f"LogiQA record {record_id} requires context, query and exactly four options")
        letter = _choice_label(label)
        choices = "\n".join(f"({letter}) {option}" for letter, option in zip("ABCD", options, strict=True))
        prompt = f"Context:\n{context}\n\nQuestion:\n{question}\n\nChoices:\n{choices}\n\nReturn only the best answer letter A, B, C or D."
        return {
            **base, "question": prompt, "goal": "Select the logically correct answer choice.",
            "expected_answer": letter, "answer_key": "answer", "scoring_method": "multiple_choice_letter",
        }
    # HumanEval uses executable tests rather than answer-string matching.
    code_prompt: Any = record.get("prompt")
    harness = record.get("test")
    entry_point = record.get("entry_point")
    if not all(isinstance(value, str) and value.strip() for value in (code_prompt, harness, entry_point)):
        raise ValueError(f"HumanEval record {record_id} requires prompt, test and entry_point strings")
    return {
        **base,
        "question": code_prompt,
        "goal": "Implement the requested function; all reference tests must pass in the OS sandbox.",
        "expected_answer": "VERIFIED",
        "answer_key": "source",
        "scoring_method": "verified_execution",
        "domain": "sandboxed_python",
        "payload": {"problem": code_prompt, "test_harness": harness, "entry_point": entry_point},
    }


def convert_records(
    dataset: str,
    records: Iterable[dict[str, Any]],
    *,
    split: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty label (for example train, validation or test)")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    converted: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if limit is not None and len(converted) >= limit:
            break
        if not isinstance(record, dict):
            raise ValueError(f"record {index} must be an object")
        converted.append(convert_record(dataset, record, split=split, index=index))
    if not converted:
        raise ValueError("no records were converted")
    return converted


def _safe_source_url(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("source_url must be a string")
    if not value.strip():
        return None
    try:
        parsed = urlsplit(value.strip())
    except ValueError as exc:
        raise ValueError("source_url must be a valid absolute HTTP(S) URL") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("source_url must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("source_url must not contain credentials, query parameters or fragments")
    return value.strip()


def load_and_verify_manifest(
    dataset_path: str | Path, *, expected_records: int
) -> dict[str, Any] | None:
    """Read a conversion manifest and verify it matches the exact derived JSONL.

    The original source file is not assumed to remain available, so its hash is
    format-validated and recorded, but cannot be rechecked here. The derived
    artifact hash and record count are verified before a research run starts.
    """
    dataset = Path(dataset_path)
    manifest_path = dataset.with_suffix(dataset.suffix + ".manifest.json")
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read dataset provenance manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("dataset provenance manifest must be a JSON object")

    required = {
        "schema_version", "converter", "dataset_format", "split", "records_written",
        "source_file_name", "source_sha256", "derived_file_name", "derived_sha256",
        "license_status",
    }
    missing = required - manifest.keys()
    if missing:
        raise ValueError(f"dataset provenance manifest is missing: {', '.join(sorted(missing))}")
    if manifest["schema_version"] != "1.0" or manifest["converter"] != "reasontree.datasets":
        raise ValueError("unsupported dataset provenance manifest schema or converter")
    if manifest["dataset_format"] not in _FORMATS:
        raise ValueError("dataset provenance dataset_format is not recognized")
    if not isinstance(manifest["split"], str) or not manifest["split"].strip():
        raise ValueError("dataset provenance split must be a non-empty string")
    if manifest["derived_file_name"] != dataset.name:
        raise ValueError("dataset provenance manifest refers to a different derived file")
    source_name = manifest["source_file_name"]
    if not isinstance(source_name, str) or not source_name or Path(source_name).name != source_name:
        raise ValueError("dataset provenance source_file_name must be a basename")
    for field_name in ("source_sha256", "derived_sha256"):
        value = manifest[field_name]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"dataset provenance {field_name} must be a lowercase SHA-256 digest")
    if isinstance(manifest["records_written"], bool) or not isinstance(manifest["records_written"], int):
        raise ValueError("dataset provenance records_written must be an integer")
    if manifest["records_written"] != expected_records:
        raise ValueError("dataset provenance record count does not match the converted dataset")
    if manifest["license_status"] not in {"operator-supplied-unverified", "unknown-not-supplied"}:
        raise ValueError("dataset provenance license_status is not recognized")
    declared_license = manifest.get("declared_license")
    if declared_license is not None and (not isinstance(declared_license, str) or len(declared_license) > 100):
        raise ValueError("dataset provenance declared_license must be a string of at most 100 characters")
    expected_license_status = "operator-supplied-unverified" if declared_license else "unknown-not-supplied"
    if manifest["license_status"] != expected_license_status:
        raise ValueError("dataset provenance license status does not match declared_license")
    source_revision = manifest.get("source_revision")
    if source_revision is not None and (not isinstance(source_revision, str) or len(source_revision) > 256):
        raise ValueError("dataset provenance source_revision must be a string of at most 256 characters")
    if manifest.get("source_url") is not None:
        _safe_source_url(manifest["source_url"])

    digest = hashlib.sha256()
    try:
        with dataset.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        manifest_bytes = manifest_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"could not hash converted dataset or provenance manifest: {exc}") from exc
    if digest.hexdigest() != manifest["derived_sha256"]:
        raise ValueError("dataset provenance derived_sha256 does not match the actual JSONL file")
    verified = dict(manifest)
    verified["derived_sha256_verified"] = True
    verified["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    verified["manifest_verification"] = (
        "derived-artifact-hash-and-record-count-verified; source-and-license-not-authenticated"
    )
    return verified


def convert_file(
    dataset: str,
    input_path: str | Path,
    output_path: str | Path,
    *,
    split: str,
    limit: int | None = None,
    source_url: str | None = None,
    source_revision: str | None = None,
    license_id: str | None = None,
) -> Path:
    if source_revision is not None and (not isinstance(source_revision, str) or len(source_revision) > 256):
        raise ValueError("source_revision must be a string of at most 256 characters")
    if license_id is not None and (not isinstance(license_id, str) or len(license_id) > 100):
        raise ValueError("license_id must be a string of at most 100 characters")
    safe_url = _safe_source_url(source_url)
    source = Path(input_path)
    source_bytes = source.read_bytes()
    try:
        if dataset.lower() == "logiqa-text":
            records = read_logiqa_text(source)
            converter_format = "logiqa-text"
            converted = convert_records("logiqa", records, split=split, limit=limit)
        else:
            records = read_jsonl(source)
            converter_format = dataset.lower()
            converted = convert_records(dataset, records, split=split, limit=limit)
    except UnicodeDecodeError as exc:
        raise ValueError("source dataset must be UTF-8 text or JSONL") from exc
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in converted)
    content_bytes = content.encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, destination)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise

    manifest = {
        "schema_version": "1.0",
        "converter": "reasontree.datasets",
        "dataset_format": converter_format,
        "split": split,
        "records_written": len(converted),
        "source_file_name": source.name,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "derived_file_name": destination.name,
        "derived_sha256": hashlib.sha256(content_bytes).hexdigest(),
        "source_url": safe_url,
        "source_revision": source_revision,
        "declared_license": license_id,
        "license_status": "operator-supplied-unverified" if license_id else "unknown-not-supplied",
    }
    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
    save_json_atomic(manifest_path, manifest)
    return destination
