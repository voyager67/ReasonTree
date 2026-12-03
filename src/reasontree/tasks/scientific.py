"""Evidence-led scientific reasoning with traceability and reproducible calculations.

This verifier checks evidence references and numeric derivations against supplied data.
It deliberately does not claim to establish scientific truth or authenticate external sources.
"""

from __future__ import annotations

from typing import Any

from reasontree.tasks._safeexpr import evaluate_arithmetic, numeric_value
from reasontree.tasks.base import ReasoningTask


class ScientificEvidenceVerifier:
    def __init__(self, evidence: list[dict[str, Any]]) -> None:
        self.evidence = evidence
        self.by_id = {item["id"]: item for item in evidence}

    def _validate_claim(self, claim: dict[str, Any]) -> tuple[bool, str]:
        if not isinstance(claim, dict) or not isinstance(claim.get("text"), str) or not claim["text"].strip():
            return False, "Each scientific claim needs non-empty text."
        evidence_ids = claim.get("evidence_ids")
        if (
            not isinstance(evidence_ids, list)
            or not evidence_ids
            or any(not isinstance(item, str) or item not in self.by_id for item in evidence_ids)
        ):
            return False, "Each claim must reference at least one supplied evidence ID."
        if len(evidence_ids) != len(set(evidence_ids)):
            return False, "Evidence IDs must not be repeated within a claim."
        variables: dict[str, Any] = {}
        for evidence_id in evidence_ids:
            facts = self.by_id[evidence_id].get("facts", {})
            if not isinstance(facts, dict):
                return False, f"Evidence {evidence_id} facts must be an object."
            for key, value in facts.items():
                if isinstance(value, (int, float, str)) and not isinstance(value, bool):
                    if key in variables:
                        return False, f"Evidence variable '{key}' is ambiguous across cited sources."
                    try:
                        numeric_value(value)
                    except ValueError:
                        continue
                    variables[key] = value
        calculations = claim.get("calculations", [])
        if not isinstance(calculations, list) or len(calculations) > 50:
            return False, "calculations must be a list containing at most 50 checks."
        for index, calculation in enumerate(calculations):
            if not isinstance(calculation, dict) or not {"expression", "reported_value"} <= set(calculation):
                return False, f"Calculation {index + 1} requires expression and reported_value."
            try:
                actual = evaluate_arithmetic(calculation["expression"], variables)
                reported = numeric_value(calculation["reported_value"])
                tolerance = numeric_value(calculation.get("absolute_tolerance", "0"))
                if tolerance < 0 or abs(actual - reported) > tolerance:
                    return False, f"Calculation {index + 1} does not match its reported value within tolerance."
            except (TypeError, ValueError, ZeroDivisionError) as exc:
                return False, f"Calculation {index + 1} is invalid: {exc}"
        return True, "Evidence references exist and supplied numerical derivations are reproducible."

    def validate_transition(self, previous: dict[str, Any], next_state: dict[str, Any]) -> tuple[bool, str]:
        try:
            if previous["question"] != next_state["question"] or previous["evidence"] != next_state["evidence"]:
                return False, "The research question and supplied evidence are immutable."
            old_claims, new_claims = previous["claims"], next_state["claims"]
            if not isinstance(old_claims, list) or not isinstance(new_claims, list) or len(new_claims) != len(old_claims) + 1:
                return False, "Each transition must append exactly one scientific claim."
            if new_claims[:-1] != old_claims:
                return False, "Previously recorded claims must be preserved."
            return self._validate_claim(new_claims[-1])
        except (KeyError, TypeError, ValueError) as exc:
            return False, f"Invalid scientific evidence state: {exc}"

    def is_goal(self, state: dict[str, Any]) -> tuple[bool, str]:
        claims = state.get("claims")
        if not isinstance(claims, list) or not claims:
            return False, "At least one evidence-linked claim is required."
        for index, claim in enumerate(claims):
            valid, note = self._validate_claim(claim)
            if not valid:
                return False, f"Claim {index + 1}: {note}"
        return True, "All claims reference supplied evidence and all included numeric checks reproduce."

    def evaluate_state(self, state: dict[str, Any]) -> float:
        claims = state.get("claims", [])
        if not isinstance(claims, list) or not claims:
            return 0.05
        valid = sum(self._validate_claim(item)[0] for item in claims)
        return min(0.95, valid / max(len(claims), 1))


class ScientificEvidenceTask(ReasoningTask):
    @classmethod
    def create(cls, question: str, evidence: list[dict[str, Any]]) -> ScientificEvidenceTask:
        if not isinstance(question, str) or not question.strip() or not isinstance(evidence, list) or not evidence or len(evidence) > 100:
            raise ValueError("provide a question and between 1 and 100 evidence records")
        normalised: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in evidence:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
                raise ValueError("each evidence record needs a non-empty string id")
            if item["id"] in seen:
                raise ValueError("evidence IDs must be unique")
            if not isinstance(item.get("facts", {}), dict):
                raise ValueError("evidence facts must be objects")
            seen.add(item["id"])
            normalised.append({"id": item["id"], "facts": item.get("facts", {}), "description": str(item.get("description", ""))[:2_000]})
        verifier = ScientificEvidenceVerifier(normalised)
        return cls(
            name="Evidence-led scientific reasoning", objective=question,
            initial_state={"question": question, "evidence": normalised, "claims": []},
            success_criteria="Produce evidence-linked claims and reproduce every supplied numerical derivation.",
            constraints=("Use only supplied evidence IDs.", "Append one claim at a time.", "Every quantitative calculation must be expressed as a verifiable arithmetic expression.", "The verifier checks traceability and arithmetic, not source authenticity or scientific truth."),
            state_schema="{question, evidence:[{id,facts,description}], claims:[{text,evidence_ids,calculations:[{expression,reported_value,absolute_tolerance?}]}]}.",
            verifier=verifier, metadata={"domain": "scientific-evidence", "verification": "evidence-reference-and-numeric-consistency", "scientific_truth_certified": False},
        )
