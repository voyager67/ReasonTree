import pytest

from reasontree.prompts import parse_candidate_payload


def test_parse_candidate_payload_handles_fenced_json():
    content = '''```json\n{"candidates":[{"state":{"answer":42},"action":"answer","summary":"done","score":0.9,"is_solution":true}]}\n```'''
    result = parse_candidate_payload(content, limit=2)
    assert len(result) == 1
    assert result[0]["state"]["answer"] == 42


def test_parse_candidate_payload_drops_invalid_candidate_entries():
    content = '{"candidates":[{"state":[],"score":1},{"state":{"x":1},"score":2},{"state":{"x":2},"score":0.5}]}'
    result = parse_candidate_payload(content, limit=4)
    assert len(result) == 1
    assert result[0]["state"] == {"x": 2}


def test_parse_candidate_payload_rejects_non_candidate_shape():
    with pytest.raises(ValueError):
        parse_candidate_payload('{"steps":[]}', limit=4)


def test_parse_candidate_payload_rejects_string_solution_flags():
    content = '{"candidates":[{"state":{"answer":42},"score":0.8,"is_solution":"false"}]}'
    assert parse_candidate_payload(content, limit=2) == []
