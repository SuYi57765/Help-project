import json

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from evals import run
from evals.run import extraction_mismatches


def test_marked_synonym_and_string_id_required():
    label = {"order_id": "0007", "request_type": "维修", "expected_solution": ["维修台灯", "修理台灯"]}
    actual = {"order_id": "0007", "request_type": "维修", "expected_solution": "修理台灯"}
    assert extraction_mismatches(label, actual) == []
    assert extraction_mismatches(label, {**actual, "order_id": 7}) == ["order_id"]
    assert extraction_mismatches(label, {**actual, "expected_solution": "退款"}) == ["expected_solution"]


def test_missing_key_differs_from_null():
    label = {"order_id": None, "request_type": None, "expected_solution": [None]}
    assert extraction_mismatches(label, {"order_id": None, "request_type": None}) == ["expected_solution"]


@pytest.mark.parametrize(("kind", "payload"), [
    ("extract", "{"),
    ("extract", "null"),
    ("chat", "event: delta\ndata: {\n\nevent: done\ndata: {}\n\n"),
    ("chat", 'event: delta\ndata: {"text":"hello"}\n\nevent: done\ndata: {\n\n'),
])
async def test_invalid_success_response_fails_one_case_and_continues(
    kind, payload, tmp_path, monkeypatch, capsys
):
    valid = {"order_id": None, "request_type": None, "expected_solution": None}
    case = {**valid, "expected_solution": [None], "kind": "extract", "description": "描述"}
    bad = {**case, "id": "broken", "kind": kind, "message": "问题", "criteria": "判据"}
    good = {**case, "id": "next"}
    (tmp_path / "ch01.jsonl").write_text("\n".join(map(json.dumps, [bad, good])), encoding="utf-8")
    monkeypatch.setattr(run, "__file__", str(tmp_path / "run.py"))
    config = Settings("http://fixture.invalid/v1", "fixture", SecretStr("test"))
    monkeypatch.setattr(run.Settings, "from_env", lambda: config)
    responses = iter([httpx.Response(200, text=payload), httpx.Response(200, json=valid)])
    monkeypatch.setattr(run.httpx, "ASGITransport",
                        lambda app: httpx.MockTransport(lambda request: next(responses)))
    assert await run.main() == 1
    output = capsys.readouterr().out.splitlines()
    assert output[-3].startswith("broken: FAIL ")
    assert output[-2:] == ["next: PASS", "1/2 passed"]
