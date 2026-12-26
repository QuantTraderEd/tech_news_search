"""F1-2 RAG subject comparison over HTTP: the `compare` request field and the `comparison` echo. No Gemini call.

Plan: doc/plans/DEV_PLAN_F1_2_PHASE1_SUBJECT_COMPARE_20261225.md, Task 6.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.rag.compare import COMPARE_RULES
from app.rag.service import _SYSTEM_INSTRUCTION
from app.rag.embedder import GeminiEmbedder
from tests.test_rag_compare import WIDE, WIDE_A, WIDE_B, WIDE_JOINT, Q, Scripted, _rag
from tests.test_rag_followup_api import PLAIN_JSON_KEYS, _app, _sse, _drop_elapsed

URL = "/api/v1/rag/ask"
CMP_Q = "DRAM vs GPQA"
BASE = {"question": CMP_Q, "top_k": 6}
CONV = {"conversation": {"turns": []}}


def test_http_compare_json_and_sse(tmp_path: Path) -> None:
    app, prompts, _ = _app(tmp_path)
    client = TestClient(app)
    body = client.post(URL, json={**BASE, "compare": {}}).json()
    assert set(body) == PLAIN_JSON_KEYS | {"comparison"}
    comparison = body["comparison"]
    assert set(comparison) == {"applied", "kind", "reason", "groups"}
    assert (comparison["applied"], comparison["kind"], comparison["reason"]) == (True, "subject", "vs_connector")
    assert [group["key"] for group in comparison["groups"]] == ["A", "B", "joint"]
    assert all(set(group) == {"key", "name", "query", "ref_indices", "found"} for group in comparison["groups"])
    assert prompts[-1][0] == _SYSTEM_INSTRUCTION + COMPARE_RULES
    name, data = _sse(client.post(URL, json={**BASE, **CONV, "compare": {}, "stream": True}).text)[0]
    assert name == "references" and list(data)[-2:] == ["conversation", "comparison"]
    assert data["comparison"] == comparison  # 같은 DB, 같은 질문
    both = client.post(URL, json={**BASE, **CONV, "compare": {}}).json()
    assert set(both) == PLAIN_JSON_KEYS | {"conversation", "suggested_questions", "comparison"}


def test_http_compare_returns_more_documents_than_top_k(tmp_path: Path) -> None:
    rag, _ = _rag(tmp_path, Scripted(WIDE))
    app = create_app(settings=rag.settings, embedder=GeminiEmbedder(settings=rag.settings), rag_service=rag)
    client = TestClient(app)
    payload = {"question": Q, "top_k": 12, "compare": {}}
    body = client.post(URL, json=payload).json()
    name, data = _sse(client.post(URL, json={**payload, "stream": True}).text)[0]
    assert name == "references"
    for result in (body, data):
        assert [ref["ref_index"] for ref in result["references"]] == list(range(1, 17))
        assert [ref["id"] for ref in result["references"]] == WIDE_A[:4] + WIDE_B[:4] + WIDE_JOINT[:8]
        assert [len(group["ref_indices"]) for group in result["comparison"]["groups"]] == [4, 4, 8]


def test_http_no_documents_keeps_the_echo(tmp_path: Path) -> None:
    app, prompts, _ = _app(tmp_path)
    client = TestClient(app)
    empty = {**BASE, "date_from": "2030-01-01", "compare": {}}  # 필터 안에 글이 없다
    for extra in ({}, CONV):
        body = client.post(URL, json={**empty, **extra}).json()
        assert body["references"] == [] and body["comparison"]["applied"] is True
        assert [(g["ref_indices"], g["found"]) for g in body["comparison"]["groups"]] == [([], 0)] * 3
        name, data = _sse(client.post(URL, json={**empty, **extra, "stream": True}).text)[0]
        assert name == "references" and data["references"] == [] and data["comparison"] == body["comparison"]
    assert prompts == []


def test_http_without_compare_is_unchanged(tmp_path: Path) -> None:
    client = TestClient(_app(tmp_path)[0])
    plain = client.post(URL, json=BASE).json()
    assert set(plain) == PLAIN_JSON_KEYS
    assert _drop_elapsed(client.post(URL, json={**BASE, "compare": None}).json()) == _drop_elapsed(plain)
    assert set(client.post(URL, json={**BASE, **CONV}).json()) == PLAIN_JSON_KEYS | {"conversation", "suggested_questions"}
    assert "comparison" not in _sse(client.post(URL, json={**BASE, "stream": True}).text)[0][1]


def test_http_compare_not_applied_echo(tmp_path: Path) -> None:
    app, prompts, _ = _app(tmp_path)
    client = TestClient(app)
    client.post(URL, json={"question": "DRAM 가격 추이 및 분석"})
    body = client.post(URL, json={"question": "DRAM 가격 추이 및 분석", "compare": {}}).json()
    assert body["comparison"] == {"applied": False, "kind": None, "reason": "no_cue", "groups": []}
    assert prompts[0] == prompts[1]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("bad", ["on", 1, True, []])
def test_http_compare_wrong_type_is_422(tmp_path: Path, bad, stream: bool) -> None:
    app, prompts, _ = _app(tmp_path)
    assert TestClient(app).post(URL, json={**BASE, "compare": bad, "stream": stream}).status_code == 422
    assert prompts == []  # 스트림을 열기 전에 거절한다


def test_http_compare_unknown_keys_are_ignored(tmp_path: Path) -> None:
    client = TestClient(_app(tmp_path)[0])
    extra = {"period_b": {"date_from": "2026-11-01", "date_to": "2026-11-30"}, "x": 1}  # 2단계 필드를 보낸 클라이언트
    res = client.post(URL, json={**BASE, "compare": extra})
    assert res.status_code == 200 and res.json()["comparison"]["kind"] == "subject"


def test_http_compare_disabled(tmp_path: Path) -> None:
    app, prompts, _ = _app(tmp_path, rag_compare_enabled=False)
    client = TestClient(app)
    assert set(client.post(URL, json={**BASE, "compare": {}}).json()) == PLAIN_JSON_KEYS
    assert "comparison" not in _sse(client.post(URL, json={**BASE, "compare": {}, "stream": True}).text)[0][1]
    assert all(system == _SYSTEM_INSTRUCTION for system, _ in prompts)
