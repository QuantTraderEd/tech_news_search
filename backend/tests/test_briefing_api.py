"""F1-3 GET /api/v1/briefing: response contract, validation, switches, sync lock and access token."""

from __future__ import annotations

import asyncio
from typing import Any
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.config import get_settings
from app.rag.briefing import BriefingService
from tests.briefing_corpus import BriefingCorpus


def _get(client: TestClient, **params: Any) -> dict[str, Any]:
    response = client.get("/api/v1/briefing", params=params)
    assert response.status_code == 200, response.text
    return response.json()


NO_ISSUES = {
    "date": None,
    "date_from": None,
    "date_to": None,
    "doc_count": 0,
    "eligible_count": 0,
    "truncated": False,
    "summary_enabled": True,
    "issues": [],
}


# ----------------------------------------------------------------------------------------------
# B15: contract and validation
# ----------------------------------------------------------------------------------------------


def test_briefing_response_matches_the_contract(tmp_path: Path) -> None:  # B15
    corpus = BriefingCorpus(tmp_path)
    ids = corpus.issue(0)
    app, _, embedder = corpus.app()
    with TestClient(app) as client:
        body = _get(client)
    issue = body["issues"][0]
    assert body == {
        "status": "ok",
        "period": "daily",
        "date": "2026-12-23",
        "date_from": "2026-12-22",
        "date_to": "2026-12-23",
        "doc_count": 3,
        "eligible_count": 3,
        "truncated": False,
        "summary_enabled": True,
        "issues": [
            {
                "key": issue["key"],
                "rank": 1,
                "title": "문서 제목 고유번호 0000",
                "source_count": 3,
                "doc_count": 3,
                "type_counts": {"twitter": 3},
                "first_date": "2026-12-23",
                "last_date": "2026-12-23",
                "docs": [
                    {
                        "number": k + 1,
                        "id": ids[k],
                        "source_type": "twitter",
                        "source": f"x0_{k}",
                        "source_label": f"x0_{k} label",
                        "published_date": "2026-12-23",
                        "published_at": "2026-12-23T01:02:03+00:00",
                        "title": f"문서 제목 고유번호 {k:04d}",
                        "url": f"https://example.com/{k}",
                        "score": issue["docs"][k]["score"],
                    }
                    for k in range(3)
                ],
            }
        ],
    }
    assert len(issue["key"]) == 12
    assert embedder.calls == 0


def test_briefing_parameters(tmp_path: Path) -> None:  # B15
    corpus = BriefingCorpus(tmp_path)
    for topic in range(8):
        corpus.issue(topic)
    app, _, _ = corpus.app()
    with TestClient(app) as client:
        assert len(_get(client)["issues"]) == 7
        assert len(_get(client, limit=10)["issues"]) == 8
        assert len(_get(client, limit=1)["issues"]) == 1
        weekly = _get(client, period="weekly", date="2026-12-24")
        assert (weekly["period"], weekly["date_from"], weekly["date_to"]) == ("weekly", "2026-12-18", "2026-12-24")
        for bad in ({"period": "monthly"}, {"limit": 0}, {"limit": 11}, {"date": "2026-13-01"}, {"date": "어제"}):
            assert client.get("/api/v1/briefing", params=bad).status_code == 422, bad
        # Accepted by strptime although they are not padded, or have no six earlier days.
        assert _get(client, date="2026-12-3")["date"] == "2026-12-03"
        first_day = _get(client, period="weekly", date="0001-01-01")
        assert (first_day["status"], first_day["date_from"]) == ("empty", "0001-01-01")
        assert _get(client, date="9999-12-31")["status"] == "empty"
        assert _get(client, date="")["date"] == "2026-12-23"


# ----------------------------------------------------------------------------------------------
# B16-B18: switches, sync lock, cache unavailable, access token
# ----------------------------------------------------------------------------------------------


def test_disabled_and_syncing_never_touch_the_vector_cache(tmp_path: Path) -> None:  # B16
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    app, cache, _ = corpus.app(briefing_enabled=False)
    with TestClient(app) as client:
        assert _get(client) == {"status": "disabled", "period": "daily", **NO_ISSUES}
    assert cache.get_index_calls == 0

    app, cache, _ = corpus.app()
    with TestClient(app) as client:
        asyncio.run(app.state.sync_lock.acquire())
        assert _get(client, period="weekly") == {"status": "unavailable", "period": "weekly", **NO_ISSUES}
        assert cache.get_index_calls == 0
        app.state.sync_lock.release()
        assert _get(client)["status"] == "ok"


def test_unavailable_without_an_index_or_a_vector_cache(tmp_path: Path) -> None:  # B16
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    app, _, _ = corpus.app(force_none=True)
    with TestClient(app) as client:
        assert _get(client)["status"] == "unavailable"

    class _RagDouble:
        def invalidate_cache(self) -> None: ...

    app = create_app(settings=corpus.settings, rag_service=_RagDouble())  # type: ignore[arg-type]
    assert app.state.briefing_service is None
    with TestClient(app) as client:
        assert _get(client) == {"status": "unavailable", "period": "daily", **NO_ISSUES}


def test_app_shares_the_rag_vector_cache(tmp_path: Path) -> None:  # B16
    corpus = BriefingCorpus(tmp_path)
    app = create_app(settings=corpus.settings)
    service = app.state.briefing_service
    assert isinstance(service, BriefingService)
    assert service._cache is app.state.rag_service.retriever.vector_cache


def test_summary_switch_only_changes_the_flag(tmp_path: Path) -> None:  # B17
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    app, _, _ = corpus.app(briefing_summary_enabled=False)
    with TestClient(app) as client:
        body = _get(client)
    assert (body["status"], body["summary_enabled"], len(body["issues"])) == ("ok", False, 1)


def test_briefing_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:  # B16, B17
    for name in ("BRIEFING_ENABLED", "BRIEFING_SUMMARY_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    assert (get_settings().briefing_enabled, get_settings().briefing_summary_enabled) == (True, True)
    monkeypatch.setenv("BRIEFING_ENABLED", "off")
    assert (get_settings().briefing_enabled, get_settings().briefing_summary_enabled) == (False, True)
    monkeypatch.setenv("BRIEFING_ENABLED", "")
    monkeypatch.setenv("BRIEFING_SUMMARY_ENABLED", "false")
    assert (get_settings().briefing_enabled, get_settings().briefing_summary_enabled) == (True, False)
    monkeypatch.setenv("BRIEFING_SUMMARY_ENABLED", "maybe")
    with pytest.raises(ValueError, match="BRIEFING_SUMMARY_ENABLED"):
        get_settings()


def test_access_token_is_required_when_configured(tmp_path: Path) -> None:  # B18
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    app, cache, embedder = corpus.app(app_access_token="secret")
    with TestClient(app) as client:
        assert client.get("/api/v1/briefing").status_code == 401
        assert cache.get_index_calls == 0
        ok = client.get("/api/v1/briefing", headers={"X-Access-Token": "secret"})
        assert (ok.status_code, ok.json()["status"]) == (200, "ok")
    assert embedder.calls == 0
