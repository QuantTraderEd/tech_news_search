"""F2-1 GET /api/v1/contents/{id}/similar: selection rule, statuses, cache isolation (no embedding API call).

Vectors are written as raw float16 blobs (no normalization), so with the reference vector e1 = (1, 0, 0, 0) a
candidate's score is exactly its first component as float16. 0.8499 and 0.85 are not representable in float16 (both
round to 0.85009765625), so the threshold boundary uses the neighbouring float16 values 0.849609375 / 0.85009765625
and an exact-equality case with SIMILAR_MIN_SCORE set to a representable score.
"""

from __future__ import annotations

import math
import sqlite3
from typing import Any
from pathlib import Path
from datetime import date, timedelta
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.config import Settings, get_settings
from app.rag.service import RagService
from app.rag.similar import MIN_REF_CHARS, text_chars, find_similar
from app.db.connection import init_db, db_session
from app.rag.retriever import HybridRetriever
from app.rag.vector_cache import VectorIndexCache

REF_DATE = date(2026, 12, 9)
LONG_TEXT = "삼성전자가 미국 데이터센터 냉각 업체를 인수한다는 소식이 전해졌다. 인수 금액은 약 19조원이다."


class _NoEmbedder:
    """Embedder double: any embedding call is a test failure (the endpoint must use stored vectors only)."""

    def __init__(self) -> None:
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    def embed_query(self, _text: str) -> np.ndarray:
        self.calls += 1
        raise AssertionError("similar contents must not call the embedding API")

    def embed_documents(self, *_args: Any, **_kwargs: Any) -> Any:
        self.calls += 1
        raise AssertionError("similar contents must not call the embedding API")


class _CountingCache(VectorIndexCache):
    def __init__(self, *args: Any, force_none: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.get_index_calls = 0
        self.force_none = force_none

    def get_index(self):  # type: ignore[override]
        self.get_index_calls += 1
        if self.force_none:
            return None
        return super().get_index()


class _Corpus:
    """Temporary DB with hand-made 4-dim float16 vectors."""

    def __init__(self, tmp_path: Path, **settings_patch: Any) -> None:
        self.db_path = tmp_path / "similar.db"
        self.settings: Settings = replace(
            get_settings(),
            storage_mode="local",
            db_path=self.db_path,
            gemini_api_key=None,
            gemini_fallback_config_path=None,
            gemini_embedding_dim=4,
            mcp_local_data_dir=tmp_path / "mcp",
            telegram_local_data_dir=tmp_path / "telegram",
            **settings_patch,
        )
        init_db(self.db_path, settings=self.settings)
        self._n = 0

    def add(
        self,
        vector: list[float] | None,
        *,
        source_type: str = "news",
        source: str = "etnews",
        title: str | None = None,
        text: str = LONG_TEXT,
        days: int = 0,
        published_date: str | None = None,
    ) -> int:
        self._n += 1
        n = self._n
        pub = published_date if published_date is not None else (REF_DATE + timedelta(days=days)).isoformat()
        row = {
            "canonical_url": f"https://example.com/{n}",
            "url": f"https://example.com/{n}",
            "external_id": str(n),
            "source_type": source_type,
            "source": source,
            "source_label": f"{source} label",
            "source_group": "",
            "categories": "[]",
            "author": "",
            "published_date": pub,
            "published_at": f"{pub}T01:02:03+00:00",
            "title": title if title is not None else f"문서 {n} 제목입니다 고유번호 {n:04d}",
            "summary": None,
            "clean_content": text,
            "original_text": "",
            "image_urls": "[]",
            "metadata": "{}",
            "collected_ymd": pub.replace("-", "")[:8],
            "created_at": "2026-12-16T00:00:00Z",
            "updated_at": "2026-12-16T00:00:00Z",
        }
        with db_session(self.db_path, settings=self.settings, commit=True) as conn:
            cid = int(
                conn.execute(
                    f"INSERT INTO contents ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
                    list(row.values()),
                ).lastrowid
            )
            if vector is not None:
                blob = np.asarray(vector, dtype=np.float16).tobytes()
                conn.execute(
                    "INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at)"
                    " VALUES (?, 'test-model', ?, 'h', ?, '2026-12-16T00:00:00Z')",
                    (cid, len(vector), blob),
                )
        return cid

    def ref(self, **kwargs: Any) -> int:
        return self.add([1.0, 0.0, 0.0, 0.0], **kwargs)

    def cand(self, score: float, axis: int = 1, **kwargs: Any) -> int:
        """Candidate whose score against the reference is float16(score)."""
        vec = [0.0, 0.0, 0.0, 0.0]
        vec[0] = score
        vec[axis] = math.sqrt(max(0.0, 1.0 - score * score))
        return self.add(vec, **kwargs)

    def client(self, *, force_none: bool = False, **settings_patch: Any) -> tuple[TestClient, _CountingCache, _NoEmbedder]:
        cfg = replace(self.settings, **settings_patch) if settings_patch else self.settings
        cache = _CountingCache(cfg.db_path, chunks_enabled=cfg.rag_chunks_enabled, force_none=force_none)
        embedder = _NoEmbedder()
        retriever = HybridRetriever(settings=cfg, embedder=embedder, vector_cache=cache)  # type: ignore[arg-type]
        rag = RagService(settings=cfg, retriever=retriever, embedder=embedder)  # type: ignore[arg-type]
        app = create_app(settings=cfg, embedder=embedder, rag_service=rag)  # type: ignore[arg-type]
        return TestClient(app), cache, embedder


def _similar(client: TestClient, content_id: int, **params: Any) -> dict[str, Any]:
    response = client.get(f"/api/v1/contents/{content_id}/similar", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _ids(body: dict[str, Any]) -> list[int]:
    return [item["id"] for item in body["items"]]


# ----------------------------------------------------------------------------------------------
# 1-4: not found, limit validation, too short, no embedding
# ----------------------------------------------------------------------------------------------


def test_unknown_content_is_404_with_detail_message(tmp_path: Path) -> None:  # 7.1-1
    corpus = _Corpus(tmp_path)
    corpus.ref()
    client, _, embedder = corpus.client()
    with client:
        response = client.get("/api/v1/contents/999/similar")
    assert response.status_code == 404
    assert response.json() == {"detail": "Content 999 not found."}
    assert embedder.calls == 0


def test_limit_is_validated_and_defaults_to_six(tmp_path: Path) -> None:  # 7.1-2
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    sources = ("news", "twitter", "telegram")
    for i in range(10):  # 10 distinct sources, cosines 0.90 .. 0.99 spread over 3 axes (no near-duplicates)
        corpus.cand(0.90 + 0.01 * i, axis=1 + i % 3, source_type=sources[i % 3], source=f"src{i}", days=i * 5)
    client, _, _ = corpus.client()
    with client:
        assert client.get(f"/api/v1/contents/{ref}/similar", params={"limit": 0}).status_code == 422
        assert client.get(f"/api/v1/contents/{ref}/similar", params={"limit": 11}).status_code == 422
        default = _similar(client, ref)
        assert default["status"] == "ok"
        assert len(default["items"]) == 6
        assert len(_similar(client, ref, limit=10)["items"]) <= 10


def test_text_chars_strips_urls_domains_and_mentions() -> None:  # 7.1-3 (helper)
    assert text_chars(None) == 0
    assert text_chars("  a   b  ") == 3
    assert text_chars("https://t.co/abc @SemiAnalysis_ www.example.com/x example.com/path t.co/q") == 0
    assert text_chars("메모리 폭등 https://x.com/a 마감") == len("메모리 폭등 마감")


def test_too_short_reference_gate(tmp_path: Path) -> None:  # 7.1-3
    corpus = _Corpus(tmp_path)
    short = corpus.ref(text="가" * (MIN_REF_CHARS - 1), source="a")
    exact = corpus.ref(text="가" * MIN_REF_CHARS, source="b")
    noisy = corpus.ref(text="@SemiAnalysis_ https://t.co/abcdefghijklmnop https://x.com/some/very/long/path 짧은 말", source="c")
    corpus.cand(0.95, source="other")
    client, cache, embedder = corpus.client()
    with client:
        assert _similar(client, short) == {"content_id": short, "status": "too_short", "items": []}
        assert cache.get_index_calls == 0  # gate runs before the cache
        assert _similar(client, noisy)["status"] == "too_short"
        assert _similar(client, exact)["status"] == "ok"
    assert embedder.calls == 0


def test_reference_without_embedding_is_no_embedding_and_never_embeds(tmp_path: Path) -> None:  # 7.1-4
    corpus = _Corpus(tmp_path)
    ref = corpus.add(None)
    corpus.cand(0.95, source="other")
    client, cache, embedder = corpus.client()
    with client:
        assert _similar(client, ref) == {"content_id": ref, "status": "no_embedding", "items": []}
    assert embedder.calls == 0
    assert cache.get_index_calls == 1


# ----------------------------------------------------------------------------------------------
# 5-11: selection rule
# ----------------------------------------------------------------------------------------------


def test_min_score_boundary_and_setting(tmp_path: Path) -> None:  # 7.1-5
    below = float(np.float16(0.849609375))  # largest float16 below 0.85
    above = float(np.float16(0.85009765625))  # smallest float16 above 0.85 (0.85 itself rounds here)
    assert below < 0.85 < above
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    c_below = corpus.cand(below, axis=1, source="s1")
    c_above = corpus.cand(above, axis=2, source="s2", source_type="twitter")
    c_089 = corpus.cand(0.89, axis=3, source="s3", source_type="telegram")
    c_0875 = corpus.cand(0.875, axis=1, source="s4", source_type="telegram", days=10)  # 0.875 is exact in float16

    client, _, _ = corpus.client()
    with client:
        ids = _ids(_similar(client, ref))
    assert c_below not in ids
    assert c_above in ids and c_089 in ids and c_0875 in ids

    client, _, _ = corpus.client(similar_min_score=0.9)
    with client:
        assert _ids(_similar(client, ref)) == []  # 0.89 and below are gone

    client, _, _ = corpus.client(similar_min_score=0.875)
    with client:
        ids = _ids(_similar(client, ref))
    assert c_0875 in ids  # score == threshold is shown (>=)
    assert c_above not in ids


def test_date_window_is_plus_minus_60_days_inclusive(tmp_path: Path) -> None:  # 7.1-6
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    inside_before = corpus.cand(0.95, axis=1, source="a", days=-60)
    inside_after = corpus.cand(0.95, axis=2, source="b", days=60, source_type="twitter")
    outside_before = corpus.cand(0.99, axis=3, source="c", days=-61, source_type="telegram")
    outside_after = corpus.cand(0.99, axis=1, source="d", days=61, source_type="telegram")
    client, _, _ = corpus.client()
    with client:
        ids = _ids(_similar(client, ref))
    assert set(ids) == {inside_before, inside_after}
    assert outside_before not in ids and outside_after not in ids


def test_cross_source_excludes_same_type_and_source_only(tmp_path: Path) -> None:  # 7.1-7
    corpus = _Corpus(tmp_path)
    ref = corpus.ref(source_type="twitter", source="wallstengine")
    same = corpus.cand(0.99, axis=1, source_type="twitter", source="wallstengine", days=5)
    same_name_other_type = corpus.cand(0.95, axis=2, source_type="telegram", source="wallstengine", days=10)
    other = corpus.cand(0.93, axis=3, source_type="twitter", source="zerohedge", days=15)
    client, _, _ = corpus.client()
    with client:
        default = _ids(_similar(client, ref))
        explicit = _ids(_similar(client, ref, cross_source="true"))
        off = _ids(_similar(client, ref, cross_source="false"))
    assert default == explicit == [same_name_other_type, other]
    assert off == [same, same_name_other_type, other]
    assert ref not in off


def test_short_candidates_are_dropped(tmp_path: Path) -> None:  # 7.1-8
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    short = corpus.cand(0.97, axis=1, source="a", text="가" * 19)
    exact = corpus.cand(0.95, axis=2, source="b", text="가" * 20, source_type="twitter")
    noisy = corpus.cand(0.93, axis=3, source="c", text="Elon rn https://t.co/xyz", source_type="telegram")
    client, _, _ = corpus.client()
    with client:
        ids = _ids(_similar(client, ref))
    assert ids == [exact]
    assert short not in ids and noisy not in ids


def test_verbatim_repost_of_reference_is_dropped(tmp_path: Path) -> None:  # 7.1-9
    title = "코어위브 $4.3B 담보대출에 $8.0B 몰려"
    corpus = _Corpus(tmp_path)
    ref = corpus.ref(source_type="telegram", source="d_ticker", title=title)
    repost = corpus.cand(0.927, axis=1, source_type="telegram", source="badonions", title=f"🔥 {title}", days=0)
    three_days = corpus.cand(0.95, axis=2, source_type="telegram", source="s3", title=title, days=3)
    low_cosine = corpus.cand(0.89, axis=3, source_type="twitter", source="s4", title=title, days=1)
    other_title = corpus.cand(0.96, axis=1, source_type="news", source="s5", days=1)
    client, _, _ = corpus.client()
    with client:
        ids = _ids(_similar(client, ref))
    assert repost not in ids
    assert set(ids) == {three_days, low_cosine, other_title}


def test_near_duplicate_candidates_are_dropped_without_refill(tmp_path: Path) -> None:  # 7.1-10
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    # a: (0.91, 0.4146, 0, 0); b: (0.90, p, q, 0) with a.b = 0.95 (>= 0.94), published one day apart.
    sa = math.sqrt(1 - 0.91**2)
    p = (0.95 - 0.91 * 0.90) / sa
    q = math.sqrt(1 - 0.90**2 - p**2)
    a = corpus.add([0.91, sa, 0.0, 0.0], source_type="twitter", source="a", days=0)
    b = corpus.add([0.90, p, q, 0.0], source_type="telegram", source="b", days=1)
    # Four more distinct candidates (pairwise cosine well below 0.94).
    others = [
        corpus.add([0.89, 0.0, 0.0, math.sqrt(1 - 0.89**2)], source_type="news", source="c", days=0),
        corpus.add([0.88, 0.0, math.sqrt(1 - 0.88**2), 0.0], source_type="telegram", source="d", days=20),
        corpus.add([0.87, -math.sqrt(1 - 0.87**2), 0.0, 0.0], source_type="news", source="e", days=-20),
        corpus.add([0.86, 0.0, -math.sqrt(1 - 0.86**2), 0.0], source_type="twitter", source="f", days=-40),
    ]
    client, _, _ = corpus.client()
    with client:
        body = _similar(client, ref)
    ids = _ids(body)
    assert b not in ids
    assert ids == [a, *others]
    assert len(ids) == 5  # the 6th slot is not refilled from below


def test_source_type_cap_and_fill_plan_example_3(tmp_path: Path) -> None:  # 7.1-11
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    # X 0.93, 0.92, 0.91, 0.90, 0.89 and Telegram 0.86, all distinct sources and >2 days apart (no dedup).
    x = [corpus.cand(s, axis=1 + i % 3, source_type="twitter", source=f"x{i}", days=3 * (i + 1))
         for i, s in enumerate((0.93, 0.92, 0.91, 0.90, 0.89))]
    tg = corpus.cand(0.86, axis=3, source_type="telegram", source="tg", days=-30)
    client, _, _ = corpus.client()
    with client:
        capped = _similar(client, ref, limit=4)
    assert _ids(capped) == [x[0], x[1], x[2], tg]
    assert [item["score"] for item in capped["items"]] == sorted((item["score"] for item in capped["items"]), reverse=True)


# ----------------------------------------------------------------------------------------------
# 12-15: switches, sync lock, unusable cache, schema
# ----------------------------------------------------------------------------------------------


def test_disabled_switch_never_touches_the_cache(tmp_path: Path) -> None:  # 7.1-12
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    corpus.cand(0.95, source="other")
    client, cache, embedder = corpus.client(similar_contents_enabled=False)
    with client:
        assert _similar(client, ref) == {"content_id": ref, "status": "disabled", "items": []}
    assert cache.get_index_calls == 0
    assert embedder.calls == 0


def test_running_sync_answers_unavailable_without_cache(tmp_path: Path) -> None:  # 7.1-13
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    corpus.cand(0.95, source="other")
    client, cache, _ = corpus.client()

    class _HeldLock:
        def locked(self) -> bool:
            return True

    with client:
        client.app.state.sync_lock = _HeldLock()  # type: ignore[attr-defined]
        assert _similar(client, ref) == {"content_id": ref, "status": "unavailable", "items": []}
    assert cache.get_index_calls == 0


def test_unusable_cache_answers_unavailable(tmp_path: Path) -> None:  # 7.1-14
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    corpus.cand(0.95, source="other")
    client, cache, _ = corpus.client(force_none=True)
    with client:
        assert _similar(client, ref) == {"content_id": ref, "status": "unavailable", "items": []}
    assert cache.get_index_calls == 1

    # A RAG service double without a retriever (older test doubles) is unavailable, not a 500.
    class _NoRetrieverRag:
        def invalidate_cache(self) -> None:
            pass

    app = create_app(settings=corpus.settings, embedder=_NoEmbedder(), rag_service=_NoRetrieverRag())  # type: ignore[arg-type]
    with TestClient(app) as bare:
        assert _similar(bare, ref)["status"] == "unavailable"


def test_response_items_fields_and_score_order(tmp_path: Path) -> None:  # 7.1-15
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    tg = corpus.cand(0.875, axis=1, source_type="telegram", source="d_ticker", days=-4)
    x = corpus.cand(0.9375, axis=2, source_type="twitter", source="wallstengine", days=-5)
    client, _, _ = corpus.client()
    with client:
        body = _similar(client, ref)
    assert set(body) == {"content_id", "status", "items"}
    assert body["content_id"] == ref and body["status"] == "ok"
    assert _ids(body) == [x, tg]
    first = body["items"][0]
    assert set(first) == {
        "id", "source_type", "source", "source_label", "published_date", "published_at", "title", "url", "score",
    }
    assert first["source_type"] == "twitter" and first["source"] == "wallstengine"
    assert first["source_label"] == "wallstengine label"
    assert first["published_date"] == (REF_DATE - timedelta(days=5)).isoformat()
    assert first["published_at"].startswith(first["published_date"])
    assert first["url"].startswith("https://example.com/")
    assert first["score"] == 0.9375 and body["items"][1]["score"] == 0.875


def test_find_similar_reads_one_index_snapshot_and_unparseable_date_shows_nothing(tmp_path: Path) -> None:
    """Extra: get_index() is called once per request; a reference without an ISO date builds no window."""
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    odd = corpus.ref(published_date="unknown", source="odd")
    corpus.cand(0.95, source="other")
    cache = _CountingCache(corpus.db_path)
    result = find_similar(cache, corpus.db_path, corpus.settings, ref, limit=6, cross_source=True)
    assert result is not None and result.status == "ok" and len(result.items) == 1
    assert cache.get_index_calls == 1
    odd_result = find_similar(cache, corpus.db_path, corpus.settings, odd, limit=6, cross_source=True)
    assert odd_result is not None and (odd_result.status, odd_result.items) == ("ok", [])
    assert find_similar(cache, corpus.db_path, corpus.settings, 12345, limit=6, cross_source=True) is None


def test_similar_endpoint_requires_app_token_when_configured(tmp_path: Path) -> None:
    """Extra: same verify_app_access as the detail endpoint."""
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    client, _, _ = corpus.client(app_access_token="secret")
    with client:
        assert client.get(f"/api/v1/contents/{ref}/similar").status_code == 401
        ok = client.get(f"/api/v1/contents/{ref}/similar", headers={"X-Access-Token": "secret"})
        assert ok.status_code == 200


def test_settings_parse_similar_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Extra: SIMILAR_CONTENTS_ENABLED / SIMILAR_MIN_SCORE parsing and range."""
    monkeypatch.delenv("SIMILAR_CONTENTS_ENABLED", raising=False)
    monkeypatch.delenv("SIMILAR_MIN_SCORE", raising=False)
    cfg = get_settings()
    assert cfg.similar_contents_enabled is True and cfg.similar_min_score == 0.85
    monkeypatch.setenv("SIMILAR_CONTENTS_ENABLED", "false")
    monkeypatch.setenv("SIMILAR_MIN_SCORE", "0.88")
    cfg = get_settings()
    assert cfg.similar_contents_enabled is False and cfg.similar_min_score == 0.88
    monkeypatch.setenv("SIMILAR_MIN_SCORE", "1.0")
    with pytest.raises(ValueError):
        get_settings()


def test_similar_never_writes_the_database(tmp_path: Path) -> None:
    """Extra: the endpoint only reads (data_version of an observer connection does not move)."""
    corpus = _Corpus(tmp_path)
    ref = corpus.ref()
    corpus.cand(0.95, source="other")
    observer = sqlite3.connect(corpus.db_path)
    before = observer.execute("PRAGMA data_version").fetchone()[0]
    cache = VectorIndexCache(corpus.db_path)
    for _ in range(3):
        find_similar(cache, corpus.db_path, corpus.settings, ref, limit=6, cross_source=True)
    assert observer.execute("PRAGMA data_version").fetchone()[0] == before
    observer.close()
    cache.close()
