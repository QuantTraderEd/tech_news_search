"""I1-2 recency decay + I1-3 near-duplicate suppression in HybridRetriever re-ranking."""

from __future__ import annotations

import sqlite3
from typing import Any
from pathlib import Path
from datetime import date, tzinfo, datetime, timezone, timedelta
from dataclasses import replace

import numpy as np
import pytest

import app.rag.retriever as retriever_module
from app.config import Settings, get_settings
from app.rag.embedder import pack_embedding
from app.db.connection import init_db, db_session
from app.rag.retriever import (
    HybridRetriever,
    select_diverse,
    normalize_title,
    recency_factors,
    strip_time_phrases,
    extract_rag_keywords,
    detect_recency_intent,
)
from app.search.repository import SearchFilters

DIM = 8
TODAY = date(2026, 12, 9)


class _FixedEmbedder:
    def __init__(self, vector: np.ndarray, *, configured: bool = True) -> None:
        self.vector = np.asarray(vector, dtype=np.float32)
        self.configured = configured

    def is_configured(self) -> bool:
        return self.configured

    def embed_query(self, _question: str) -> np.ndarray:
        return self.vector


def _unit(values: list[float]) -> np.ndarray:
    v = np.asarray(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def _blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    v = (1.0 - t) * a + t * b
    return (v / np.linalg.norm(v)).astype(np.float32)


def _settings(db_path: Path, **overrides: Any) -> Settings:
    return replace(
        get_settings(),
        storage_mode="local",
        db_path=db_path,
        gemini_api_key=None,
        gemini_fallback_config_path=None,
        gemini_embedding_dim=DIM,
        rag_recency_enabled=True,
        rag_recency_half_life_days=14.0,
        rag_recency_weight=0.4,
        rag_dedup_enabled=True,
        rag_dedup_similarity=0.94,
        rag_dedup_window_days=2,
        rag_dedup_title_similarity=0.90,
        **overrides,
    )


def _insert(conn: sqlite3.Connection, n: int, *, published: str, title: str, body: str, source: str = "thelec",
            vector: np.ndarray | None = None) -> int:
    cur = conn.execute(
        """
        INSERT INTO contents (
            canonical_url, url, external_id, source_type, source, source_label, source_group, categories,
            author, published_date, published_at, title, summary, clean_content, original_text, image_urls,
            metadata, collected_ymd, created_at, updated_at
        ) VALUES (?, ?, ?, 'news', ?, ?, 'media', '[]', '', ?, ?, ?, NULL, ?, '', '[]', '{}', '20261209',
                  '2026-12-09T00:00:00Z', '2026-12-09T00:00:00Z')
        """,
        (f"https://example.com/{n}", f"https://example.com/{n}", str(n), source, source, published, published,
         title, body),
    )
    doc_id = int(cur.lastrowid)
    if vector is not None:
        conn.execute(
            """
            INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at)
            VALUES (?, 'test-model', ?, 'h', ?, '2026-12-09T00:00:00Z')
            """,
            (doc_id, int(vector.size), pack_embedding(vector)),
        )
    return doc_id


# Topic axes: 0 = HBM pricing (query), 1..7 = unrelated directions used to spread documents apart.
_AXES = [_unit([1.0 if i == k else 0.0 for i in range(DIM)]) for k in range(DIM)]
_QUERY = _AXES[0]


def _seed_recency_db(tmp_path: Path, **overrides: Any) -> tuple[Settings, dict[str, int]]:
    """Old docs are slightly more similar to the query than new ones; every doc is distinct (no near-dups).

    Their text never contains the question keywords, so the order is purely the vector ranking.
    """
    cfg = _settings(tmp_path / "recency.db", **overrides)
    init_db(cfg.db_path, settings=cfg)
    ids: dict[str, int] = {}
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for k, (label, published, t) in enumerate(
            [
                ("old_a", "2026-03-02", 0.20),
                ("old_b", "2026-04-11", 0.24),
                ("old_c", "2026-05-20", 0.28),
                ("new_a", "2026-12-07", 0.32),
                ("new_b", "2026-12-05", 0.36),
                ("new_c", "2026-12-01", 0.40),
            ]
        ):
            vec = _blend(_QUERY, _AXES[k + 1], t)
            ids[label] = _insert(conn, k, published=published, title=f"메모리 업황 {label}",
                                 body=f"메모리 업황 {label}", vector=vec)
        # A fresh FTS-only hit (no embedding): it only shares the generic keyword "가격".
        ids["fts_only"] = _insert(conn, 99, published="2026-12-08", title="음료 가격 인상", body="가격 인상 가격")
    return cfg, ids


def _retriever(cfg: Settings, query: np.ndarray = _QUERY, **kwargs: Any) -> HybridRetriever:
    return HybridRetriever(settings=cfg, embedder=_FixedEmbedder(query), today_fn=lambda: TODAY, **kwargs)


# ----------------------------------------------------------------------------------------------
# Time intent detection and keyword handling
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "cue"),
    [
        ("최근 HBM 가격 전망", "최근"),
        ("최근의 HBM 수급", "최근"),
        ("요즘은 엔비디아 실적 반응이 어때", "요즘"),
        ("삼성전자 파운드리 현황", "현황"),
        ("이번 주 반도체 수출", "이번 주"),
        ("지난달 D램 가격", "지난달"),
        ("Latest Anthropic IPO news", "Latest"),
        ("what happened to TSMC this week", "this week"),
        ("12월 HBM 가격", "12월"),
        ("2026년 11월 반도체 수출", "2026년 11월"),
        ("4분기 메모리 업황", "4분기"),
        ("메타 4Q26 실적", "4Q26"),
        ("Q4 2026 guidance", "Q4 2026"),
    ],
)
def test_detect_recency_intent_positive(question: str, cue: str) -> None:
    assert detect_recency_intent(question, today=TODAY) == cue


@pytest.mark.parametrize(
    "question",
    [
        "DRAM 가격 추이 분석",
        "엔비디아 HBM 공급망 동향 알려줘",
        "HBM3E 12단 양산",
        "1개월 수익률",
        "3월 HBM 가격",  # past month
        "10월 수출 동향",  # ended 39 days before TODAY
        "메타 3Q26 실적",  # past quarter
        "2분기 실적",
        "2025년 12월 반도체 수출",
        "2027년 1분기 전망",  # future period
        "MI300X Q3X 비교",
    ],
)
def test_detect_recency_intent_negative(question: str) -> None:
    assert detect_recency_intent(question, today=TODAY) is None


def test_detect_recency_intent_month_without_year_wraps_to_last_year() -> None:
    assert detect_recency_intent("12월 HBM 가격", today=date(2027, 1, 10)) == "12월"
    assert detect_recency_intent("4분기 실적", today=date(2027, 1, 10)) == "4분기"
    assert detect_recency_intent("11월 HBM 가격", today=date(2027, 1, 10)) is None


_SEOUL = timezone(timedelta(hours=9))


def _set_clock(monkeypatch: pytest.MonkeyPatch, utc_iso: str) -> None:
    """Fix the retriever's clock at a UTC instant, on a machine whose local time is Seoul."""
    instant = datetime.fromisoformat(utc_iso)

    class _SeoulMachineClock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:
            # Naive now() is the Korean wall clock: code that reads the local date fails here even on a UTC runner.
            return instant.astimezone(tz) if tz is not None else instant.astimezone(_SEOUL).replace(tzinfo=None)

    monkeypatch.setattr(retriever_module, "datetime", _SeoulMachineClock)


def test_period_cues_read_today_as_the_utc_date(monkeypatch: pytest.MonkeyPatch) -> None:
    # 2027-02-01 00:30 in Seoul is still 2027-01-31 in UTC: "2월" has not started, "1월" is the current month.
    _set_clock(monkeypatch, "2027-01-31T15:30:00+00:00")
    assert detect_recency_intent("2월 메모리 가격") is None
    assert detect_recency_intent("1월 메모리 가격") == "1월"
    # 09:00 in Seoul: the UTC date turns and "2월" becomes the current month.
    _set_clock(monkeypatch, "2027-02-01T00:00:00+00:00")
    assert detect_recency_intent("2월 메모리 가격") == "2월"


def test_retriever_takes_the_utc_date_as_today_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    retriever = HybridRetriever(settings=_settings(tmp_path / "news.db"), embedder=_FixedEmbedder(_QUERY))
    _set_clock(monkeypatch, "2027-01-01T15:30:00+00:00")  # 2027-01-02 00:30 in Seoul
    assert retriever.today_fn() == date(2027, 1, 1)
    _set_clock(monkeypatch, "2027-01-01T23:59:59+00:00")  # 2027-01-02 08:59:59 in Seoul
    assert retriever.today_fn() == date(2027, 1, 1)
    _set_clock(monkeypatch, "2027-01-02T00:00:00+00:00")  # 2027-01-02 09:00:00 in Seoul
    assert retriever.today_fn() == date(2027, 1, 2)


def test_time_cues_are_detected_but_never_become_keywords() -> None:
    for question, expected in [
        ("최신 TSMC 2나노 동향", ["TSMC", "2나노"]),
        ("이번 주 반도체 수출 동향", ["반도체", "수출"]),
        ("지난 달에 HBM 가격", ["HBM", "가격"]),
        ("요즘 현재까지 HBM", ["HBM"]),
        ("latest Anthropic IPO news this week", ["Anthropic", "IPO"]),
    ]:
        assert detect_recency_intent(question, today=TODAY) is not None
        core, _ = extract_rag_keywords(strip_time_phrases(question))
        assert core == expected, question
    # "주가" (stock price) is a topic word, not a time phrase.
    assert extract_rag_keywords(strip_time_phrases("이번 주가 상승 이유"))[0] == ["주가", "상승", "이유"]


# ----------------------------------------------------------------------------------------------
# Pure re-ranking helpers
# ----------------------------------------------------------------------------------------------


def test_recency_factors_anchor_gate_and_bounds() -> None:
    published = {1: date(2026, 12, 1), 2: date(2026, 11, 17), 3: date(2026, 1, 1), 4: None, 5: date(2026, 12, 30)}
    factors = recency_factors(published, half_life_days=14.0, weight=0.4, today=TODAY)
    # Anchor = newest candidate capped at today (doc 5 is "in the future" -> age 0).
    assert factors[5] == pytest.approx(1.0)
    assert factors[1] == pytest.approx(0.6 + 0.4 / (1 + 8 / 14))
    assert factors[2] == pytest.approx(0.6 + 0.4 / (1 + 22 / 14))
    assert factors[5] > factors[1] > factors[2] > factors[3] > 0.6
    assert factors[4] == pytest.approx(0.6)  # unknown date -> floor

    # The anchor follows the pool: a stale pool still prefers its newest doc.
    stale = recency_factors({1: date(2026, 6, 1), 2: date(2026, 5, 1)}, half_life_days=14.0, weight=0.4, today=TODAY)
    assert stale[1] == pytest.approx(1.0) and stale[2] < 0.75

    gated = recency_factors(published, half_life_days=14.0, weight=0.4, today=TODAY, eligible={1, 3})
    assert gated[2] == pytest.approx(0.6) and gated[5] == pytest.approx(0.6)
    assert gated[1] == factors[1]
    assert recency_factors({}, half_life_days=14.0, weight=0.4, today=TODAY) == {}
    assert recency_factors({7: None}, half_life_days=14.0, weight=0.4, today=TODAY) == {7: 1.0}


def test_select_diverse_keeps_order_without_near_duplicates() -> None:
    ranked = [10, 11, 12, 13, 14, 15]
    vectors = {i: _AXES[k] for k, i in enumerate(ranked)}
    published = {i: date(2026, 12, 1) for i in ranked}
    selected, dup_of = select_diverse(ranked, vectors, published, top_k=4, similarity=0.94, window_days=2)
    assert selected == ranked[:4] and dup_of == {}


def test_select_diverse_defers_near_duplicates_within_the_date_window() -> None:
    base = _AXES[1]
    twin = _blend(base, _AXES[2], 0.05)  # cosine ~0.9987 with base
    assert float(base @ twin) > 0.99
    vectors = {1: base, 2: twin, 3: _AXES[3], 4: _AXES[4], 5: _blend(base, _AXES[5], 0.03)}
    published = {1: date(2026, 12, 1), 2: date(2026, 12, 2), 3: date(2026, 12, 1), 4: date(2026, 12, 1),
                 5: date(2026, 9, 1)}

    selected, dup_of = select_diverse([1, 2, 3, 4, 5], vectors, published, top_k=3, similarity=0.94, window_days=2)
    assert selected == [1, 3, 4] and dup_of == {}

    # Doc 5 is as similar but published 3 months apart (recurring template): not a duplicate.
    selected, dup_of = select_diverse([1, 2, 5, 3], vectors, published, top_k=3, similarity=0.94, window_days=2)
    assert selected == [1, 5, 3]

    # Pool exhausted -> deferred near-duplicates fill the remaining slots, in order, flagged.
    selected, dup_of = select_diverse([1, 2, 3], vectors, published, top_k=3, similarity=0.94, window_days=2)
    assert selected == [1, 3, 2] and dup_of == {2: 1}

    # Threshold above the pair's cosine -> no deferral.
    selected, _ = select_diverse([1, 2, 3], vectors, published, top_k=3, similarity=0.9999, window_days=2)
    assert selected == [1, 2, 3]


def test_select_diverse_ignores_docs_without_comparable_vectors_or_dates() -> None:
    base = _AXES[1]
    vectors = {1: base, 2: base.copy(), 4: np.ones(4, dtype=np.float32) / 2.0, 5: base.copy()}
    published = {1: date(2026, 12, 1), 2: date(2026, 12, 1), 3: date(2026, 12, 1), 4: date(2026, 12, 1), 5: None}
    # 3: no vector, 4: other dimension, 5: unknown date -> never deferred; 2: exact duplicate of 1.
    selected, dup_of = select_diverse([1, 2, 3, 4, 5], vectors, published, top_k=4, similarity=0.94, window_days=2)
    assert selected == [1, 3, 4, 5] and dup_of == {}
    assert select_diverse([1, 2], {}, published, top_k=5, similarity=0.94, window_days=2) == ([1, 2], {})
    assert select_diverse([1, 2], vectors, published, top_k=0, similarity=0.94, window_days=2) == ([], {})


def test_select_diverse_same_title_reposts_use_the_lower_cosine_bar() -> None:
    base = _AXES[1]
    repost = _blend(base, _AXES[2], 0.28)  # cosine ~0.93: below 0.94, above the 0.90 same-title bar
    other = _blend(base, _AXES[3], 0.60)  # cosine ~0.55: same (generic analyst-header) title, different report
    assert 0.90 < float(base @ repost) < 0.94 and float(base @ other) < 0.88
    vectors = {1: base, 2: repost, 3: other, 4: _AXES[4], 5: _AXES[5]}
    published = {i: date(2026, 7, 21) for i in vectors}
    scoop = normalize_title("[단독] SK하이닉스의 승부수…인텔 美오하이오 공장 산다")
    assert scoop == normalize_title("💾 [단독] SK하이닉스의 승부수…인텔 美 오하이오 공장 산다")
    titles = {1: "[단독] SK하이닉스의 승부수…인텔 美오하이오 공장 산다",
              2: "💾 [단독] SK하이닉스의 승부수…인텔 美 오하이오 공장 산다",
              3: "[단독] SK하이닉스의 승부수…인텔 美오하이오 공장 산다", 4: None, 5: "속보"}
    kwargs: dict[str, Any] = {"top_k": 3, "similarity": 0.94, "window_days": 2}

    assert select_diverse([1, 2, 3, 4, 5], vectors, published, **kwargs) == ([1, 2, 3], {})  # no titles given
    selected, _ = select_diverse([1, 2, 3, 4, 5], vectors, published, titles=titles, title_similarity=0.90, **kwargs)
    assert selected == [1, 3, 4]  # the repost is deferred, the low-cosine same-title doc is kept
    selected, _ = select_diverse([1, 2, 3, 4, 5], vectors, published, titles=titles, title_similarity=1.0, **kwargs)
    assert selected == [1, 2, 3]  # 1.0 disables the title rule
    far = {**published, 2: date(2026, 7, 30)}
    selected, _ = select_diverse([1, 2, 3, 4, 5], vectors, far, titles=titles, title_similarity=0.90, **kwargs)
    assert selected == [1, 2, 3]  # outside the date window

    assert normalize_title("속보!") is None and normalize_title(None) is None
    assert normalize_title("Watch Now: NVDA GTC") == "watchnownvdagtc"


# ----------------------------------------------------------------------------------------------
# HybridRetriever integration
# ----------------------------------------------------------------------------------------------


def test_temporal_question_promotes_recent_docs_and_gates_fts_only_hits(tmp_path: Path) -> None:
    cfg, ids = _seed_recency_db(tmp_path)
    retriever = _retriever(cfg)

    plain, _ = retriever.retrieve("HBM 가격 전망", top_k=3)
    assert [d.id for d in plain] == [ids["old_a"], ids["old_b"], ids["old_c"]]
    assert all(d.recency_factor is None for d in plain)

    recent, kw = retriever.retrieve("최근 HBM 가격 전망", top_k=3)
    assert "최근" not in kw
    assert [d.id for d in recent] == [ids["new_a"], ids["new_b"], ids["new_c"]]
    assert all(d.recency_factor is not None and 0.6 <= d.recency_factor <= 1.0 for d in recent)
    assert recent[0].recency_factor == pytest.approx(0.6 + 0.4 / (1 + 1 / 14), abs=1e-4)  # anchor = 12-08

    # rrf_score keeps its plain-fusion meaning: the same doc has the same rrf_score with or without recency.
    everything, _ = retriever.retrieve("최근 HBM 가격 전망", top_k=10)
    plain_all, _ = retriever.retrieve("HBM 가격 전망", top_k=10)
    assert {d.id: d.rrf_score for d in everything} == {d.id: d.rrf_score for d in plain_all}
    # The fresh FTS-only "가격" hit earns no freshness credit while vector evidence exists.
    fts_only = next(d for d in everything if d.id == ids["fts_only"])
    assert fts_only.vector_rank is None and fts_only.recency_factor == pytest.approx(0.6)
    assert [d.id for d in everything][-1] == ids["fts_only"]
    # Without the gate (factor ~0.97) it would have overtaken every old doc (factor ~0.62).
    assert fts_only.rrf_score * 0.97 > max(d.rrf_score * d.recency_factor for d in everything if d.id in
                                           {ids["old_a"], ids["old_b"], ids["old_c"]})


def test_recency_is_off_for_non_temporal_questions_date_filters_and_settings(tmp_path: Path) -> None:
    cfg, ids = _seed_recency_db(tmp_path)
    retriever = _retriever(cfg)
    baseline, _ = retriever.retrieve("HBM 가격 전망", top_k=6, recency=False, dedup=False)
    key = [(d.id, d.rrf_score, d.vector_score, d.vector_rank, d.fts_rank) for d in baseline]

    non_temporal, _ = retriever.retrieve("HBM 가격 전망", top_k=6)
    assert [(d.id, d.rrf_score, d.vector_score, d.vector_rank, d.fts_rank) for d in non_temporal] == key

    # An explicit date range is the user's own time scope: no automatic recency on top of it.
    in_range, _ = retriever.retrieve("최근 HBM 가격 전망", top_k=6, filters=SearchFilters(date_from="2026-01-01"))
    assert [d.id for d in in_range] == [d.id for d in baseline]
    assert all(d.recency_factor is None for d in in_range)
    to_only, _ = retriever.retrieve("최근 HBM 가격 전망", top_k=6, filters=SearchFilters(date_to="2026-12-31"))
    assert [d.id for d in to_only] == [d.id for d in baseline]

    for overrides in ({"rag_recency_enabled": False}, {"rag_recency_weight": 0.0}):
        off = _retriever(replace(cfg, **overrides))
        docs, _ = off.retrieve("최근 HBM 가격 전망", top_k=6)
        assert [d.id for d in docs] == [d.id for d in baseline]
        assert all(d.recency_factor is None for d in docs)
    forced_off, _ = retriever.retrieve("최근 HBM 가격 전망", top_k=6, recency=False)
    assert [d.id for d in forced_off] == [d.id for d in baseline]


def _seed_duplicate_db(tmp_path: Path) -> tuple[Settings, dict[str, int]]:
    """Three outlets reprint the same story (near-identical vectors, same days) + distinct related docs.

    Bodies mention "솔리다임 공장" (for the FTS-only test); the vector tests ask "낸드 증설 투자", which no
    body contains, so their order is purely the vector ranking.
    """
    cfg = _settings(tmp_path / "dups.db")
    init_db(cfg.db_path, settings=cfg)
    story = _blend(_QUERY, _AXES[1], 0.15)
    ids: dict[str, int] = {}
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        ids["story_zdnet"] = _insert(conn, 1, published="2026-12-03", title="솔리다임 공장 1보", body="솔리다임 공장",
                                     source="zdnet", vector=story)
        ids["story_etnews"] = _insert(conn, 2, published="2026-12-03", title="솔리다임 공장 2보",
                                      body="솔리다임 공장", source="etnews", vector=_blend(story, _AXES[6], 0.03))
        ids["story_tg"] = _insert(conn, 3, published="2026-12-04", title="솔리다임 美 공장 3보", body="솔리다임 공장",
                                  source="thelec", vector=_blend(story, _AXES[7], 0.05))
        for k, label in enumerate(["view_a", "view_b", "view_c"]):
            ids[label] = _insert(conn, 10 + k, published="2026-12-02", title=f"업황 {label}",
                                 body=f"솔리다임 공장 {label}", vector=_blend(_QUERY, _AXES[2 + k], 0.45 + 0.05 * k))
    return cfg, ids


def test_near_duplicate_reprints_are_deferred_behind_distinct_views(tmp_path: Path) -> None:
    cfg, ids = _seed_duplicate_db(tmp_path)
    retriever = _retriever(cfg)

    raw, _ = retriever.retrieve("낸드 증설 투자", top_k=4, dedup=False)
    assert [d.id for d in raw][:3] == [ids["story_zdnet"], ids["story_etnews"], ids["story_tg"]]

    docs, _ = retriever.retrieve("낸드 증설 투자", top_k=4)
    assert [d.id for d in docs] == [ids["story_zdnet"], ids["view_a"], ids["view_b"], ids["view_c"]]
    assert all(d.duplicate_of is None for d in docs)

    # With fewer distinct docs than slots, reprints come back last and are flagged.
    docs, _ = retriever.retrieve("낸드 증설 투자", top_k=6)
    assert [d.id for d in docs][:4] == [ids["story_zdnet"], ids["view_a"], ids["view_b"], ids["view_c"]]
    assert {d.id: d.duplicate_of for d in docs[4:]} == {
        ids["story_etnews"]: ids["story_zdnet"],
        ids["story_tg"]: ids["story_zdnet"],
    }

    # Uncached SQL fallback reads the same stored vectors and yields the same selection.
    uncached = _retriever(cfg, cache_enabled=False)
    assert [d.id for d in uncached.retrieve("낸드 증설 투자", top_k=4)[0]] == [d.id for d in docs[:4]]

    # Disabled via settings -> plain RRF order.
    off = _retriever(replace(cfg, rag_dedup_enabled=False))
    assert [d.id for d in off.retrieve("낸드 증설 투자", top_k=4)[0]] == [d.id for d in raw]
    # A 0-day window still catches the same-day reprint but not the next-day one.
    same_day = _retriever(replace(cfg, rag_dedup_window_days=0))
    got = [d.id for d in same_day.retrieve("낸드 증설 투자", top_k=4)[0]]
    assert got[:2] == [ids["story_zdnet"], ids["story_tg"]] and ids["story_etnews"] not in got


def test_rerank_reads_vectors_from_the_cache_without_embedding_sql(tmp_path: Path, monkeypatch) -> None:
    cfg, ids = _seed_duplicate_db(tmp_path)
    statements: list[str] = []
    real_connect = sqlite3.connect

    def _tracing_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", _tracing_connect)
    retriever = _retriever(cfg)
    retriever.retrieve("낸드 증설 투자", top_k=4)  # loads the in-memory index
    statements.clear()
    docs, _ = retriever.retrieve("최근 낸드 증설 투자", top_k=4)
    assert ids["story_etnews"] not in {d.id for d in docs}
    assert not [s for s in statements if "content_embeddings" in s]
    assert retriever.vector_cache.stats.builds == 1


def test_rerank_falls_back_to_sql_when_the_cache_lookup_fails(tmp_path: Path, monkeypatch) -> None:
    cfg, ids = _seed_duplicate_db(tmp_path)
    retriever = _retriever(cfg)

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("cache exploded")

    monkeypatch.setattr(retriever.vector_cache, "get_vectors", _boom)
    docs, _ = retriever.retrieve("낸드 증설 투자", top_k=4)
    assert [d.id for d in docs] == [ids["story_zdnet"], ids["view_a"], ids["view_b"], ids["view_c"]]


def test_fts_only_mode_still_applies_recency_and_dedup(tmp_path: Path) -> None:
    cfg, ids = _seed_duplicate_db(tmp_path)
    retriever = HybridRetriever(settings=cfg, embedder=_FixedEmbedder(_QUERY, configured=False),
                                today_fn=lambda: TODAY)
    docs, _ = retriever.retrieve("최근 솔리다임 공장", top_k=6)
    assert all(d.vector_rank is None for d in docs)
    returned = [d.id for d in docs]
    # Every FTS-only doc is eligible for the bonus when no vector evidence exists at all.
    assert all(d.recency_factor is not None and d.recency_factor > 0.6 for d in docs)
    # Stored vectors still identify the reprints even though the query was never embedded.
    first_story = next(i for i in returned if i in {ids["story_zdnet"], ids["story_etnews"], ids["story_tg"]})
    later = [d for d in docs if d.duplicate_of is not None]
    assert later and all(d.duplicate_of == first_story for d in later)
    assert returned.index(first_story) < min(returned.index(d.id) for d in later)


# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------


def test_settings_parse_rag_rerank_env(monkeypatch) -> None:
    for name in ("RAG_RECENCY_ENABLED", "RAG_RECENCY_HALF_LIFE_DAYS", "RAG_RECENCY_WEIGHT", "RAG_DEDUP_ENABLED",
                 "RAG_DEDUP_SIMILARITY", "RAG_DEDUP_WINDOW_DAYS", "RAG_DEDUP_TITLE_SIMILARITY"):
        monkeypatch.delenv(name, raising=False)
    cfg = get_settings()
    assert (cfg.rag_recency_enabled, cfg.rag_recency_half_life_days, cfg.rag_recency_weight) == (True, 14.0, 0.4)
    assert (cfg.rag_dedup_enabled, cfg.rag_dedup_similarity, cfg.rag_dedup_window_days) == (True, 0.94, 2)
    assert cfg.rag_dedup_title_similarity == 0.90

    monkeypatch.setenv("RAG_RECENCY_ENABLED", "off")
    monkeypatch.setenv("RAG_RECENCY_HALF_LIFE_DAYS", "30")
    monkeypatch.setenv("RAG_RECENCY_WEIGHT", "0.25")
    monkeypatch.setenv("RAG_DEDUP_ENABLED", "FALSE")
    monkeypatch.setenv("RAG_DEDUP_SIMILARITY", "0.96")
    monkeypatch.setenv("RAG_DEDUP_WINDOW_DAYS", "0")
    monkeypatch.setenv("RAG_DEDUP_TITLE_SIMILARITY", "1")
    cfg = get_settings()
    assert cfg.rag_dedup_title_similarity == 1.0
    assert (cfg.rag_recency_enabled, cfg.rag_recency_half_life_days, cfg.rag_recency_weight) == (False, 30.0, 0.25)
    assert (cfg.rag_dedup_enabled, cfg.rag_dedup_similarity, cfg.rag_dedup_window_days) == (False, 0.96, 0)

    for name, bad in [
        ("RAG_RECENCY_ENABLED", "maybe"),
        ("RAG_RECENCY_WEIGHT", "1.5"),
        ("RAG_RECENCY_WEIGHT", "nan"),
        ("RAG_RECENCY_HALF_LIFE_DAYS", "0"),
        ("RAG_DEDUP_SIMILARITY", "abc"),
        ("RAG_DEDUP_WINDOW_DAYS", "-1"),
        ("RAG_DEDUP_TITLE_SIMILARITY", "0.2"),
    ]:
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError):
            get_settings()
        monkeypatch.delenv(name)
