"""F1-3 trend briefing: issue clustering rules and the briefing computed from a DB (no Gemini, no embedding call).

The rule tests feed hand-made similarity matrices, so a boundary value is compared exactly as written. The document
values around the thresholds are neighbouring float16 numbers (the storage type of the embeddings): 0.83984375 /
0.84033203125 around 0.84 and 0.89990234375 / 0.900390625 around 0.90.
"""

from __future__ import annotations

import gc
import math
import random
import weakref
import threading
from typing import Any
from pathlib import Path
from datetime import date, timedelta
from dataclasses import replace

import numpy as np
import pytest

from app.rag import briefing as briefing_module
from app.rag.briefing import (
    MAX_LIMIT,
    MIN_SOURCES,
    ISSUE_SIMILARITY,
    MAX_CANDIDATE_ISSUES,
    SAME_SOURCE_SIMILARITY,
    Briefing,
    BriefingService,
    issue_key,
    window_for,
    fold_similar,
    build_briefing,
    cluster_issues,
    pick_documents,
)
from tests.briefing_corpus import TODAY, CountingCache, BriefingCorpus

BELOW_ISSUE, ABOVE_ISSUE = 0.83984375, 0.84033203125
BELOW_SAME, ABOVE_SAME = 0.89990234375, 0.900390625


def _sims(n: int, pairs: dict[tuple[int, int], float], base: float = 0.5) -> np.ndarray:
    sims = np.full((n, n), base, dtype=np.float32)
    np.fill_diagonal(sims, 1.0)
    for (i, j), value in pairs.items():
        sims[i, j] = sims[j, i] = value
    return sims


def _cluster(sims: np.ndarray, codes: list[int], eligible: list[bool] | None = None) -> list[list[int]]:
    mask = np.ones(len(codes), dtype=bool) if eligible is None else np.array(eligible)
    return [[int(i) for i in members] for members in cluster_issues(sims, np.array(codes), mask)]


# ----------------------------------------------------------------------------------------------
# B1: window
# ----------------------------------------------------------------------------------------------


def test_window_for_daily_and_weekly_are_calendar_days() -> None:  # B1
    anchor = date(2026, 12, 23)
    assert window_for("daily", anchor) == (date(2026, 12, 22), anchor)
    assert window_for("weekly", anchor) == (date(2026, 12, 17), anchor)
    with pytest.raises(ValueError):
        window_for("monthly", anchor)


def test_window_for_does_not_run_before_the_first_calendar_day() -> None:  # B1 (?date=0001-01-01 is a valid date)
    assert window_for("weekly", date(1, 1, 3)) == (date(1, 1, 1), date(1, 1, 3))


# ----------------------------------------------------------------------------------------------
# B2-B6: clustering
# ----------------------------------------------------------------------------------------------


def test_three_sources_above_the_threshold_make_one_issue() -> None:  # B2
    codes = [0, 1, 2]
    linked = _sims(3, {(0, 1): ABOVE_ISSUE, (0, 2): ABOVE_ISSUE, (1, 2): ABOVE_ISSUE})
    assert _cluster(linked, codes) == [[0, 1, 2]]
    exact = np.float32(ISSUE_SIMILARITY)  # >=, compared as float32
    assert _cluster(_sims(3, {(0, 1): exact, (0, 2): exact, (1, 2): exact}), codes) == [[0, 1, 2]]
    below = _sims(3, {(0, 1): BELOW_ISSUE, (0, 2): BELOW_ISSUE, (1, 2): BELOW_ISSUE})
    assert _cluster(below, codes) == []


def test_seed_is_first_and_members_follow_by_cosine_then_id() -> None:  # B2
    # Only document 3 is linked to every other one, so it is the seed.
    sims = _sims(5, {(3, 0): 0.86, (3, 1): 0.88, (3, 2): 0.86, (3, 4): 0.95})
    assert _cluster(sims, [0, 1, 2, 3, 4]) == [[3, 4, 1, 0, 2]]


def test_one_source_or_two_sources_never_make_an_issue() -> None:  # B3
    same_source = {(i, j): 0.95 for i in range(5) for j in range(i + 1, 5)}
    assert _cluster(_sims(8, same_source), [0, 0, 0, 0, 0, 1, 2, 3]) == []
    two_sources = {(0, 1): 0.95, (0, 2): 0.95, (1, 2): 0.95}
    assert _cluster(_sims(3, two_sources), [0, 1, 1]) == []
    assert MIN_SOURCES == 3


def test_same_source_documents_need_the_higher_threshold() -> None:  # B4
    # 3 and 4 share the seed's source: 0.86 / just below 0.90 stay out, 0.90 and above join.
    links = {(0, 1): 0.95, (0, 2): 0.95, (1, 2): 0.86}
    codes = [0, 1, 2, 0, 0]
    assert _cluster(_sims(5, {**links, (0, 3): 0.86, (0, 4): BELOW_SAME}), codes) == [[0, 1, 2]]
    exact = np.float32(SAME_SOURCE_SIMILARITY)
    assert _cluster(_sims(5, {**links, (0, 3): exact, (0, 4): ABOVE_SAME}), codes) == [[0, 1, 2, 4, 3]]


def test_ineligible_documents_are_neither_seed_member_nor_counted() -> None:  # B5
    # 0 would be the seed (linked to four sources) and 4 would be a member.
    links = {(0, 1): 0.9, (0, 2): 0.9, (0, 3): 0.9, (0, 4): 0.9, (1, 2): 0.9, (1, 3): 0.9, (1, 4): 0.9}
    codes = [0, 1, 2, 3, 4]
    assert _cluster(_sims(5, links), codes) == [[0, 1, 2, 3, 4]]
    assert _cluster(_sims(5, links), codes, [False, True, True, True, False]) == [[1, 2, 3]]
    # The ineligible third source does not count toward reach.
    assert _cluster(_sims(5, links), codes, [False, True, True, False, False]) == []
    assert _cluster(_sims(5, links), codes, [False] * 5) == []


def test_empty_window_has_no_issue() -> None:  # B5
    assert cluster_issues(np.empty((0, 0), np.float32), np.empty(0, np.int64), np.empty(0, bool)) == []


def test_seed_order_is_reach_then_degree_then_id() -> None:  # B6
    # 8 reaches three other sources with three neighbours, 0 only two sources with four closer neighbours.
    near = {(0, k): 0.99 for k in (1, 2, 3, 4)}
    sims = _sims(9, {**near, (8, 5): 0.85, (8, 6): 0.85, (8, 7): 0.85})
    assert _cluster(sims, [0, 1, 1, 2, 2, 0, 1, 2, 3]) == [[8, 5, 6, 7], [0, 1, 2, 3, 4]]
    # Equal reach (3): 3 has three cross-source neighbours (two of one source), 0 only two.
    sims = _sims(7, {(0, 1): 0.9, (0, 2): 0.9, (3, 4): 0.85, (3, 5): 0.85, (3, 6): 0.85})
    assert _cluster(sims, [0, 1, 2, 0, 1, 2, 2]) == [[3, 4, 5, 6], [0, 1, 2]]
    # Equal reach and degree: the smaller id, whatever the cosines are.
    sims = _sims(6, {(0, 1): 0.85, (0, 2): 0.85, (3, 4): 0.99, (3, 5): 0.99})
    assert _cluster(sims, [0, 1, 2, 0, 1, 2]) == [[0, 1, 2], [3, 4, 5]]


def test_a_document_belongs_to_one_issue_and_reach_counts_only_free_documents() -> None:  # B6
    # 0 takes 1, 2, 3. 4 was linked to sources 1 (doc 1, taken) and 2 (doc 5): one free source is left.
    links = {(0, 1): 0.9, (0, 2): 0.9, (0, 3): 0.9, (4, 1): 0.9, (4, 5): 0.9}
    assert _cluster(_sims(6, links), [0, 1, 2, 3, 4, 2]) == [[0, 1, 2, 3]]
    # With another free document of source 1 linked to 4, reach is still 3 after doc 1 was taken.
    links[(4, 6)] = 0.9
    assert _cluster(_sims(7, links), [0, 1, 2, 3, 4, 2, 1]) == [[0, 1, 2, 3], [4, 5, 6]]


def test_seed_tie_break_counts_only_free_neighbours() -> None:  # B6
    # 0 takes 1-4. Then 5 and 9 both reach 3: 5 had four neighbours, but 1 and 2 are taken, so 9 with three goes first.
    links = {(0, 1), (0, 2), (0, 3), (0, 4), (5, 1), (5, 2), (5, 6), (5, 7), (9, 10), (9, 11), (9, 12)}
    sims = _sims(13, dict.fromkeys(links, 0.88))
    assert _cluster(sims, [0, 1, 2, 3, 4, 5, 1, 2, 2, 6, 1, 2, 2]) == [[0, 1, 2, 3, 4], [9, 10, 11, 12], [5, 6, 7]]


def test_clustering_stops_at_the_candidate_cap() -> None:  # B6
    n = MAX_CANDIDATE_ISSUES + 1
    links = {}
    for k in range(n):
        links.update({(3 * k, 3 * k + 1): 0.9, (3 * k, 3 * k + 2): 0.9, (3 * k + 1, 3 * k + 2): 0.9})
    issues = _cluster(_sims(3 * n, links), [0, 1, 2] * n)
    assert MAX_CANDIDATE_ISSUES == 40
    assert issues == [[3 * k, 3 * k + 1, 3 * k + 2] for k in range(40)]


def _cluster_by_recounting(sims: np.ndarray, codes: list[int], eligible: list[bool]) -> list[list[int]]:
    """Section 5.2 step 6 written literally: recount every free document's neighbours before each seed."""
    free = {i for i, ok in enumerate(eligible) if ok}

    def linked(i: int, j: int) -> bool:
        return i != j and sims[i, j] >= np.float32(0.90 if codes[i] == codes[j] else 0.84)

    issues: list[list[int]] = []
    while free and len(issues) < 40:
        def order(i: int) -> tuple[int, int, int]:
            others = [j for j in free if codes[j] != codes[i] and linked(i, j)]
            return -len({codes[j] for j in others}), -len(others), i

        seed = min(free, key=order)
        if 1 - order(seed)[0] < 3:
            break
        members = sorted((j for j in free if linked(seed, j)), key=lambda j: (-float(sims[seed, j]), j))
        issues.append([seed, *members])
        free -= {seed, *members}
    return issues


@pytest.mark.parametrize("seed", range(6))
def test_clustering_matches_a_literal_recount(seed: int) -> None:  # B6
    rng, pick = np.random.default_rng(seed), random.Random(seed)
    n = 90
    centers = rng.standard_normal((6, 12))
    points = centers[[pick.randrange(6) for _ in range(n)]] + 0.33 * rng.standard_normal((n, 12))
    points = (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)
    codes = [pick.randrange(9) for _ in range(n)]
    eligible = [pick.random() > 0.1 for _ in range(n)]
    sims = points @ points.T
    expected = _cluster_by_recounting(sims, codes, eligible)
    assert len(expected) >= 3
    assert _cluster(sims, codes, eligible) == expected


# ----------------------------------------------------------------------------------------------
# B7: folding look-alike issues
# ----------------------------------------------------------------------------------------------


def _at(*degrees: float) -> np.ndarray:
    return np.array([[math.cos(math.radians(d)), math.sin(math.radians(d))] for d in degrees], dtype=np.float32)


def _fold(matrix: np.ndarray, issues: list[list[int]], ranks: list[tuple[int, ...]]) -> list[list[int]]:
    return [[int(i) for i in m] for m in fold_similar([np.array(m) for m in issues], matrix, ranks)]


def test_fold_drops_a_lower_ranked_look_alike() -> None:  # B7
    near, far = math.degrees(math.acos(0.9305)), math.degrees(math.acos(0.9295))
    assert _fold(_at(0, near), [[0], [1]], [(0,), (1,)]) == [[0]]
    assert _fold(_at(0, far), [[0], [1]], [(0,), (1,)]) == [[0], [1]]
    # Rank decides who stays, not the input order; the result is in rank order.
    assert _fold(_at(0, near, 90), [[0], [1], [2]], [(3,), (1,), (2,)]) == [[1], [2]]


def test_fold_compares_only_with_kept_issues() -> None:  # B7
    # 20 deg = 0.940 (folds), 40 deg = 0.766 from the first and 0.940 from the dropped one.
    assert _fold(_at(0, 20, 40), [[0], [1], [2]], [(0,), (1,), (2,)]) == [[0], [2]]


def test_fold_uses_the_normalized_member_mean() -> None:  # B7
    # Members at -30/+30 deg: the mean points at 0 deg with length 0.866; unnormalized it would miss 0.93.
    assert _fold(_at(-30, 30, 10), [[0, 1], [2]], [(0,), (1,)]) == [[0, 1]]
    # The mean, not the seed: seed at 0 deg but the centroid at 20 deg, 40 deg away from the second issue.
    assert _fold(_at(0, 40, -20), [[0, 1], [2]], [(0,), (1,)]) == [[0, 1], [2]]


# ----------------------------------------------------------------------------------------------
# B8: representative documents and the issue key
# ----------------------------------------------------------------------------------------------

DAY = date(2026, 12, 22)


def _pick(
    types: list[str],
    sources: list[str],
    pairs: dict[tuple[int, int], float] | None = None,
    *,
    dates: list[date | None] | None = None,
    titles: list[str | None] | None = None,
) -> list[int]:
    n = len(types)
    return pick_documents(
        np.arange(n),
        types,
        sources,
        dates or [DAY] * n,
        titles or [None] * n,
        _sims(n, pairs or {}, base=0.86),
        similarity=0.94,
        title_similarity=0.90,
        window_days=2,
    )


def test_pick_orders_types_and_caps_each_type_at_three() -> None:  # B8
    types = ["telegram", "twitter", "news", "twitter", "twitter", "twitter", "telegram"]
    assert _pick(types, ["t1", "x1", "n1", "x2", "x3", "x4", "t2"]) == [2, 1, 3, 4, 0, 6]


def test_pick_takes_each_source_once_before_filling_up() -> None:  # B8
    assert _pick(["twitter"] * 5, ["a", "a", "b", "a", "c"]) == [0, 2, 4]
    assert _pick(["twitter"] * 4, ["a", "a", "b", "a"]) == [0, 2, 1]
    # The same source name in another type is another source.
    assert _pick(["news", "twitter", "twitter"], ["a", "b", "a"]) == [0, 1, 2]


def test_pick_skips_near_duplicates_of_any_type() -> None:  # B8
    types, sources = ["news", "twitter", "telegram"], ["n", "x", "t"]
    assert _pick(types, sources, {(0, 1): 0.95}) == [0, 2]
    assert _pick(types, sources, {(0, 1): 0.9375}) == [0, 1, 2]  # below 0.94, titles differ
    same_title = ["같은제목입니다하나", "같은제목입니다하나", None]
    assert _pick(types, sources, {(0, 1): 0.90625}, titles=same_title) == [0, 2]
    assert _pick(types, sources, {(0, 1): 0.89}, titles=same_title) == [0, 1, 2]
    assert _pick(types, sources, {(0, 1): 0.90625}) == [0, 1, 2]  # None titles are never "the same title"


def test_pick_duplicate_needs_publication_dates_within_two_days() -> None:  # B8
    types, sources, titles = ["news", "twitter"], ["n", "x"], ["같은제목입니다하나"] * 2
    for day, expected in ((date(2026, 12, 20), [0]), (date(2026, 12, 19), [0, 1]), (date(2026, 12, 24), [0])):
        assert _pick(types, sources, {(0, 1): 0.99}, dates=[DAY, day], titles=titles) == expected
    assert _pick(types, sources, {(0, 1): 0.99}, dates=[DAY, None], titles=titles) == [0, 1]


def test_pick_skipped_duplicate_leaves_its_slot_to_the_next_candidate() -> None:  # B8
    assert _pick(["twitter"] * 5, ["a", "b", "c", "d", "a"], {(0, 1): 0.95}) == [0, 2, 3]


def test_issue_key_follows_the_numbering_and_is_stable() -> None:  # B8
    ids = [145210, 145216, 147097, 147092, 147185, 144982, 145002]
    assert issue_key(ids) == issue_key(iter(ids)) == "bfc2db4b3441"  # value of the reference output (key v2)
    assert issue_key(reversed(ids)) != issue_key(ids)  # [n] of a cached summary would name other documents
    assert issue_key(ids[:-1]) != issue_key(ids)
    assert issue_key(np.array([2, 10])) == issue_key([2, 10]) != issue_key([10, 2])


# ----------------------------------------------------------------------------------------------
# B9-B12: briefing from a DB
# ----------------------------------------------------------------------------------------------


def _build(corpus: BriefingCorpus, period: str = "daily", anchor: date | None = None, **kwargs: Any) -> Briefing:
    kwargs.setdefault("today", TODAY)
    return build_briefing(corpus.cache(), corpus.db_path, corpus.settings, period=period, anchor=anchor, **kwargs)


def _doc_ids(briefing: Briefing) -> list[list[int]]:
    return [[doc.id for doc in issue.docs] for issue in briefing.issues]


def test_default_anchor_is_the_latest_embedded_day_and_daily_covers_the_day_before(tmp_path: Path) -> None:  # B9
    corpus = BriefingCorpus(tmp_path)
    yesterday = corpus.issue(0, days=-1)
    corpus.issue(1, days=-2)  # outside the daily window
    corpus.add(2, "early_bird")  # the only document of the anchor day
    corpus.add(3, "no_vector", days=1, embed=False)
    briefing = _build(corpus)
    assert briefing.status == "ok"
    assert (briefing.period, briefing.date, briefing.date_from, briefing.date_to) == (
        "daily", "2026-12-23", "2026-12-22", "2026-12-23",
    )
    assert briefing.doc_count == briefing.eligible_count == 4
    assert briefing.truncated is False
    assert _doc_ids(briefing) == [yesterday]
    assert len(_build(corpus, "weekly").issues) == 2


def test_documents_dated_in_the_future_do_not_move_the_anchor(tmp_path: Path) -> None:  # B9
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    corpus.issue(1, days=2)
    assert _build(corpus).date == "2026-12-23"
    corpus.add(2, "ahead_of_utc", days=1)  # tomorrow is allowed: sources ahead of UTC
    assert _build(corpus).date == "2026-12-24"
    # Without `today` the bound is the UTC clock: a corpus entirely in the far future has no anchor.
    corpus.execute("UPDATE contents SET published_date = '2999-01-01'")
    assert _build(corpus, today=None).status == "empty"


def test_explicit_anchor_selects_its_own_window(tmp_path: Path) -> None:  # B9
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    old = corpus.issue(1, days=-5)
    briefing = _build(corpus, anchor=TODAY - timedelta(days=5))
    assert (briefing.date, briefing.date_from, briefing.date_to) == ("2026-12-18", "2026-12-17", "2026-12-18")
    assert _doc_ids(briefing) == [old]


def test_empty_and_unavailable(tmp_path: Path) -> None:  # B10
    corpus = BriefingCorpus(tmp_path)
    assert _build(corpus) == Briefing("empty", "daily")  # no embedding at all
    corpus.add(0, "a", embed=False)
    assert _build(corpus) == Briefing("empty", "daily")

    corpus.issue(0, sources=2)
    briefing = _build(corpus)
    assert (briefing.status, briefing.doc_count, briefing.issues) == ("empty", 2, ())
    assert briefing.date == "2026-12-23"

    quiet = _build(corpus, anchor=date(2026, 11, 1))  # no document in the window
    assert (quiet.status, quiet.doc_count, quiet.date, quiet.date_from) == ("empty", 0, "2026-11-01", "2026-10-31")

    cache = corpus.cache(force_none=True)
    unavailable = build_briefing(cache, corpus.db_path, corpus.settings, period="daily", today=TODAY)
    assert unavailable == Briefing("unavailable", "daily")
    assert cache.get_index_calls == 1


def test_oversized_window_keeps_the_latest_documents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # B11
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(1)  # the smallest ids, but the latest day
    corpus.issue(0, sources=4, days=-1)
    corpus.issue(2, days=-1)
    monkeypatch.setattr(briefing_module, "MAX_WINDOW_DOCS", 10)
    full = _build(corpus)
    assert (full.truncated, full.doc_count, len(full.issues)) == (False, 10, 3)
    # The day before gives up its smallest ids first: topic 0 keeps only two of its four documents.
    monkeypatch.setattr(briefing_module, "MAX_WINDOW_DOCS", 8)
    cut = _build(corpus)
    assert (cut.truncated, cut.doc_count, cut.eligible_count) == (True, 10, 8)
    assert _doc_ids(cut) == [[1, 2, 3], [8, 9, 10]]


def test_window_cap_is_five_thousand_documents() -> None:  # B11 (the memory bound; the tests above lower it)
    assert briefing_module.MAX_WINDOW_DOCS == 5_000


def test_eligibility_reads_the_first_600_characters(tmp_path: Path) -> None:  # B12
    corpus = BriefingCorpus(tmp_path)
    corpus.add(0, "edge", text="@a " * 186 + "가" * 100)  # 558 characters of mentions, then 42 that count
    assert _build(corpus).eligible_count == 1


def test_missing_rows_and_short_texts_are_left_out(tmp_path: Path) -> None:  # B12
    corpus = BriefingCorpus(tmp_path)
    ids = corpus.issue(0, sources=3)
    exact = corpus.add(0, "exact", text="가" * 40)
    corpus.add(0, "short", text="가" * 39)
    corpus.add(0, "links_only", text="https://t.co/abcdefghijklmnopqrstuvwxyz0123456789 @someone 짧은 글입니다")
    corpus.add(0, "late_text", text=" " * 600 + "가" * 100)  # only the first 600 characters count
    briefing = _build(corpus)
    assert (briefing.doc_count, briefing.eligible_count) == (7, 4)
    assert briefing.issues[0].doc_count == 4
    assert {doc.id for doc in briefing.issues[0].docs} <= {*ids, exact}

    # The index was loaded before a document disappeared from the DB.
    cache = corpus.cache()
    index = cache.get_index()
    corpus.execute("DELETE FROM contents WHERE id = ?", (ids[0],))

    class _OldIndex(CountingCache):
        def get_index(self):  # type: ignore[override]
            return index

    stale = build_briefing(_OldIndex(corpus.db_path), corpus.db_path, corpus.settings, period="daily", today=TODAY)
    assert (stale.doc_count, stale.issues[0].doc_count) == (6, 3)
    assert ids[0] not in _doc_ids(stale)[0]


# ----------------------------------------------------------------------------------------------
# B13: the per-index result cache
# ----------------------------------------------------------------------------------------------


def _count_row_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    reads: list[int] = []
    original = briefing_module.db_session

    def counting(*args: Any, **kwargs: Any) -> Any:
        assert kwargs.get("read_only") is True
        reads.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(briefing_module, "db_session", counting)
    return reads


def _service(corpus: BriefingCorpus, cache: CountingCache | None = None) -> BriefingService:
    return BriefingService(cache or corpus.cache(), corpus.db_path, corpus.settings, today_fn=lambda: TODAY)


def test_service_computes_once_per_index_period_and_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # B13
    corpus = BriefingCorpus(tmp_path)
    for topic in range(5):
        corpus.issue(topic, sources=3 + topic)
    corpus.add(9, "day_before", days=-1)
    reads = _count_row_reads(monkeypatch)
    cache = corpus.cache()
    service = _service(corpus, cache)
    first = service.get("daily")
    assert len(first.issues) == 5 and len(reads) == 1
    assert service.get("daily") == first
    assert service.get("daily", TODAY) == first  # the resolved day is the cache key
    top = service.get("daily", limit=3)
    assert top.issues == first.issues[:3]
    assert (top.status, top.doc_count) == ("ok", first.doc_count)
    assert len(reads) == 1
    assert service.get("weekly").period == "weekly"
    assert service.get("daily", TODAY - timedelta(days=1)).date == "2026-12-22"
    assert len(reads) == 3

    corpus.issue(6, sources=9)  # a committed write gives a new index
    assert service.get("daily").issues[0].source_count == 9
    cache.invalidate()
    service.get("daily")
    assert len(reads) == 5


def test_service_keeps_no_strong_reference_to_the_index(tmp_path: Path) -> None:  # B13
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    cache = corpus.cache()
    service = _service(corpus, cache)
    assert service.get("daily").status == "ok"
    index = cache.get_index()
    assert index is not None
    index_ref, partition_ref = weakref.ref(index), weakref.ref(next(iter(index.partitions.values())))
    del index
    cache.invalidate()
    gc.collect()
    assert index_ref() is None and partition_ref() is None
    assert service.get("daily").status == "ok"


def test_service_does_not_cache_unavailable(tmp_path: Path) -> None:  # B13
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    cache = corpus.cache(force_none=True)
    service = _service(corpus, cache)
    assert service.get("daily") == Briefing("unavailable", "daily")
    cache.force_none = False
    assert service.get("daily").status == "ok"


def test_service_cache_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # B13 (any ?date= is accepted)
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    reads = _count_row_reads(monkeypatch)
    service = _service(corpus)
    service.get("daily")
    for days in range(1, briefing_module.MAX_CACHED_BRIEFINGS + 5):
        service.get("daily")  # recently used: stays
        service.get("daily", TODAY - timedelta(days=days))
    computed = len(reads)
    service.get("daily")
    assert len(reads) == computed
    assert len(service._results) == briefing_module.MAX_CACHED_BRIEFINGS


def test_concurrent_requests_compute_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # B13
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    reads = _count_row_reads(monkeypatch)
    service = _service(corpus)
    barrier, results = threading.Barrier(6), []

    def run() -> None:
        barrier.wait()
        results.append(service.get("daily"))

    threads = [threading.Thread(target=run) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert len(results) == 6 and all(result == results[0] for result in results)
    assert len(reads) == 1


# ----------------------------------------------------------------------------------------------
# B14: order and fields
# ----------------------------------------------------------------------------------------------


def test_rank_fields_and_find_issue(tmp_path: Path) -> None:  # B14
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0, sources=3)
    wide = corpus.issue(1, sources=4, days=-1)
    seed_title = "마이크론 1분기 실적 발표"
    corpus.execute("UPDATE contents SET title = ? WHERE id = ?", (seed_title, wide[0]))
    news = corpus.add(1, "etnews", source_type="news", days=0)
    telegram = [corpus.add(1, "bumgore", source_type="telegram", days=-1) for _ in range(2)]
    service = _service(corpus)
    briefing = service.get("daily", limit=MAX_LIMIT)
    assert [issue.rank for issue in briefing.issues] == [1, 2]
    first, second = briefing.issues
    assert (first.source_count, first.doc_count) == (6, 7)
    assert list(first.type_counts.items()) == [("news", 1), ("twitter", 4), ("telegram", 2)]
    assert (first.title, first.first_date, first.last_date) == (seed_title, "2026-12-22", "2026-12-23")
    assert [doc.id for doc in first.docs] == [news, *wide[:3], *telegram]
    assert [doc.number for doc in first.docs] == [1, 2, 3, 4, 5, 6]
    assert first.key == issue_key(doc.id for doc in first.docs)
    for doc in first.docs:
        assert doc.score == round(doc.score, 4) <= 1.0
    assert first.docs[1].score > 0.999 and first.docs[0].score == pytest.approx(0.88, abs=0.002)
    doc = first.docs[0]
    assert (doc.source_type, doc.source, doc.source_label, doc.published_date, doc.published_at, doc.url) == (
        "news", "etnews", "etnews label", "2026-12-23", "2026-12-23T01:02:03+00:00", "https://example.com/7",
    )
    assert (second.source_count, second.type_counts) == (3, {"twitter": 3})

    assert service.find_issue("daily", None, second.key) == second
    assert service.find_issue("daily", TODAY, first.key) == first
    assert service.find_issue("daily", None, "0" * 12) is None


def test_source_count_ranks_before_types_and_documents(tmp_path: Path) -> None:  # B14
    corpus = BriefingCorpus(tmp_path)
    corpus.add(0, "n", source_type="news")
    corpus.add(0, "t", source_type="telegram")
    for closeness in (0.88, 0.95, 0.95):
        corpus.add(0, "x", closeness=closeness)
    corpus.issue(1, sources=4)
    ranked = [(issue.source_count, len(issue.type_counts), issue.doc_count) for issue in _build(corpus).issues]
    assert ranked == [(4, 1, 4), (3, 3, 5)]


def _representatives(corpus: BriefingCorpus, **settings_patch: Any) -> list[int]:
    settings = replace(corpus.settings, **settings_patch)
    briefing = build_briefing(corpus.cache(), corpus.db_path, settings, period="daily", today=TODAY)
    return _doc_ids(briefing)[0]


def test_representatives_follow_the_dedup_similarities_and_normalized_titles(tmp_path: Path) -> None:  # B14
    corpus = BriefingCorpus(tmp_path)
    corpus.add(0, "a", closeness=0.92, title="[속보] 마이크론 실적 발표!")
    corpus.add(0, "b", closeness=0.92, title="마이크론 실적 발표 속보")
    corpus.add(0, "c", closeness=0.92, title="(속보) 마이크론, 실적 발표")  # the title of "a" once normalized
    corpus.add(0, "d", closeness=0.92, title="다른 제목의 분석 글입니다")
    assert _representatives(corpus) == [1, 2, 4]
    assert _representatives(corpus, rag_dedup_title_similarity=0.93) == [1, 2, 3]
    assert _representatives(corpus, rag_dedup_similarity=0.91) == [1]


def test_representatives_follow_the_dedup_window(tmp_path: Path) -> None:  # B14
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0, sources=2, closeness=0.97)
    corpus.add(0, "day_before", closeness=0.97, days=-1)
    assert _representatives(corpus) == [1]
    assert _representatives(corpus, rag_dedup_window_days=0) == [1, 3]


def test_ties_rank_by_type_count_then_documents_then_seed_id(tmp_path: Path) -> None:  # B14
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0)
    corpus.issue(1)
    corpus.add(1, "x1_0", closeness=0.95)  # fourth document, no fourth source
    corpus.add(2, "a"), corpus.add(2, "b"), corpus.add(2, "c", source_type="news")
    corpus.issue(3)
    briefing = _build(corpus)
    assert [(issue.source_count, len(issue.type_counts), issue.doc_count) for issue in briefing.issues] == [
        (3, 2, 3), (3, 1, 4), (3, 1, 3), (3, 1, 3),
    ]
    assert _doc_ids(briefing)[2:] == [[1, 2, 3], [11, 12, 13]]


def test_score_is_clamped_to_one(tmp_path: Path) -> None:  # B14
    corpus = BriefingCorpus(tmp_path)
    ids = corpus.issue(0)
    # float16 rounding can leave a stored vector slightly longer than 1.
    corpus.execute(
        "UPDATE content_embeddings SET embedding = ? WHERE content_id = ?",
        ((np.eye(1, 128, 0, dtype=np.float16)[0] * np.float16(1.001)).tobytes(), ids[0]),
    )
    assert {doc.id: doc.score for doc in _build(corpus).issues[0].docs}[ids[0]] == 1.0


def test_look_alike_issue_is_folded_and_ranks_stay_consecutive(tmp_path: Path) -> None:  # B14
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0, sources=5, closeness=0.845)
    corpus.issue(1, sources=4)
    corpus.issue(2, sources=3)
    # Centroid of topic 1 turned to within 0.93 of topic 0 while the documents stay below 0.84 to it.
    for k, doc_id in enumerate(range(6, 10)):
        vector = np.zeros(128, dtype=np.float16)
        vector[0], vector[1], vector[100 + k] = 0.91, 0.1414, 0.39
        corpus.execute(
            "UPDATE content_embeddings SET embedding = ? WHERE content_id = ?", (vector.tobytes(), doc_id)
        )
    briefing = _build(corpus)
    assert [(issue.rank, issue.source_count) for issue in briefing.issues] == [(1, 5), (2, 3)]
