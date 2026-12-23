"""F1-3 trend briefing: issue clustering rules (no Gemini call, no embedding call).

The rule tests feed hand-made similarity matrices, so a boundary value is compared exactly as written. The document
values around the thresholds are neighbouring float16 numbers (the storage type of the embeddings): 0.83984375 /
0.84033203125 around 0.84 and 0.89990234375 / 0.900390625 around 0.90.
"""

from __future__ import annotations

import math
import random
from datetime import date

import numpy as np
import pytest

from app.rag.briefing import (
    MIN_SOURCES,
    ISSUE_SIMILARITY,
    MAX_CANDIDATE_ISSUES,
    SAME_SOURCE_SIMILARITY,
    issue_key,
    window_for,
    fold_similar,
    cluster_issues,
    pick_documents,
)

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


def test_issue_key_ignores_order_and_is_stable() -> None:  # B8
    ids = [145210, 145216, 147097, 147092, 147185, 144982, 145002]
    assert issue_key(ids) == issue_key(reversed(ids)) == "8db2a2629494"  # value of the plan's reference output
    assert issue_key(ids[:-1]) != issue_key(ids)
    assert issue_key(np.array([2, 10])) == issue_key([10, 2])
