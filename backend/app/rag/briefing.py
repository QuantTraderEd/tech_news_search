"""F1-3 trend briefing: issues that several sources covered in the last days, from stored embeddings only.

The rule (never a Gemini call) was calibrated on the real corpus, see
``doc/plans/DEV_PLAN_F1_3_TREND_BRIEFING_20261223.md``:

1. window: the anchor day and the day before (``daily``) or the last seven days (``weekly``)
2. two documents are linked when their cosine is >= ``ISSUE_SIMILARITY``, or >= ``SAME_SOURCE_SIMILARITY`` when both
   come from the same source (posts of one channel resemble each other whatever they are about)
3. the document linked to the most *other* sources seeds an issue and takes every document linked to it; repeat while a
   seed reaches ``MIN_SOURCES`` sources
4. rank by the number of sources; drop an issue whose centroid is too close to a higher-ranked one
5. show up to ``DOCS_PER_TYPE`` documents per source type, one per source first, without near-duplicates
"""

from __future__ import annotations

import hashlib
from datetime import date
from collections.abc import Iterable, Sequence

import numpy as np

from app.rag.similar import _within

PERIOD_DAYS = {"daily": 2, "weekly": 7}
# These values were chosen together by reading real issues, so they are constants instead of settings.
ISSUE_SIMILARITY = 0.84
SAME_SOURCE_SIMILARITY = 0.90
MIN_SOURCES = 3
FOLD_SIMILARITY = 0.93
MAX_CANDIDATE_ISSUES = 40
DOCS_PER_TYPE = 3
TYPE_ORDER = ("news", "twitter", "telegram")
# Part of every issue key: change it when the meaning of a key changes.
KEY_VERSION = "v1"


def window_for(period: str, anchor: date) -> tuple[date, date]:
    """First and last day (both inclusive) of the briefing window that ends on ``anchor``."""
    days = PERIOD_DAYS.get(period)
    if days is None:
        raise ValueError(f"Unsupported briefing period '{period}'. Expected one of {list(PERIOD_DAYS)}.")
    return date.fromordinal(max(anchor.toordinal() - days + 1, date.min.toordinal())), anchor


def cluster_issues(sims: np.ndarray, source_codes: np.ndarray, eligible: np.ndarray) -> list[np.ndarray]:
    """Group documents into issues; each result lists row positions, the seed first, then by cosine to the seed.

    ``sims`` is the float32 cosine matrix of the window and ``source_codes`` a non-negative integer per source. Rows must
    be in ascending id order, because the last tie-break is the smaller position. Every other seed comparison is on
    integers, so the grouping does not depend on rounding beyond the two thresholds.
    """
    if not eligible.any():
        return []
    same_source = source_codes[:, None] == source_codes[None, :]
    # float32 on both sides: against a float64 threshold, documents exactly on the boundary would switch sides.
    linked = sims >= np.float32(ISSUE_SIMILARITY)
    linked &= ~same_source | (sims >= np.float32(SAME_SOURCE_SIMILARITY))
    linked &= eligible[:, None] & eligible[None, :]
    np.fill_diagonal(linked, False)
    cross = linked & ~same_source
    del same_source

    # Free cross-source neighbours of every document, per source. Kept up to date while issues take documents away:
    # recounting them for every seed is about ten times slower on a weekly window.
    n_sources = int(source_codes.max()) + 1
    per_source = np.stack(
        [np.count_nonzero(cross[:, source_codes == code], axis=1) for code in range(n_sources)], axis=1
    )
    degree = per_source.sum(axis=1)
    free = eligible.copy()
    positions = np.arange(sims.shape[0])
    issues: list[np.ndarray] = []
    while len(issues) < MAX_CANDIDATE_ISSUES:
        reach = np.count_nonzero(per_source, axis=1) + 1
        reach[~free] = 0
        seed = int(np.lexsort((positions, -degree, -reach))[0])
        if reach[seed] < MIN_SOURCES:
            break
        members = np.flatnonzero(linked[seed] & free)
        members = members[np.lexsort((members, -sims[seed, members]))]
        members = np.concatenate(([seed], members))
        issues.append(members)
        free[members] = False
        for member in members:
            neighbours = cross[:, member]
            per_source[neighbours, source_codes[member]] -= 1
            degree[neighbours] -= 1
    return issues


def fold_similar(issues: list[np.ndarray], matrix: np.ndarray, rank_keys: list[tuple]) -> list[np.ndarray]:
    """Issues in ``rank_keys`` order (ascending) without those whose centroid is close to an already kept issue.

    A dropped issue is not merged into the kept one: its documents would pull the representatives away from the seed.
    """
    kept: list[np.ndarray] = []
    centroids: list[np.ndarray] = []
    for index in sorted(range(len(issues)), key=lambda i: rank_keys[i]):
        members = issues[index]
        centroid = matrix[members].mean(axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        if any(float(other @ centroid) >= FOLD_SIMILARITY for other in centroids):
            continue
        kept.append(members)
        centroids.append(centroid)
    return kept


def pick_documents(
    members: Iterable[int],
    source_types: Sequence[str],
    sources: Sequence[str],
    dates: Sequence[date | None],
    titles: Sequence[str | None],
    sims: np.ndarray,
    *,
    similarity: float,
    title_similarity: float,
    window_days: int,
) -> list[int]:
    """Representative documents of one issue: per source type, one per source first, then the next closest ones.

    ``members`` is in ``cluster_issues`` order; the other sequences are indexed by its row positions and ``titles`` are
    ``normalize_title`` values. Near-duplicates (I1-3 rule) of any document picked so far are skipped.
    """
    positions = [int(i) for i in members]
    chosen: list[int] = []

    def is_duplicate(i: int) -> bool:
        for j in chosen:
            if not _within(dates[i], dates[j], window_days):
                continue
            same_title = titles[i] is not None and titles[i] == titles[j]
            if sims[i, j] >= similarity or (same_title and sims[i, j] >= title_similarity):
                return True
        return False

    for source_type in TYPE_ORDER:
        candidates = [i for i in positions if source_types[i] == source_type]
        picked: list[int] = []
        used_sources: set[str] = set()
        for one_per_source in (True, False):
            for i in candidates:
                if len(picked) == DOCS_PER_TYPE:
                    break
                if i in picked or (one_per_source and sources[i] in used_sources) or is_duplicate(i):
                    continue
                picked.append(i)
                used_sources.add(sources[i])
                chosen.append(i)
    return chosen


def issue_key(doc_ids: Iterable[int]) -> str:
    """Stable id of an issue: the same representative documents give the same key in any period or window."""
    joined = ",".join(str(i) for i in sorted(int(doc_id) for doc_id in doc_ids))
    return hashlib.sha256(f"{KEY_VERSION}|{joined}".encode()).hexdigest()[:12]
