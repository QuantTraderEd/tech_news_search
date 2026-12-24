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
import sqlite3
import weakref
import threading
from typing import Literal
from pathlib import Path
from datetime import UTC, date, datetime, timedelta
from collections import Counter, OrderedDict
from dataclasses import replace, dataclass
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from app.config import Settings
from app.rag.similar import _within, text_chars, _parse_date
from app.db.connection import db_session
from app.rag.retriever import normalize_title
from app.rag.vector_cache import VectorIndex, VectorPartition, VectorIndexCache
from app.search.repository import SearchFilters

# ``disabled`` is answered by the API route, before anything here runs.
BriefingStatus = Literal["ok", "empty", "unavailable", "disabled"]

PERIOD_DAYS = {"daily": 2, "weekly": 7}
# These values were chosen together by reading real issues, so they are constants instead of settings.
ISSUE_SIMILARITY = 0.84
SAME_SOURCE_SIMILARITY = 0.90
MIN_SOURCES = 3
# Shorter posts ("breaking", a bare link) match each other without being about the same thing.
MIN_DOC_CHARS = 40
ELIGIBILITY_PREFIX_CHARS = 600
FOLD_SIMILARITY = 0.93
MAX_CANDIDATE_ISSUES = 40
DOCS_PER_TYPE = 3
# The cosine matrix grows with the square of the window (100 MB at 5,000 documents).
MAX_WINDOW_DOCS = 5_000
DEFAULT_LIMIT = 7
MAX_LIMIT = 10
MAX_CACHED_BRIEFINGS = 32  # any ``date`` can be asked for, so the results need a bound
TYPE_ORDER = ("news", "twitter", "telegram")
# Part of every issue key: change it when the meaning of a key changes.
KEY_VERSION = "v2"

_WINDOW_SQL = f"""
SELECT id, source_type, source, source_label, published_date, published_at, title, url,
       substr(clean_content, 1, {ELIGIBILITY_PREFIX_CHARS}) AS head
FROM contents
WHERE published_date BETWEEN ? AND ?
"""


@dataclass(frozen=True)
class BriefingDoc:
    number: int  # 1-based citation number inside the issue
    id: int
    source_type: str
    source: str
    source_label: str
    published_date: str
    published_at: str
    title: str
    url: str
    score: float  # cosine to the seed


@dataclass(frozen=True)
class BriefingIssue:
    key: str
    rank: int
    title: str  # the seed's title, until a summary brings a better one
    source_count: int
    doc_count: int
    type_counts: dict[str, int]
    first_date: str
    last_date: str
    docs: tuple[BriefingDoc, ...]


@dataclass(frozen=True)
class Briefing:
    status: BriefingStatus
    period: str
    date: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    doc_count: int = 0  # embedded documents of the window, including those beyond MAX_WINDOW_DOCS
    eligible_count: int = 0
    truncated: bool = False
    issues: tuple[BriefingIssue, ...] = ()

    def find_issue(self, key: str) -> BriefingIssue | None:
        return next((issue for issue in self.issues if issue.key == key), None)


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
    """Stable id of an issue from its representative documents in number order (1..K).

    The order counts: a summary cached under the key cites documents by number, and the same documents can be numbered
    differently in another window, where another document is the seed.
    """
    joined = ",".join(str(int(doc_id)) for doc_id in doc_ids)
    return hashlib.sha256(f"{KEY_VERSION}|{joined}".encode()).hexdigest()[:12]


def briefing_without_issues(status: BriefingStatus, period: str, anchor: date | None) -> Briefing:
    """A briefing without issues; the window is filled in when its anchor day is known."""
    if anchor is None:
        return Briefing(status, period)
    date_from, date_to = window_for(period, anchor)
    return Briefing(status, period, date_to.isoformat(), date_from.isoformat(), date_to.isoformat())


def _utc_today() -> date:
    return datetime.now(UTC).date()


def _resolve_anchor(partition: VectorPartition | None, anchor: date | None, today: date) -> date | None:
    """The requested day, or the latest day with an embedded document (None when there is none)."""
    if anchor is not None or partition is None:
        return anchor
    # One document with a wrong future date must not move the window; one day of slack covers sources ahead of UTC.
    return _parse_date(partition.max_date((today + timedelta(days=1)).isoformat()))


def _compute(
    partition: VectorPartition | None, db_path: Path | str, settings: Settings, period: str, anchor: date | None
) -> Briefing:
    """The briefing (up to ``MAX_LIMIT`` issues) of the window ending on ``anchor``."""
    base = briefing_without_issues("empty", period, anchor)
    if partition is None or anchor is None:
        return base
    mask = partition.mask(SearchFilters(date_from=base.date_from, date_to=base.date_to))
    index_rows = np.flatnonzero(mask)
    if index_rows.size == 0:
        return base
    with db_session(db_path, settings=settings, read_only=True) as conn:
        by_id = {int(row["id"]): row for row in conn.execute(_WINDOW_SQL, (base.date_from, base.date_to))}

    # The index can be older than the DB: a document that is gone by now is left out.
    found = [(int(i), by_id[doc_id]) for i, doc_id in zip(index_rows, partition.ids[index_rows].tolist(), strict=True)
             if doc_id in by_id]
    doc_count = len(found)
    truncated = doc_count > MAX_WINDOW_DOCS
    if truncated:
        found.sort(key=lambda item: (item[1]["published_date"], item[1]["id"]), reverse=True)
        found = sorted(found[:MAX_WINDOW_DOCS], key=lambda item: item[0])  # back to id order (cluster_issues)
    rows = [row for _, row in found]
    eligible = np.array([text_chars(row["head"]) >= MIN_DOC_CHARS for row in rows], dtype=bool)
    # Stored vectors are unit length up to float16 rounding; they are not normalized again.
    matrix = partition.matrix[[i for i, _ in found]].astype(np.float32, copy=False)
    issues = _select_issues(rows, matrix, eligible, settings)
    return replace(
        base,
        status="ok" if issues else "empty",
        doc_count=doc_count,
        eligible_count=int(np.count_nonzero(eligible)),
        truncated=truncated,
        issues=issues,
    )


def _select_issues(
    rows: list[sqlite3.Row], matrix: np.ndarray, eligible: np.ndarray, settings: Settings
) -> tuple[BriefingIssue, ...]:
    if not eligible.any():
        return ()
    source_types = [row["source_type"] for row in rows]
    sources = [row["source"] for row in rows]
    code_of: dict[tuple[str, str], int] = {}
    codes = np.array([code_of.setdefault(pair, len(code_of)) for pair in zip(source_types, sources, strict=True)])
    sims = matrix @ matrix.T

    def rank_key(members: np.ndarray) -> tuple[int, int, int, int]:
        n_types = len({source_types[i] for i in members})
        return -len(set(codes[members].tolist())), -n_types, -len(members), rows[members[0]]["id"]

    candidates = cluster_issues(sims, codes, eligible)
    ranked = fold_similar(candidates, matrix, [rank_key(members) for members in candidates])[:MAX_LIMIT]
    dates = [_parse_date(row["published_date"]) for row in rows]
    titles = [normalize_title(row["title"]) for row in rows]
    issues: list[BriefingIssue] = []
    for rank, members in enumerate(ranked, start=1):
        picked = pick_documents(
            members,
            source_types,
            sources,
            dates,
            titles,
            sims,
            similarity=settings.rag_dedup_similarity,
            title_similarity=settings.rag_dedup_title_similarity,
            window_days=settings.rag_dedup_window_days,
        )
        seed = int(members[0])
        type_counts = Counter(source_types[i] for i in members)
        published = [rows[i]["published_date"] for i in members]
        issues.append(
            BriefingIssue(
                key=issue_key(rows[i]["id"] for i in picked),
                rank=rank,
                title=rows[seed]["title"],
                source_count=len(set(codes[members].tolist())),
                doc_count=len(members),
                type_counts={kind: type_counts[kind] for kind in TYPE_ORDER if type_counts[kind]},
                first_date=min(published),
                last_date=max(published),
                docs=tuple(
                    _briefing_doc(number, rows[i], float(sims[seed, i])) for number, i in enumerate(picked, start=1)
                ),
            )
        )
    return tuple(issues)


def _briefing_doc(number: int, row: sqlite3.Row, score: float) -> BriefingDoc:
    return BriefingDoc(
        number=number,
        id=int(row["id"]),
        source_type=row["source_type"],
        source=row["source"],
        source_label=row["source_label"],
        published_date=row["published_date"],
        published_at=row["published_at"],
        title=row["title"],
        url=row["url"],
        score=min(round(score, 4), 1.0),
    )


def build_briefing(
    cache: VectorIndexCache,
    db_path: Path | str,
    settings: Settings,
    *,
    period: str,
    anchor: date | None = None,
    today: date | None = None,
) -> Briefing:
    """Compute one briefing without any result cache (up to ``MAX_LIMIT`` issues)."""
    index = cache.get_index()  # the only snapshot used below
    if index is None:
        return briefing_without_issues("unavailable", period, anchor)
    partition = index.partition(settings.gemini_embedding_dim)
    return _compute(partition, db_path, settings, period, _resolve_anchor(partition, anchor, today or _utc_today()))


class BriefingService:
    """Briefings cached per (period, anchor day) for as long as the vector cache serves the same index."""

    def __init__(
        self,
        cache: VectorIndexCache,
        db_path: Path | str,
        settings: Settings,
        *,
        today_fn: Callable[[], date] | None = None,
    ) -> None:
        self._cache = cache
        self._db_path = db_path
        self._settings = settings
        self._today = today_fn or _utc_today
        # Serializes computations, so simultaneous requests for one briefing compute it once.
        self._lock = threading.Lock()
        self._results: OrderedDict[tuple[str, date], Briefing] = OrderedDict()
        # Weak: a strong reference would keep hundreds of MB of the previous index alive after a reload.
        self._index_ref: weakref.ref[VectorIndex] | None = None

    def get(self, period: str, anchor: date | None = None, limit: int = DEFAULT_LIMIT) -> Briefing:
        """The briefing of ``period`` ending on ``anchor`` (default: the latest day) with its top ``limit`` issues."""
        index = self._cache.get_index()  # before taking our lock: this one waits on the vector cache's own locks
        if index is None:
            return briefing_without_issues("unavailable", period, anchor)
        partition = index.partition(self._settings.gemini_embedding_dim)
        anchor = _resolve_anchor(partition, anchor, self._today())
        if anchor is None:
            return briefing_without_issues("empty", period, None)
        with self._lock:
            if self._index_ref is None or self._index_ref() is not index:
                self._results.clear()
                self._index_ref = weakref.ref(index)
            briefing = self._results.get((period, anchor))
            if briefing is None:
                briefing = _compute(partition, self._db_path, self._settings, period, anchor)
                self._results[(period, anchor)] = briefing
                if len(self._results) > MAX_CACHED_BRIEFINGS:
                    self._results.popitem(last=False)
            else:
                self._results.move_to_end((period, anchor))
        return replace(briefing, issues=briefing.issues[:limit])

    def find_issue(self, period: str, anchor: date | None, key: str) -> BriefingIssue | None:
        """The issue with ``key`` in the current briefing, None when there is none (any more)."""
        return self.get(period, anchor, MAX_LIMIT).find_issue(key)
