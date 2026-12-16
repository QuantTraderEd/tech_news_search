"""F2-1: documents similar to one document, from other sources, using only stored embeddings.

``find_similar`` answers ``GET /api/v1/contents/{id}/similar``. It reads the reference document's stored vector
from the shared RAG ``VectorIndexCache`` (I2-1) and never calls the embedding API. The rule was calibrated by
reading real documents (``doc/plans/DEV_PLAN_F2_1_SIMILAR_CONTENTS_20261216.md``):

1. reference row missing -> None (404); reference text shorter than ``MIN_REF_CHARS`` -> ``too_short``
2. one ``get_index()`` snapshot; None -> ``unavailable``; no stored vector -> ``no_embedding``
3. top ``POOL`` neighbours published within ``WINDOW_DAYS`` of the reference, excluding the reference itself and
   (``cross_source``) every document of the same (source_type, source)
4. keep cosine >= ``settings.similar_min_score``; drop candidates shorter than ``MIN_CAND_CHARS``
5. drop verbatim reposts of the reference (same normalized title, <= 2 days, cosine >= ``REPOST_SIMILARITY``)
6. drop near-duplicates of an already kept candidate (I1-3 rule, ``settings.rag_dedup_*``); slots are not refilled
7. at most ``ceil(limit / 2)`` per source_type, then fill the remaining slots by score; sort by score
"""

from __future__ import annotations

import re
import math
from typing import Literal
from pathlib import Path
from datetime import date, timedelta
from dataclasses import field, dataclass
from collections.abc import Sequence

import numpy as np

from app.config import Settings
from app.db.connection import db_session
from app.rag.retriever import normalize_title
from app.rag.vector_cache import VectorIndexCache
from app.search.repository import SearchFilters

SimilarStatus = Literal["ok", "too_short", "no_embedding", "unavailable", "disabled"]

WINDOW_DAYS = 60
MIN_REF_CHARS = 20
MIN_CAND_CHARS = 20
POOL = 60
REPOST_SIMILARITY = 0.90
# Days between a candidate and the reference within which a same-title candidate counts as a repost (I1-3 value).
REPOST_WINDOW_DAYS = 2

_NOISE_RE = re.compile(r"(https?://\S+|www\.\S+|t\.co/\S*|\S+\.(?:com|kr|net|io|ly)/\S*|@\w+)")
_SPACE_RE = re.compile(r"\s+")

_ROW_COLUMNS = "id, source_type, source, source_label, published_date, published_at, title, url, clean_content"


def text_chars(text: str | None) -> int:
    """Length of the text without URLs, bare domains with a path and @mentions, whitespace collapsed."""
    return len(_SPACE_RE.sub(" ", _NOISE_RE.sub(" ", text or "")).strip())


@dataclass(frozen=True)
class SimilarItem:
    id: int
    source_type: str
    source: str
    source_label: str
    published_date: str
    published_at: str
    title: str
    url: str
    score: float


@dataclass(frozen=True)
class SimilarResult:
    content_id: int
    status: SimilarStatus
    items: list[SimilarItem] = field(default_factory=list)


def _parse_date(value: object) -> date | None:
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _within(a: date | None, b: date | None, days: int) -> bool:
    return a is not None and b is not None and abs((a - b).days) <= days


def _apply_type_cap(ranked: Sequence[tuple[int, float]], types: dict[int, str], limit: int) -> list[tuple[int, float]]:
    """At most ceil(limit/2) per source_type in score order, then fill the free slots by score; sorted by score."""
    per_type = math.ceil(limit / 2)
    chosen: list[tuple[int, float]] = []
    picked: set[int] = set()
    counts: dict[str, int] = {}
    for doc_id, score in ranked:
        if len(chosen) >= limit:
            break
        kind = types[doc_id]
        if counts.get(kind, 0) < per_type:
            chosen.append((doc_id, score))
            picked.add(doc_id)
            counts[kind] = counts.get(kind, 0) + 1
    for doc_id, score in ranked:
        if len(chosen) >= limit:
            break
        if doc_id not in picked:
            chosen.append((doc_id, score))
            picked.add(doc_id)
    chosen.sort(key=lambda hit: -hit[1])
    return chosen


def find_similar(
    cache: VectorIndexCache,
    db_path: Path | str,
    settings: Settings,
    content_id: int,
    *,
    limit: int = 6,
    cross_source: bool = True,
) -> SimilarResult | None:
    """Similar documents of ``content_id`` (None when the document does not exist)."""
    # Read-only: this endpoint never writes, and a read-write handle that closes last would checkpoint and unlink
    # ``<db>-wal`` by path (the hazard the vector cache's watcher avoids around snapshot replacement).
    with db_session(db_path, settings=settings, read_only=True) as conn:
        ref = conn.execute(f"SELECT {_ROW_COLUMNS} FROM contents WHERE id = ?", (content_id,)).fetchone()
        if ref is None:
            return None
        if text_chars(ref["clean_content"]) < MIN_REF_CHARS:
            return SimilarResult(content_id, "too_short")

        index = cache.get_index()  # the only snapshot used below
        if index is None:
            return SimilarResult(content_id, "unavailable")
        partition = None
        ref_vector: np.ndarray | None = None
        for candidate_partition in index.partitions.values():
            found = candidate_partition.vectors([content_id])
            if content_id in found:
                partition, ref_vector = candidate_partition, found[content_id]
                break
        if partition is None or ref_vector is None:
            return SimilarResult(content_id, "no_embedding")

        ref_date = _parse_date(ref["published_date"])
        if ref_date is None:  # no window can be built: show nothing rather than months-apart look-alikes
            return SimilarResult(content_id, "ok")
        window = timedelta(days=WINDOW_DAYS)
        filters = SearchFilters(date_from=(ref_date - window).isoformat(), date_to=(ref_date + window).isoformat())
        hits = partition.top_k(
            ref_vector,
            POOL,
            filters=filters,
            exclude_ids=[content_id],
            exclude_source=(ref["source_type"], ref["source"]) if cross_source else None,
            block_rows=cache.block_rows,
        )
        hits = [(doc_id, score) for doc_id, score in hits if score >= settings.similar_min_score]
        if not hits:
            return SimilarResult(content_id, "ok")

        ids = [doc_id for doc_id, _ in hits]
        marks = ", ".join("?" for _ in ids)
        rows = {
            int(row["id"]): row
            for row in conn.execute(f"SELECT {_ROW_COLUMNS} FROM contents WHERE id IN ({marks})", ids).fetchall()
        }

    hits = [(doc_id, score) for doc_id, score in hits if doc_id in rows]
    hits = [(doc_id, score) for doc_id, score in hits if text_chars(rows[doc_id]["clean_content"]) >= MIN_CAND_CHARS]

    ref_title = normalize_title(ref["title"])
    dates = {doc_id: _parse_date(rows[doc_id]["published_date"]) for doc_id, _ in hits}
    titles = {doc_id: normalize_title(rows[doc_id]["title"]) for doc_id, _ in hits}
    vectors = partition.vectors([doc_id for doc_id, _ in hits])
    window_days = settings.rag_dedup_window_days
    kept: list[tuple[int, float]] = []
    for doc_id, score in hits:
        if (
            ref_title is not None
            and titles[doc_id] == ref_title
            and _within(dates[doc_id], ref_date, REPOST_WINDOW_DAYS)
            and score >= REPOST_SIMILARITY
        ):
            continue  # the reader is already looking at this text
        duplicate = False
        for kept_id, _ in kept:
            if not _within(dates[doc_id], dates[kept_id], window_days):
                continue
            cosine = float(vectors[doc_id] @ vectors[kept_id])
            same_title = titles[doc_id] is not None and titles[doc_id] == titles[kept_id]
            if cosine >= settings.rag_dedup_similarity or (same_title and cosine >= settings.rag_dedup_title_similarity):
                duplicate = True
                break
        if not duplicate:
            kept.append((doc_id, score))

    types = {doc_id: str(rows[doc_id]["source_type"]) for doc_id, _ in kept}
    chosen = _apply_type_cap(kept, types, limit)
    items = [
        SimilarItem(
            id=doc_id,
            source_type=rows[doc_id]["source_type"],
            source=rows[doc_id]["source"],
            source_label=rows[doc_id]["source_label"],
            published_date=rows[doc_id]["published_date"],
            published_at=rows[doc_id]["published_at"],
            title=rows[doc_id]["title"],
            url=rows[doc_id]["url"],
            score=round(score, 4),
        )
        for doc_id, score in chosen
    ]
    return SimilarResult(content_id, "ok", items)
