"""In-memory vector index cache for hybrid RAG retrieval (I2-1).

``VectorIndexCache`` loads every ``content_embeddings`` row joined with its ``contents`` filter columns
once into contiguous NumPy matrices (one partition per embedding dimension) and answers cosine top-k
queries without touching SQLite again until the database actually changes.

Filter semantics mirror ``app.search.repository._build_source_where`` exactly. The two expressions
whose SQL semantics are easy to get subtly wrong in Python (``TRIM(summary)`` and
``json_each(categories)``) are evaluated by SQLite itself during the load.

Change detection (see ``doc/plans/DEV_PLAN_I2_1_VECTOR_MATRIX_CACHE_20261208.md`` §3.5):

1. Fast path: the DB / ``-wal`` filesystem fingerprint equals the cached one and every file was last
   modified outside the racy window -> serve without any SQL (same rule as ``SearchRepository``).
2. Otherwise ``PRAGMA data_version`` on a persistent **read-only** watcher connection tells whether any
   connection committed since the index was loaded: unchanged -> re-arm the fast path, changed -> reload.
3. A different ``(st_dev, st_ino)`` (snapshot ``os.replace``) reopens the watcher and reloads.

With ``chunks_enabled`` the same load also reads ``content_chunks`` (I1-1 phase 2) into per-dimension
``ChunkPartition``s that share the filter semantics; chunk writes are commits too, so they reload the index.
"""

from __future__ import annotations

import time
import bisect
import logging
import sqlite3
import threading
import urllib.parse
from typing import Any, Literal, ClassVar
from pathlib import Path
from dataclasses import field, replace, dataclass
from collections.abc import Iterable, Sequence

import numpy as np

from app.rag.chunks import ChunkBest, best_chunk_per_doc
from app.search.repository import _VALID_SOURCE_TYPES, SearchFilters, _stat_signature, _parse_filter_csv

logger = logging.getLogger(__name__)

StorageDType = Literal["float32", "float16"]

_FileStat = tuple[int, int, int, int, int]
_Fingerprint = tuple[str, _FileStat, _FileStat | None]
_Ident = tuple[int, int]

_LOAD_CHUNK_ROWS = 4096

_COUNT_SQL = """
SELECT e.dimensions, COUNT(*)
FROM content_embeddings e
JOIN contents c ON c.id = e.content_id
GROUP BY e.dimensions
"""

# has_summary reuses the exact SQL expression of _build_source_where so TRIM() semantics cannot drift.
_LOAD_SQL = """
SELECT
    e.content_id,
    e.dimensions,
    e.embedding,
    c.source_type,
    c.source,
    c.published_date,
    (c.summary IS NOT NULL AND TRIM(c.summary) != '') AS has_summary,
    c.categories
FROM content_embeddings e
JOIN contents c ON c.id = e.content_id
ORDER BY e.content_id
"""

_CHUNK_TABLE_SQL = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'content_chunks'"

_CHUNK_COUNT_SQL = """
SELECT ch.dimensions, COUNT(*)
FROM content_chunks ch
JOIN contents c ON c.id = ch.content_id
GROUP BY ch.dimensions
"""

# Same filter columns as _LOAD_SQL, attached to every chunk of the document.
_CHUNK_LOAD_SQL = """
SELECT
    ch.content_id,
    ch.dimensions,
    ch.embedding,
    c.source_type,
    c.source,
    c.published_date,
    (c.summary IS NOT NULL AND TRIM(c.summary) != '') AS has_summary,
    c.categories,
    ch.chunk_index,
    ch.char_start,
    ch.char_end
FROM content_chunks ch
JOIN contents c ON c.id = ch.content_id
ORDER BY ch.content_id, ch.chunk_index
"""

# Only text values can equal the text parameters of `json_each.value IN (?, ...)`.
_CATEGORY_VALUES_SQL = "SELECT value FROM json_each(?) WHERE typeof(value) = 'text'"


# ----------------------------------------------------------------------------------------------
# Immutable index snapshot
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Vocab:
    """Exact-match string vocabulary backing an int32 code column."""

    values: tuple[Any, ...]
    index: dict[Any, int]

    @classmethod
    def encode(cls, raw: Sequence[Any]) -> tuple[_Vocab, np.ndarray]:
        index: dict[Any, int] = {}
        codes = np.empty(len(raw), dtype=np.int32)
        for i, value in enumerate(raw):
            code = index.get(value)
            if code is None:
                code = len(index)
                index[value] = code
            codes[i] = code
        return cls(tuple(index), index), codes

    def codes_of(self, tokens: Iterable[str]) -> list[int]:
        return [self.index[t] for t in tokens if t in self.index]


def _readonly(arr: np.ndarray) -> np.ndarray:
    arr.flags.writeable = False
    return arr


def _isin(codes: np.ndarray, wanted: list[int]) -> np.ndarray:
    if not wanted:
        return np.zeros(codes.shape[0], dtype=bool)
    if len(wanted) == 1:
        return codes == wanted[0]
    return np.isin(codes, np.asarray(wanted, dtype=codes.dtype))


class VectorPartition:
    """Immutable vectors + filter metadata for every embedding of one dimension, ordered by content_id."""

    def __init__(
        self,
        *,
        dim: int,
        ids: np.ndarray,
        matrix: np.ndarray,
        source_types: Sequence[Any],
        sources: Sequence[Any],
        published_dates: Sequence[Any],
        has_summary: Sequence[Any],
        categories: Sequence[Any],
        category_values: dict[Any, frozenset[str]],
    ) -> None:
        n = int(ids.shape[0])
        if matrix.shape != (n, dim):
            raise ValueError(f"matrix shape {matrix.shape} does not match ({n}, {dim})")
        self.dim = dim
        self.ids = _readonly(ids)
        self.matrix = _readonly(matrix)
        self._source_type_vocab, codes = _Vocab.encode(source_types)
        self._source_type_codes = _readonly(codes)
        self._source_vocab, codes = _Vocab.encode(sources)
        self._source_codes = _readonly(codes)
        self._category_vocab, codes = _Vocab.encode(categories)
        self._category_codes = _readonly(codes)
        self._category_sets = tuple(category_values.get(v, frozenset()) for v in self._category_vocab.values)
        self._has_summary = _readonly(np.fromiter((bool(v) for v in has_summary), dtype=bool, count=n))
        self._date_vocab, self._date_codes, self._date_valid = self._encode_dates(published_dates)

    # -- construction helpers ------------------------------------------------------------------

    @staticmethod
    def _encode_dates(raw: Sequence[Any]) -> tuple[list[str], np.ndarray, np.ndarray | None]:
        """Rank-encode published_date so text range filters become integer comparisons.

        Python ``str`` ordering (code points) equals SQLite BINARY collation on UTF-8 (memcmp), so
        ``code >= bisect_left(vocab, date_from)`` <=> ``published_date >= date_from``. Non-text
        values follow SQLite's cross-type order (numbers < text < blobs); NULL never matches.
        """
        vocab = sorted({v for v in raw if isinstance(v, str)})
        rank = {v: i for i, v in enumerate(vocab)}
        codes = np.empty(len(raw), dtype=np.int32)
        valid: np.ndarray | None = None
        for i, value in enumerate(raw):
            if isinstance(value, str):
                codes[i] = rank[value]
            elif isinstance(value, (int, float)):
                codes[i] = -1
            elif value is None:
                if valid is None:
                    valid = np.ones(len(raw), dtype=bool)
                valid[i] = False
                codes[i] = -1
            else:  # BLOB sorts after every text value
                codes[i] = len(vocab)
        return vocab, _readonly(codes), (_readonly(valid) if valid is not None else None)

    # -- introspection -------------------------------------------------------------------------

    @property
    def size(self) -> int:
        return int(self.ids.shape[0])

    @property
    def nbytes(self) -> int:
        arrays = (
            self.ids,
            self.matrix,
            self._source_type_codes,
            self._source_codes,
            self._category_codes,
            self._has_summary,
            self._date_codes,
        )
        return int(sum(a.nbytes for a in arrays))

    def rows_for(self, content_ids: Iterable[int]) -> np.ndarray:
        """Row positions for content_ids (``-1`` where the id has no vector in this partition)."""
        wanted = np.fromiter((int(x) for x in content_ids), dtype=np.int64)
        if wanted.size == 0 or self.size == 0:
            return np.full(wanted.shape[0], -1, dtype=np.int64)
        pos = np.searchsorted(self.ids, wanted)
        clipped = np.minimum(pos, self.size - 1)
        return np.where(self.ids[clipped] == wanted, clipped, -1).astype(np.int64)

    def vectors(self, content_ids: Iterable[int]) -> dict[int, np.ndarray]:
        """Return float32 copies of the stored vectors for the content_ids that have one."""
        ids = list(content_ids)
        rows = self.rows_for(ids)
        return {
            int(cid): self.matrix[int(r)].astype(np.float32)
            for cid, r in zip(ids, rows, strict=True)
            if r >= 0
        }

    # -- filtering -----------------------------------------------------------------------------

    def _category_mask(self, wanted: list[str]) -> np.ndarray:
        wanted_set = set(wanted)
        codes = [code for code, values in enumerate(self._category_sets) if values & wanted_set]
        return _isin(self._category_codes, codes)

    def mask(self, filters: SearchFilters | None) -> np.ndarray | None:
        """Boolean row mask equivalent to ``_build_source_where(filters, apply_source_type_filter=True)``.

        Returns None when no condition applies (every row qualifies).
        """
        if filters is None:
            return None

        media_list = _parse_filter_csv(filters.media, lower=True)
        twitter_list = _parse_filter_csv(filters.twitter_user, lower=True, strip_at=True)
        telegram_list = _parse_filter_csv(filters.telegram_channel, lower=True, strip_at=True)
        category_list = _parse_filter_csv(filters.category, lower=False)
        explicit_types = _parse_filter_csv(filters.source_type, lower=True)
        selected_types = [t for t in explicit_types if t in _VALID_SOURCE_TYPES]

        if selected_types:
            target_types = selected_types
        else:
            implied: list[str] = []
            if media_list or category_list:
                implied.append("news")
            if twitter_list:
                implied.append("twitter")
            if telegram_list:
                implied.append("telegram")
            target_types = implied if implied else list(_VALID_SOURCE_TYPES)

        mask: np.ndarray | None = None
        if not (
            len(target_types) == len(_VALID_SOURCE_TYPES)
            and not (media_list or twitter_list or telegram_list or category_list)
        ):
            mask = np.zeros(self.size, dtype=bool)
            for source_type in target_types:
                branch = _isin(self._source_type_codes, self._source_type_vocab.codes_of([source_type]))
                if source_type == "news":
                    if media_list:
                        branch &= _isin(self._source_codes, self._source_vocab.codes_of(media_list))
                    if category_list:
                        branch &= self._category_mask(category_list)
                elif source_type == "twitter":
                    if twitter_list:
                        branch &= _isin(self._source_codes, self._source_vocab.codes_of(twitter_list))
                elif source_type == "telegram":
                    if telegram_list:
                        branch &= _isin(self._source_codes, self._source_vocab.codes_of(telegram_list))
                mask |= branch

        def _and(current: np.ndarray | None, extra: np.ndarray) -> np.ndarray:
            return extra if current is None else current & extra

        if filters.date_from:
            lo = bisect.bisect_left(self._date_vocab, filters.date_from)
            mask = _and(mask, self._date_codes >= lo)
        if filters.date_to:
            hi = bisect.bisect_right(self._date_vocab, filters.date_to) - 1
            mask = _and(mask, self._date_codes <= hi)
        if (filters.date_from or filters.date_to) and self._date_valid is not None:
            mask = _and(mask, self._date_valid)
        if filters.has_summary:
            mask = _and(mask, self._has_summary)
        return mask

    def source_mask(self, source_type: str, source: str) -> np.ndarray:
        """Rows whose ``source_type`` and ``source`` both equal the given values exactly (no case folding)."""
        type_codes = self._source_type_vocab.codes_of([source_type])
        source_codes = self._source_vocab.codes_of([source])
        if not type_codes or not source_codes:
            return np.zeros(self.size, dtype=bool)
        return (self._source_type_codes == type_codes[0]) & (self._source_codes == source_codes[0])

    def max_date(self, upper: str | None = None) -> str | None:
        """Latest text ``published_date`` (at most ``upper``, inclusive) among the rows, None when there is none."""
        # Every vocabulary entry comes from a row, so the sorted vocabulary answers without scanning the codes.
        end = len(self._date_vocab) if upper is None else bisect.bisect_right(self._date_vocab, upper)
        return self._date_vocab[end - 1] if end else None

    # -- scoring -------------------------------------------------------------------------------

    def _prepare_query(self, query: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(np.asarray(query, dtype=np.float32).ravel())
        if q.shape[0] != self.dim:
            raise ValueError(f"query has {q.shape[0]} dims, partition has {self.dim}")
        return q

    def scores(self, query: np.ndarray, rows: np.ndarray | None = None, *, block_rows: int = 4096) -> np.ndarray:
        """float32 dot products of the query with every row (or only ``rows``).

        float32 storage scans with a single BLAS ``gemv``. Sparse row subsets are gathered and scored
        ``block_rows`` at a time. float16 storage is upcast block by block, so no full float32 copy
        of the matrix is ever allocated.
        """
        q = self._prepare_query(query)
        matrix = self.matrix
        is_f32 = matrix.dtype == np.float32
        if rows is None:
            if is_f32:
                return matrix @ q
            total = self.size
        else:
            total = int(rows.shape[0])
            if is_f32 and total * 2 >= self.size:
                return (matrix @ q)[rows]

        out = np.empty(total, dtype=np.float32)
        if total == 0:
            return out
        block = max(1, min(int(block_rows), total))
        buf32 = np.empty((block, self.dim), dtype=np.float32)
        gather = None if (rows is None or is_f32) else np.empty((block, self.dim), dtype=matrix.dtype)
        for start in range(0, total, block):
            stop = min(start + block, total)
            n = stop - start
            dst = buf32[:n]
            if rows is None:
                np.copyto(dst, matrix[start:stop])
            elif is_f32:
                np.take(matrix, rows[start:stop], axis=0, out=dst, mode="clip")
            else:
                assert gather is not None
                np.take(matrix, rows[start:stop], axis=0, out=gather[:n], mode="clip")
                np.copyto(dst, gather[:n])
            np.matmul(dst, q, out=out[start:stop])
        return out

    def top_k(
        self,
        query: np.ndarray,
        k: int,
        *,
        filters: SearchFilters | None = None,
        exclude_ids: Iterable[int] | None = None,
        exclude_source: tuple[str, str] | None = None,
        block_rows: int = 4096,
    ) -> list[tuple[int, float]]:
        """Top-k ``(content_id, score)`` by descending dot product among rows passing the filters.

        ``exclude_source=(source_type, source)`` also drops every row whose source_type and source both equal it
        (exact match, F2-1 "other sources only"). Without it the result and the code path are unchanged.
        """
        if k <= 0 or self.size == 0:
            return []
        mask = self.mask(filters)
        if exclude_ids is not None:
            excluded = self.rows_for(exclude_ids)
            excluded = excluded[excluded >= 0]
            if excluded.size:
                mask = np.ones(self.size, dtype=bool) if mask is None else mask.copy()
                mask[excluded] = False
        if exclude_source is not None:
            same_source = self.source_mask(*exclude_source)
            if same_source.any():
                mask = np.ones(self.size, dtype=bool) if mask is None else mask.copy()
                mask[same_source] = False

        rows = None if mask is None else np.flatnonzero(mask)
        if rows is not None and rows.size == 0:
            return []
        scores = self.scores(query, rows, block_rows=block_rows)
        candidate_ids = self.ids if rows is None else self.ids[rows]

        n = int(scores.shape[0])
        k = min(int(k), n)
        if k < n:
            top_idx = np.argpartition(scores, -k)[-k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        else:
            top_idx = np.argsort(scores)[::-1]
        return [(int(candidate_ids[i]), float(scores[i])) for i in top_idx]


class ChunkPartition:
    """Chunk vectors of one dimension (I1-1 phase 2): a ``VectorPartition`` keyed by the owning content_id.

    ``vectors.ids`` repeats the content_id of every chunk (sorted by content_id, then chunk_index), which the mask
    and scoring code handle as-is; only ``rows_for``/``vectors`` assume unique ids and are not used here.
    """

    def __init__(
        self, vectors: VectorPartition, *, chunk_indexes: np.ndarray, starts: np.ndarray, ends: np.ndarray
    ) -> None:
        n = vectors.size
        if not (chunk_indexes.shape[0] == starts.shape[0] == ends.shape[0] == n):
            raise ValueError("chunk metadata length does not match the chunk matrix")
        self.vectors = vectors
        self.chunk_indexes = _readonly(chunk_indexes)
        self.starts = _readonly(starts)
        self.ends = _readonly(ends)

    @property
    def dim(self) -> int:
        return self.vectors.dim

    @property
    def size(self) -> int:
        return self.vectors.size

    @property
    def nbytes(self) -> int:
        return self.vectors.nbytes + int(self.chunk_indexes.nbytes + self.starts.nbytes + self.ends.nbytes)

    def best_per_doc(
        self, query: np.ndarray, *, filters: SearchFilters | None = None, block_rows: int = 4096
    ) -> ChunkBest:
        """Best chunk (highest dot product) of every document whose chunks pass the filters."""
        if self.size == 0:
            return ChunkBest.empty()
        mask = self.vectors.mask(filters)
        rows = None if mask is None else np.flatnonzero(mask)
        if rows is not None and rows.size == 0:
            return ChunkBest.empty()
        scores = self.vectors.scores(query, rows, block_rows=block_rows)
        sel = slice(None) if rows is None else rows
        return best_chunk_per_doc(
            self.vectors.ids[sel], scores, self.chunk_indexes[sel], self.starts[sel], self.ends[sel]
        )


@dataclass(frozen=True)
class VectorIndex:
    """Immutable snapshot of all embeddings, partitioned by dimension (+ optional chunk partitions)."""

    partitions: dict[int, VectorPartition]
    load_ms: float = 0.0
    skipped_rows: int = 0
    chunk_partitions: dict[int, ChunkPartition] = field(default_factory=dict)

    def partition(self, dim: int) -> VectorPartition | None:
        return self.partitions.get(int(dim))

    def chunk_partition(self, dim: int) -> ChunkPartition | None:
        return self.chunk_partitions.get(int(dim))

    @property
    def size(self) -> int:
        return sum(p.size for p in self.partitions.values())

    @property
    def chunk_size(self) -> int:
        return sum(p.size for p in self.chunk_partitions.values())

    @property
    def nbytes(self) -> int:
        return sum(p.nbytes for p in self.partitions.values()) + sum(
            p.nbytes for p in self.chunk_partitions.values()
        )


class _PartitionBuilder:
    def __init__(self, dim: int, capacity: int, dtype: np.dtype) -> None:
        self.dim = dim
        self.matrix = np.empty((capacity, dim), dtype=dtype)
        self.ids = np.empty(capacity, dtype=np.int64)
        self.count = 0
        self.pending_ids: list[int] = []
        self.pending_blobs: list[bytes] = []
        self.source_types: list[Any] = []
        self.sources: list[Any] = []
        self.dates: list[Any] = []
        self.has_summary: list[Any] = []
        self.categories: list[Any] = []
        # Chunk partitions only (I1-1 phase 2).
        self.chunk_indexes: list[int] = []
        self.starts: list[int] = []
        self.ends: list[int] = []

    def flush(self) -> None:
        n = len(self.pending_blobs)
        if not n:
            return
        stop = self.count + n
        if stop > self.matrix.shape[0]:
            raise ValueError("content_embeddings changed during load (run it inside one read transaction)")
        chunk = np.frombuffer(b"".join(self.pending_blobs), dtype=np.float16).reshape(n, self.dim)
        np.copyto(self.matrix[self.count : stop], chunk)
        self.ids[self.count : stop] = self.pending_ids
        self.count = stop
        self.pending_ids.clear()
        self.pending_blobs.clear()

    def build(self, category_values: dict[Any, frozenset[str]]) -> VectorPartition:
        self.flush()
        # Row slices of a C-contiguous array stay contiguous; unused capacity only exists for skipped rows.
        ids = self.ids[: self.count]
        matrix = self.matrix[: self.count]
        order = None
        if ids.size > 1 and not bool(np.all(ids[1:] > ids[:-1])):
            order = np.argsort(ids, kind="stable")
            ids, matrix = ids[order], matrix[order]

        def _ordered(values: list[Any]) -> list[Any]:
            return values if order is None else [values[int(i)] for i in order]

        return VectorPartition(
            dim=self.dim,
            ids=ids,
            matrix=matrix,
            source_types=_ordered(self.source_types),
            sources=_ordered(self.sources),
            published_dates=_ordered(self.dates),
            has_summary=_ordered(self.has_summary),
            categories=_ordered(self.categories),
            category_values=category_values,
        )

    def build_chunks(self, category_values: dict[Any, frozenset[str]]) -> ChunkPartition:
        self.flush()
        n = self.count
        ids = self.ids[:n]
        matrix = self.matrix[:n]
        chunk_indexes = np.asarray(self.chunk_indexes, dtype=np.int32)
        starts = np.asarray(self.starts, dtype=np.int64)
        ends = np.asarray(self.ends, dtype=np.int64)
        order = None
        if n > 1 and not bool(np.all(ids[1:] >= ids[:-1])):  # SQL already orders by (content_id, chunk_index)
            order = np.lexsort((chunk_indexes, ids))
            ids, matrix = ids[order], matrix[order]
            chunk_indexes, starts, ends = chunk_indexes[order], starts[order], ends[order]

        def _ordered(values: list[Any]) -> list[Any]:
            return values if order is None else [values[int(i)] for i in order]

        vectors = VectorPartition(
            dim=self.dim,
            ids=ids,
            matrix=matrix,
            source_types=_ordered(self.source_types),
            sources=_ordered(self.sources),
            published_dates=_ordered(self.dates),
            has_summary=_ordered(self.has_summary),
            categories=_ordered(self.categories),
            category_values=category_values,
        )
        return ChunkPartition(vectors, chunk_indexes=chunk_indexes, starts=starts, ends=ends)


def _new_builders(conn: sqlite3.Connection, count_sql: str, dtype: np.dtype) -> dict[int, _PartitionBuilder]:
    builders: dict[int, _PartitionBuilder] = {}
    for dim, count in conn.execute(count_sql).fetchall():
        if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 and count:
            builders[dim] = _PartitionBuilder(dim, int(count), dtype)
    return builders


def _consume_rows(
    cursor: sqlite3.Cursor, builders: dict[int, _PartitionBuilder], distinct_categories: set[Any], *, chunks: bool
) -> int:
    """Append every valid row to the builder of its dimension; returns the number of skipped rows."""
    skipped = 0
    while True:
        rows = cursor.fetchmany(_LOAD_CHUNK_ROWS)
        if not rows:
            break
        for row in rows:
            content_id, dim, blob, source_type, source, published_date, has_summary, categories = row[:8]
            builder = builders.get(dim) if isinstance(dim, int) else None
            if builder is None or not isinstance(blob, bytes) or len(blob) != dim * 2:
                skipped += 1
                continue
            builder.pending_ids.append(int(content_id))
            builder.pending_blobs.append(blob)
            builder.source_types.append(source_type)
            builder.sources.append(source)
            builder.dates.append(published_date)
            builder.has_summary.append(has_summary)
            builder.categories.append(categories)
            if chunks:
                builder.chunk_indexes.append(int(row[8]))
                builder.starts.append(int(row[9]))
                builder.ends.append(int(row[10]))
            distinct_categories.add(categories)
        for builder in builders.values():
            builder.flush()
    return skipped


def load_vector_index(
    conn: sqlite3.Connection, *, storage_dtype: StorageDType = "float32", include_chunks: bool = False
) -> VectorIndex:
    """Load every valid embedding (``len(blob) == dimensions * 2``) with its filter metadata.

    With ``include_chunks`` the ``content_chunks`` vectors are loaded too (skipped when the table does not exist).
    Run inside one read transaction so the matrix, metadata and any version token agree.
    """
    started = time.perf_counter()
    dtype = np.dtype(np.float32 if storage_dtype == "float32" else np.float16)
    distinct_categories: set[Any] = set()
    builders = _new_builders(conn, _COUNT_SQL, dtype)
    skipped = _consume_rows(conn.execute(_LOAD_SQL), builders, distinct_categories, chunks=False)

    chunk_builders: dict[int, _PartitionBuilder] = {}
    if include_chunks and conn.execute(_CHUNK_TABLE_SQL).fetchone() is not None:
        chunk_builders = _new_builders(conn, _CHUNK_COUNT_SQL, dtype)
        if chunk_builders:
            skipped += _consume_rows(conn.execute(_CHUNK_LOAD_SQL), chunk_builders, distinct_categories, chunks=True)

    category_values: dict[Any, frozenset[str]] = {}
    for raw in distinct_categories:
        try:
            values = conn.execute(_CATEGORY_VALUES_SQL, (raw,)).fetchall()
            category_values[raw] = frozenset(str(v[0]) for v in values)
        except sqlite3.Error:
            # Malformed JSON: the SQL path would raise; treat the row as having no categories.
            category_values[raw] = frozenset()

    partitions = {dim: b.build(category_values) for dim, b in builders.items() if b.count}
    chunk_partitions = {dim: b.build_chunks(category_values) for dim, b in chunk_builders.items() if b.count}
    return VectorIndex(
        partitions=partitions,
        load_ms=(time.perf_counter() - started) * 1000.0,
        skipped_rows=skipped,
        chunk_partitions=chunk_partitions,
    )


# ----------------------------------------------------------------------------------------------
# Change-detecting, thread-safe cache
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _CacheState:
    index: VectorIndex
    ident: _Ident
    watcher_epoch: int
    data_version: int
    fingerprint: _Fingerprint
    stable: bool


@dataclass
class VectorCacheStats:
    builds: int = 0
    fast_hits: int = 0
    verified_hits: int = 0
    fallbacks: int = 0
    invalidations: int = 0
    last_build_ms: float | None = None
    rows: int = 0
    chunk_rows: int = 0
    nbytes: int = 0
    errors: list[str] = field(default_factory=list)


class VectorIndexCache:
    """Process-wide, thread-safe, change-detecting cache of the embedding matrix.

    ``get_index()`` / ``search()`` / ``get_vectors()`` return ``None`` whenever the cache cannot be
    used (disabled, ``:memory:``/URI database, missing file, load error). Callers then fall back to
    their direct SQL path.
    """

    # Files modified within this window of the fingerprint capture may share a timestamp tick with a
    # later same-size write, so such fingerprints are re-verified with PRAGMA data_version.
    RACY_WINDOW_NS: ClassVar[int] = 2_000_000_000

    def __init__(
        self,
        db_path: Path | str,
        *,
        enabled: bool = True,
        storage_dtype: StorageDType = "float32",
        block_rows: int = 4096,
        busy_timeout_ms: int = 5000,
        mmap_size_bytes: int = 0,
        chunks_enabled: bool = False,
    ) -> None:
        if storage_dtype not in ("float32", "float16"):
            raise ValueError(f"unsupported storage_dtype: {storage_dtype!r}")
        raw = str(db_path)
        cacheable = enabled and raw not in ("", ":memory:") and not raw.startswith("file:")
        self._path: str | None = str(Path(raw).expanduser()) if cacheable else None
        self.storage_dtype: StorageDType = storage_dtype
        self.block_rows = max(1, int(block_rows))
        self._busy_timeout_ms = max(int(busy_timeout_ms), 0)
        self._mmap_size_bytes = max(int(mmap_size_bytes), 0)
        # I1-1 phase 2: also load content_chunks vectors (search_chunks() returns None when disabled).
        self.chunks_enabled = bool(chunks_enabled)

        self._state: _CacheState | None = None
        self._generation = 0
        self._state_lock = threading.Lock()
        # Serializes watcher-connection use (verification + reload): this is the single-flight lock.
        self._db_lock = threading.Lock()
        self._watcher: sqlite3.Connection | None = None
        self._watcher_ident: _Ident | None = None
        self._watcher_epoch = 0
        self._watcher_stale = False
        self._stats = VectorCacheStats()

    # -- public API ----------------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._path is not None

    @property
    def stats(self) -> VectorCacheStats:
        with self._state_lock:
            return replace(self._stats, errors=list(self._stats.errors))

    def invalidate(self) -> None:
        """Drop the cached index; the next lookup reloads (results of an in-flight reload are discarded)."""
        with self._state_lock:
            self._state = None
            self._generation += 1
            self._watcher_stale = True
            self._stats.invalidations += 1
            self._stats.rows = 0
            self._stats.chunk_rows = 0
            self._stats.nbytes = 0

    def close(self) -> None:
        """Invalidate and close the read-only watcher connection."""
        self.invalidate()
        with self._db_lock:
            self._close_watcher()

    def get_index(self) -> VectorIndex | None:
        """Return an index that reflects the current database contents, loading it if needed."""
        if self._path is None:
            return None
        captured = self._capture()
        if captured is None:
            return self._fallback()
        fingerprint, _ = captured
        state = self._state
        if state is not None and state.stable and state.fingerprint == fingerprint:
            self._bump("fast_hits")
            return state.index

        with self._db_lock:
            with self._state_lock:
                generation = self._generation
            captured = self._capture()
            if captured is None:
                return self._fallback()
            fingerprint, stable = captured
            state = self._state
            if state is not None and state.stable and state.fingerprint == fingerprint:
                self._bump("fast_hits")
                return state.index

            ident: _Ident = (fingerprint[1][0], fingerprint[1][1])
            try:
                conn = self._ensure_watcher(ident)
                if conn is None:
                    return self._fallback()
                if state is not None and state.ident == ident and state.watcher_epoch == self._watcher_epoch:
                    if _data_version(conn) == state.data_version:
                        # Fingerprint was captured before reading data_version, so content at capture
                        # time equals the cached snapshot: re-arm the fast path with it.
                        self._publish(replace(state, fingerprint=fingerprint, stable=stable), generation)
                        self._bump("verified_hits")
                        return state.index
                index, version = self._load(conn)
            except (sqlite3.Error, ValueError, MemoryError) as exc:
                logger.warning("Vector index cache load failed; falling back to SQL scan: %s", exc)
                self._close_watcher()
                with self._state_lock:
                    self._stats.errors = (self._stats.errors + [str(exc)])[-5:]
                return self._fallback()

            new_state = _CacheState(
                index=index,
                ident=ident,
                watcher_epoch=self._watcher_epoch,
                data_version=version,
                fingerprint=fingerprint,
                stable=stable,
            )
            with self._state_lock:
                self._stats.builds += 1
                self._stats.last_build_ms = index.load_ms
            self._publish(new_state, generation)
            logger.info(
                "Vector index cache loaded %d vectors + %d chunk vectors (%d dims, %.1f MB, %s) in %.1f ms",
                index.size,
                index.chunk_size,
                len(index.partitions),
                index.nbytes / 1e6,
                self.storage_dtype,
                index.load_ms,
            )
            return index

    def search(
        self,
        query_vec: np.ndarray,
        *,
        filters: SearchFilters | None = None,
        limit: int,
        exclude_ids: Iterable[int] | None = None,
    ) -> list[tuple[int, float]] | None:
        """Top-``limit`` ``(content_id, cosine)`` among vectors with the query's dimension, or None if unusable."""
        index = self.get_index()
        if index is None:
            return None
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        partition = index.partition(int(q.shape[0]))
        if partition is None:
            return []
        return partition.top_k(q, limit, filters=filters, exclude_ids=exclude_ids, block_rows=self.block_rows)

    def search_chunks(
        self, query_vec: np.ndarray, *, filters: SearchFilters | None = None
    ) -> ChunkBest | None:
        """Best chunk per document among chunk vectors with the query's dimension; None if unusable or disabled."""
        if not self.chunks_enabled:
            return None
        index = self.get_index()
        if index is None:
            return None
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        partition = index.chunk_partition(int(q.shape[0]))
        if partition is None:
            return ChunkBest.empty()
        return partition.best_per_doc(q, filters=filters, block_rows=self.block_rows)

    def get_vectors(self, content_ids: Iterable[int], *, dim: int | None = None) -> dict[int, np.ndarray] | None:
        """Stored vectors (float32 copies) by content_id without any embedding API call, or None if unusable."""
        index = self.get_index()
        if index is None:
            return None
        ids = list(content_ids)
        if dim is not None:
            partition = index.partition(dim)
            return partition.vectors(ids) if partition is not None else {}
        found: dict[int, np.ndarray] = {}
        for partition in index.partitions.values():
            found.update(partition.vectors(ids))
        return found

    # -- internals -----------------------------------------------------------------------------

    def _bump(self, counter: str) -> None:
        with self._state_lock:
            setattr(self._stats, counter, getattr(self._stats, counter) + 1)

    def _fallback(self) -> None:
        self._bump("fallbacks")
        return None

    def _capture(self) -> tuple[_Fingerprint, bool] | None:
        """Return (fingerprint, stable) like SearchRepository._capture_fingerprint, or None if no DB file."""
        assert self._path is not None
        now_ns = time.time_ns()
        main = _stat_signature(self._path)
        if main is None:
            return None
        wal = _stat_signature(self._path + "-wal")
        if wal is not None and wal[0][2] == 0:
            wal = None  # an empty WAL holds no frames
        newest_mtime = max(main[1], wal[1] if wal else main[1])
        stable = newest_mtime < now_ns - self.RACY_WINDOW_NS
        return (self._path, main[0], wal[0] if wal else None), stable

    def _publish(self, state: _CacheState, generation: int) -> None:
        with self._state_lock:
            if generation != self._generation:
                return  # invalidated meanwhile: the caller still gets its (fresh) result
            self._state = state
            self._stats.rows = state.index.size
            self._stats.chunk_rows = state.index.chunk_size
            self._stats.nbytes = state.index.nbytes

    def _close_watcher(self) -> None:
        if self._watcher is not None:
            try:
                self._watcher.close()
            except sqlite3.Error:
                pass
        self._watcher = None
        self._watcher_ident = None

    def _ensure_watcher(self, ident: _Ident) -> sqlite3.Connection | None:
        """Return the read-only watcher connection bound to the file with ``ident`` (caller holds _db_lock).

        Read-only matters: a read-write connection checkpoints and deletes ``<path>-wal`` *by path* when
        it is the last one to close, which would hit the new database after a snapshot os.replace().
        """
        assert self._path is not None
        with self._state_lock:
            stale = self._watcher_stale
            self._watcher_stale = False
        if self._watcher is not None and not stale and self._watcher_ident == ident:
            return self._watcher
        self._close_watcher()

        uri = "file:" + urllib.parse.quote(self._path) + "?mode=ro"
        conn = sqlite3.connect(
            uri,
            uri=True,
            timeout=max(self._busy_timeout_ms / 1000.0, 1.0),
            check_same_thread=False,
            isolation_level=None,
        )
        try:
            conn.execute("PRAGMA query_only = ON")
            conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
            if self._mmap_size_bytes:
                conn.execute(f"PRAGMA mmap_size = {self._mmap_size_bytes}")
            _data_version(conn)
        except sqlite3.Error:
            conn.close()
            raise
        after = _stat_signature(self._path)
        if after is None or (after[0][0], after[0][1]) != ident:
            conn.close()  # file swapped while opening: cannot tell which inode we hold
            return None
        self._watcher = conn
        self._watcher_ident = ident
        self._watcher_epoch += 1
        return conn

    def _load(self, conn: sqlite3.Connection) -> tuple[VectorIndex, int]:
        conn.execute("BEGIN")
        try:
            version = _data_version(conn)  # starts the read snapshot the load below sees
            index = load_vector_index(conn, storage_dtype=self.storage_dtype, include_chunks=self.chunks_enabled)
        finally:
            if conn.in_transaction:
                conn.execute("COMMIT")
        return index, version


def _data_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA data_version").fetchone()[0])
