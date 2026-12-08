"""Incremental 768-dim float16 semantic embedder using Gemini (gemini-embedding-001) + SQLite BLOBs."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from app.config import Settings, get_settings
from app.db.connection import db_session, init_db

logger = logging.getLogger(__name__)

_RETRY_INFO_TYPE = "type.googleapis.com/google.rpc.RetryInfo"


class EmbeddingRateLimitError(RuntimeError):
    """Raised when a rate-limit (429) delay exceeds the caller's allowed server-side wait."""

    def __init__(self, message: str, *, retry_after_sec: float) -> None:
        super().__init__(message)
        self.retry_after_sec = retry_after_sec


@dataclass
class EmbedStats:
    """Metrics returned after an incremental embedding pass."""

    model: str
    dimensions: int
    candidates: int = 0
    embedded_count: int = 0
    skipped_unchanged: int = 0
    failed_batches: int = 0
    api_calls: int = 0
    elapsed_ms: float = 0.0
    error: str | None = None
    # Paging / time-budget / rate-limit pause fields (I4-2 2·3단계)
    has_more: bool = False
    remaining_candidates: int = 0
    retry_after_sec: float | None = None
    stopped_reason: str = "completed"


def build_embedding_text(
    *,
    title: str,
    summary: str | None = None,
    clean_content: str = "",
    original_text: str = "",
    source_label: str = "",
    max_chars: int = 2400,
) -> str:
    """Build compact, high-signal bilingual text representation for semantic embedding."""
    parts: list[str] = []
    if source_label:
        parts.append(f"[{source_label}]")
    if title:
        parts.append(title.strip())
    if summary and summary.strip():
        parts.append(f"요약: {summary.strip()}")
    if clean_content and clean_content.strip():
        parts.append(clean_content.strip()[:1500])
    if original_text and original_text.strip() and original_text.strip() != clean_content.strip():
        parts.append(original_text.strip()[:600])

    combined = "\n".join(parts).strip()
    if len(combined) > max_chars:
        combined = combined[:max_chars].rstrip()
    return combined


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest of embedding input text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_embedding_hash(
    *,
    title: str,
    summary: str | None = None,
    clean_content: str = "",
    original_text: str = "",
) -> str:
    """Return the label-independent change-detection hash stored in content_embeddings.content_hash.

    The text sent to Gemini still starts with ``[source_label]``, but the hash covers only the
    semantic body (title/summary/clean_content/original_text, with the same truncation rules), so
    renaming a channel's display label in config.py never triggers a paid re-embedding.
    """
    return compute_content_hash(
        build_embedding_text(
            title=title,
            summary=summary,
            clean_content=clean_content,
            original_text=original_text,
            source_label="",
        )
    )


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Normalize a 1D float32 vector to unit L2 length (safely returning zeros if norm is 0)."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def pack_embedding(values: Sequence[float] | np.ndarray) -> bytes:
    """L2-normalize and serialize a vector as compact float16 bytes (1,536 bytes for 768 dims)."""
    normed = l2_normalize(np.asarray(values, dtype=np.float32))
    return normed.astype(np.float16).tobytes()


def unpack_embedding(blob: bytes, dimensions: int | None = None) -> np.ndarray:
    """Deserialize float16 SQLite BLOB back into a float32 numpy vector."""
    arr = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
    if dimensions is not None and arr.size != dimensions:
        raise ValueError(f"Expected {dimensions} embedding dims, got {arr.size}.")
    return arr


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    body = getattr(exc, "details", None)
    if not isinstance(body, dict):
        return None
    err = body.get("error", body)
    details = err.get("details") if isinstance(err, dict) else None
    if not isinstance(details, list):
        return None
    for item in details:
        if not isinstance(item, dict) or item.get("@type") != _RETRY_INFO_TYPE:
            continue
        raw_delay = item.get("retryDelay")
        if isinstance(raw_delay, str) and raw_delay.endswith("s"):
            try:
                sec = float(raw_delay[:-1])
                if math.isfinite(sec) and sec > 0:
                    return sec
            except ValueError:
                continue
    return None


def _is_rate_limit_error(exc: Exception) -> bool:
    if getattr(exc, "code", None) == 429:
        return True
    msg = str(exc).lower()
    return "resource_exhausted" in msg or "429" in msg


def _is_retryable_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (429, 500, 503, 504):
        return True
    if _is_rate_limit_error(exc):
        return True
    name = type(exc).__name__.lower()
    return any(tok in name for tok in ("timeout", "networkerror", "connection", "remoteprotocol"))


class GeminiEmbedder:
    """Batch semantic embedder persisting 768d float16 vectors into SQLite content_embeddings."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        genai_client: Any | None = None,
        embed_fn: Callable[[list[str], str], list[list[float]]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_attempts: int = 4,
        base_retry_delay: float = 5.0,
        max_retry_delay: float = 60.0,
    ) -> None:
        self.settings = settings or get_settings()
        self._genai_client = genai_client
        self._embed_fn = embed_fn
        self._sleep_fn = sleep_fn
        self._max_attempts = max(max_attempts, 1)
        self._base_retry_delay = base_retry_delay
        self._max_retry_delay = max_retry_delay

    def is_configured(self) -> bool:
        return (
            self._embed_fn is not None
            or self._genai_client is not None
            or bool(self.settings.resolve_gemini_api_key())
        )

    def _get_client(self) -> Any:
        if self._genai_client is None:
            api_key = self.settings.resolve_gemini_api_key()
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not configured for embeddings.")
            from google import genai

            self._genai_client = genai.Client(api_key=api_key)
        return self._genai_client

    def _call_embed_api(self, texts: list[str], task_type: str) -> list[list[float]]:
        if self._embed_fn is not None:
            return self._embed_fn(texts, task_type)

        from google.genai import types

        client = self._get_client()
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.settings.gemini_embedding_dim,
        )
        response = client.models.embed_content(
            model=self.settings.gemini_embedding_model,
            contents=texts,
            config=config,
        )
        embeddings = getattr(response, "embeddings", None) or []
        vectors: list[list[float]] = []
        for emb in embeddings:
            vals = getattr(emb, "values", None)
            if vals is None:
                raise RuntimeError("Gemini embed_content response contained an empty embedding vector.")
            vectors.append(list(vals))
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Gemini embed_content count mismatch: sent {len(texts)}, received {len(vectors)}."
            )
        return vectors

    def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        max_wait_seconds: float | None = None,
    ) -> list[np.ndarray]:
        """Embed a batch of texts with retry backoff on 429/503/network errors.

        When ``max_wait_seconds`` is set and a 429 rate-limit delay exceeds it, raises
        ``EmbeddingRateLimitError`` immediately instead of sleeping inside the server (so HTTP
        proxies like Firebase Hosting's 60s timeout are not exceeded).
        """
        if not texts:
            return []

        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                raw_vectors = self._call_embed_api(texts, task_type)
                return [l2_normalize(np.asarray(vec, dtype=np.float32)) for vec in raw_vectors]
            except Exception as exc:
                last_exc = exc
                is_rate_limit = _is_rate_limit_error(exc)
                server_delay = _extract_retry_delay_seconds(exc)
                if server_delay is not None:
                    delay = min(server_delay + 1.0, self._max_retry_delay)
                else:
                    delay = min(self._base_retry_delay * (2 ** (attempt - 1)), self._max_retry_delay)
                if is_rate_limit and max_wait_seconds is not None and delay > max_wait_seconds:
                    raise EmbeddingRateLimitError(
                        f"{type(exc).__name__}: {exc}",
                        retry_after_sec=delay,
                    ) from exc
                if attempt >= self._max_attempts or not _is_retryable_error(exc):
                    raise
                logger.warning(
                    "Embedding batch failed (%s). Retrying in %.1fs (attempt %d/%d)...",
                    type(exc).__name__,
                    delay,
                    attempt,
                    self._max_attempts,
                )
                self._sleep_fn(delay)

        assert last_exc is not None
        raise last_exc

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single user question using RETRIEVAL_QUERY task type."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")
        return self.embed_texts([cleaned], task_type="RETRIEVAL_QUERY")[0]

    def embed_pending(
        self,
        db_path: Path | str | None = None,
        *,
        batch_size: int = 50,
        max_items: int | None = None,
        source_type: str | None = None,
        time_budget_sec: float | None = None,
        fail_fast_on_rate_limit: bool = False,
        fast_scan: bool = False,
    ) -> EmbedStats:
        """Incrementally embed missing or changed rows in contents, committing each batch safely.

        With ``fast_scan=True`` (used by paged web sync), SQL narrows candidates to unembedded rows
        first and then rows with ``contents.updated_at >= content_embeddings.embedded_at``, avoiding
        full-table SHA-256 hashing on every page. With ``time_budget_sec`` and/or
        ``fail_fast_on_rate_limit=True``, stops cleanly between batches (preserving committed work)
        and returns ``has_more=True`` / ``retry_after_sec`` so the client can resume safely.
        """
        started = time.perf_counter()
        target_db = db_path if db_path is not None else self.settings.db_path
        init_db(target_db, settings=self.settings)

        model = self.settings.gemini_embedding_model
        dim = self.settings.gemini_embedding_dim
        stats = EmbedStats(model=model, dimensions=dim)

        if not self.is_configured():
            stats.error = "GEMINI_API_KEY is not configured; skipped embedding."
            stats.stopped_reason = "error"
            stats.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return stats

        batch_sz = max(1, min(int(batch_size), 100))
        scoped_type = source_type if (source_type and source_type != "all") else None

        with db_session(target_db, settings=self.settings, commit=False) as conn:
            pending, hash_migrations, has_more_beyond_limit = self._collect_pending_rows(
                conn,
                model=model,
                dim=dim,
                scoped_type=scoped_type,
                max_items=max_items,
                fast_scan=fast_scan,
                stats=stats,
            )

            if hash_migrations:
                self._migrate_legacy_hashes(conn, hash_migrations)

            stats.candidates = len(pending)
            processed_in_loop = 0
            for idx in range(0, len(pending), batch_sz):
                if (
                    idx > 0
                    and time_budget_sec is not None
                    and (time.perf_counter() - started) >= time_budget_sec
                ):
                    stats.stopped_reason = "time_budget"
                    break

                chunk = pending[idx : idx + batch_sz]
                texts = [item[2] for item in chunk]
                max_wait = 0.0 if fail_fast_on_rate_limit else None
                try:
                    stats.api_calls += 1
                    vectors = self.embed_texts(
                        texts,
                        task_type="RETRIEVAL_DOCUMENT",
                        max_wait_seconds=max_wait,
                    )
                except EmbeddingRateLimitError as exc:
                    stats.retry_after_sec = round(exc.retry_after_sec, 1)
                    stats.stopped_reason = "rate_limited"
                    logger.info(
                        "Rate limit (429) hit during paged embedding; pausing for client retry in %.1fs "
                        "(%d embedded so far).",
                        stats.retry_after_sec,
                        stats.embedded_count,
                    )
                    break
                except Exception as exc:
                    stats.failed_batches += 1
                    stats.error = f"{type(exc).__name__}: {exc}"
                    stats.stopped_reason = "error"
                    logger.error("Stopping embedding run after batch failure: %s", stats.error)
                    break

                now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                with conn:
                    conn.executemany(
                        """
                        INSERT INTO content_embeddings (
                            content_id, model, dimensions, content_hash, embedding, embedded_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(content_id) DO UPDATE SET
                            model = excluded.model,
                            dimensions = excluded.dimensions,
                            content_hash = excluded.content_hash,
                            embedding = excluded.embedding,
                            embedded_at = excluded.embedded_at
                        """,
                        [
                            (
                                content_id,
                                model,
                                len(vec),
                                content_hash,
                                pack_embedding(vec),
                                now_iso,
                            )
                            for (content_id, content_hash, _), vec in zip(chunk, vectors)
                        ],
                    )
                stats.embedded_count += len(chunk)
                processed_in_loop += len(chunk)

            unprocessed_in_batch = max(len(pending) - processed_in_loop, 0)
            if stats.stopped_reason == "completed" and has_more_beyond_limit:
                stats.stopped_reason = "max_items"

            if has_more_beyond_limit:
                missing_count = self._count_missing_embeddings(
                    conn,
                    model=model,
                    dim=dim,
                    scoped_type=scoped_type,
                )
                stats.remaining_candidates = max(missing_count, unprocessed_in_batch + 1)
            else:
                stats.remaining_candidates = unprocessed_in_batch

            stats.has_more = (
                stats.remaining_candidates > 0 and stats.stopped_reason != "error"
            )

        stats.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return stats

    @staticmethod
    def _count_missing_embeddings(
        conn: Any,
        *,
        model: str,
        dim: int,
        scoped_type: str | None,
    ) -> int:
        params: list[Any] = [model, dim]
        scope_sql = ""
        if scoped_type:
            scope_sql = "AND c.source_type = ?"
            params.append(scoped_type)
        row = conn.execute(
            f"""
            SELECT COUNT(*) FROM contents c
            LEFT JOIN content_embeddings e ON e.content_id = c.id
            WHERE (e.content_id IS NULL OR e.model != ? OR e.dimensions != ?)
            {scope_sql}
            """,
            params,
        ).fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _evaluate_candidate_row(
        row: Any,
        *,
        model: str,
        dim: int,
        stats: EmbedStats,
        hash_migrations: list[tuple[int, str, str]],
    ) -> tuple[int, str, str] | None:
        emb_text = build_embedding_text(
            title=row["title"],
            summary=row["summary"],
            clean_content=row["clean_content"],
            original_text=row["original_text"],
            source_label=row["source_label"],
        )
        if not emb_text:
            return None
        content_hash = compute_embedding_hash(
            title=row["title"],
            summary=row["summary"],
            clean_content=row["clean_content"],
            original_text=row["original_text"],
        )
        stored_hash = row["emb_hash"]
        if row["emb_model"] == model and row["emb_dim"] == dim and stored_hash is not None:
            if stored_hash == content_hash:
                stats.skipped_unchanged += 1
                return None
            # Legacy hash = sha256 of the full label-prefixed text. A match means the body is
            # unchanged, so only the stored hash is upgraded (no Gemini API call).
            legacy_hash = compute_content_hash(emb_text)
            if stored_hash == legacy_hash:
                stats.skipped_unchanged += 1
                hash_migrations.append((int(row["id"]), legacy_hash, content_hash))
                return None
        return (int(row["id"]), content_hash, emb_text)

    @classmethod
    def _collect_pending_rows(
        cls,
        conn: Any,
        *,
        model: str,
        dim: int,
        scoped_type: str | None,
        max_items: int | None,
        fast_scan: bool,
        stats: EmbedStats,
    ) -> tuple[list[tuple[int, str, str]], list[tuple[int, str, str]], bool]:
        pending: list[tuple[int, str, str]] = []
        hash_migrations: list[tuple[int, str, str]] = []
        has_more_beyond_limit = False

        def _consume_cursor(cur: Any) -> bool:
            nonlocal has_more_beyond_limit
            try:
                for row in cur:
                    candidate = cls._evaluate_candidate_row(
                        row,
                        model=model,
                        dim=dim,
                        stats=stats,
                        hash_migrations=hash_migrations,
                    )
                    if candidate is None:
                        continue
                    if max_items is not None and len(pending) >= max_items:
                        has_more_beyond_limit = True
                        return True
                    pending.append(candidate)
            finally:
                cur.close()
            return False

        if fast_scan:
            scope_clause = "AND c.source_type = ?" if scoped_type else ""
            params1: list[Any] = [model, dim]
            if scoped_type:
                params1.append(scoped_type)
            cur1 = conn.execute(
                f"""
                SELECT
                    c.id, c.source_label, c.title, c.summary, c.clean_content, c.original_text,
                    e.model AS emb_model, e.dimensions AS emb_dim, e.content_hash AS emb_hash
                FROM contents c
                LEFT JOIN content_embeddings e ON e.content_id = c.id
                WHERE (e.content_id IS NULL OR e.model != ? OR e.dimensions != ?)
                {scope_clause}
                ORDER BY c.published_date DESC, c.id DESC
                """,
                params1,
            )
            if not _consume_cursor(cur1):
                params2: list[Any] = [model, dim]
                if scoped_type:
                    params2.append(scoped_type)
                cur2 = conn.execute(
                    f"""
                    SELECT
                        c.id, c.source_label, c.title, c.summary, c.clean_content, c.original_text,
                        e.model AS emb_model, e.dimensions AS emb_dim, e.content_hash AS emb_hash
                    FROM contents c
                    JOIN content_embeddings e ON e.content_id = c.id
                    WHERE e.model = ? AND e.dimensions = ? AND c.updated_at >= e.embedded_at
                    {scope_clause}
                    ORDER BY c.published_date DESC, c.id DESC
                    """,
                    params2,
                )
                _consume_cursor(cur2)
        else:
            where_sql = "WHERE c.source_type = ?" if scoped_type else ""
            params: list[Any] = [scoped_type] if scoped_type else []
            cur = conn.execute(
                f"""
                SELECT
                    c.id, c.source_label, c.title, c.summary, c.clean_content, c.original_text,
                    e.model AS emb_model, e.dimensions AS emb_dim, e.content_hash AS emb_hash
                FROM contents c
                LEFT JOIN content_embeddings e ON e.content_id = c.id
                {where_sql}
                ORDER BY c.published_date DESC, c.id DESC
                """,
                params,
            )
            _consume_cursor(cur)

        return pending, hash_migrations, has_more_beyond_limit

    @staticmethod
    def _migrate_legacy_hashes(
        conn: Any,
        migrations: list[tuple[int, str, str]],
        *,
        chunk_size: int = 1000,
    ) -> int:
        """Rewrite legacy label-inclusive content_hash values to label-independent ones in place.

        Committed before any API batch so the upgrade survives a later embedding failure. The
        ``content_hash = legacy`` guard avoids clobbering a hash another process just rewrote.
        """
        migrated = 0
        for idx in range(0, len(migrations), chunk_size):
            chunk = migrations[idx : idx + chunk_size]
            with conn:
                cur = conn.executemany(
                    "UPDATE content_embeddings SET content_hash = ? WHERE content_id = ? AND content_hash = ?",
                    [(new_hash, content_id, legacy_hash) for content_id, legacy_hash, new_hash in chunk],
                )
                migrated += max(cur.rowcount, 0)
        logger.info(
            "Migrated %d legacy embedding hashes to label-independent hashes without API calls.",
            migrated,
        )
        return migrated


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for backfilling or incrementally updating content_embeddings."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Generate SQLite float16 embeddings via Gemini.")
    parser.add_argument("--batch-size", type=int, default=50, help="Batch size per API call (1-100)")
    parser.add_argument("--max-items", type=int, default=None, help="Maximum pending items to embed")
    parser.add_argument(
        "--source-type",
        default="all",
        choices=("all", "news", "twitter", "telegram"),
        help="Optional source_type filter",
    )
    args = parser.parse_args(argv)

    embedder = GeminiEmbedder()
    stats = embedder.embed_pending(
        batch_size=args.batch_size,
        max_items=args.max_items,
        source_type=args.source_type,
    )
    print(json.dumps(stats.__dict__, ensure_ascii=False, indent=2))
    return 1 if stats.failed_batches > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
