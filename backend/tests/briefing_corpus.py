"""Shared F1-3 test corpus: a temporary DB whose document vectors have chosen cosines, and call-counting doubles."""

from __future__ import annotations

import math
from typing import Any
from pathlib import Path
from datetime import date, timedelta
from dataclasses import replace

import numpy as np
from fastapi import FastAPI

from app.main import create_app
from app.config import Settings, get_settings
from app.rag.service import RagService
from app.rag.briefing import BriefingService
from app.db.connection import init_db, db_session
from app.rag.retriever import HybridRetriever
from app.rag.vector_cache import VectorIndex, VectorIndexCache

DIM = 128
TOPICS = 16
TODAY = date(2026, 12, 23)
LONG_TEXT = "마이크론이 회계연도 1분기 실적을 발표했다. 고대역폭메모리 매출이 분기 최대치를 기록했고 다음 분기 전망도 시장 예상을 웃돌았다."


class NoEmbedder:
    """Embedder double: any embedding call is a test failure (a briefing uses stored vectors only)."""

    def __init__(self) -> None:
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    def embed_query(self, _text: str) -> np.ndarray:
        self.calls += 1
        raise AssertionError("the briefing must not call the embedding API")

    def embed_documents(self, *_args: Any, **_kwargs: Any) -> Any:
        self.calls += 1
        raise AssertionError("the briefing must not call the embedding API")


class CountingCache(VectorIndexCache):
    def __init__(self, *args: Any, force_none: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.get_index_calls = 0
        self.force_none = force_none

    def get_index(self) -> VectorIndex | None:
        self.get_index_calls += 1
        return None if self.force_none else super().get_index()


class BriefingCorpus:
    """Documents of topic ``t`` have cosine ``closeness`` with each other and 0 with every other topic."""

    def __init__(self, tmp_path: Path, **settings_patch: Any) -> None:
        self.db_path = tmp_path / "briefing.db"
        self.settings: Settings = replace(
            get_settings(),
            storage_mode="local",
            db_path=self.db_path,
            app_access_token=None,
            gemini_api_key=None,
            gemini_fallback_config_path=None,
            gemini_embedding_dim=DIM,
            mcp_local_data_dir=tmp_path / "mcp",
            telegram_local_data_dir=tmp_path / "telegram",
            # Off by default in the app; the corpus tests the summaries unless a test switches them off.
            **{"briefing_summary_enabled": True, **settings_patch},
        )
        init_db(self.db_path, settings=self.settings)
        self._n = 0

    def add(
        self,
        topic: int,
        source: str,
        *,
        source_type: str = "twitter",
        days: int = 0,
        closeness: float = 0.88,
        title: str | None = None,
        text: str = LONG_TEXT,
        summary: str | None = None,
        original_text: str = "",
        embed: bool = True,
    ) -> int:
        """Insert one document published ``days`` after TODAY; returns its id."""
        n = self._n
        self._n += 1
        pub = (TODAY + timedelta(days=days)).isoformat()
        row = {
            "canonical_url": f"https://example.com/{n}",
            "url": f"https://example.com/{n}",
            "external_id": str(n),
            "source_type": source_type,
            "source": source,
            "source_label": f"{source} label",
            "published_date": pub,
            "published_at": f"{pub}T01:02:03+00:00",
            "title": title if title is not None else f"문서 제목 고유번호 {n:04d}",
            "summary": summary,
            "clean_content": text,
            "original_text": original_text,
            "collected_ymd": pub.replace("-", ""),
            "created_at": "2026-12-23T00:00:00Z",
            "updated_at": "2026-12-23T00:00:00Z",
        }
        with db_session(self.db_path, settings=self.settings, commit=True) as conn:
            doc_id = int(
                conn.execute(
                    f"INSERT INTO contents ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
                    list(row.values()),
                ).lastrowid
            )
            if embed:
                vector = np.zeros(DIM, dtype=np.float16)
                vector[topic] = math.sqrt(closeness)
                vector[TOPICS + n] = math.sqrt(1.0 - closeness)  # an axis of its own keeps other documents apart
                conn.execute(
                    "INSERT INTO content_embeddings (content_id, model, dimensions, content_hash, embedding, embedded_at)"
                    " VALUES (?, 'test-model', ?, 'h', ?, '2026-12-23T00:00:00Z')",
                    (doc_id, DIM, vector.tobytes()),
                )
        return doc_id

    def issue(self, topic: int, sources: int = 3, **kwargs: Any) -> list[int]:
        """One document of the topic from each of ``sources`` X accounts."""
        return [self.add(topic, f"x{topic}_{k}", **kwargs) for k in range(sources)]

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with db_session(self.db_path, settings=self.settings, commit=True) as conn:
            conn.execute(sql, params)

    def cache(self, *, force_none: bool = False) -> CountingCache:
        return CountingCache(self.db_path, force_none=force_none)

    def app(self, *, force_none: bool = False, **settings_patch: Any) -> tuple[FastAPI, CountingCache, NoEmbedder]:
        """The API on this DB, without a Gemini key; ``settings_patch`` changes single settings."""
        settings = replace(self.settings, **settings_patch)
        cache, embedder = self.cache(force_none=force_none), NoEmbedder()
        retriever = HybridRetriever(settings=settings, embedder=embedder, vector_cache=cache)  # type: ignore[arg-type]
        rag = RagService(settings=settings, retriever=retriever, embedder=embedder)  # type: ignore[arg-type]
        app = create_app(settings=settings, embedder=embedder, rag_service=rag)  # type: ignore[arg-type]
        app.state.briefing_service = BriefingService(cache, self.db_path, settings, today_fn=lambda: TODAY)
        return app, cache, embedder
