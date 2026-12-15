"""I5-6 §7.1 T15 ~ T21: the sync floor check (R8) and the unchanged behaviour without a floor (R9).

Local sync reads tmp_path JSON files; the GCS cases use tests/fake_gcs.py. Embedding is off or a fake embedder.
No real GCS or Gemini call. Test ids refer to doc/plans/DEV_PLAN_I5_6_RETENTION_ROLLING_20261211.md §7.1.
"""

from __future__ import annotations

import json
import sqlite3
import dataclasses
from typing import Any
from pathlib import Path
from dataclasses import replace

import pytest

from app.config import Settings, get_settings
from app.ingestion import sync_service as sync_module
from tests.fake_gcs import FakeStorageClient
from app.db.connection import init_db, db_session
from app.ingestion.sync_service import SyncResult, SyncService

FLOOR = "2025-12-01"
FIXED_NOW = "2026-12-11T00:00:00Z"


def _settings(tmp_path: Path, data: Path, **overrides: Any) -> Settings:
    return replace(
        get_settings(),
        storage_mode="local",  # type: ignore[arg-type]
        db_path=tmp_path / "search.db",
        mcp_local_data_dir=data / "mcp",
        telegram_local_data_dir=data / "telegram",
        gcs_bucket_name="test-bucket",
        gcs_news_data_prefix="news_data",
        gcs_snapshot_blob="search_db/news_search.db.zst",
        **overrides,
    )


def _tg(msg_id: int, date: str, text: str, channel: str = "d_ticker") -> dict[str, Any]:
    return {
        "id": msg_id,
        "date": f"{date}T10:00:00+00:00",
        "text": text,
        "views": 10,
        "forwards": 1,
        "url": f"https://t.me/{channel}/{msg_id}",
        "has_media": False,
        "media_type": None,
    }


def _write_tg(data: Path, ymd: str, messages: list[dict[str, Any]], channel: str = "d_ticker") -> None:
    folder = data / "telegram" / ymd
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"telegram_{channel}_{ymd}.json").write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")


def _write_news(data: Path, items: list[tuple[str, str, str]]) -> None:
    (data / "mcp").mkdir(parents=True, exist_ok=True)
    payload = [
        {"title": title, "url": url, "published_date": date, "content": f"{title} 본문 내용입니다."}
        for url, date, title in items
    ]
    (data / "mcp" / "etnews_it_articles.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _set_floor(cfg: Settings, floor: str = FLOOR) -> None:
    init_db(cfg.db_path, settings=cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            "INSERT INTO retention_state (id, floor_date, retention_months, updated_at) VALUES (1, ?, 12, 'u') "
            "ON CONFLICT(id) DO UPDATE SET floor_date = excluded.floor_date",
            (floor,),
        )


def _rows(cfg: Settings, table: str, order: str) -> list[tuple[Any, ...]]:
    with db_session(cfg.db_path, settings=cfg, read_only=True) as conn:
        return [tuple(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY {order}")]


def _dates(cfg: Settings) -> dict[str, str]:
    with db_session(cfg.db_path, settings=cfg, read_only=True) as conn:
        return {r[0]: r[1] for r in conn.execute("SELECT canonical_url, published_date FROM contents")}


def _mixed_inputs(data: Path) -> None:
    """Files with documents on both sides of FLOOR (including one file that mixes both, case E)."""
    _write_tg(data, "20251120", [_tg(1, "2025-11-20", "11월 메모\n\nHBM 공급 점검."), _tg(2, "2025-11-30", "11월 말\n\nDRAM.")])
    _write_tg(data, "20251201", [_tg(3, "2025-11-29", "늦게 올라온 글\n\n본문."), _tg(4, "2025-12-01", "12월 첫날\n\n본문.")])
    _write_tg(data, "20260105", [_tg(5, "2026-01-05", "1월\n\n본문.")])
    _write_news(
        data,
        [
            ("https://etnews.com/a1", "2025-11-03", "옛 기사"),
            ("https://etnews.com/a2", "2025-12-15", "새 기사"),
        ],
    )


# ---------------------------------------------------------------------------------------------
# T15 no floor: identical to the 42b4a9a path (R9), including RETENTION_ENABLED=false with a stored floor (T18)
# ---------------------------------------------------------------------------------------------


def _comparable(result: SyncResult) -> dict[str, Any]:
    out = dataclasses.asdict(result)
    for key in ("elapsed_ms", "skipped_retention", "retention_floor"):
        out.pop(key)
    return out


def test_t15_r9_without_floor_sync_equals_the_path_without_the_check(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "data"
    _mixed_inputs(data)
    monkeypatch.setattr(sync_module, "_utc_now_iso", lambda: FIXED_NOW)
    original = sync_module._upsert_content
    calls: list[str | None] = []

    def recording(conn: sqlite3.Connection, rec: Any, **kwargs: Any) -> str:
        calls.append(kwargs.get("retention_floor"))
        return original(conn, rec, **kwargs)

    def without_check(conn: sqlite3.Connection, rec: Any, **kwargs: Any) -> str:
        kwargs.pop("retention_floor", None)  # the pre-I5-6 call
        return original(conn, rec, **kwargs)

    runs: dict[str, tuple[Settings, SyncResult]] = {}
    for name in ("baseline", "no_floor", "disabled_with_floor"):
        (tmp_path / name).mkdir()
        cfg = _settings(tmp_path / name, data)
        if name == "disabled_with_floor":
            cfg = replace(cfg, retention_enabled=False)
            _set_floor(cfg)
        monkeypatch.setattr(sync_module, "_upsert_content", without_check if name == "baseline" else recording)
        runs[name] = (cfg, SyncService(cfg).sync_local(upload_snapshot=False))

    base_cfg, base = runs["baseline"]
    assert base.inserted_count == 7
    for name in ("no_floor", "disabled_with_floor"):
        cfg, result = runs[name]
        assert _comparable(result) == _comparable(base), name
        assert (result.skipped_retention, result.retention_floor) == (0, None)
        assert _rows(cfg, "contents", "id") == _rows(base_cfg, "contents", "id")
        assert _rows(cfg, "synced_files", "file_key") == _rows(base_cfg, "synced_files", "file_key")
    assert calls and set(calls) == {None}


# ---------------------------------------------------------------------------------------------
# T16 ~ T18 with a floor
# ---------------------------------------------------------------------------------------------


def test_t16_r8_floor_skips_only_new_documents_and_keeps_updates(tmp_path: Path) -> None:
    data = tmp_path / "data"
    cfg = _settings(tmp_path, data)
    # Before any floor: A (2025-11-10) and B (2025-12-05) exist.
    _write_tg(data, "20251110", [_tg(10, "2025-11-10", "A 원래 제목\n\n본문 A.")])
    _write_tg(data, "20251205", [_tg(11, "2025-12-05", "B 원래 제목\n\n본문 B.")])
    first = SyncService(cfg).sync_local(upload_snapshot=False)
    assert (first.inserted_count, first.retention_floor) == (2, None)

    _set_floor(cfg)
    # Changed files: A gets a new title (stays below the floor), B moves below the floor (Telegram date wins),
    # C is new below the floor, D is new exactly on the floor.
    _write_tg(data, "20251110", [_tg(10, "2025-11-10", "A 바뀐 제목\n\n본문 A."), _tg(12, "2025-11-15", "C 새 글\n\n본문 C.")])
    _write_tg(data, "20251205", [_tg(11, "2025-11-28", "B 원래 제목\n\n본문 B."), _tg(13, FLOOR, "D 새 글\n\n본문 D.")])
    second = SyncService(cfg).sync_local(upload_snapshot=False)
    assert second.retention_floor == FLOOR
    assert (second.inserted_count, second.updated_count, second.skipped_retention) == (1, 2, 1)
    assert second.unchanged_count == 0 and second.processed_files == 2
    dates = _dates(cfg)
    assert dates == {
        "https://t.me/d_ticker/10": "2025-11-10",
        "https://t.me/d_ticker/11": "2025-11-28",
        "https://t.me/d_ticker/13": FLOOR,
    }
    with db_session(cfg.db_path, settings=cfg, read_only=True) as conn:
        title = conn.execute("SELECT title FROM contents WHERE canonical_url LIKE '%/10'").fetchone()[0]
    assert "A 바뀐 제목" in title


def test_t17_file_with_only_filtered_documents_is_recorded_and_forced_again(tmp_path: Path) -> None:
    data = tmp_path / "data"
    cfg = _settings(tmp_path, data)
    _set_floor(cfg)
    _write_tg(data, "20251120", [_tg(1, "2025-11-20", "옛 글\n\n본문."), _tg(2, "2025-11-21", "옛 글 2\n\n본문.")])
    first = SyncService(cfg).sync_local(upload_snapshot=False)
    assert (first.processed_files, first.inserted_count, first.skipped_retention) == (1, 0, 2)
    keys = [r[0] for r in _rows(cfg, "synced_files", "file_key")]
    assert keys == ["local:telegram:20251120/telegram_d_ticker_20251120.json"]
    again = SyncService(cfg).sync_local(upload_snapshot=False)
    assert (again.skipped_files, again.processed_files, again.skipped_retention) == (1, 0, 0)
    forced = SyncService(cfg).sync_local(upload_snapshot=False, force=True)
    assert (forced.forced_files, forced.processed_files, forced.inserted_count, forced.skipped_retention) == (
        1,
        1,
        0,
        2,
    )
    assert _dates(cfg) == {}


def test_t18_switch_off_ignores_the_stored_floor(tmp_path: Path) -> None:
    data = tmp_path / "data"
    cfg = replace(_settings(tmp_path, data), retention_enabled=False)
    _set_floor(cfg)
    _write_tg(data, "20251120", [_tg(1, "2025-11-20", "옛 글\n\n본문.")])
    result = SyncService(cfg).sync_local(upload_snapshot=False)
    assert (result.inserted_count, result.skipped_retention, result.retention_floor) == (1, 0, None)
    assert _rows(cfg, "retention_state", "id")[0][1] == FLOOR  # the stored value is kept


# ---------------------------------------------------------------------------------------------
# T19 dry run · T20 embedding
# ---------------------------------------------------------------------------------------------


def test_t19_dry_run_reports_the_floor_without_counting_or_writing(tmp_path: Path) -> None:
    data = tmp_path / "data"
    cfg = _settings(tmp_path, data)
    _set_floor(cfg)
    _write_tg(data, "20251120", [_tg(1, "2025-11-20", "옛 글\n\n본문.")])
    before = cfg.db_path.read_bytes()
    watcher = sqlite3.connect(cfg.db_path)
    version = watcher.execute("PRAGMA data_version").fetchone()[0]
    preview = SyncService(cfg).sync_local(dry_run=True)
    assert (preview.dry_run, preview.pending_files, preview.skipped_retention, preview.retention_floor) == (
        True,
        1,
        0,
        FLOOR,
    )
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == version
    watcher.close()
    assert cfg.db_path.read_bytes() == before
    disabled = SyncService(replace(cfg, retention_enabled=False)).sync_local(dry_run=True)
    assert disabled.retention_floor is None
    # A DB without the I5-6 tables (or no DB) previews without a floor.
    other = _settings(tmp_path / "x", data)
    assert SyncService(other).sync_local(dry_run=True).retention_floor is None
    assert not other.db_path.exists()


class _RecordingEmbedder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed_pending(self, db_path: Path, **_kwargs: Any) -> Any:
        conn = sqlite3.connect(db_path)
        try:
            pending = [
                r[0]
                for r in conn.execute(
                    "SELECT canonical_url FROM contents c LEFT JOIN content_embeddings e ON e.content_id = c.id "
                    "WHERE e.content_id IS NULL"
                )
            ]
        finally:
            conn.close()
        self.seen.extend(pending)
        return type("Stats", (), {"embedded_count": len(pending), "error": None, "has_more": False})()


def test_t20_filtered_documents_never_reach_the_embedder(tmp_path: Path) -> None:
    data = tmp_path / "data"
    cfg = _settings(tmp_path, data)
    _set_floor(cfg)
    _mixed_inputs(data)
    embedder = _RecordingEmbedder()
    result = SyncService(cfg, embedder=embedder).sync_local(upload_snapshot=False, embed=True)
    assert result.skipped_retention == 4 and result.inserted_count == 3
    assert sorted(embedder.seen) == ["https://etnews.com/a2", "https://t.me/d_ticker/4", "https://t.me/d_ticker/5"]


# ---------------------------------------------------------------------------------------------
# T21 re-ingestion cases A ~ E (fake GCS)
# ---------------------------------------------------------------------------------------------


def _put_tg(bucket: Any, ymd: str, messages: list[dict[str, Any]], md5: str) -> None:
    bucket.put_json(f"news_data/{ymd}/telegram_d_ticker_{ymd}.json", messages, md5_hash=md5)


def test_t21_reingestion_cases_a_to_e(tmp_path: Path) -> None:
    cfg = _settings(tmp_path, tmp_path / "unused")
    client = FakeStorageClient()
    bucket = client.bucket("test-bucket")
    old = [_tg(1, "2025-11-20", "옛 글 1\n\n본문."), _tg(2, "2025-11-25", "옛 글 2\n\n본문.")]
    _put_tg(bucket, "20251120", old, "v1")
    service = SyncService(cfg, storage_client=client)
    assert service.sync_gcs().inserted_count == 2
    # The roll's effect: the month is gone and the floor is set; synced_files keeps the file.
    _set_floor(cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("DELETE FROM contents WHERE published_date < ?", (FLOOR,))

    a = service.sync_gcs()  # A: synced_files kept -> file skipped
    assert (a.skipped_files, a.processed_files, a.inserted_count) == (1, 0, 0)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:  # B: synced_files row removed
        conn.execute("DELETE FROM synced_files")
    b = service.sync_gcs()
    assert (b.processed_files, b.inserted_count, b.skipped_retention) == (1, 0, 2)
    c = service.sync_gcs(force=True)  # C: --force
    assert (c.forced_files, c.inserted_count, c.skipped_retention) == (1, 0, 2)
    _put_tg(bucket, "20251120", old + [_tg(3, "2025-11-26", "옛 글 3\n\n본문.")], "v2")  # D: fingerprint changed
    d = service.sync_gcs()
    assert (d.changed_files, d.inserted_count, d.skipped_retention) == (1, 0, 3)
    # E: a folder inside the window holding older posts next to newer ones -> only the newer ones.
    _put_tg(bucket, "20251203", [_tg(4, "2025-11-30", "늦은 글\n\n본문."), _tg(5, "2025-12-03", "새 글\n\n본문.")], "v1")
    e = service.sync_gcs(date_from="20251201")
    assert (e.processed_files, e.inserted_count, e.skipped_retention) == (1, 1, 1)
    assert _dates(cfg) == {"https://t.me/d_ticker/5": "2025-12-03"}


def test_r6_sync_code_never_deletes_contents() -> None:
    source = Path(sync_module.__file__).read_text(encoding="utf-8").upper()
    assert "DELETE FROM CONTENTS" not in source.replace("\n", " ")


@pytest.mark.parametrize("enabled", [True, False])
def test_cli_summary_has_the_retention_fields(tmp_path: Path, monkeypatch, capsys, enabled: bool) -> None:
    data = tmp_path / "data"
    cfg = replace(_settings(tmp_path, data), retention_enabled=enabled)
    _set_floor(cfg)
    _write_tg(data, "20251120", [_tg(1, "2025-11-20", "옛 글\n\n본문.")])
    monkeypatch.setattr(sync_module, "get_settings", lambda: cfg)
    assert sync_module.main(["--no-snapshot"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["skipped_retention"] == (1 if enabled else 0)
    assert summary["retention_floor"] == (FLOOR if enabled else None)
