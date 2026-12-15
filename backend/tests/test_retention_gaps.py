"""I5-6 independent verification: tests for gaps found by the mutation check (doc/plans/DEV_PLAN_I5_6_... §13).

- R1: a newly uploaded object that does not re-download intact must not justify deleting its month
  (the re-download verification of upload_new is the evidence, not the local manifest).
- R4: the final transaction raises the floor only when nothing is left below the new floor.
- R8 / R9: a failure while reading the floor stops the sync instead of silently syncing without a floor.
- 5.6: a roll that deleted documents runs the FTS optimize once (and a roll that deleted nothing does not).
No real GCS or Gemini call (tests/fake_gcs.py).
"""

from __future__ import annotations

import sqlite3
from typing import Any
from pathlib import Path

import pytest

from app.db import retention
from app.db.archive import object_name
from tests.test_retention import (
    FLOOR,
    PREFIX,
    ids_of,
    make_env,
    row_digests,
    standard_env,
    assert_invariants,
)
from tests.test_sync_retention import _tg, _rows, _settings, _write_tg, _set_floor
from app.ingestion.sync_service import SyncService


def test_r1_uploaded_object_that_does_not_redownload_intact_deletes_nothing_of_its_month(tmp_path: Path) -> None:
    env = standard_env(tmp_path)  # 2025-10 verify_existing, 2025-11 / 2025-12 upload_new
    g = env.generation
    target = object_name(PREFIX, "2025-11", g)
    corrupted: list[str] = []

    def corrupt_target(data: bytes) -> list[bytes]:
        version = env.bucket.objects.get(target)
        if version is not None and data is version.data and not corrupted:
            corrupted.append(target)
            flipped = bytearray(data)
            flipped[len(flipped) // 2] ^= 0xFF
            return [bytes(flipped)]
        return [data]

    env.bucket.download_chunks = corrupt_target
    n_ids = ids_of(env, "u:n1", "u:n2", "u:n3")
    report = env.roll()
    assert corrupted == [target]
    assert report.status == "stopped" and report.stopped is not None and report.stopped["month"] == "2025-11"
    assert list(report.outcomes) == ["2025-10"] and env.stored_floor() == "2025-11-01"
    current = row_digests(env.db, env.cfg)
    assert all(i in current for i in n_ids), "2025-11 must stay in the DB: its object was not verified"
    env.bucket.download_chunks = None
    assert_invariants(env)
    final = env.roll()  # the uploaded object is intact now: verified (same content_sha256), then deleted
    assert final.status == "completed" and env.stored_floor() == FLOOR
    assert final.outcomes["2025-11"].action == "verify_existing"
    assert_invariants(env)


def test_r4_final_floor_is_not_raised_over_a_document_that_appeared_below_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only 2025-10 is below the floor 2026-01-01, so the month transaction raises the floor to 2025-11-01 and the
    # final transaction would raise it to 2026-01-01. A document dated 2025-11 appears in between (a concurrent writer).
    env = make_env(tmp_path, [{"url": "u:o1", "date": "2025-10-03"}, {"url": "u:j1", "date": "2026-01-05"}])
    plan = env.plan()
    assert [m.month for m in plan.months] == ["2025-10"] and plan.floor_after == FLOOR

    def hook(step: str, month: str | None) -> None:
        if step == "finalize":
            env.edit(
                "INSERT INTO contents (canonical_url, url, source_type, source, source_label, published_date, "
                "published_at, title, clean_content, collected_ymd, created_at, updated_at) VALUES "
                "('u:late', 'u:late', 'telegram', 'src', 'Src', '2025-11-15', '2025-11-15', '늦게 온 글', '본문', "
                "'20251115', 'c', 'u')"
            )

    monkeypatch.setattr(retention, "_before_step", hook)
    report = env.execute(plan)
    late = ids_of(env, "u:late")[0]
    env.refresh_original(late)
    assert report.status == "stopped" and report.stopped is not None and report.stopped["step"] == "finalize"
    assert env.stored_floor() == "2025-11-01", "R4: the floor must not rise over the 2025-11 document"
    assert late in row_digests(env.db, env.cfg)
    assert_invariants(env)


def test_r8_floor_read_failure_stops_the_sync_instead_of_syncing_without_a_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    cfg = _settings(tmp_path, data)
    _set_floor(cfg)
    _write_tg(data, "20251120", [_tg(1, "2025-11-20", "옛 글\n\n본문.")])

    def broken(conn: sqlite3.Connection) -> Any:
        raise sqlite3.OperationalError("disk I/O error (injected)")

    monkeypatch.setattr(retention, "read_state", broken)
    with pytest.raises(sqlite3.OperationalError):
        SyncService(cfg).sync_local(upload_snapshot=False)
    assert _rows(cfg, "contents", "id") == [], "nothing may be inserted while the floor is unknown"


def test_fts_optimize_runs_once_after_a_delete_and_not_without_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = standard_env(tmp_path)
    calls: list[int] = []
    real = retention.optimize_fts
    monkeypatch.setattr(retention, "optimize_fts", lambda conn: (calls.append(1), real(conn))[1])
    report = env.roll()
    assert report.deleted_count == 7 and report.fts_optimized and calls == [1]
    again = env.roll()
    assert again.status == "noop" and not again.fts_optimized and calls == [1]
    zero = make_env(tmp_path / "zero", [{"url": "u:j1", "date": "2026-01-05"}])
    floor_only = zero.roll()
    assert floor_only.status == "completed" and floor_only.deleted_count == 0 and calls == [1]
    assert_invariants(env)
