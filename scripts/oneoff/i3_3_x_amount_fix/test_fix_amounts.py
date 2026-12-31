"""Tests of the one-off fix of five X posts (I3-3 follow-up). Run from backend/:

GEMINI_FALLBACK_CONFIG_PATH= GEMINI_API_KEY= PYTHONPATH=. pytest -q ../scripts/oneoff/i3_3_x_amount_fix
"""

from __future__ import annotations

import json
import shutil
import datetime as dt
from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace

import pytest
import fix_amounts as fx

from app.config import get_settings
from tests.fake_gcs import FakeStorageClient
from app.db.snapshot import SnapshotManager, SnapshotConflictError
from app.rag.embedder import GeminiEmbedder
from app.db.connection import init_db, db_session
from app.ingestion.normalizer import normalize_twitter_post
from app.ingestion.sync_service import _upsert_content

P1, P2, P3, P4, P5 = (t.post_id for t in fx.TARGETS)
OTHER = "2124000000000000001"
WRONG_TITLE = "엔비디아 지원 AI 클라우드 Nscale, 3.36조원 규모 투자 유치"
RIGHT_TITLE = "엔비디아 지원 AI 클라우드 Nscale, 33.6억 달러 규모 투자 유치"
SEEDED_AT = "2026-12-23T00:00:00Z"
FIXED_AT = "2026-12-31T06:00:00Z"


def _raw(post_id: str, body: str, title: str, summary: str) -> dict:
    return {
        "id": post_id,
        "url": f"https://x.com/wallstengine/status/{post_id}",
        "created_at": "2026-04-30T01:00:00.000Z",
        "text": f"English original of the post {post_id} about chips and money.",
        "translated_text": body,
        "title": title,
        "summary": summary,
    }


def _posts(*, corrected: bool) -> dict[str, dict]:
    def pick(old: str, new: str) -> str:
        return new if corrected else old

    amount = pick("3.36억 달러", "33.6억 달러")
    bonds, nvidia = pick("2.36억 달러", "23.6억 달러"), pick("1억 달러 투자", "10억 달러 투자")
    return {
        P1: _raw(P1, f"테스트 시장이 {pick('1,200억 달러', '120억 달러')}에 도달합니다.", "테라다인 상향", "* 목표가 400달러"),
        P2: _raw(P2, "총 조달액은 33억 6,000만 달러입니다.", WRONG_TITLE, f"* {amount} 유치\n* {bonds}와 {nvidia}"),
        P3: _raw(P3, f"인수 금액인 {pick('32억 달러', '320억 달러')}를 넘었습니다.", "지스케일러 인수", "* 439억 달러"),
        P4: _raw(P4, "연간 400억~500억 달러의 매출입니다.", "전망 비판", f"* GW당 {pick('40~50억 달러', '400~500억 달러')}"),
        P5: _raw(P5, f"인도에 {pick('1,000만 루피', '1,000억 루피')}를 투자합니다.", "인도 공장", "* 12억 달러"),
    }


def _next_day(day: str) -> str:
    return (dt.datetime.strptime(day, "%Y%m%d") + dt.timedelta(days=1)).strftime("%Y%m%d")


@pytest.fixture
def prod(tmp_path: Path) -> SimpleNamespace:
    """A fake production: the snapshot holds the old amounts, the day files hold the corrected ones."""
    settings = replace(get_settings(), storage_mode="local", db_path=tmp_path / "prod" / "seed.db")  # type: ignore[arg-type]
    client = FakeStorageClient()
    bucket = client.bucket(settings.gcs_bucket_name)
    files: dict[str, list[dict]] = {}
    for target in fx.TARGETS:
        files.setdefault(target.day, []).append(_posts(corrected=True)[target.post_id])

    def put_files() -> None:
        for day, posts in files.items():
            bucket.put_json(f"{settings.gcs_news_data_prefix}/{day}/summarized_posts_agg.json", posts)

    settings.db_path.parent.mkdir(parents=True)
    init_db(settings.db_path, settings=settings)
    with db_session(settings.db_path, settings=settings, commit=True) as conn:
        stored = [(_posts(corrected=False)[t.post_id], t.day) for t in fx.TARGETS]
        stored.append((_raw(OTHER, "다른 글도 32억 달러를 말합니다.", "다른 글", "* 다른 요약"), "20261123"))
        for raw, day in stored:
            for item, collected in ((raw, day), ({k: raw[k] for k in ("id", "url", "created_at", "text")}, _next_day(day))):
                rec = normalize_twitter_post(item, collected_ymd=collected)
                assert rec is not None
                _upsert_content(conn, rec, file_role="twitter_summary_agg", now_iso=SEEDED_AT)
    put_files()
    SnapshotManager(settings, storage_client=client).upload_snapshot(force=True)
    return SimpleNamespace(
        settings=settings, client=client, bucket=bucket, files=files, put_files=put_files, dir=tmp_path / "work"
    )


def _post(files: dict[str, list[dict]], post_id: str) -> dict:
    return next(p for posts in files.values() for p in posts if p["id"] == post_id)


def _rows(db: Path) -> dict[str, dict]:
    with db_session(db, read_only=True) as conn:
        return {r["external_id"]: dict(r) for r in conn.execute("SELECT * FROM contents")}


def _edit(db: Path, sql: str, *params: object) -> None:
    with db_session(db, commit=True) as conn:
        assert conn.execute(sql, params).rowcount == 1


def _prepare(prod: SimpleNamespace) -> int:
    return fx.prepare(prod.settings, prod.client, prod.dir, now_iso=FIXED_AT)


def _generation(prod: SimpleNamespace) -> int:
    return prod.bucket.generation_of(prod.settings.gcs_snapshot_blob)


def _reseed(prod: SimpleNamespace) -> None:
    SnapshotManager(prod.settings, storage_client=prod.client).upload_snapshot(force=True)


def test_prepare_changes_only_the_five_posts(prod: SimpleNamespace) -> None:
    assert _prepare(prod) == 0
    base, work = _rows(prod.dir / "base.db"), _rows(prod.dir / "work.db")
    ids = sorted(work[t.post_id]["id"] for t in fx.TARGETS)
    assert fx.changed_ids(prod.dir / "base.db", prod.dir / "work.db") == ids
    assert "120억 달러" in work[P1]["clean_content"] and "1,200억" not in work[P1]["clean_content"]
    assert work[P2]["summary"] == "* 33.6억 달러 유치\n* 23.6억 달러와 10억 달러 투자"
    assert "인 320억 달러" in work[P3]["clean_content"]
    assert work[P4]["summary"] == "* GW당 400~500억 달러"
    assert "1,000억 루피" in work[P5]["clean_content"]
    for target in fx.TARGETS:
        before, after = base[target.post_id], work[target.post_id]
        assert {k for k in before if before[k] != after[k]} == {target.field, "updated_at"}
        assert after["updated_at"] == FIXED_AT
    assert _generation(prod) == 1


def test_an_already_changed_value_stops_everything(prod: SimpleNamespace) -> None:
    _edit(prod.settings.db_path, "UPDATE contents SET summary='* GW당 400~500억 달러' WHERE external_id=?", P4)
    _reseed(prod)
    assert _prepare(prod) == 1
    assert fx.changed_ids(prod.dir / "base.db", prod.dir / "work.db") == []
    assert not (prod.dir / "prepared.json").exists()


def test_a_stopped_prepare_removes_the_earlier_approval_files(prod: SimpleNamespace) -> None:
    assert _prepare(prod) == 0
    assert (prod.dir / "preview.md").exists()
    _post(prod.files, P5)["translated_text"] = "전혀 다른 번역입니다."
    prod.put_files()
    assert _prepare(prod) == 1
    assert not (prod.dir / "prepared.json").exists() and not (prod.dir / "preview.md").exists()


def test_a_file_that_differs_beyond_the_amount_stops(prod: SimpleNamespace, capsys) -> None:
    _post(prod.files, P3)["translated_text"] += " 덧붙인 말."
    prod.put_files()
    assert _prepare(prod) == 1
    assert P3 in capsys.readouterr().out


def test_a_post_missing_from_its_file_stops(prod: SimpleNamespace, capsys) -> None:
    prod.files["20260430"].clear()
    prod.put_files()
    assert _prepare(prod) == 1
    assert P1 in capsys.readouterr().out


def test_title_follows_a_corrected_file(prod: SimpleNamespace) -> None:
    _post(prod.files, P2)["title"] = RIGHT_TITLE
    prod.put_files()
    assert _prepare(prod) == 0
    assert _rows(prod.dir / "work.db")[P2]["title"] == RIGHT_TITLE
    assert json.loads((prod.dir / "prepared.json").read_text())["warnings"] == []


def test_a_wrong_title_left_in_the_file_is_a_warning(prod: SimpleNamespace) -> None:
    assert _prepare(prod) == 0
    assert _rows(prod.dir / "work.db")[P2]["title"] == WRONG_TITLE
    warnings = json.loads((prod.dir / "prepared.json").read_text())["warnings"]
    assert len(warnings) == 1 and P2 in warnings[0]
    assert warnings[0] in (prod.dir / "preview.md").read_text()


def test_values_survive_rereading_the_earlier_day_files(prod: SimpleNamespace) -> None:
    assert _prepare(prod) == 0
    fixed = _rows(prod.dir / "work.db")
    with db_session(prod.dir / "work.db", commit=True) as conn:
        for corrected in (True, False):
            for target in fx.TARGETS:
                rec = normalize_twitter_post(_posts(corrected=corrected)[target.post_id], collected_ymd=target.day)
                assert rec is not None
                _upsert_content(conn, rec, file_role="twitter_summary_agg", now_iso="2027-01-01T00:00:00Z")
    assert _rows(prod.dir / "work.db") == fixed


def test_upload_replaces_the_approved_generation(prod: SimpleNamespace) -> None:
    assert _prepare(prod) == 0
    status = fx.upload(prod.settings, prod.client, prod.dir, approved_generation=1)
    assert (status.action, status.previous_generation, status.generation) == ("uploaded", 1, 2)
    assert fx.verify(prod.settings, prod.client, prod.dir, stage="uploaded") == 0


def test_upload_refuses_a_moved_generation(prod: SimpleNamespace) -> None:
    assert _prepare(prod) == 0
    _reseed(prod)
    before = prod.bucket.objects[prod.settings.gcs_snapshot_blob]
    with pytest.raises(SnapshotConflictError):
        fx.upload(prod.settings, prod.client, prod.dir, approved_generation=1)
    assert prod.bucket.objects[prod.settings.gcs_snapshot_blob] is before


def test_upload_refuses_a_generation_that_was_not_prepared(prod: SimpleNamespace) -> None:
    assert _prepare(prod) == 0
    with pytest.raises(ValueError, match="generation"):
        fx.upload(prod.settings, prod.client, prod.dir, approved_generation=2)
    assert _generation(prod) == 1


def test_upload_refuses_a_work_copy_changed_after_the_preview(prod: SimpleNamespace) -> None:
    assert _prepare(prod) == 0
    _edit(prod.dir / "work.db", "UPDATE contents SET title='x' WHERE external_id=?", OTHER)
    with pytest.raises(ValueError, match="work.db"):
        fx.upload(prod.settings, prod.client, prod.dir, approved_generation=1)
    assert _generation(prod) == 1


def test_uploads_during_the_pull_stop_prepare(prod: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two uploads during one pull: the marker would name the last one while base.db holds the one before it."""
    download = SnapshotManager.download_snapshot

    def busy_download(self: SnapshotManager, **kwargs: object) -> object:
        _reseed(prod)
        status = download(self, **kwargs)  # type: ignore[arg-type]
        _edit(prod.settings.db_path, "UPDATE contents SET summary='* 새 글' WHERE external_id=?", OTHER)
        _reseed(prod)
        return status

    with monkeypatch.context() as patch:
        patch.setattr(SnapshotManager, "download_snapshot", busy_download)
        assert _prepare(prod) == 1
    assert _generation(prod) == 3
    assert not (prod.dir / "prepared.json").exists()

    assert _prepare(prod) == 0  # a rerun must pull again, not trust the marker of the stopped run
    assert json.loads((prod.dir / "prepared.json").read_text())["generation"] == 3
    assert _rows(prod.dir / "work.db")[OTHER]["summary"] == "* 새 글"


def _sync_after_upload(prod: SimpleNamespace, *, embed: bool = True, sql: str = "", param: str = "") -> None:
    """What the next scheduled sync does to the uploaded snapshot: embed, then upload the DB again."""
    db = prod.dir.parent / "instance.db"
    shutil.copyfile(prod.dir / "work.db", db)
    settings = replace(prod.settings, db_path=db)
    if sql:
        _edit(db, sql, param)
    if embed:
        fake = GeminiEmbedder(settings=settings, embed_fn=lambda texts, _task: [[0.1] * 768 for _ in texts])
        assert fake.embed_pending(db).error is None
    SnapshotManager(settings, storage_client=prod.client).upload_snapshot(force=True)


def test_verify_passes_after_the_next_sync(prod: SimpleNamespace) -> None:
    assert _prepare(prod) == 0
    fx.upload(prod.settings, prod.client, prod.dir, approved_generation=1)
    _sync_after_upload(prod)
    assert fx.verify(prod.settings, prod.client, prod.dir, stage="synced") == 0


def test_verify_reports_a_missing_embedding(prod: SimpleNamespace, capsys) -> None:
    assert _prepare(prod) == 0
    fx.upload(prod.settings, prod.client, prod.dir, approved_generation=1)
    _sync_after_upload(prod, embed=False)
    assert fx.verify(prod.settings, prod.client, prod.dir, stage="synced") == 1
    assert P1 in capsys.readouterr().out


def test_verify_reports_another_changed_row(prod: SimpleNamespace, capsys) -> None:
    assert _prepare(prod) == 0
    other_id = _rows(prod.dir / "work.db")[OTHER]["id"]
    fx.upload(prod.settings, prod.client, prod.dir, approved_generation=1)
    _sync_after_upload(prod, sql="UPDATE contents SET summary='* 바뀐 요약' WHERE external_id=?", param=OTHER)
    assert fx.verify(prod.settings, prod.client, prod.dir, stage="synced") == 1
    assert str(other_id) in capsys.readouterr().out


def test_verify_reports_a_reverted_value(prod: SimpleNamespace, capsys) -> None:
    assert _prepare(prod) == 0
    fx.upload(prod.settings, prod.client, prod.dir, approved_generation=1)
    _sync_after_upload(prod, sql="UPDATE contents SET summary='* GW당 40~50억 달러' WHERE external_id=?", param=P4)
    assert fx.verify(prod.settings, prod.client, prod.dir, stage="synced") == 1
    assert P4 in capsys.readouterr().out


def test_old_rows_taken_over_by_a_new_day_are_not_reported(prod: SimpleNamespace) -> None:
    """A post that a folder inside the sync window lists again may change; only untouched old rows must not."""
    assert _prepare(prod) == 0
    fx.upload(prod.settings, prod.client, prod.dir, approved_generation=1)
    _sync_after_upload(
        prod, sql="UPDATE contents SET summary='* 새 요약', collected_ymd='20261231' WHERE external_id=?", param=OTHER
    )
    assert fx.verify(prod.settings, prod.client, prod.dir, stage="synced") == 0
