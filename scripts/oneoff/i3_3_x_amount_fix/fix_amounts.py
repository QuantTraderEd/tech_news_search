"""One-off: put the corrected amounts of five X posts into the production snapshot (I3-3 follow-up).

The collector corrected these posts in an earlier day's file, but the later-day rule (``x_later_day_wins``) kept the
stored text. ``prepare`` pulls the production snapshot, writes the corrected records into a copy through the app's own
merge and leaves a preview. ``upload`` puts that copy in place of the approved generation only. ``verify`` pulls the
production snapshot again and checks it. Nothing here calls Gemini: the next scheduled sync embeds the five posts.

Run from backend/ with GOOGLE_CLOUD_PROJECT set:
    python ../scripts/oneoff/i3_3_x_amount_fix/fix_amounts.py prepare --dir DIR
    python ../scripts/oneoff/i3_3_x_amount_fix/fix_amounts.py upload  --dir DIR --generation G    # after approval
    python ../scripts/oneoff/i3_3_x_amount_fix/fix_amounts.py verify  --dir DIR --stage uploaded|synced
"""

from __future__ import annotations

import sys
import json
import shutil
import sqlite3
import argparse
import datetime as dt
from typing import Any, Literal
from pathlib import Path
from contextlib import closing
from dataclasses import replace, dataclass

BACKEND = Path(__file__).resolve().parents[3] / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.config import Settings, get_settings  # noqa: E402
from app.db.snapshot import (  # noqa: E402
    SnapshotStatus,
    SnapshotManager,
    SnapshotConflictError,
    read_snapshot_marker,
    snapshot_marker_path,
)
from app.rag.embedder import compute_embedding_hash  # noqa: E402
from app.db.connection import db_session  # noqa: E402
from app.db.pull_snapshot_cli import pull_snapshot  # noqa: E402
from app.ingestion.gcs_loader import load_gcs_json, discover_gcs_files  # noqa: E402
from app.ingestion.normalizer import NormalizedContent  # noqa: E402
from app.ingestion.sync_service import _utc_now_iso, _upsert_content, _extract_records_from_payload  # noqa: E402

KST = dt.timezone(dt.timedelta(hours=9))
SYNC_LOOKBACK_DAYS = 3  # the scheduled sync reads today's folder and the three before it
AGG_FILE = "summarized_posts_agg.json"
TEXT_FIELDS = ("title", "summary", "clean_content")


@dataclass(frozen=True)
class Target:
    post_id: str
    day: str  # folder of the corrected file
    field: Literal["clean_content", "summary"]
    swaps: tuple[tuple[str, str], ...]  # (stored amount, right amount)
    wrong_title: str | None = None  # part of a title that is wrong in the file too


TARGETS: tuple[Target, ...] = (
    Target("2049817452603932996", "20260430", "clean_content", (("1,200억 달러", "120억 달러"),)),
    Target(
        "2103475403839213906",
        "20260925",
        "summary",
        (("3.36억 달러", "33.6억 달러"), ("2.36억 달러", "23.6억 달러"), ("1억 달러 투자", "10억 달러 투자")),
        wrong_title="3.36조",
    ),
    Target("2124814390943965680", "20261123", "clean_content", (("32억 달러", "320억 달러"),)),
    Target("2124603245092102390", "20261123", "summary", (("40~50억 달러", "400~500억 달러"),)),
    Target("2124675272469565816", "20261123", "clean_content", (("1,000만 루피", "1,000억 루피"),)),
)


def load_records(settings: Settings, storage_client: Any) -> dict[str, NormalizedContent]:
    """The five posts as the app reads them from the corrected files (missing posts are left out)."""
    records: dict[str, NormalizedContent] = {}
    for day in sorted({t.day for t in TARGETS}):
        wanted = {t.post_id for t in TARGETS if t.day == day}
        items = discover_gcs_files(
            settings, date_from=day, date_to=day, scope="twitter", storage_client=storage_client
        )
        for item in items:
            if item.file_name == AGG_FILE:
                found, _ = _extract_records_from_payload(item, load_gcs_json(item))
                records.update({r.external_id: r for r in found if r.external_id in wanted})
    return records


def _stored(conn: sqlite3.Connection, post_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM contents WHERE source_type = 'twitter' AND external_id = ?", (post_id,)
    ).fetchall()


def find_problems(conn: sqlite3.Connection, records: dict[str, NormalizedContent]) -> tuple[list[str], list[str]]:
    """(problems that stop the fix, warnings). The file may differ from the row in the listed amounts only."""
    problems: list[str] = []
    warnings: list[str] = []
    for target in TARGETS:
        rows, rec = _stored(conn, target.post_id), records.get(target.post_id)
        if len(rows) != 1 or rec is None:
            problems.append(f"{target.post_id}: rows in the DB = {len(rows)}, in the {target.day} file = {rec is not None}")
            continue
        row = rows[0]
        if row["canonical_url"] != rec.canonical_url:
            problems.append(f"{target.post_id}: canonical_url differs")
        expected = row[target.field] or ""
        for old, new in target.swaps:
            if expected.count(old) != 1:
                problems.append(f"{target.post_id}: '{old}' is in the stored {target.field} {expected.count(old)} times")
            expected = expected.replace(old, new)
        if expected != getattr(rec, target.field):
            problems.append(f"{target.post_id}: {target.field} of the file differs beyond the amounts")
        for name in (*TEXT_FIELDS, "original_text"):
            if name == target.field or row[name] == getattr(rec, name):
                continue
            if name == "title" and target.wrong_title and target.wrong_title not in rec.title:
                continue
            problems.append(f"{target.post_id}: {name} of the file differs")
        if target.wrong_title and target.wrong_title in rec.title:
            warnings.append(f"{target.post_id}: 파일의 제목도 틀린 금액이라 제목은 고쳐지지 않는다: {rec.title}")
    return problems, warnings


def apply_fix(conn: sqlite3.Connection, records: dict[str, NormalizedContent], now_iso: str) -> list[int]:
    """Merge the five records with the later-day rule off, in one transaction. Returns the changed ids."""
    ids: list[int] = []
    with conn:
        for target in TARGETS:
            outcome = _upsert_content(
                conn,
                records[target.post_id],
                file_role="twitter_summary_agg",
                now_iso=now_iso,
                x_later_day_wins=False,
            )
            if outcome != "updated":
                raise RuntimeError(f"{target.post_id}: {outcome}")
            ids.append(int(_stored(conn, target.post_id)[0]["id"]))
    return ids


def changed_ids(base: Path, work: Path, before_ymd: str | None = None) -> list[int]:
    """Ids of the contents rows that differ between two DB files (added and removed rows too).

    With ``before_ymd`` only rows collected before that day on both sides are compared, without updated_at: a post
    that a folder inside the sync window listed again may change.
    """
    with closing(sqlite3.connect(f"{work.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.execute("ATTACH ? AS base", (f"{base.resolve().as_uri()}?mode=ro",))
        cols = [r[1] for r in conn.execute("PRAGMA main.table_info(contents)")]
        if before_ymd is not None:
            cols.remove("updated_at")
        names = ", ".join(cols)
        ids: set[int] = set()
        for left, right in (("base", "main"), ("main", "base")):
            ids.update(
                r[0]
                for r in conn.execute(
                    f"SELECT id FROM (SELECT {names} FROM {left}.contents EXCEPT SELECT {names} FROM {right}.contents)"
                )
            )
        if before_ymd is not None:
            query = "SELECT collected_ymd FROM {}.contents WHERE id = ?"
            for row_id in list(ids):
                days = [conn.execute(query.format(side), (row_id,)).fetchone() for side in ("base", "main")]
                if any(day is not None and (day[0] or "") >= before_ymd for day in days):
                    ids.discard(row_id)
        return sorted(ids)


def _check_fts(db: Path, settings: Settings) -> None:
    """Compare both FTS indexes with the contents table (raises sqlite3.DatabaseError on a mismatch)."""
    with db_session(db, settings=settings) as conn:
        for table in ("contents_fts", "contents_fts_word"):
            conn.execute(f"INSERT INTO {table}({table}, rank) VALUES ('integrity-check', 1)")
        conn.rollback()


def _excerpt(text: str, other: str, width: int = 40) -> str:
    """The part of ``text`` around where it differs from ``other``."""
    start = next((i for i, (a, b) in enumerate(zip(text, other)) if a != b), 0)
    end = next((i for i, (a, b) in enumerate(zip(reversed(text), reversed(other))) if a != b), 0)
    return text[max(0, start - width) : max(start, len(text) - end) + width].replace("\n", " ⏎ ").replace("|", "\\|")


def _write_preview(path: Path, info: dict[str, Any], before: dict[str, dict], after: dict[str, dict]) -> None:
    lines = [
        "# X 글 5건 금액 바로잡기 미리보기",
        "",
        f"- 기준 스냅샷 generation: `{info['generation']}`",
        f"- 바뀌는 글: {len(info['ids'])}건 (id {', '.join(map(str, info['ids']))}). 다른 글의 변화 0건, 검색 색인 검사 통과",
        "- 임베딩: 다음 예약 동기화가 5건을 다시 만든다",
        *(f"- 경고: {w}" for w in info["warnings"]),
        "",
        "| 글 | 필드 | 지금 | 고친 뒤 |",
        "| --- | --- | --- | --- |",
    ]
    for target in TARGETS:
        old, new = before[target.post_id], after[target.post_id]
        for name in TEXT_FIELDS:
            if old[name] != new[name]:
                cells = (_excerpt(old[name], new[name]), _excerpt(new[name], old[name]))
                lines.append(f"| `{target.post_id}` | {name} | {cells[0]} | {cells[1]} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _texts(db: Path) -> dict[str, dict[str, Any]]:
    with db_session(db, read_only=True) as conn:
        return {t.post_id: {k: row[k] for k in ("id", *TEXT_FIELDS)} for t in TARGETS for row in _stored(conn, t.post_id)}


def prepare(settings: Settings, storage_client: Any, out_dir: Path, *, now_iso: str | None = None) -> int:
    """Pull the snapshot, fix a copy and write preview.md and prepared.json. 1 = stopped, nothing was changed."""
    now_iso = now_iso or _utc_now_iso()
    out_dir.mkdir(parents=True, exist_ok=True)
    base, work = out_dir / "base.db", out_dir / "work.db"
    for name in ("prepared.json", "preview.md", "work.db", "work.db-wal", "work.db-shm", "work.db.snapshot.json"):
        (out_dir / name).unlink(missing_ok=True)
    settings = replace(settings, storage_mode="local", db_path=work)

    # When production is replaced during the pull, pull_snapshot reads the generation again and may record one newer
    # than the data it got. Only a pull that starts and ends on the same generation is safe to upload over.
    generation = SnapshotManager(settings, storage_client=storage_client).remote_generation()
    pull_snapshot(settings, storage_client=storage_client, output=base, force=True, backup=False)
    marker = read_snapshot_marker(base)
    if marker is None:
        raise RuntimeError("base.db has no snapshot marker")
    if marker["generation"] != generation:
        print(f"멈춤: 받는 동안 운영 스냅샷이 바뀌었다 ({generation} -> {marker['generation']}). 다시 실행한다.")
        return 1
    with closing(sqlite3.connect(base)) as src, closing(sqlite3.connect(work)) as dst:
        src.backup(dst)
    shutil.copyfile(snapshot_marker_path(base), snapshot_marker_path(work))

    records = load_records(settings, storage_client)
    with db_session(work, settings=settings) as conn:
        problems, warnings = find_problems(conn, records)
        for line in (*problems, *warnings):
            print(line)
        if problems:
            print("멈춤: 위 문제 때문에 아무것도 쓰지 않았다.")
            return 1
        ids = sorted(apply_fix(conn, records, now_iso))

    diff = changed_ids(base, work)
    if diff != ids:
        print(f"멈춤: 바뀐 행 {diff}이 대상 {ids}과 다르다.")
        return 1
    _check_fts(work, settings)

    day = dt.datetime.fromisoformat(now_iso).astimezone(KST).date() - dt.timedelta(days=SYNC_LOOKBACK_DAYS)
    after = _texts(work)
    info = {
        "generation": marker["generation"],
        "applied_at": now_iso,
        "window_from": day.strftime("%Y%m%d"),
        "ids": ids,
        "warnings": warnings,
        "expected": after,
    }
    _write_preview(out_dir / "preview.md", info, _texts(base), after)
    (out_dir / "prepared.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"준비 완료: generation {info['generation']}, 바뀐 행 {ids}, 미리보기 {out_dir / 'preview.md'}")
    return 0


def _prepared(out_dir: Path) -> dict[str, Any]:
    return json.loads((out_dir / "prepared.json").read_text(encoding="utf-8"))


def upload(settings: Settings, storage_client: Any, out_dir: Path, approved_generation: int) -> SnapshotStatus:
    """Upload work.db in place of the approved generation; refuses when production or the copy changed since."""
    info, work = _prepared(out_dir), out_dir / "work.db"
    manager = SnapshotManager(
        replace(settings, storage_mode="cloud_run_snapshot", db_path=work), storage_client=storage_client
    )
    if not approved_generation == info["generation"] == manager.local_generation():
        raise ValueError(
            f"approved generation {approved_generation}, prepared {info['generation']}, "
            f"work.db {manager.local_generation()}: run prepare again"
        )
    if changed_ids(out_dir / "base.db", work) != info["ids"] or _texts(work) != info["expected"]:
        raise ValueError("work.db changed after the preview: run prepare again")
    if manager.remote_generation() != approved_generation:
        raise SnapshotConflictError(gcs_uri=manager.gcs_uri, expected_generation=approved_generation)
    return manager.upload_snapshot(run_optimize=False)


def verify(
    settings: Settings, storage_client: Any, out_dir: Path, *, stage: Literal["uploaded", "synced"]
) -> int:
    """Pull production again and check it: right after the upload, or after the next scheduled sync (embeddings)."""
    info, base, after = _prepared(out_dir), out_dir / "base.db", out_dir / "after.db"
    settings = replace(settings, storage_mode="local", db_path=after)
    pulled = pull_snapshot(settings, storage_client=storage_client, output=after, force=True, backup=False)
    problems: list[str] = []

    now = _texts(after)
    for post_id, expected in info["expected"].items():
        if now.get(post_id) != expected:
            problems.append(f"{post_id}: 값이 다르다: {now.get(post_id)}")
    before_ymd = info["window_from"] if stage == "synced" else None
    others = [i for i in changed_ids(base, after, before_ymd) if i not in info["ids"]]
    if others:
        problems.append(f"5건 밖에서 바뀐 행 {len(others)}건: {others[:50]}")
    if stage == "synced":
        with db_session(after, settings=settings, read_only=True) as conn:
            for target in TARGETS:
                row = conn.execute(
                    "SELECT c.*, e.content_hash, e.embedded_at FROM contents c "
                    "LEFT JOIN content_embeddings e ON e.content_id = c.id "
                    "WHERE c.source_type = 'twitter' AND c.external_id = ?",
                    (target.post_id,),
                ).fetchone()
                texts = {k: row[k] for k in (*TEXT_FIELDS, "original_text")} if row else {}
                if not row or row["content_hash"] != compute_embedding_hash(**texts):
                    problems.append(f"{target.post_id}: 임베딩이 새 값으로 만들어지지 않았다")
    for line in problems:
        print(line)
    print(f"generation {pulled.remote.generation}: {'실패' if problems else '확인 통과'} ({stage})")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="운영 X 글 5건 금액 바로잡기 (I3-3 후속, 일회용)")
    parser.add_argument("command", choices=("prepare", "upload", "verify"))
    parser.add_argument("--dir", type=Path, required=True, help="DB 사본과 미리보기를 두는 폴더 (빈 공간 8GB 이상)")
    parser.add_argument("--generation", type=int, help="upload: 승인받은 기준 스냅샷 generation")
    parser.add_argument("--stage", choices=("uploaded", "synced"), help="verify: 올린 직후 / 다음 예약 동기화 뒤")
    args = parser.parse_args(argv)
    if args.command == "upload" and args.generation is None:
        parser.error("upload 에는 --generation 이 필요합니다.")
    if args.command == "verify" and args.stage is None:
        parser.error("verify 에는 --stage 가 필요합니다.")

    from google.cloud import storage

    settings, client = get_settings(), storage.Client()
    if args.command == "prepare":
        return prepare(settings, client, args.dir)
    if args.command == "verify":
        return verify(settings, client, args.dir, stage=args.stage)
    status = upload(settings, client, args.dir, args.generation)
    print(f"{status.action}: generation {status.previous_generation} -> {status.generation} (method={status.method})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
