"""검색 DB 의 월 단위 보관 파일(I5-5)을 만들고, GCS 에 새 객체로 올리고, 목록·검증·로컬 복원을 하는 CLI.

    python -m app.db.archive_cli export  (--months SPEC | --closed) [--db PATH] [--allow-open-month] ...
    python -m app.db.archive_cli upload  (--months SPEC | --closed) [--include-archived] [-n] [-y] ...
    python -m app.db.archive_cli list    [--months SPEC] [--json]
    python -m app.db.archive_cli verify  (--months SPEC | --object NAME | --file PATH ...) [--against-db PATH]
    python -m app.db.archive_cli restore (--months SPEC | --object NAME | --file PATH ...) [--db PATH]
                                         [--on-conflict abort|skip|replace] [-n] [-y] ...

- 보관 파일 하나 = 게시일(published_date) 한 달의 글 전체 + 그 글들의 임베딩·청크 (SQLite + zstd).
  객체 경로: gs://$GCS_BUCKET_NAME/$GCS_ARCHIVE_PREFIX/YYYY-MM/part-<운영 스냅샷 generation>.sqlite.zst
- upload 는 매번 운영 스냅샷을 임시 폴더에 새로 받아 거기서 잘라 낸다(로컬 DB 는 올리는 원본으로 쓰지 않는다).
  새 객체로만 올리고(if_generation_match=0) 다시 받아 검증한다. 어떤 객체·DB 의 글도 지우지 않는다.
- restore 는 로컬 DB 전용이다(cloud_run_snapshot 모드·Cloud Run 에서는 거부). Gemini 호출이 없다.
- 출력: 결과(list 의 표·JSON)는 stdout, 진행·요약·경고 로그는 stderr.
- 종료 코드: 0 성공·미리보기·취소·할 일 없음, 1 실패, 2 인자 오류·거부.
"""

from __future__ import annotations

import os
import sys
import json
import time
import shutil
import logging
import sqlite3
import argparse
import datetime as dt
import tempfile
from typing import Any, Callable
from pathlib import Path
from dataclasses import replace, dataclass

from app.config import Settings, get_settings
from app.db.archive import (
    RESTORE_POLICIES,
    ARCHIVE_OBJECT_SUFFIX,
    DEFAULT_CLOSE_GRACE_DAYS,
    RemotePart,
    RestorePlan,
    ArchiveError,
    ArchiveStore,
    ArchiveManifest,
    ArchiveVerifyError,
    export_month,
    month_counts,
    plan_restore,
    apply_restore,
    compare_with_db,
    is_month_closed,
    compress_archive,
    parse_month_spec,
    decompress_archive,
    verify_archive_file,
    malformed_date_count,
)
from app.db.snapshot import SnapshotManager, read_snapshot_marker, snapshot_marker_path
from app.db.retention import MARK_ARCHIVE_RESTORE, mark_local_db
from app.db.connection import init_db, get_connection
from app.db.pull_snapshot_cli import LOG_FORMAT, LOG_DATEFMT, find_open_handles

# `python -m` 으로 실행하면 __name__ 이 "__main__" 이 되므로 이름을 고정해 app.* 로거 계층에 둔다.
logger = logging.getLogger("app.db.archive_cli")

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2

ConfirmFn = Callable[[str], bool]

_STATE_LABELS = {
    "new": "새로 올림",
    "present_same": "같은 내용 있음(검증만)",
    "archived": "이미 보관됨, 건너뜀",
    "empty": "0건, 건너뜀",
    "conflict": "충돌(같은 generation, 다른 내용)",
    "exported": "내보냄",
}
_CLASS_LABELS = (
    ("new", "새 글"),
    ("identical", "같음"),
    ("changed", "다름"),
    ("id_taken", "id 충돌"),
    ("url_elsewhere", "url 다른 id"),
    ("superseded", "더 새 파일이 씀"),
)


class UsageError(Exception):
    """Invalid arguments or a refused environment (exit code 2)."""


# ---------------------------------------------------------------------------------------------
# 출력 도우미
# ---------------------------------------------------------------------------------------------


def _mb(n: int | None) -> str:
    return "-" if n is None else f"{n / (1024 * 1024):,.1f} MiB"


def _counts_text(counts: dict[str, Any]) -> str:
    return f"{counts['contents']:,} · {counts['content_embeddings']:,} · {counts['content_chunks']:,}"


def _object_basename(name: str) -> str:
    return name.rsplit("/", 1)[-1]


def _utc_today() -> dt.date:
    return dt.datetime.now(dt.timezone.utc).date()


def _open_month_message(months: list[str], today: dt.date, grace_days: int) -> str:
    return f"아직 끝나지 않은 달: {', '.join(months)} (UTC {today.isoformat()}, 유예 {grace_days}일)"


def _confirm_tty(prompt: str) -> bool:
    return input(prompt).strip().lower() in ("y", "yes")


def _resolve_confirm(args: argparse.Namespace, confirm: ConfirmFn | None) -> ConfirmFn | None:
    """None when no question is needed (-y / -n); raises UsageError when one is needed but stdin is not a tty."""
    if args.yes or args.dry_run:
        return None
    if confirm is not None:
        return confirm
    if not sys.stdin.isatty():
        raise UsageError("비대화식 실행에는 -y/--yes 가 필요합니다.")
    return _confirm_tty


def _refuse_cloud_run(settings: Settings, command: str) -> None:
    if settings.is_cloud_run_snapshot_mode or os.environ.get("K_SERVICE"):
        raise UsageError(
            f"{command} 는 로컬 전용입니다: STORAGE_MODE=cloud_run_snapshot 이거나 Cloud Run(K_SERVICE) 에서는 실행하지 않습니다."
        )


def _grace_days(args: argparse.Namespace) -> int:
    if args.grace_days < 0:
        raise UsageError("--grace-days 는 0 이상이어야 합니다.")
    return int(args.grace_days)


def _months_arg(spec: str | None) -> list[str] | None:
    if spec is None:
        return None
    try:
        return parse_month_spec(spec)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc


def _require_closed(months: list[str], today: dt.date, grace_days: int) -> None:
    still_open = [m for m in months if not is_month_closed(m, today=today, grace_days=grace_days)]
    if still_open:
        raise UsageError(_open_month_message(still_open, today, grace_days))


def _closed_months(counts: dict[str, dict[str, int]], today: dt.date, grace_days: int) -> list[str]:
    return [m for m in sorted(counts) if is_month_closed(m, today=today, grace_days=grace_days)]


def _default_out_dir(settings: Settings) -> Path:
    return settings.project_root / "data" / "archive"


def _work_dir(args: argparse.Namespace) -> Path:
    path = (args.work_dir or Path(tempfile.gettempdir())).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------------------------
# 내보내기 공통
# ---------------------------------------------------------------------------------------------


@dataclass
class PlanRow:
    month: str
    state: str
    manifest: ArchiveManifest | None = None
    local: Path | None = None
    compressed_bytes: int | None = None
    note: str = ""

    @property
    def name(self) -> str:
        return "" if self.local is None else self.local.name


def _export_one(
    conn: sqlite3.Connection,
    month: str,
    tmp: Path,
    out_dir: Path,
    *,
    generation: int | None,
    source_blob: str | None,
    month_closed: bool,
) -> tuple[ArchiveManifest, Path, int]:
    """export_month -> compress -> round trip check -> move to <out_dir>/<month>/part-….sqlite.zst."""
    raw = tmp / f"{month}.sqlite"
    zst = tmp / f"{month}{ARCHIVE_OBJECT_SUFFIX}"
    check = tmp / f"{month}.check.sqlite"
    for path in (raw, zst, check):
        path.unlink(missing_ok=True)
    try:
        manifest = export_month(
            conn, month, raw, source_generation=generation, source_blob=source_blob, month_closed=month_closed
        )
        _, compressed = compress_archive(raw, zst)
        raw.unlink()
        decompress_archive(zst, check)
        again = verify_archive_file(check)
        if again.content_sha256 != manifest.content_sha256 or again.counts != manifest.counts:
            raise ArchiveVerifyError(f"{month}: 압축 왕복 뒤 내용이 다릅니다")
        check.unlink()
        stem = f"part-{generation}" if generation else f"part-local-{manifest.content_sha256[:12]}"
        dest = out_dir / month / f"{stem}{ARCHIVE_OBJECT_SUFFIX}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(zst), str(dest))
        return manifest, dest, compressed
    finally:
        for path in (raw, zst, check):
            path.unlink(missing_ok=True)


def _log_plan_table(rows: list[PlanRow]) -> None:
    logger.info(
        "%-7s %9s %9s %7s %10s  %-14s  %s", "월", "문서", "임베딩", "청크", "보관 파일", "content_sha256", "상태"
    )
    for row in rows:
        m = row.manifest
        label = _STATE_LABELS.get(row.state, row.state) + (f" ({row.note})" if row.note else "")
        if m is None:
            logger.info("%-7s %9s %9s %7s %10s  %-14s  %s", row.month, "-", "-", "-", "-", "-", label)
            continue
        logger.info(
            "%-7s %9s %9s %7s %10s  %-14s  %s",
            row.month,
            f"{m.counts['contents']:,}",
            f"{m.counts['content_embeddings']:,}",
            f"{m.counts['content_chunks']:,}",
            _mb(row.compressed_bytes),
            m.content_sha256[:12],
            label,
        )


def _log_malformed(malformed: int) -> None:
    if malformed:
        logger.warning(
            "published_date 가 YYYY-MM-DD 가 아닌 글 %s건은 어느 달에도 들지 않아 보관하지 않습니다.", f"{malformed:,}"
        )


# ---------------------------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------------------------


def _marker_generation(db: Path, settings: Settings) -> tuple[int | None, str]:
    """Snapshot generation the DB file is still exactly a copy of (per its marker), or None with the reason."""
    data = read_snapshot_marker(db)
    if data is None:
        return None, "스냅샷 마커 없음"
    expected_uri = f"gs://{settings.gcs_bucket_name}/{settings.gcs_snapshot_blob}"
    if data.get("gcs_uri") != expected_uri:
        return None, "마커의 스냅샷 경로가 설정과 다름"
    generation = data.get("generation")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation <= 0:
        return None, "마커에 generation 없음"
    wal = Path(f"{db}-wal")
    if wal.is_file() and wal.stat().st_size > 0:
        return None, "WAL 에 반영 전 변경 있음"
    st = db.stat()
    if data.get("db_size") != st.st_size or data.get("db_mtime_ns") != st.st_mtime_ns:
        return None, "받은 뒤 DB 파일이 바뀜"
    return generation, "받은 뒤 바뀌지 않음"


def cmd_export(args: argparse.Namespace, settings: Settings, today: dt.date) -> int:
    grace_days = _grace_days(args)
    months = _months_arg(args.months)
    if months is not None and not args.allow_open_month:
        _require_closed(months, today, grace_days)
    db = (args.db or settings.db_path).expanduser().resolve()
    if not db.is_file():
        raise UsageError(f"DB 파일이 없습니다: {db}")
    out_dir = (args.out_dir or _default_out_dir(settings)).expanduser().resolve()
    work_dir = _work_dir(args)

    generation, reason = _marker_generation(db, settings)
    source_blob = settings.gcs_snapshot_blob if generation else None
    logger.info(
        "원본 DB: %s · %s",
        db,
        f"스냅샷 generation {generation} ({reason})" if generation else f"generation 모름 ({reason}) → part-local-*",
    )
    logger.info("끝난 달 기준: UTC %s, 유예 %d일", today.isoformat(), grace_days)
    cfg = replace(settings, db_path=db)
    tmp = Path(tempfile.mkdtemp(prefix="tns_archive_", dir=work_dir))
    rows: list[PlanRow] = []
    try:
        conn = get_connection(db, settings=cfg, read_only=True)
        try:
            counts = month_counts(conn)
            malformed = malformed_date_count(conn)
            targets = months if months is not None else _closed_months(counts, today, grace_days)
            for month in targets:
                if counts.get(month, {}).get("contents", 0) == 0:
                    rows.append(PlanRow(month, "empty"))
                    continue
                closed = is_month_closed(month, today=today, grace_days=grace_days)
                manifest, local, compressed = _export_one(
                    conn,
                    month,
                    tmp,
                    out_dir,
                    generation=generation,
                    source_blob=source_blob,
                    month_closed=closed,
                )
                rows.append(PlanRow(month, "exported", manifest, local, compressed, "" if closed else "끝나지 않은 달"))
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if generation is not None and _marker_generation(db, settings)[0] != generation:
        for row in rows:
            if row.local is not None:
                row.local.unlink(missing_ok=True)
        raise ArchiveError(f"내보내는 동안 DB 가 바뀌었습니다: {db} — 만든 파일을 지웠습니다. 다시 실행하세요.")

    _log_plan_table(rows)
    _log_malformed(malformed)
    exported = [r for r in rows if r.state == "exported"]
    if not targets:
        logger.info("내보낼 달이 없습니다.")
    for row in exported:
        logger.info("파일: %s", row.local)
    logger.info(
        "완료: 내보냄 %d · 0건 %d / 문서 %s · 압축 %s → %s",
        len(exported),
        len(rows) - len(exported),
        f"{sum(r.manifest.counts['contents'] for r in exported if r.manifest):,}",
        _mb(sum(r.compressed_bytes or 0 for r in exported)),
        out_dir,
    )
    if generation is None and exported:
        logger.info("part-local-* 파일은 원본 스냅샷 generation 을 몰라 upload 대상이 아닙니다.")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------
# upload
# ---------------------------------------------------------------------------------------------


def _group_by_month(parts: list[RemotePart]) -> dict[str, list[RemotePart]]:
    out: dict[str, list[RemotePart]] = {}
    for part in parts:
        out.setdefault(part.month, []).append(part)
    return out


def _remove_snapshot_copy(snap: Path) -> None:
    for path in (snap, Path(f"{snap}-wal"), Path(f"{snap}-shm"), Path(f"{snap}-journal"), snapshot_marker_path(snap)):
        path.unlink(missing_ok=True)


def _log_listing(store: ArchiveStore, parts: list[RemotePart]) -> None:
    for part in parts:
        meta = part.metadata
        logger.info(
            "목록: %s %s 문서 %s · 임베딩 %s · 청크 %s, %s, content_sha256 %s",
            part.month,
            _object_basename(part.name),
            meta.get("contents", "-"),
            meta.get("content-embeddings", "-"),
            meta.get("content-chunks", "-"),
            _mb(part.size),
            (meta.get("content-sha256") or "-")[:12],
        )


def cmd_upload(
    args: argparse.Namespace,
    settings: Settings,
    storage_client: Any | None,
    today: dt.date,
    confirm: ConfirmFn | None,
) -> int:
    _refuse_cloud_run(settings, "upload")
    grace_days = _grace_days(args)
    months = _months_arg(args.months)
    if months is not None:
        _require_closed(months, today, grace_days)
    ask = _resolve_confirm(args, confirm)
    out_dir = (args.out_dir or _default_out_dir(settings)).expanduser().resolve()
    work_dir = _work_dir(args)
    store = ArchiveStore(settings, storage_client)
    existing = _group_by_month(store.list_parts())

    tmp = Path(tempfile.mkdtemp(prefix="tns_archive_", dir=work_dir))
    try:
        snap = tmp / "snapshot.db"
        snap_cfg = replace(settings, db_path=snap)
        started = time.perf_counter()
        status = SnapshotManager(snap_cfg, storage_client=store.storage_client).download_snapshot(force=True)
        generation = status.generation
        valid_generation = isinstance(generation, int) and not isinstance(generation, bool) and generation > 0
        if status.action != "restored" or not valid_generation:
            raise ArchiveError(f"운영 스냅샷이 없습니다: gs://{settings.gcs_bucket_name}/{settings.gcs_snapshot_blob}")
        logger.info(
            "운영 스냅샷: gs://%s/%s generation %d → 임시 폴더에 받음 (%s, %.1fs)",
            settings.gcs_bucket_name,
            settings.gcs_snapshot_blob,
            generation,
            _mb(status.compressed_bytes),
            time.perf_counter() - started,
        )
        logger.info("끝난 달 기준: UTC %s, 유예 %d일", today.isoformat(), grace_days)

        rows: list[PlanRow] = []
        conn = get_connection(snap, settings=snap_cfg, read_only=True)
        try:
            counts = month_counts(conn)
            malformed = malformed_date_count(conn)
            targets = months if months is not None else _closed_months(counts, today, grace_days)
            for month in targets:
                if counts.get(month, {}).get("contents", 0) == 0:
                    rows.append(PlanRow(month, "empty"))
                    continue
                parts = existing.get(month, [])
                same_generation = [p for p in parts if p.source_generation == generation]
                if parts and not same_generation and not args.include_archived:
                    note = ", ".join(_object_basename(p.name) for p in parts)
                    rows.append(PlanRow(month, "archived", note=note))
                    continue
                manifest, local, compressed = _export_one(
                    conn,
                    month,
                    tmp,
                    out_dir,
                    generation=generation,
                    source_blob=settings.gcs_snapshot_blob,
                    month_closed=True,
                )
                if not same_generation:
                    state, note = "new", ""
                elif same_generation[0].metadata.get("content-sha256") == manifest.content_sha256:
                    # Same snapshot, same rows: an earlier run already archived this month.
                    state = "present_same" if args.include_archived else "archived"
                    note = _object_basename(same_generation[0].name) + ", 같은 내용"
                else:
                    state, note = "conflict", _object_basename(same_generation[0].name)
                rows.append(PlanRow(month, state, manifest, local, compressed, note))
        finally:
            conn.close()
        _remove_snapshot_copy(snap)  # give the ~1 GB back before uploading

        _log_plan_table(rows)
        _log_malformed(malformed)
        totals = {state: sum(1 for r in rows if r.state == state) for state in _STATE_LABELS}
        logger.info(
            "합계: 새로 올림 %d · 같은 내용 있음 %d · 이미 보관된 달 %d · 0건 %d · 충돌 %d / 문서 %s · 압축 %s",
            totals["new"],
            totals["present_same"],
            totals["archived"],
            totals["empty"],
            totals["conflict"],
            f"{sum(r.manifest.counts['contents'] for r in rows if r.manifest and r.state != 'archived'):,}",
            _mb(sum(r.compressed_bytes or 0 for r in rows if r.state in ("new", "present_same", "conflict"))),
        )
        logger.info("대상: %sYYYY-MM/part-%d%s", store.prefix_uri, generation, ARCHIVE_OBJECT_SUFFIX)
        if args.dry_run:
            logger.info("dry-run: 올리지 않았습니다. 로컬 사본: %s", out_dir)
            return EXIT_OK
        conflicts = [r for r in rows if r.state == "conflict"]
        if conflicts:
            for row in conflicts:
                logger.error(
                    "%s: 같은 generation %d 의 객체(%s)가 다른 내용으로 이미 있습니다. 아무 달도 올리지 않았습니다.",
                    row.month,
                    generation,
                    row.note,
                )
            return EXIT_FAILED
        todo = [r for r in rows if r.state in ("new", "present_same")]
        if not todo:
            logger.info("올릴 것이 없습니다.")
            return EXIT_OK
        if ask is not None and not ask(
            f"위 {len(todo)}개 보관 파일을 {store.prefix_uri} 에 새 객체로 올릴까요? [y/N] "
        ):
            logger.info("취소했습니다.")
            return EXIT_OK

        uploaded = present = failed = 0
        for row in todo:
            assert row.manifest is not None and row.local is not None
            name = f"{store.prefix}/{row.month}/{row.local.name}"
            try:
                action = "이미 있음"
                if row.state == "new":
                    outcome = store.upload_part(row.local, row.manifest)
                    name = outcome.name
                    action = "올림" if outcome.action == "uploaded" else "이미 있음"
                verified = store.verify_part(name, tmp, expected=row.manifest)
            except Exception as exc:  # one month failing must not stop the others
                failed += 1
                logger.error("%s %s 실패: %s: %s", row.month, row.local.name, type(exc).__name__, exc)
                continue
            if action == "올림":
                uploaded += 1
            else:
                present += 1
            logger.info(
                "%s %s %s → 검증 완료 (%s, %s, content_sha256 %s)",
                row.month,
                _object_basename(name),
                action,
                _counts_text(verified.manifest.counts),
                _mb(verified.size),
                verified.manifest.content_sha256[:12],
            )
        _log_listing(store, store.list_parts(months=[r.month for r in todo]))
        logger.info("완료: 올림 %d · 이미 있음(검증만) %d · 실패 %d", uploaded, present, failed)
        return EXIT_FAILED if failed else EXIT_OK
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------------------------


def cmd_list(args: argparse.Namespace, settings: Settings, storage_client: Any | None) -> int:
    months = _months_arg(args.months)
    store = ArchiveStore(settings, storage_client)
    parts = store.list_parts(months)
    if args.json:
        print(json.dumps([p.as_json() for p in parts], ensure_ascii=False, indent=2))
        return EXIT_OK
    if not parts:
        print("보관 객체 없음")
        return EXIT_OK
    print(f"{store.prefix_uri}  (객체 {len(parts)}개)")
    print(
        f"{'월':<7}  {'객체':<36} {'문서':>8} {'임베딩':>8} {'청크':>6} {'압축':>10}  {'content_sha256':<14}  올린 시각(UTC)"
    )
    totals = {"contents": 0, "content-embeddings": 0, "content-chunks": 0}
    for part in parts:
        meta = part.metadata
        for key in totals:
            try:
                totals[key] += int(meta.get(key, 0))
            except ValueError:
                pass
        updated = (
            part.updated.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
            if isinstance(part.updated, dt.datetime)
            else "-"
        )
        print(
            f"{part.month:<7}  {_object_basename(part.name):<36} {int(meta.get('contents', 0) or 0):>8,} "
            f"{int(meta.get('content-embeddings', 0) or 0):>8,} {int(meta.get('content-chunks', 0) or 0):>6,} "
            f"{_mb(part.size):>10}  {(meta.get('content-sha256') or '-')[:12]:<14}  {updated}"
        )
    print(
        f"합계: {len({p.month for p in parts})}개 달, 객체 {len(parts)}개, 문서 {totals['contents']:,} · "
        f"임베딩 {totals['content-embeddings']:,} · 청크 {totals['content-chunks']:,}, "
        f"압축 {_mb(sum(p.size or 0 for p in parts))}"
    )
    return EXIT_OK


# ---------------------------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------------------------


def _comparison_text(conn: sqlite3.Connection | None, path: Path, manifest: ArchiveManifest) -> tuple[bool, str]:
    if conn is None:
        return True, ""
    if manifest.selection_kind != "month":
        return True, ", DB 대조 생략(subset)"
    result = compare_with_db(conn, path, manifest)
    if result.same:
        return True, ", DB와 같음"
    examples = (result.only_archive + result.only_db + result.differ)[:5]
    return False, (
        f", DB와 다름: 보관 파일에만 {len(result.only_archive):,}건 · DB에만 {len(result.only_db):,}건 · "
        f"내용 다름 {len(result.differ):,}건 (id 예: {', '.join(map(str, examples))})"
    )


def cmd_verify(args: argparse.Namespace, settings: Settings, storage_client: Any | None) -> int:
    months = _months_arg(args.months)
    if months is None and not args.object and not args.file:
        raise UsageError("--months, --object, --file 중 하나 이상을 지정하세요.")
    against: Path | None = None
    if args.against_db is not None:
        against = args.against_db.expanduser().resolve()
        if not against.is_file():
            raise UsageError(f"대조할 DB 파일이 없습니다: {against}")
    work_dir = _work_dir(args)
    names: list[str] = list(args.object or [])
    failures = 0
    store: ArchiveStore | None = None
    if months is not None or names:
        store = ArchiveStore(settings, storage_client)
        if months is not None:
            found = [p.name for p in store.list_parts(months)]
            if not found:
                logger.error("검증할 보관 객체가 없습니다: %s", args.months)
                failures += 1
            names = found + [n for n in names if n not in found]

    conn = get_connection(against, settings=replace(settings, db_path=against), read_only=True) if against else None
    tmp = Path(tempfile.mkdtemp(prefix="tns_archive_verify_", dir=work_dir))
    try:
        for name in names:
            assert store is not None
            outcome: dict[str, Any] = {}

            def inspect(path: Path, manifest: ArchiveManifest, outcome: dict[str, Any] = outcome) -> None:
                outcome["ok"], outcome["text"] = _comparison_text(conn, path, manifest)

            try:
                verified = store.verify_part(name, tmp, inspect=inspect)
            except Exception as exc:
                failures += 1
                logger.error("%s 실패: %s: %s", name, type(exc).__name__, exc)
                continue
            if not outcome.get("ok", True):
                failures += 1
            log = logger.info if outcome.get("ok", True) else logger.error
            log(
                "%s 검증 완료 (%s, content_sha256 %s)%s",
                name,
                _counts_text(verified.manifest.counts),
                verified.manifest.content_sha256[:12],
                outcome.get("text", ""),
            )
        for raw_path in args.file or []:
            path = raw_path.expanduser().resolve()
            try:
                if path.name.endswith(".zst"):
                    target = tmp / (path.name[: -len(".zst")] or "archive.sqlite")
                    target.unlink(missing_ok=True)
                    decompress_archive(path, target)
                else:
                    target = path
                manifest = verify_archive_file(target)
                ok, text = _comparison_text(conn, target, manifest)
            except Exception as exc:
                failures += 1
                logger.error("%s 실패: %s: %s", path, type(exc).__name__, exc)
                continue
            if not ok:
                failures += 1
            (logger.info if ok else logger.error)(
                "%s 검증 완료 (%s, content_sha256 %s)%s",
                path,
                _counts_text(manifest.counts),
                manifest.content_sha256[:12],
                text,
            )
    finally:
        if conn is not None:
            conn.close()
        shutil.rmtree(tmp, ignore_errors=True)
    logger.info("검증: 실패 %d", failures)
    return EXIT_FAILED if failures else EXIT_OK


# ---------------------------------------------------------------------------------------------
# restore
# ---------------------------------------------------------------------------------------------


def _log_restore_plan(plan: RestorePlan) -> None:
    for item in plan.files:
        logger.info(
            "보관 파일: %s %s (검증 완료, %s) → %s",
            item.manifest.month,
            item.label,
            _counts_text(item.manifest.counts),
            " · ".join(f"{label} {item.counts[cls]:,}" for cls, label in _CLASS_LABELS),
        )
    logger.info(
        "분류: %s (정책 %s)",
        " · ".join(f"{label} {plan.total(cls):,}" for cls, label in _CLASS_LABELS),
        plan.policy,
    )


def _gather_archives(
    args: argparse.Namespace, settings: Settings, storage_client: Any | None, tmp: Path, months: list[str] | None
) -> list[tuple[Path, ArchiveManifest]]:
    archives: list[tuple[Path, ArchiveManifest]] = []
    names: list[str] = []
    if months is not None or args.object:
        store = ArchiveStore(settings, storage_client)
        if months is not None:
            names = [p.name for p in store.list_parts(months)]
            if not names:
                raise ArchiveError(f"복원할 보관 객체가 없습니다: {args.months}")
        names += [n for n in args.object or [] if n not in names]
        for name in names:
            stem = _object_basename(name).removesuffix(ARCHIVE_OBJECT_SUFFIX)
            month = name.rsplit("/", 2)[-2] if name.count("/") >= 2 else "x"
            dest = tmp / f"{month}_{stem}.sqlite"
            _, manifest = store.fetch_part(name, dest)
            archives.append((dest, manifest))
    for index, raw_path in enumerate(args.file or []):
        path = raw_path.expanduser().resolve()
        if not path.is_file():
            raise UsageError(f"보관 파일이 없습니다: {path}")
        base = path.name.removesuffix(".zst").removesuffix(".sqlite")
        dest = tmp / f"file{index}_{base}.sqlite"
        if path.name.endswith(".zst"):
            decompress_archive(path, dest)
        elif path.name.endswith(".sqlite"):
            shutil.copyfile(path, dest)  # an archive file the user gave, never a live DB
        else:
            raise UsageError(f"보관 파일은 .sqlite.zst 또는 .sqlite 여야 합니다: {path}")
        archives.append((dest, verify_archive_file(dest)))
    return archives


def _target_counts(target: Path, settings: Settings) -> tuple[int, int] | None:
    """(contents, content_embeddings) of the target through the app's read-only connection (quoted URI)."""
    try:
        conn = get_connection(target, settings=replace(settings, db_path=target), read_only=True)
        try:
            contents = conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0]
            embedded = conn.execute("SELECT COUNT(*) FROM content_embeddings").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return int(contents), int(embedded)


def cmd_restore(
    args: argparse.Namespace, settings: Settings, storage_client: Any | None, confirm: ConfirmFn | None
) -> int:
    _refuse_cloud_run(settings, "restore")
    months = _months_arg(args.months)
    if months is None and not args.object and not args.file:
        raise UsageError("--months, --object, --file 중 하나 이상을 지정하세요.")
    ask = _resolve_confirm(args, confirm)
    target = (args.db or settings.db_path).expanduser().resolve()
    exists = target.is_file()
    if exists:
        logger.info("대상 DB: %s (%s) · STORAGE_MODE=%s", target, _mb(target.stat().st_size), settings.storage_mode)
        stats = _target_counts(target, settings)
        if stats is not None:
            logger.info("대상 현황: 전체 %s · 임베딩 %s", f"{stats[0]:,}", f"{stats[1]:,}")
        for pid, cmd in find_open_handles(target):
            logger.warning("DB 사용 중: pid %d %s (WAL 이라 그대로 진행합니다)", pid, cmd[:160])
    else:
        logger.info("대상 DB: %s (없음, 새로 만듦) · STORAGE_MODE=%s", target, settings.storage_mode)
    work_dir = _work_dir(args)
    tmp = Path(tempfile.mkdtemp(prefix="tns_restore_", dir=work_dir))
    cfg = replace(settings, db_path=target)
    try:
        archives = _gather_archives(args, settings, storage_client, tmp, months)
        if not archives:
            raise ArchiveError("복원할 보관 파일이 없습니다.")
        plan_kwargs = {
            "embedding_model": settings.gemini_embedding_model,
            "embedding_dim": settings.gemini_embedding_dim,
            "policy": args.on_conflict,
            "allow_model_mismatch": args.allow_model_mismatch,
        }
        if exists:
            # Read-only for a dry run; otherwise the same connection classifies and then writes.
            conn = get_connection(target, settings=cfg, read_only=args.dry_run)
        else:  # classify against an empty DB without creating the target (yet)
            empty = tmp / "empty_target.db"
            init_db(empty, settings=replace(settings, db_path=empty))
            conn = get_connection(empty, settings=replace(settings, db_path=empty), read_only=True)
        try:
            plan = plan_restore(conn, archives, **plan_kwargs)
            _log_restore_plan(plan)
            if args.dry_run:
                if plan.blocked:
                    logger.info("막는 행이 있습니다: 실행하려면 --on-conflict skip|replace 를 지정하세요.")
                logger.info("dry-run: DB 를 바꾸지 않았습니다.")
                return EXIT_OK
            if plan.blocked:
                logger.error(
                    "충돌 %s건이 있어 아무것도 쓰지 않았습니다 — --on-conflict skip|replace 로 다시 실행하세요.",
                    f"{plan.blocking_rows:,}",
                )
                return EXIT_FAILED
            if plan.write_rows == 0:
                logger.info("쓸 행이 없습니다 (DB 변경 없음).")
                return EXIT_OK
            prompt = (
                f"{target} 에 새 글 {plan.new_rows:,}건을 넣습니다 (교체 {plan.replace_rows:,}건). 진행할까요? [y/N] "
            )
            if ask is not None and not ask(prompt):
                logger.info("취소했습니다.")
                return EXIT_OK
            if not exists:
                conn.close()
                init_db(target, settings=cfg)
                conn = get_connection(target, settings=cfg)
                plan = plan_restore(conn, archives, **plan_kwargs)
            # I5-6: a restored DB differs from production on purpose; upload_snapshot refuses it from now on.
            mark_local_db(conn, MARK_ARCHIVE_RESTORE, f"{plan.new_rows} new, {plan.replace_rows} replaced")
            report = apply_restore(conn, plan, fts_optimize=not args.no_fts_optimize)
        finally:
            conn.close()
        fts = (
            "생략(--no-fts-optimize)" if report.fts_optimize_seconds is None else f"{report.fts_optimize_seconds:.1f}s"
        )
        logger.info(
            "완료: %s건 넣음 (교체 %s건, %.1fs), FTS 정리 %s, 해시 확인 완료 %d개 파일%s",
            f"{report.new_rows:,}",
            f"{report.replaced_rows:,}",
            report.seconds,
            fts,
            len(report.hash_checked),
            f" (겹침·충돌로 해시 확인 생략: {', '.join(report.hash_not_checked)})" if report.hash_not_checked else "",
        )
        logger.info(
            "주의: 이 DB 를 pull_prod_db.sh 로 다시 받으면 복원한 글은 사라집니다. 이 DB 를 운영 스냅샷으로 올리지 마세요."
        )
        return EXIT_OK
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------------------------
# 인자·진입점
# ---------------------------------------------------------------------------------------------


def _months_group(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--months", metavar="SPEC", help="YYYY-MM 또는 YYYY-MM..YYYY-MM, 쉼표로 여러 개")
    group.add_argument("--closed", action="store_true", help="원본 DB 에 글이 있는 달 가운데 끝난 달 전부")


def _grace_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--grace-days",
        type=int,
        default=DEFAULT_CLOSE_GRACE_DAYS,
        help=f"끝난 달 판정 유예 일수: UTC 오늘 ≥ 다음 달 1일 + N일 (기본 {DEFAULT_CLOSE_GRACE_DAYS})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="archive_db.sh",
        description="검색 DB 의 게시 월 단위 보관 파일(글 + 임베딩 + 청크)을 만들고, GCS 에 올리고, 검증·복원합니다.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("export", help="로컬 DB 에서 보관 파일을 만듭니다 (GCS 사용 안 함)")
    p.add_argument("--db", type=Path, default=None, help="원본 DB (기본: DB_PATH)")
    _months_group(p)
    _grace_arg(p)
    p.add_argument("--allow-open-month", action="store_true", help="끝나지 않은 달도 내보냄 (명세 month_closed=false)")
    p.add_argument("--out-dir", type=Path, default=None, help="보관 파일 폴더 (기본: data/archive)")
    p.add_argument("--work-dir", type=Path, default=None, help="임시 폴더 (기본: 시스템 임시 폴더)")

    p = sub.add_parser("upload", help="운영 스냅샷을 받아 보관 파일을 만들고 새 객체로 올린 뒤 다시 받아 검증합니다")
    _months_group(p)
    p.add_argument("--include-archived", action="store_true", help="이미 보관된 달도 지금 스냅샷으로 새 part 를 만듦")
    _grace_arg(p)
    p.add_argument("--out-dir", type=Path, default=None, help="로컬 사본 폴더 (기본: data/archive)")
    p.add_argument("--work-dir", type=Path, default=None, help="임시 폴더 (스냅샷 사본 약 1GB, 기본: 시스템 임시 폴더)")
    p.add_argument("-n", "--dry-run", action="store_true", help="스냅샷 받기·내보내기·로컬 사본까지만 (GCS 쓰기 없음)")
    p.add_argument("-y", "--yes", action="store_true", help="확인 질문 생략 (비대화식 실행 시 필요)")

    p = sub.add_parser("list", help="보관 객체 목록 (메타데이터만)")
    p.add_argument("--months", metavar="SPEC", default=None, help="이 달들만")
    p.add_argument("--json", action="store_true", help="JSON 배열로 출력")

    p = sub.add_parser("verify", help="보관 객체·파일을 다시 읽어 검증하고, 원하면 DB 와 대조합니다")
    p.add_argument("--months", metavar="SPEC", default=None, help="이 달들의 모든 객체")
    p.add_argument("--object", action="append", default=None, metavar="NAME", help="객체 이름 (여러 번)")
    p.add_argument("--file", action="append", type=Path, default=None, metavar="PATH", help="로컬 보관 파일 (여러 번)")
    p.add_argument("--against-db", type=Path, default=None, metavar="PATH", help="같은 달의 행과 대조할 DB")
    p.add_argument("--work-dir", type=Path, default=None, help="임시 폴더")

    p = sub.add_parser("restore", help="보관 파일을 로컬 DB 에 넣습니다 (Gemini 호출 없음)")
    p.add_argument("--months", metavar="SPEC", default=None, help="이 달들의 모든 객체")
    p.add_argument("--object", action="append", default=None, metavar="NAME", help="객체 이름 (여러 번)")
    p.add_argument("--file", action="append", type=Path, default=None, metavar="PATH", help="로컬 보관 파일 (여러 번)")
    p.add_argument("--db", type=Path, default=None, help="대상 DB (기본: DB_PATH, 없으면 새로 만듦)")
    p.add_argument(
        "--on-conflict",
        choices=RESTORE_POLICIES,
        default="abort",
        help="abort: 충돌이 있으면 아무것도 쓰지 않음(기본) · skip: 새 글만 · replace: 같은 글의 다른 내용은 보관본으로",
    )
    p.add_argument("--allow-model-mismatch", action="store_true", help="임베딩 모델·차원이 설정과 달라도 복원")
    p.add_argument("--no-fts-optimize", action="store_true", help="복원 뒤 FTS 정리 생략")
    p.add_argument("--work-dir", type=Path, default=None, help="임시 폴더")
    p.add_argument("-n", "--dry-run", action="store_true", help="분류만 출력 (DB 변경 없음)")
    p.add_argument("-y", "--yes", action="store_true", help="확인 질문 생략 (비대화식 실행 시 필요)")
    return parser


def _attach_stderr_handler(target: logging.Logger) -> logging.Handler:
    """Logs go to stderr so that stdout carries only results (list, list --json): `list --json | jq` stays JSON."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
    target.addHandler(handler)
    return handler


def main(
    argv: list[str] | None = None,
    *,
    storage_client: Any | None = None,
    today: dt.date | None = None,
    settings: Settings | None = None,
    confirm: ConfirmFn | None = None,
) -> int:
    """CLI entrypoint. storage_client / today / settings / confirm are injectable for tests."""
    app_logger = logging.getLogger("app")
    previous_level = app_logger.level
    app_logger.setLevel(logging.INFO)
    handler = _attach_stderr_handler(app_logger)
    try:
        try:
            args = build_parser().parse_args(argv)
        except SystemExit as exc:  # --help (0) or an argparse error (2)
            return exc.code if isinstance(exc.code, int) else EXIT_USAGE
        return _run(args, storage_client, today, settings, confirm)
    finally:
        app_logger.removeHandler(handler)
        app_logger.setLevel(previous_level)


def _run(
    args: argparse.Namespace,
    storage_client: Any | None,
    today: dt.date | None,
    settings: Settings | None,
    confirm: ConfirmFn | None,
) -> int:
    from google.auth.exceptions import DefaultCredentialsError

    try:
        cfg = settings or get_settings()
    except ValueError as exc:
        logger.error("설정 오류: %s", exc)
        return EXIT_USAGE
    day = today or _utc_today()
    try:
        if args.command == "export":
            return cmd_export(args, cfg, day)
        if args.command == "upload":
            return cmd_upload(args, cfg, storage_client, day, confirm)
        if args.command == "list":
            return cmd_list(args, cfg, storage_client)
        if args.command == "verify":
            return cmd_verify(args, cfg, storage_client)
        return cmd_restore(args, cfg, storage_client, confirm)
    except UsageError as exc:
        logger.error("%s", exc)
        return EXIT_USAGE
    except DefaultCredentialsError:
        logger.error("GCS 인증 정보가 없습니다. `gcloud auth application-default login` 후 다시 실행하세요.")
        return EXIT_FAILED
    except (ArchiveError, sqlite3.Error, OSError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
