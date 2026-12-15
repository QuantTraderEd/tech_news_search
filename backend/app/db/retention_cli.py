"""보관 기간 롤링(I5-6)을 로컬 DB 와 로컬 폴더 보관소로 돌리는 개발·검증용 CLI.

    python -m app.db.retention_cli status --db PATH [--today YYYY-MM-DD] [--json]
    python -m app.db.retention_cli seed   --archive-dir DIR --from DIR
    python -m app.db.retention_cli roll   --db PATH --archive-dir DIR [--today YYYY-MM-DD] [--floor YYYY-MM-01]
                                          [--months N] [--max-months N] [-n] [-y] [--json]

- status: 저장된 하한일, 계산한 하한일, 그 아래 달별 건수 (읽기 전용, 보관 기간 표가 없는 DB 도 됨).
- seed: I5-5 로컬 사본 폴더(data/archive/YYYY-MM/part-<G>.sqlite.zst)를 풀어 검증한 뒤 보관소 폴더에 같은
  이름·메타데이터의 객체로 넣는다 (검증용).
- roll: 운영 API 와 같은 plan_roll·execute_roll 을 로컬 폴더 보관소로 돌린다. 보관소 폴더는 GCS 와 같은 이름
  (<GCS_ARCHIVE_PREFIX>/YYYY-MM/part-<G>.sqlite.zst)과 옆 메타데이터 JSON 을 쓴다. G 는 DB 스냅샷 마커의
  generation, 없으면 지금 시각(마이크로초).
- 운영에 쓰지 못하게 하는 장치: STORAGE_MODE=cloud_run_snapshot·Cloud Run(K_SERVICE) 에서 거부, GCS 클라이언트를
  만들지 않음, 스냅샷을 올리지 않음, 실행한 DB 에 local_db_marks(retention_local_roll)를 써서 이후
  upload_snapshot 이 그 DB 를 거부한다. 로컬 하한일은 운영 하한일과 별개다.
- 출력: 결과는 stdout(--json 이면 JSON), 진행 로그는 stderr. 종료 코드: 0 성공·미리보기·할 일 없음·취소,
  1 실패·중단(stopped), 2 인자 오류·거부.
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
from dataclasses import replace

from app.config import RETENTION_MONTHS_RANGE, Settings, get_settings
from app.db.archive import (
    ArchiveError,
    ArchiveStore,
    month_counts,
    parse_object_name,
    decompress_archive,
    verify_archive_file,
    malformed_date_count,
)
from app.db.snapshot import read_snapshot_marker
from app.db.retention import (
    MARKS_TABLE,
    MARK_LOCAL_ROLL,
    RollPlan,
    RollReport,
    RetentionError,
    RetentionFloorError,
    plan_roll,
    utc_today,
    month_rows,
    read_state,
    execute_roll,
    compute_floor,
    mark_local_db,
    check_expected,
)
from app.db.connection import init_db, get_connection
from app.db.pull_snapshot_cli import LOG_FORMAT, LOG_DATEFMT
from app.db.local_object_store import LocalObjectClient

logger = logging.getLogger("app.db.retention_cli")

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2

ConfirmFn = Callable[[str], bool]


class UsageError(Exception):
    """Invalid arguments or a refused environment (exit code 2)."""


class LocalArchiveStore(ArchiveStore):
    """ArchiveStore over a local folder: log lines show folder paths, never a gs:// URI."""

    def __init__(self, settings: Settings, root: Path) -> None:
        super().__init__(settings, LocalObjectClient(root))
        self.root = Path(root)

    def uri(self, name: str = "") -> str:
        return str(self.root / name)


def _refuse_production(settings: Settings, command: str) -> None:
    if settings.is_cloud_run_snapshot_mode or os.environ.get("K_SERVICE"):
        raise UsageError(
            f"{command} 는 로컬 전용입니다: STORAGE_MODE=cloud_run_snapshot 이거나 Cloud Run(K_SERVICE) 에서는 실행하지 않습니다."
        )


def _existing_db(path: Path) -> Path:
    db = path.expanduser().resolve()
    if not db.is_file():
        raise UsageError(f"DB 가 없습니다: {db}")
    return db


def _months_arg(value: int | None, settings: Settings) -> int:
    months = settings.retention_months if value is None else value
    low, high = RETENTION_MONTHS_RANGE
    if not low <= months <= high:
        raise UsageError(f"--months 는 {low}~{high} 사이여야 합니다: {months}")
    return months


def _positive_int(text: str) -> int:
    """argparse type: an integer >= 1 (refused while parsing, before any DB is opened)."""
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"정수여야 합니다: {text}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"1 이상이어야 합니다: {text}")
    return value


def _today_arg(value: str | None) -> dt.date:
    if value is None:
        return utc_today()
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise UsageError(f"--today 는 YYYY-MM-DD 여야 합니다: {value}") from exc


def _emit(data: dict[str, Any], as_json: bool, lines: list[str]) -> None:
    if as_json:
        print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print("\n".join(lines))


# ---------------------------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------------------------


def _summary(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def cmd_status(args: argparse.Namespace, settings: Settings) -> int:
    db = _existing_db(args.db)
    today = _today_arg(args.today)
    months = _months_arg(args.months, settings)
    computed = compute_floor(today, months)
    conn = get_connection(db, settings=replace(settings, db_path=db), read_only=True)
    try:
        conn.execute("BEGIN")
        state = read_state(conn)
        counts = month_counts(conn)
        malformed = malformed_date_count(conn)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        marks = (
            [list(r) for r in conn.execute(f"SELECT kind, created_at, detail FROM {MARKS_TABLE} ORDER BY kind")]
            if MARKS_TABLE in tables
            else []
        )
        conn.execute("ROLLBACK")
    finally:
        conn.close()
    stored = None if state is None else state.floor_date
    floor_after = computed if stored is None else max(stored, computed)
    below = {m: c for m, c in sorted(counts.items()) if m < floor_after[:7]}
    data = {
        "db": str(db),
        "retention_enabled": settings.retention_enabled,
        "retention_months": months,
        "today_utc": today.isoformat(),
        "stored_floor": stored,
        "computed_floor": computed,
        "floor_after_roll": floor_after,
        "months_below": below,
        "rows_below": sum(c["contents"] for c in below.values()),
        "total_rows": sum(c["contents"] for c in counts.values()),
        "malformed_dates": malformed,
        "last_roll_at": None if state is None else state.last_roll_at,
        "last_roll_summary": None if state is None else _summary(state.last_roll_summary),
        "local_db_marks": marks,
    }
    lines = [
        f"DB: {db}",
        f"보관 기간: {months}개월 ({'켜짐' if settings.retention_enabled else '꺼짐: RETENTION_ENABLED=false'})",
        f"오늘(UTC): {today.isoformat()} · 저장된 하한일: {stored or '없음'} · 계산한 하한일: {computed}",
        f"전체 {data['total_rows']:,}건 · 하한일 {floor_after} 아래 {data['rows_below']:,}건",
    ]
    lines += [
        f"  {m}: 글 {c['contents']:,} (뉴스 {c.get('news', 0):,} · 텔레그램 {c.get('telegram', 0):,} · X {c.get('twitter', 0):,})"
        for m, c in below.items()
    ]
    if malformed:
        lines.append(f"published_date 형식 밖 {malformed:,}건 (롤링 대상 아님)")
    if marks:
        lines.append("로컬 전용 표시: " + ", ".join(f"{k} ({t})" for k, t, _ in marks) + " — 운영 스냅샷으로 올리지 않습니다")
    _emit(data, args.json, lines)
    return EXIT_OK


# ---------------------------------------------------------------------------------------------
# seed
# ---------------------------------------------------------------------------------------------


def cmd_seed(args: argparse.Namespace, settings: Settings) -> int:
    _refuse_production(settings, "seed")
    source = args.source.expanduser().resolve()
    if not source.is_dir():
        raise UsageError(f"--from 폴더가 없습니다: {source}")
    archive_dir = args.archive_dir.expanduser().resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)
    store = LocalArchiveStore(settings, archive_dir)
    files = sorted(source.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]/part-*.sqlite.zst"))
    if not files:
        raise UsageError(f"{source} 아래에 YYYY-MM/part-<G>.sqlite.zst 파일이 없습니다")
    work = Path(tempfile.mkdtemp(dir=archive_dir, prefix=".seed_"))
    results = []
    try:
        for zst in files:
            rel = zst.relative_to(source).as_posix()
            parsed = parse_object_name(store.prefix, f"{store.prefix}/{rel}")
            if parsed is None:
                raise ArchiveError(f"{rel}: 보관 객체 이름 규칙에 맞지 않습니다")
            raw = work / "seed.sqlite"
            try:
                decompress_archive(zst, raw)
                manifest = verify_archive_file(raw)
            finally:
                raw.unlink(missing_ok=True)
            if (manifest.month, manifest.source_generation) != parsed:
                raise ArchiveError(f"{rel}: 이름 {parsed} 와 명세 ({manifest.month}, {manifest.source_generation}) 가 다릅니다")
            outcome = store.upload_part(zst, manifest)
            results.append({"object": rel, "action": outcome.action, "contents": manifest.counts["contents"]})
            logger.info("%s: %s (%s건)", rel, outcome.action, f"{manifest.counts['contents']:,}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    data = {"archive_dir": str(archive_dir), "objects": results}
    lines = [f"보관소: {archive_dir}"] + [f"  {r['object']}: {r['action']} ({r['contents']:,}건)" for r in results]
    _emit(data, args.json, lines)
    return EXIT_OK


# ---------------------------------------------------------------------------------------------
# roll
# ---------------------------------------------------------------------------------------------


def _base_generation(db: Path) -> tuple[int, bool]:
    """(G, from_marker): the DB's snapshot marker generation, else now in microseconds."""
    marker = read_snapshot_marker(db)
    generation = None if marker is None else marker.get("generation")
    if isinstance(generation, int) and not isinstance(generation, bool) and generation > 0:
        return generation, True
    return time.time_ns() // 1000, False


def _plan_data(plan: RollPlan) -> dict[str, Any]:
    return {
        "today_utc": plan.today.isoformat(),
        "retention_months": plan.retention_months,
        "stored_floor": plan.stored_floor,
        "computed_floor": plan.computed_floor,
        "target_floor": plan.target_floor,
        "floor_after": plan.floor_after,
        "source_generation": plan.source_generation,
        "total_rows": plan.total_rows,
        "malformed_dates": plan.malformed_dates,
        "warnings": list(plan.warnings),
    }


def _plan_lines(plan: RollPlan, archive_dir: Path) -> list[str]:
    lines = [
        f"오늘(UTC) {plan.today.isoformat()} · 보관 {plan.retention_months}개월 · 저장된 하한일 {plan.stored_floor or '없음'}"
        f" → {plan.floor_after} · 기준 generation {plan.source_generation}",
        f"보관소: {archive_dir}",
    ]
    for row in month_rows(plan):
        lines.append(
            f"  {row['month']} [{row['selection']}] 글 {row['contents']:,} · 임베딩 {row['embeddings']:,} · "
            f"청크 {row['chunks']:,} · {row['action']} {row['object']}"
        )
    lines.append(f"지울 글 {plan.total_rows:,}건" + ("" if plan.months else " (하한일만 바뀜)" if plan.floor_changes else ""))
    lines += [f"경고: {w}" for w in plan.warnings]
    return lines


def _report_data(report: RollReport) -> dict[str, Any]:
    return {
        "status": report.status,
        "roll_id": report.roll_id,
        "deleted_count": report.deleted_count,
        "uploaded_objects": report.uploaded_objects,
        "verified_objects": report.verified_objects,
        "floor_after": report.floor_after,
        "has_more_months": report.has_more_months,
        "remaining_months": report.remaining_months,
        "stopped": report.stopped,
        "fts_optimized": report.fts_optimized,
        "months": month_rows(report.plan, report),
        "warnings": report.warnings,
        "elapsed_ms": report.elapsed_ms,
    }


def _resolve_confirm(args: argparse.Namespace, confirm: ConfirmFn | None) -> ConfirmFn | None:
    if args.yes or args.dry_run:
        return None
    if confirm is not None:
        return confirm
    if not sys.stdin.isatty():
        raise UsageError("비대화식 실행에는 -y/--yes 가 필요합니다.")
    return lambda prompt: input(prompt).strip().lower() in ("y", "yes")


def cmd_roll(args: argparse.Namespace, settings: Settings, confirm: ConfirmFn | None) -> int:
    _refuse_production(settings, "roll")
    if not settings.retention_enabled:
        raise UsageError("RETENTION_ENABLED=false 입니다: 롤링을 하지 않습니다.")
    db = _existing_db(args.db)
    today = _today_arg(args.today)
    months = _months_arg(args.months, settings)
    ask = _resolve_confirm(args, confirm)
    archive_dir = args.archive_dir.expanduser().resolve()
    cfg = replace(settings, db_path=db)
    store = LocalArchiveStore(cfg, archive_dir)
    generation, from_marker = _base_generation(db)
    source_blob = cfg.gcs_snapshot_blob if from_marker else None
    how = "스냅샷 마커 generation" if from_marker else "마커 없음: 지금 시각(마이크로초)"
    logger.info("DB: %s · 기준 generation %s (%s)", db, generation, how)

    plan_kwargs = {"today": today, "retention_months": months, "source_generation": generation, "floor": args.floor}
    conn = get_connection(db, settings=cfg, read_only=True)  # the preview writes nothing (no init_db)
    try:
        plan = plan_roll(conn, store, **plan_kwargs)
    finally:
        conn.close()
    lines = _plan_lines(plan, archive_dir)
    if args.dry_run or plan.is_noop:
        data = {
            "dry_run": args.dry_run,
            "status": "noop" if plan.is_noop else "preview",
            **_plan_data(plan),
            "months": month_rows(plan),
        }
        done = "할 일 없음 (DB 변경 없음)" if plan.is_noop else "dry-run: DB·보관소를 바꾸지 않았습니다."
        _emit(data, args.json, lines + [done])
        return EXIT_OK
    if ask is not None:
        print("\n".join(lines), file=sys.stderr)
        if not ask(f"{db} 에서 글 {plan.total_rows:,}건을 지우고 하한일을 {plan.floor_after} 로 올립니다. 진행할까요? [y/N] "):
            logger.info("취소했습니다.")
            return EXIT_OK

    init_db(db, settings=cfg)
    conn = get_connection(db, settings=cfg)
    try:
        current = plan_roll(conn, store, **plan_kwargs)
        check_expected(current, plan.floor_after, plan.total_rows)  # the same check as the API (supplement 1)
        # Marked before the first write: from now on upload_snapshot refuses this DB (R13, 5.9).
        mark_local_db(conn, MARK_LOCAL_ROLL, f"floor {plan.floor_after}, archive {archive_dir}")
        report = execute_roll(
            conn,
            store,
            current,
            work_parent=db.parent,
            source_blob=source_blob,
            max_months=args.max_months or max(len(current.months), 1),
            time_budget_sec=float("inf"),
            upload_snapshot=None,  # never uploads a snapshot (R13)
        )
    finally:
        conn.close()
    out = _report_data(report)
    result_lines = lines + [
        f"결과: {report.status} · 삭제 {report.deleted_count:,}건 · 올린 객체 {report.uploaded_objects}개 · "
        f"검증 {report.verified_objects}개 · 하한일 {report.floor_after} · {report.elapsed_ms / 1000:.1f}초"
    ]
    if report.remaining_months:
        result_lines.append(f"남은 달: {', '.join(report.remaining_months)}")
    if report.stopped:
        result_lines.append(f"중단: {report.stopped['month'] or '-'} ({report.stopped['step']}) {report.stopped['error']}")
    _emit({"dry_run": False, **_plan_data(current), **out}, args.json, result_lines)
    return EXIT_FAILED if report.status == "stopped" else EXIT_OK


# ---------------------------------------------------------------------------------------------
# 인자·진입점
# ---------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.db.retention_cli",
        description="보관 기간 롤링(I5-6)을 로컬 DB 와 로컬 폴더 보관소로 돌립니다 (운영·GCS 사용 안 함).",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("status", help="하한일과 그 아래 달별 건수 (읽기 전용)")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--today", default=None, help="UTC 오늘 (YYYY-MM-DD, 기본: 지금)")
    p.add_argument("--months", type=int, default=None, help="보관 개월 수 (기본: RETENTION_MONTHS)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("seed", help="I5-5 로컬 사본 폴더를 보관소 폴더에 넣습니다 (검증용)")
    p.add_argument("--archive-dir", type=Path, required=True, help="보관소 폴더")
    p.add_argument("--from", dest="source", type=Path, required=True, help="YYYY-MM/part-<G>.sqlite.zst 가 있는 폴더")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("roll", help="보관소에 보관하고 검증한 달만 DB 에서 지웁니다")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--archive-dir", type=Path, required=True, help="보관소 폴더")
    p.add_argument("--today", default=None, help="UTC 오늘 (YYYY-MM-DD, 기본: 지금)")
    p.add_argument("--floor", default=None, help="하한일 YYYY-MM-01 (계산한 하한일보다 늦을 수 없음)")
    p.add_argument("--months", type=int, default=None, help="보관 개월 수 (기본: RETENTION_MONTHS)")
    p.add_argument("--max-months", type=_positive_int, default=None, help="한 번에 처리할 달 수, 1 이상 (기본: 전부)")
    p.add_argument("-n", "--dry-run", action="store_true", help="계획만 출력 (DB·보관소 변경 없음)")
    p.add_argument("-y", "--yes", action="store_true", help="확인 질문 생략 (비대화식 실행 시 필요)")
    p.add_argument("--json", action="store_true")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    settings: Settings | None = None,
    confirm: ConfirmFn | None = None,
) -> int:
    """CLI entrypoint. settings / confirm are injectable for tests."""
    app_logger = logging.getLogger("app")
    previous_level = app_logger.level
    app_logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
    app_logger.addHandler(handler)
    try:
        try:
            args = build_parser().parse_args(argv)
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else EXIT_USAGE
        try:
            cfg = settings or get_settings()
        except ValueError as exc:
            logger.error("설정 오류: %s", exc)
            return EXIT_USAGE
        try:
            if args.command == "status":
                return cmd_status(args, cfg)
            if args.command == "seed":
                return cmd_seed(args, cfg)
            return cmd_roll(args, cfg, confirm)
        except (UsageError, RetentionFloorError) as exc:
            logger.error("%s", exc)
            return EXIT_USAGE
        except (RetentionError, ArchiveError, sqlite3.Error, OSError) as exc:
            logger.error("%s: %s", type(exc).__name__, exc)
            return EXIT_FAILED
    finally:
        app_logger.removeHandler(handler)
        app_logger.setLevel(previous_level)


if __name__ == "__main__":
    sys.exit(main())
