"""운영 GCS DB 스냅샷(검색 색인 + 임베딩)을 로컬 SQLite 로 내려받는 CLI.

Cloud Run 운영 서비스는 동기화·임베딩 뒤 SQLite DB 전체(contents, FTS5, content_embeddings,
synced_files, sync_history)를 압축해 gs://$GCS_BUCKET_NAME/$GCS_SNAPSHOT_BLOB 에 올린다.
이 CLI 는 그 스냅샷을 받아 로컬 DB 를 원자적으로 교체한다.

    python -m app.db.pull_snapshot_cli [--output PATH] [--force] [--dry-run] [-y]
                                       [--no-backup] [--backup-dir DIR] [--keep-backups N]

- 교체 전 기존 DB 를 SQLite 백업 API 로 data/backups/ 에 보관한다 (기본 최근 3개 유지).
- 받은 스냅샷의 generation 과 DB 파일 지문을 <DB>.snapshot.json 에 기록해 두고,
  운영 스냅샷과 로컬 DB 가 그 뒤로 모두 그대로면 다운로드를 건너뛴다 (--force 로 무시).
- DB 파일을 열고 있는 프로세스가 있으면 교체하지 않는다 (다른 연결의 WAL 이 새 DB 에 섞이는 것 방지).
- 진행 상황·결과는 tech_news_summary_mcp 와 같은 형식의 로그로 stdout 에 출력한다.
"""

from __future__ import annotations

import os
import sys
import json
import stat
import logging
import sqlite3
import argparse
import datetime as dt
from typing import Any, Callable
from pathlib import Path
from dataclasses import replace, dataclass

from app.config import Settings, get_settings
from app.db.snapshot import SNAPSHOT_MARKER_SUFFIX, SnapshotManager, snapshot_marker_path

# `python -m` 으로 실행하면 __name__ 이 "__main__" 이 되므로 이름을 고정해 app.* 로거 계층에 둔다.
logger = logging.getLogger("app.db.pull_snapshot_cli")

# tech_news_summary_mcp 의 로거 구성과 같은 형식 (StreamHandler(sys.stdout) + INFO)
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(filename)s %(lineno)d: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

MARKER_SUFFIX = SNAPSHOT_MARKER_SUFFIX  # 마커 파일은 SnapshotManager(Cloud Run 동기화)와 공유한다
SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
DEFAULT_KEEP_BACKUPS = 3


class PullError(Exception):
    """Raised when the snapshot cannot be pulled safely."""


@dataclass(frozen=True)
class RemoteSnapshot:
    gcs_uri: str
    generation: int | None
    size: int | None
    updated: dt.datetime | None


@dataclass
class PullResult:
    action: str  # pulled | skipped_unchanged | dry_run | cancelled
    db_path: Path
    remote: RemoteSnapshot
    stats_before: dict[str, Any] | None = None
    stats_after: dict[str, Any] | None = None
    backup_path: Path | None = None
    open_handles: list[tuple[int, str]] | None = None


def marker_path(db_path: Path) -> Path:
    return snapshot_marker_path(db_path)


def _sidecars(db_path: Path) -> list[Path]:
    return [Path(f"{db_path}{suffix}") for suffix in SIDECAR_SUFFIXES]


# as_uri() percent-encodes the path: a raw "%20", "#" or "?" in it would otherwise be decoded or cut by SQLite's
# URI parser and open (or create) a different file.
def _connect_ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)


def fetch_remote(settings: Settings, storage_client: Any) -> RemoteSnapshot:
    """Read GCS snapshot metadata (generation, size, updated) without downloading it."""
    gcs_uri = f"gs://{settings.gcs_bucket_name}/{settings.gcs_snapshot_blob}"
    blob = storage_client.bucket(settings.gcs_bucket_name).get_blob(settings.gcs_snapshot_blob)
    if blob is None:
        raise PullError(f"운영 스냅샷이 없습니다: {gcs_uri}")
    return RemoteSnapshot(
        gcs_uri=gcs_uri,
        generation=blob.generation,
        size=blob.size,
        updated=blob.updated,
    )


def read_db_stats(db_path: Path) -> dict[str, Any] | None:
    """Return row counts and freshness of a SQLite search DB (read-only), or None if absent."""
    if not db_path.is_file():
        return None
    stats: dict[str, Any] = {"size_bytes": db_path.stat().st_size}
    try:
        conn = _connect_ro(db_path)
        try:
            counts = {"news": 0, "twitter": 0, "telegram": 0}
            for source_type, count in conn.execute("SELECT source_type, COUNT(*) FROM contents GROUP BY source_type"):
                counts[source_type] = count
            stats.update(counts)
            stats["all"] = sum(counts.values())
            stats["embedded"] = conn.execute("SELECT COUNT(*) FROM content_embeddings").fetchone()[0]
            stats["max_published_date"] = conn.execute("SELECT MAX(published_date) FROM contents").fetchone()[0]
            stats["last_synced_at"] = conn.execute("SELECT MAX(synced_at) FROM sync_history").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        stats["error"] = f"{type(exc).__name__}: {exc}"
    return stats


def _db_fingerprint(db_path: Path) -> dict[str, int]:
    st = db_path.stat()
    return {"db_size": st.st_size, "db_mtime_ns": st.st_mtime_ns}


def is_unchanged(db_path: Path, remote: RemoteSnapshot) -> bool:
    """True when db_path is still exactly the snapshot generation pulled last time."""
    marker = marker_path(db_path)
    if not db_path.is_file() or not marker.is_file() or remote.generation is None:
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if data.get("gcs_uri") != remote.gcs_uri or data.get("generation") != remote.generation:
        return False
    wal = Path(f"{db_path}-wal")
    if wal.is_file() and wal.stat().st_size > 0:  # 커밋 대기 중인 로컬 변경
        return False
    fingerprint = _db_fingerprint(db_path)
    return all(data.get(key) == value for key, value in fingerprint.items())


def write_marker(db_path: Path, remote: RemoteSnapshot) -> None:
    payload = {
        "gcs_uri": remote.gcs_uri,
        "generation": remote.generation,
        "snapshot_size": remote.size,
        "snapshot_updated": remote.updated.isoformat() if remote.updated else None,
        "pulled_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        **_db_fingerprint(db_path),
    }
    marker_path(db_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def find_open_handles(db_path: Path) -> list[tuple[int, str]]:
    """List (pid, cmdline) of processes holding the DB or its sidecars open (Linux /proc scan).

    파일 경로 대신 (st_dev, st_ino) 로 비교하므로 Docker 바인드 마운트로 연 경우도 찾는다.
    권한이 없어 볼 수 없는 프로세스(다른 사용자 소유)는 건너뛴다.
    """
    targets: set[tuple[int, int]] = set()
    for path in (db_path, *_sidecars(db_path)):
        try:
            st = path.stat()
        except OSError:
            continue
        targets.add((st.st_dev, st.st_ino))
    proc = Path("/proc")
    if not targets or not proc.is_dir():
        return []

    found: list[tuple[int, str]] = []
    for pid_dir in proc.iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            fds = list((pid_dir / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                st = os.stat(fd)
            except OSError:
                continue
            if (st.st_dev, st.st_ino) in targets:
                try:
                    raw = (pid_dir / "cmdline").read_bytes()
                    cmdline = raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()
                except OSError:
                    cmdline = "?"
                found.append((int(pid_dir.name), cmdline))
                break
    return sorted(found)


def backup_database(db_path: Path, backup_dir: Path, keep: int) -> Path:
    """Copy db_path (including committed WAL frames) via the SQLite backup API, then prune old backups."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = backup_dir / f"{db_path.stem}_{stamp}.db"
    partial = dst.with_name(dst.name + ".partial")
    try:
        src = _connect_ro(db_path)
        try:
            out = sqlite3.connect(str(partial))
            try:
                src.backup(out)
            finally:
                out.close()
        finally:
            src.close()
        os.replace(partial, dst)
    finally:
        if partial.exists():
            partial.unlink()

    if keep > 0:
        backups = sorted(backup_dir.glob(f"{db_path.stem}_????????_??????.db"))
        for old in backups[:-keep]:
            old.unlink()
            logger.info("오래된 백업 삭제: %s", old)
    return dst


def _default_file_mode() -> int:
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def quick_check(db_path: Path) -> str:
    conn = _connect_ro(db_path)
    try:
        return str(conn.execute("PRAGMA quick_check").fetchone()[0])
    finally:
        conn.close()


# ---------------------------------------------------------------- 로그 메시지 포맷


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "-"
    return f"{n / (1024 * 1024):,.1f} MB"


def _fmt_stats(stats: dict[str, Any] | None) -> str:
    if stats is None:
        return "없음"
    if "error" in stats:
        return f"읽기 실패 ({stats['error']})"
    return (
        f"전체 {stats['all']:,} (뉴스 {stats['news']:,} · X {stats['twitter']:,} · 텔레그램 {stats['telegram']:,})"
        f" · 임베딩 {stats['embedded']:,} · 최신 게시일 {stats['max_published_date'] or '-'}"
        f" · 마지막 동기화 {stats['last_synced_at'] or '-'}"
    )


def _fmt_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> str:
    if not before or not after or "error" in before or "error" in after:
        return ""
    parts = []
    for key, label in (("all", "전체"), ("embedded", "임베딩")):
        diff = after[key] - before[key]
        parts.append(f"{label} {diff:+,}")
    return " (" + ", ".join(parts) + ")"


def _log_plan(result: PullResult, *, backup: bool, backup_dir: Path | None, keep: int) -> None:
    remote = result.remote
    updated = remote.updated.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if remote.updated else "-"
    logger.info(
        "운영 스냅샷: %s (%s 압축, 갱신 %s, generation %s)",
        remote.gcs_uri,
        _fmt_bytes(remote.size),
        updated,
        remote.generation,
    )
    if result.stats_before is None:
        logger.info("로컬 DB: %s (없음, 새로 생성)", result.db_path)
        return
    logger.info("로컬 DB: %s (%s)", result.db_path, _fmt_bytes(result.stats_before.get("size_bytes")))
    logger.info("로컬 현황: %s", _fmt_stats(result.stats_before))
    if backup:
        target = backup_dir or (result.db_path.parent / "backups")
        logger.info("백업 폴더: %s (%s)", target, f"최근 {keep}개 유지" if keep > 0 else "모두 유지")
    else:
        logger.info("백업: 생략 (--no-backup)")
    for pid, cmd in result.open_handles or []:
        logger.warning("DB 사용 중: pid %d %s", pid, cmd[:160])


# ---------------------------------------------------------------- 스냅샷 받기


def pull_snapshot(
    settings: Settings,
    *,
    storage_client: Any,
    output: Path | None = None,
    force: bool = False,
    dry_run: bool = False,
    backup: bool = True,
    backup_dir: Path | None = None,
    keep_backups: int = DEFAULT_KEEP_BACKUPS,
    confirm: Callable[[], bool] | None = None,
) -> PullResult:
    """Download the production snapshot and replace the local DB (or write it to output)."""
    db_path = (output or settings.db_path).expanduser().resolve()
    remote = fetch_remote(settings, storage_client)
    result = PullResult(action="dry_run", db_path=db_path, remote=remote, stats_before=read_db_stats(db_path))

    if not force and is_unchanged(db_path, remote):
        result.action = "skipped_unchanged"
        return result

    exists = db_path.is_file()
    result.open_handles = find_open_handles(db_path) if exists else []
    _log_plan(result, backup=backup, backup_dir=backup_dir, keep=keep_backups)

    if dry_run:
        return result
    if result.open_handles:
        raise PullError(
            f"DB 파일을 열고 있는 프로세스가 있어 교체하지 않습니다: {db_path} "
            "— 로컬 API 를 멈춘 뒤 다시 실행하세요 (scripts/stop_dev.sh 또는 docker compose stop backend)."
        )
    if exists and confirm is not None and not confirm():
        result.action = "cancelled"
        return result

    if exists and backup:
        target_dir = backup_dir or (db_path.parent / "backups")
        try:
            result.backup_path = backup_database(db_path, target_dir, keep_backups)
        except sqlite3.DatabaseError as exc:
            raise PullError(
                f"기존 DB 백업 실패 ({type(exc).__name__}: {exc}). 백업 없이 교체하려면 --no-backup 을 지정하세요."
            ) from exc
        logger.info("기존 DB 백업 완료: %s", result.backup_path)

    # 복원 파일은 임시파일(0600)을 rename 한 것이므로 기존 DB 권한(없으면 umask 기본값)으로 되돌린다.
    file_mode = stat.S_IMODE(db_path.stat().st_mode) if exists else _default_file_mode()

    manager = SnapshotManager(replace(settings, db_path=db_path), storage_client=storage_client)
    status = manager.download_snapshot(force=True)
    if status.action != "restored":
        raise PullError(f"스냅샷 복원 실패: {status.action}")
    if status.generation is not None and status.generation != remote.generation:
        # 메타데이터 조회와 다운로드 사이에 스냅샷이 바뀌었다 → 실제로 받은 generation 을 기록한다.
        remote = fetch_remote(settings, storage_client)
        result.remote = remote
    os.chmod(db_path, file_mode)

    check = quick_check(db_path)
    if check != "ok":
        hint = f" 백업: {result.backup_path}" if result.backup_path else ""
        raise PullError(f"받은 DB 무결성 검사 실패 (quick_check: {check}).{hint}")

    result.stats_after = read_db_stats(db_path)
    write_marker(db_path, remote)
    result.action = "pulled"
    return result


# ---------------------------------------------------------------- CLI


def _attach_stdout_handler(target: logging.Logger) -> logging.Handler:
    """tech_news_summary_mcp 와 같은 Formatter·StreamHandler(sys.stdout) 를 붙인다."""
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)
    stream_log = logging.StreamHandler(sys.stdout)
    stream_log.setFormatter(formatter)
    target.addHandler(stream_log)
    return stream_log


def _confirm_interactive() -> bool:
    answer = input("로컬 DB 를 운영 스냅샷으로 교체할까요? 로컬에만 있는 변경은 사라집니다. [y/N] ")
    return answer.strip().lower() in ("y", "yes")


def main(argv: list[str] | None = None, *, storage_client: Any | None = None) -> int:
    """CLI entrypoint: pull the production GCS snapshot into the local SQLite DB."""
    # 이 CLI 와 app.db.snapshot(다운로드·복원) 로그를 함께 출력하도록 app 로거에 핸들러를 붙이고,
    # 끝나면 떼어 내 같은 프로세스(테스트 등)의 다른 로깅 설정에 영향을 남기지 않는다.
    app_logger = logging.getLogger("app")
    previous_level = app_logger.level
    app_logger.setLevel(logging.INFO)
    handler = _attach_stdout_handler(app_logger)
    try:
        return _run(argv, storage_client)
    finally:
        app_logger.removeHandler(handler)
        app_logger.setLevel(previous_level)


def _run(argv: list[str] | None, storage_client: Any | None) -> int:
    parser = argparse.ArgumentParser(
        description="운영 GCS DB 스냅샷(검색 색인 + 임베딩)을 받아 로컬 SQLite DB 를 교체합니다."
    )
    parser.add_argument("--output", type=Path, default=None, help="로컬 DB 대신 이 경로에 저장 (기본: DB_PATH)")
    parser.add_argument("--force", action="store_true", help="마지막으로 받은 스냅샷과 같아도 다시 받음")
    parser.add_argument("-n", "--dry-run", action="store_true", help="운영 스냅샷·로컬 DB 정보만 출력")
    parser.add_argument("-y", "--yes", action="store_true", help="교체 확인 질문 생략 (비대화식 실행 시 필요)")
    parser.add_argument("--no-backup", action="store_true", help="교체 전 기존 DB 백업 생략")
    parser.add_argument("--backup-dir", type=Path, default=None, help="백업 폴더 (기본: <DB 폴더>/backups)")
    parser.add_argument(
        "--keep-backups",
        type=int,
        default=DEFAULT_KEEP_BACKUPS,
        help=f"유지할 백업 개수, 0 이면 모두 유지 (기본: {DEFAULT_KEEP_BACKUPS})",
    )
    args = parser.parse_args(argv)
    if args.keep_backups < 0:
        parser.error("--keep-backups 는 0 이상이어야 합니다.")

    confirm: Callable[[], bool] | None = None
    if not args.yes and not args.dry_run:
        if not sys.stdin.isatty():
            logger.error("비대화식 실행에는 -y/--yes 가 필요합니다.")
            return 2
        confirm = _confirm_interactive

    from google.auth.exceptions import DefaultCredentialsError

    settings = get_settings()
    try:
        if storage_client is None:
            from google.cloud import storage

            storage_client = storage.Client()
        result = pull_snapshot(
            settings,
            storage_client=storage_client,
            output=args.output,
            force=args.force,
            dry_run=args.dry_run,
            backup=not args.no_backup,
            backup_dir=args.backup_dir,
            keep_backups=args.keep_backups,
            confirm=confirm,
        )
    except PullError as exc:
        logger.error("%s", exc)
        return 1
    except DefaultCredentialsError:
        logger.error("GCS 인증 정보가 없습니다. `gcloud auth application-default login` 후 다시 실행하세요.")
        return 1

    if result.action == "skipped_unchanged":
        logger.info(
            "변경 없음: 로컬 DB 가 이미 최신 운영 스냅샷입니다 (generation %s). 다시 받으려면 --force 를 지정하세요.",
            result.remote.generation,
        )
        logger.info("로컬 현황: %s", _fmt_stats(result.stats_before))
    elif result.action == "dry_run":
        logger.info("dry-run: 다운로드하지 않았습니다.")
    elif result.action == "cancelled":
        logger.info("취소했습니다.")
    else:
        logger.info("완료: %s", result.db_path)
        logger.info(
            "교체 후 현황: %s%s",
            _fmt_stats(result.stats_after),
            _fmt_delta(result.stats_before, result.stats_after),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
