"""일간 트렌드 브리핑을 md · html 파일로 내보내기 (F1-3 후속).

    python -m app.cli.briefing_export_cli [--date D | --from A --to B] [--format md,html] [--output-dir DIR] [--db PATH]

이슈는 화면과 같은 `BriefingService` 가 로컬 DB 에 저장된 임베딩으로 묶는다. 글 아래 요약은 수집할 때 만들어 DB 에 넣어 둔
것(`contents.summary`)이다. DB 는 읽기만 하고 Gemini 는 호출하지 않는다.
날짜마다 `data/briefing/briefing_daily_<날짜>.md` · `.html` 을 쓴다(같은 날짜면 덮어씀).

종료 코드: 0 하루 이상 저장, 2 인자 오류 · DB 를 읽을 수 없음 · 저장 실패, 3 저장한 날이 없음.
"""

from __future__ import annotations

import re
import sys
import html
import sqlite3
import argparse
from typing import Mapping, Sequence
from pathlib import Path
from datetime import date, datetime, timedelta
from urllib.parse import quote

from app.config import PROJECT_ROOT, Settings, get_settings
from app.rag.similar import _parse_date
from app.rag.briefing import Briefing, BriefingIssue, BriefingService
from app.db.connection import db_session
from app.rag.vector_cache import VectorIndexCache
from app.cli.usage_digest_cli import md_cell, write_atomic

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "briefing"
PULL_HINT = "운영 DB 를 받으려면 scripts/pull_prod_db.sh 를 실행하세요."
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_NOTHING_SAVED = 3

TYPE_LABELS = {"news": "뉴스", "twitter": "X", "telegram": "텔레그램"}
# 저장된 요약은 거의 모두 3줄이다. 드물게 아주 긴 것(최대 15,501자)이 있어 자른다.
MAX_SUMMARY_LINES = 5
MAX_SUMMARY_LINE_CHARS = 300
SUMMARY_NOTE = "글 아래 요약은 수집할 때 만들어 둔 AI 요약이며, 요약이 없는 글은 제목만 나옵니다."

_BULLET_RE = re.compile(r"^\s*(?:[*\-•·]|\d+[.)])\s+")  # frontend/src/utils/format.ts 의 splitSummaryLines 와 같다
_HTTP_RE = re.compile(r"https?://", re.IGNORECASE)
_MD_URL_UNSAFE_RE = re.compile(r"[\s()<>\\]")  # md 링크 주소를 끝내거나 깨뜨리는 글자

_STYLE = """
body{font:16px/1.6 system-ui,"Noto Sans KR",sans-serif;max-width:820px;margin:32px auto;padding:0 16px;color:#1e293b}
h1{font-size:24px;margin:0 0 4px}
h2{font-size:18px;margin:0 0 4px}
h1,h2,li{overflow-wrap:anywhere}
section{border-top:1px solid #e2e8f0;padding:20px 0}
footer{border-top:1px solid #e2e8f0;padding-top:12px}
ul{padding-left:20px;margin:8px 0 0}
li{margin:6px 0}
li ul{padding-left:18px;margin:2px 0 10px;font-size:14px;color:#334155}
li li{margin:2px 0}
a{color:#1d4ed8}
.source{font-size:13px;font-weight:600;color:#475569}
.meta{font-size:13px;color:#64748b;margin:0}
time{white-space:nowrap}
"""


# ---------------------------------------------------------------- 저장된 요약


def summary_lines(summary: str | None) -> list[str]:
    """저장된 요약을 글머리 기호 없는 줄로 나눈다."""
    lines = (_one_line(_BULLET_RE.sub("", line).replace("**", "")) for line in (summary or "").splitlines())
    return [
        line if len(line) <= MAX_SUMMARY_LINE_CHARS else line[: MAX_SUMMARY_LINE_CHARS - 1] + "…"
        for line in lines
        if line
    ][:MAX_SUMMARY_LINES]


def load_summaries(db_path: Path, settings: Settings, doc_ids: Sequence[int]) -> dict[int, list[str]]:
    """글 id 별 요약 줄. 요약이 없는 글은 넣지 않는다."""
    marks = ",".join("?" for _ in doc_ids)
    with db_session(db_path, settings=settings, read_only=True) as conn:
        rows = conn.execute(f"SELECT id, summary FROM contents WHERE id IN ({marks})", list(doc_ids)).fetchall()
    return {int(row["id"]): lines for row in rows if (lines := summary_lines(row["summary"]))}


# ---------------------------------------------------------------- 파일 내용


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _title(briefing: Briefing) -> str:
    return f"일간 트렌드 브리핑 {briefing.date}"


def _period(briefing: Briefing) -> str:
    return (
        f"{briefing.date_from} ~ {briefing.date_to} · 글 {briefing.doc_count:,}건에서 "
        f"여러 출처가 함께 다룬 이슈 {len(briefing.issues)}개"
    )


def _counts(issue: BriefingIssue) -> str:
    by_type = ", ".join(f"{TYPE_LABELS[kind]} {count}" for kind, count in issue.type_counts.items())
    return f"출처 {issue.source_count}곳 · 글 {issue.doc_count}건 ({by_type})"


def _latest_note(latest: str) -> str:
    return f"DB의 마지막 글 날짜: {latest}"


def render_markdown(briefing: Briefing, summaries: Mapping[int, Sequence[str]], latest: str) -> str:
    """브리핑 하나의 md. ``summaries`` 는 글 id 별 요약 줄, ``latest`` 는 DB 의 마지막 글 날짜다."""
    out = [f"# {_title(briefing)}", "", _period(briefing), ""]
    for issue in briefing.issues:
        out += [f"## {issue.rank}. {md_cell(_one_line(issue.title))}", "", _counts(issue), ""]
        for doc in issue.docs:
            title = md_cell(_one_line(doc.title))
            if _HTTP_RE.match(doc.url):
                title = f"[{title}]({_MD_URL_UNSAFE_RE.sub(lambda match: quote(match[0]), doc.url)})"
            source = f"{TYPE_LABELS[doc.source_type]} · {md_cell(_one_line(doc.source_label))}"
            out.append(f"- **{source}** {title} ({doc.published_date})")
            out += [f"  - {md_cell(line)}" for line in summaries.get(doc.id, ())]
        out.append("")
    out += ["---", "", SUMMARY_NOTE, "", _latest_note(latest), ""]
    return "\n".join(out)


def render_html(briefing: Briefing, summaries: Mapping[int, Sequence[str]], latest: str) -> str:
    """``render_markdown`` 과 같은 내용의 html. 파일 하나로 열리고 외부 자원과 스크립트를 쓰지 않는다."""
    title = html.escape(_title(briefing))
    out = [
        "<!doctype html>",
        '<html lang="ko">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{title}</title>",
        f"<style>{_STYLE}</style>",
        "</head>",
        "<body>",
        f"<h1>{title}</h1>",
        f'<p class="meta">{html.escape(_period(briefing))}</p>',
    ]
    for issue in briefing.issues:
        out += [
            "<section>",
            f"<h2>{issue.rank}. {html.escape(_one_line(issue.title))}</h2>",
            f'<p class="meta">{html.escape(_counts(issue))}</p>',
            "<ul>",
        ]
        for doc in issue.docs:
            doc_title = html.escape(_one_line(doc.title))
            if _HTTP_RE.match(doc.url):
                href = html.escape(doc.url)
                doc_title = f'<a href="{href}" target="_blank" rel="noopener noreferrer">{doc_title}</a>'
            source = html.escape(f"{TYPE_LABELS[doc.source_type]} · {_one_line(doc.source_label)}")
            out.append(
                f'<li><span class="source">{source}</span> {doc_title} '
                f'<time class="meta">{html.escape(doc.published_date)}</time>'
            )
            if lines := summaries.get(doc.id):
                out += ["<ul>", *(f"<li>{html.escape(line)}</li>" for line in lines), "</ul>"]
            out.append("</li>")
        out += ["</ul>", "</section>"]
    out += [
        "<footer>",
        f'<p class="meta">{html.escape(SUMMARY_NOTE)}</p>',
        f'<p class="meta">{html.escape(_latest_note(latest))}</p>',
        "</footer>",
        "</body>",
        "</html>",
        "",
    ]
    return "\n".join(out)


RENDERERS = {"md": render_markdown, "html": render_html}


# ---------------------------------------------------------------- 명령줄


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _day(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(f"날짜는 YYYY-MM-DD 로 적어야 합니다: {value!r}") from None


def _formats(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",")]
    if any(name not in RENDERERS for name in names):
        raise argparse.ArgumentTypeError(f"md, html 가운데서 골라야 합니다: {value!r}")
    return list(dict.fromkeys(names))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/briefing_export.sh",
        description="일간 트렌드 브리핑(그날과 전날, 이슈 최대 7개)을 md · html 파일로 저장합니다. 날짜를 주지 않으면 DB 의 가장 최근 날짜입니다.",
    )
    parser.add_argument("--date", type=_day, help="하루 (YYYY-MM-DD)")
    parser.add_argument("--from", dest="date_from", type=_day, help="기간의 첫날. --to 와 함께 줍니다")
    parser.add_argument("--to", dest="date_to", type=_day, help="기간의 마지막 날(포함)")
    parser.add_argument("--format", dest="formats", type=_formats, default="md,html", help="md | html | md,html (기본)")
    parser.add_argument("--output-dir", type=Path, help="저장할 폴더 (기본: data/briefing, 없으면 만듦)")
    parser.add_argument("--db", type=Path, help="읽을 로컬 DB (기본: DB_PATH)")
    # 실행 스크립트가 backend/ 로 옮겨 가기 전의 폴더. 상대 경로를 사용자가 있던 곳에서 찾는다.
    parser.add_argument("--base-dir", type=Path, default=Path(), help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None, *, settings: Settings | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if (args.date_from is None) != (args.date_to is None):
        parser.error("--from 과 --to 는 함께 줘야 합니다.")
    if args.date and args.date_from:
        parser.error("--date 는 --from, --to 와 함께 쓸 수 없습니다.")
    if args.date_from and args.date_from > args.date_to:
        parser.error("--from 이 --to 보다 늦습니다.")

    cfg = settings or get_settings()
    db_path = args.base_dir / args.db.expanduser() if args.db else cfg.db_path
    output_dir = args.base_dir / args.output_dir.expanduser() if args.output_dir else DEFAULT_OUTPUT_DIR
    if not db_path.is_file():
        _progress(f"오류: DB 가 없습니다: {db_path}. {PULL_HINT}")
        return EXIT_USAGE

    cache = VectorIndexCache(db_path)
    try:
        service = BriefingService(cache, db_path, cfg)
        newest = _briefing(service)
        if newest.date is None:
            _progress(f"임베딩이 있는 글이 DB 에 없습니다: {db_path}")
            return EXIT_NOTHING_SAVED
        latest = date.fromisoformat(newest.date)
        first, last = args.date_from or args.date or latest, args.date_to or args.date or latest
        saved_days = _export(service, db_path, cfg, first, last, latest, args.formats, output_dir)
    except sqlite3.Error as exc:
        _progress(f"오류: DB 를 읽지 못했습니다: {db_path} ({exc})")
        return EXIT_USAGE
    except OSError as exc:
        _progress(f"오류: 저장하지 못했습니다: {exc}")
        return EXIT_USAGE
    finally:
        cache.close()
    return EXIT_OK if saved_days else EXIT_NOTHING_SAVED


def _briefing(service: BriefingService, day: date | None = None) -> Briefing:
    """``day`` (없으면 가장 최근 날짜)의 브리핑. 읽을 수 없는 DB 를 이슈가 없는 날로 넘기지 않는다."""
    briefing = service.get("daily", day)
    if briefing.status == "unavailable":
        raise sqlite3.OperationalError("저장된 임베딩을 불러올 수 없음")
    return briefing


def _first_day(db_path: Path, settings: Settings) -> date | None:
    with db_session(db_path, settings=settings, read_only=True) as conn:
        return _parse_date(conn.execute("SELECT MIN(published_date) FROM contents").fetchone()[0])


def _days(first: date, last: date) -> str:
    return f"{first}" if first == last else f"{first} ~ {last}"


def _export(
    service: BriefingService,
    db_path: Path,
    settings: Settings,
    first: date,
    last: date,
    latest: date,
    formats: Sequence[str],
    output_dir: Path,
) -> int:
    """``first`` ~ ``last`` 의 브리핑을 날짜마다 저장하고 저장한 날 수를 돌려준다."""
    one_day = timedelta(days=1)
    oldest = _first_day(db_path, settings) or first
    if first < oldest:
        _progress(f"{_days(first, min(last, oldest - one_day))}: DB 의 첫 글 날짜({oldest})보다 앞이라 건너뜁니다.")
    saved_days = 0
    day = max(first, oldest)
    while day <= min(last, latest):
        if _export_day(_briefing(service, day), day, db_path, settings, latest, formats, output_dir):
            saved_days += 1
        day += one_day
    if last > latest:
        # 그날 글이 없어도 전날 글로 이슈가 나오므로, 계산하면 전날 내용이 그날 브리핑처럼 보인다.
        late = _days(max(first, latest + one_day), last)
        _progress(f"{late}: DB 의 마지막 글 날짜({latest})보다 뒤라 건너뜁니다. {PULL_HINT}")
    return saved_days


def _export_day(
    briefing: Briefing,
    day: date,
    db_path: Path,
    settings: Settings,
    latest: date,
    formats: Sequence[str],
    output_dir: Path,
) -> bool:
    if not briefing.issues:
        reason = "여러 출처가 함께 다룬 이슈가 없어" if briefing.doc_count else "그날과 전날 모두 DB 에 글이 없어"
        _progress(f"{day}: {reason} 건너뜁니다.")
        return False
    summaries = load_summaries(db_path, settings, [doc.id for issue in briefing.issues for doc in issue.docs])
    for name in formats:
        path = output_dir / f"briefing_daily_{day}.{name}"
        write_atomic(path, RENDERERS[name](briefing, summaries, latest.isoformat()))
        print(f"저장: {path}")
    if day == latest:
        _progress(f"{day}: DB 의 마지막 글 날짜라 하루치가 다 모이지 않았을 수 있습니다.")
    return True


if __name__ == "__main__":
    sys.exit(main())
