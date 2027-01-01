"""일간 트렌드 브리핑을 md · html 파일로 내보내기 (F1-3 후속).

이슈는 화면과 같은 `BriefingService` 가 로컬 DB 에 저장된 임베딩으로 묶는다. 글 아래 요약은 수집할 때 만들어 DB 에 넣어 둔
것(`contents.summary`)이다. DB 는 읽기만 하고 Gemini 는 호출하지 않는다.
"""

from __future__ import annotations

import re
import html
from typing import Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

from app.config import Settings
from app.rag.briefing import Briefing, BriefingIssue
from app.db.connection import db_session
from app.cli.usage_digest_cli import md_cell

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
