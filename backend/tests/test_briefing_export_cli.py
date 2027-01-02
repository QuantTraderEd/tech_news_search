"""F1-3 follow-up: a past day's briefing written as md and html (local DB only, no Gemini, no embedding call)."""

from __future__ import annotations

import os
import sys
import stat
import hashlib
import sqlite3
import subprocess
from pathlib import Path
from dataclasses import replace
from html.parser import HTMLParser

import pytest

from app.cli import briefing_export_cli
from app.config import PROJECT_ROOT
from app.rag.briefing import Briefing, BriefingDoc, BriefingIssue
from tests.briefing_corpus import BriefingCorpus
from app.cli.briefing_export_cli import main, render_html, summary_lines, load_summaries, render_markdown

LATEST = "2026-12-23"
SCRIPT = PROJECT_ROOT / "scripts" / "briefing_export.sh"
HOSTILE = "<script>alert(1)</script> [a](b)"


class Page(HTMLParser):
    """Tags, links and visible text of a rendered page."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.links: list[str] = []
        self.texts: list[str] = []
        self._in_style = False
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self._in_style = tag == "style"
        if tag == "a":
            self.links.append(dict(attrs)["href"] or "")

    def handle_endtag(self, tag: str) -> None:
        self._in_style = False

    def handle_data(self, data: str) -> None:
        if not self._in_style and data.strip():
            self.texts.append(data.strip())


def _doc(number: int, **patch: object) -> BriefingDoc:
    doc = BriefingDoc(
        number=number,
        id=number,
        source_type="twitter",
        source="a",
        source_label="@a",
        published_date="2026-12-14",
        published_at="2026-12-14T01:02:03+00:00",
        title="오라클 2분기 실적 요약",
        url="https://x.com/a/status/1",
        score=0.9,
    )
    return replace(doc, **patch)


def _briefing(*docs: BriefingDoc, title: str = "오라클 실적") -> Briefing:
    issue = BriefingIssue(
        key="0123456789ab",
        rank=1,
        title=title,
        source_count=11,
        doc_count=24,
        type_counts={"twitter": 10, "telegram": 14},
        first_date="2026-12-14",
        last_date="2026-12-15",
        docs=docs,
    )
    return Briefing(
        "ok", "daily", "2026-12-15", "2026-12-14", "2026-12-15", doc_count=1014, eligible_count=900, issues=(issue,)
    )


TWO_DOCS = (
    _doc(1),
    _doc(
        2,
        source_type="telegram",
        source_label="딘스티커 (@d_ticker)",
        title="오라클 실적 리뷰",
        url="https://t.me/d_ticker/4451",
        published_date="2026-12-15",
    ),
)


# ---------------------------------------------------------------- rendering


def test_markdown_lists_issues_and_docs() -> None:
    assert render_markdown(_briefing(*TWO_DOCS), {1: ["매출 221억 달러", "클라우드 80% 증가"]}, LATEST) == (
        "# 일간 트렌드 브리핑 2026-12-15\n"
        "\n"
        "2026-12-14 ~ 2026-12-15 · 글 1,014건에서 여러 출처가 함께 다룬 이슈 1개\n"
        "\n"
        "## 1. 오라클 실적\n"
        "\n"
        "출처 11곳 · 글 24건 (X 10, 텔레그램 14)\n"
        "\n"
        "- **X · @a** [오라클 2분기 실적 요약](https://x.com/a/status/1) (2026-12-14)\n"
        "  - 매출 221억 달러\n"
        "  - 클라우드 80% 증가\n"
        "- **텔레그램 · 딘스티커 (@d\\_ticker)** [오라클 실적 리뷰](https://t.me/d_ticker/4451) (2026-12-15)\n"
        "\n"
        "---\n"
        "\n"
        "글 아래 요약은 수집할 때 만들어 둔 AI 요약이며, 요약이 없는 글은 제목만 나옵니다.\n"
        "\n"
        "DB의 마지막 글 날짜: 2026-12-23\n"
    )


def test_html_has_same_issues_and_links() -> None:
    html = render_html(_briefing(*TWO_DOCS), {1: ["매출 221억 달러"]}, LATEST)
    page = Page(html)
    assert html.startswith("<!doctype html>") and '<html lang="ko">' in html and '<meta charset="utf-8">' in html
    assert page.links == ["https://x.com/a/status/1", "https://t.me/d_ticker/4451"]
    assert "script" not in page.tags and "link" not in page.tags and "@import" not in html and "url(" not in html
    for text in (
        "일간 트렌드 브리핑 2026-12-15",
        "2026-12-14 ~ 2026-12-15 · 글 1,014건에서 여러 출처가 함께 다룬 이슈 1개",
        "1. 오라클 실적",
        "출처 11곳 · 글 24건 (X 10, 텔레그램 14)",
        "X · @a",
        "매출 221억 달러",
        "텔레그램 · 딘스티커 (@d_ticker)",
        "2026-12-15",
        "글 아래 요약은 수집할 때 만들어 둔 AI 요약이며, 요약이 없는 글은 제목만 나옵니다.",
        "DB의 마지막 글 날짜: 2026-12-23",
    ):
        assert text in page.texts


def test_titles_and_summaries_are_escaped() -> None:
    briefing = _briefing(_doc(1, title=HOSTILE, source_label=HOSTILE), title=HOSTILE)
    md, html = render_markdown(briefing, {1: [HOSTILE]}, LATEST), render_html(briefing, {1: [HOSTILE]}, LATEST)
    assert "<script" not in md and "[a](b)" not in md
    assert md.count("\\[a\\](b)") == 4  # issue title, source label, document title, summary line
    page = Page(html)
    assert "script" not in page.tags and page.links == ["https://x.com/a/status/1"]
    assert sum(HOSTILE in text for text in page.texts) == 4


def test_line_breaks_in_a_title_stay_on_one_line() -> None:
    md = render_markdown(_briefing(_doc(1, title="첫 줄\n\n# 둘째 줄")), {}, LATEST)
    assert "[첫 줄 \\# 둘째 줄](https://x.com/a/status/1)" in md


def test_only_http_urls_are_linked() -> None:
    briefing = _briefing(
        _doc(1, title="위험한 주소", url="javascript:alert(1)"),
        _doc(2, title="괄호 주소", url="https://example.com/HBM_(메모리) 4"),
        _doc(3, title="따옴표 주소", url='http://example.com/"onclick="x'),
    )
    md, page = render_markdown(briefing, {}, LATEST), Page(render_html(briefing, {}, LATEST))
    assert "- **X · @a** 위험한 주소 (2026-12-14)\n" in md and "javascript:" not in md
    assert "[괄호 주소](https://example.com/HBM_%28메모리%29%204)" in md
    assert page.links == ["https://example.com/HBM_(메모리) 4", 'http://example.com/"onclick="x']
    assert "위험한 주소" in page.texts


# ---------------------------------------------------------------- summaries


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ("* 첫째\n* 둘째\n\n- 셋째\n1. 넷째", ["첫째", "둘째", "셋째", "넷째"]),  # same example as utils.test.ts
        (None, []),
        ("  \n \n", []),
        ("\n".join(f"* {i}째 줄" for i in range(1, 7)), ["1째 줄", "2째 줄", "3째 줄", "4째 줄", "5째 줄"]),
        ("* **굵게** 쓴 글\r\n* **", ["굵게 쓴 글"]),
        ("* " + "가" * 300, ["가" * 300]),
        ("* " + "가" * 301, ["가" * 299 + "…"]),
    ],
)
def test_summary_lines(summary: str | None, expected: list[str]) -> None:
    assert summary_lines(summary) == expected


def test_load_summaries_returns_only_documents_with_one(tmp_path: Path) -> None:
    corpus = BriefingCorpus(tmp_path)
    with_summary = corpus.add(0, "a", summary="* 첫째\n* 둘째")
    without = [corpus.add(0, "b", summary=None), corpus.add(0, "c", summary="  ")]
    not_asked = corpus.add(0, "d", summary="* 다른 글")
    loaded = load_summaries(corpus.db_path, corpus.settings, [with_summary, *without])
    assert loaded == {with_summary: ["첫째", "둘째"]} and not_asked not in loaded
    assert load_summaries(corpus.db_path, corpus.settings, []) == {}


def test_summary_is_shown_only_when_present() -> None:
    briefing = _briefing(*TWO_DOCS)
    summaries = {2: ["클라우드 80% 증가"]}
    md, html = render_markdown(briefing, summaries, LATEST), render_html(briefing, summaries, LATEST)
    lines = md.splitlines()
    first = next(i for i, line in enumerate(lines) if "오라클 2분기 실적 요약" in line)
    assert lines[first + 1].startswith("- **텔레그램")  # nothing under the document without a summary
    assert lines[first + 2] == "  - 클라우드 80% 증가"
    texts = Page(html).texts
    assert texts.index("클라우드 80% 증가") > texts.index("오라클 실적 리뷰")
    assert Page(html).tags.count("ul") == 2  # the document list and one summary


# ---------------------------------------------------------------- command line


@pytest.fixture
def corpus(tmp_path: Path) -> BriefingCorpus:
    """Issues on 2026-12-20 and on the latest day 2026-12-23, so the window of 12-22 (21 ~ 22) has none."""
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0, days=-3, title="지난 이슈")
    corpus.issue(1, title="최근 이슈", summary="* 요약 첫 줄\n* 요약 둘째 줄")
    return corpus


def _run(corpus: BriefingCorpus, out: Path, *args: str) -> int:
    return main(["--output-dir", str(out), *args], settings=corpus.settings)


def _names(out: Path) -> list[str]:
    return sorted(path.name for path in out.iterdir()) if out.exists() else []


def test_single_date_writes_both_files(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "new" / "briefing"
    assert _run(corpus, out, "--date", "2026-12-20") == 0
    assert _names(out) == ["briefing_daily_2026-12-20.html", "briefing_daily_2026-12-20.md"]
    md = (out / "briefing_daily_2026-12-20.md").read_text(encoding="utf-8")
    assert md.startswith("# 일간 트렌드 브리핑 2026-12-20\n") and "## 1. 지난 이슈\n" in md
    assert "DB의 마지막 글 날짜: 2026-12-23\n" in md
    assert "지난 이슈" in (out / "briefing_daily_2026-12-20.html").read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert f"저장: {out / 'briefing_daily_2026-12-20.md'}" in captured.out and captured.err == ""


def test_stored_summaries_reach_both_files(corpus: BriefingCorpus, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _run(corpus, out, "--date", "2026-12-23") == 0
    assert "  - 요약 첫 줄\n  - 요약 둘째 줄\n" in (out / "briefing_daily_2026-12-23.md").read_text(encoding="utf-8")
    assert "<li>요약 첫 줄</li>" in (out / "briefing_daily_2026-12-23.html").read_text(encoding="utf-8")


def test_range_writes_one_set_per_day_and_skips_empty(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert _run(corpus, out, "--from", "2026-12-20", "--to", "2026-12-23", "--format", "md") == 0
    assert _names(out) == [f"briefing_daily_2026-12-{day}.md" for day in (20, 21, 23)]
    err = capsys.readouterr().err
    assert "2026-12-22" in err and "2026-12-21" not in err


def test_default_is_latest_day(corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    assert _run(corpus, out) == 0
    assert _names(out) == ["briefing_daily_2026-12-23.html", "briefing_daily_2026-12-23.md"]
    assert "하루치가 다 모이지 않았을 수 있습니다" in capsys.readouterr().err


@pytest.mark.parametrize(("value", "suffixes"), [("md", [".md"]), ("html", [".html"]), ("html, md", [".html", ".md"])])
def test_format(corpus: BriefingCorpus, tmp_path: Path, value: str, suffixes: list[str]) -> None:
    out = tmp_path / "out"
    assert _run(corpus, out, "--date", "2026-12-20", "--format", value) == 0
    assert _names(out) == [f"briefing_daily_2026-12-20{suffix}" for suffix in suffixes]


def test_date_after_latest_is_skipped(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The window of 12-24 still holds the posts of 12-23: computed, it would look like a briefing of 12-24.
    out = tmp_path / "out"
    assert _run(corpus, out, "--date", "2026-12-24") == 3
    assert _names(out) == []
    err = capsys.readouterr().err
    assert "2026-12-24" in err and "2026-12-23" in err and "scripts/pull_prod_db.sh" in err


def test_date_before_the_first_post_is_skipped(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(corpus, tmp_path / "out", "--date", "2026-12-10") == 3
    err = capsys.readouterr().err
    assert "2026-12-10: DB 의 첫 글 날짜(2026-12-20)보다 앞이라" in err and "이슈가 없어" not in err


def test_range_before_the_first_post_is_one_line(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert _run(corpus, out, "--from", "2016-12-01", "--to", "2026-12-20", "--format", "md") == 0
    assert _names(out) == ["briefing_daily_2026-12-20.md"]
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("2016-12-01 ~ 2026-12-19: ")


def test_day_without_posts_is_not_called_a_day_without_issues(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus.add(5, "alone", days=-6)  # 2026-12-17: one post is no issue, and 12-19 (18 ~ 19) has no post at all
    assert _run(corpus, tmp_path / "out", "--from", "2026-12-18", "--to", "2026-12-19") == 3
    first, second = capsys.readouterr().err.splitlines()
    assert first.startswith("2026-12-18: ") and "이슈가 없어" in first
    assert second.startswith("2026-12-19: ") and "글이 없어" in second


def test_range_of_one_day(corpus: BriefingCorpus, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _run(corpus, out, "--from", "2026-12-20", "--to", "2026-12-20", "--format", "md") == 0
    assert _names(out) == ["briefing_daily_2026-12-20.md"]


def test_range_past_the_latest_day_keeps_the_days_before(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert _run(corpus, out, "--from", "2026-12-23", "--to", "2062-12-25", "--format", "md") == 0
    assert _names(out) == ["briefing_daily_2026-12-23.md"]
    assert capsys.readouterr().err.count("scripts/pull_prod_db.sh") == 1  # one line, not one per day


@pytest.mark.parametrize(
    "args",
    [
        ["--date", "2026-13-01"],
        ["--date", "어제"],
        ["--from", "2026-12-21", "--to", "2026-12-20"],
        ["--from", "2026-12-20"],
        ["--to", "2026-12-20"],
        ["--date", "2026-12-20", "--from", "2026-12-20", "--to", "2026-12-21"],
        ["--format", "pdf"],
        ["--format", ""],
    ],
)
def test_bad_arguments(corpus: BriefingCorpus, tmp_path: Path, args: list[str]) -> None:
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        _run(corpus, out, *args)
    assert exc.value.code == 2 and _names(out) == []


def test_missing_db(corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "none" / "news.db"
    assert _run(corpus, tmp_path / "out", "--db", str(missing)) == 2
    assert not missing.parent.exists() and "scripts/pull_prod_db.sh" in capsys.readouterr().err


def test_file_that_is_not_a_db(corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    broken = tmp_path / "broken.db"
    broken.write_text("DB 가 아닌 파일", encoding="utf-8")
    assert _run(corpus, tmp_path / "out", "--db", str(broken)) == 2
    assert "읽지 못했습니다" in capsys.readouterr().err


def test_db_that_disappears_midway_is_an_error(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write = briefing_export_cli.write_atomic

    def write_then_lose_db(path: Path, text: str) -> None:
        write(path, text)
        corpus.db_path.unlink(missing_ok=True)

    monkeypatch.setattr(briefing_export_cli, "write_atomic", write_then_lose_db)
    assert _run(corpus, tmp_path / "out", "--from", "2026-12-20", "--to", "2026-12-23", "--format", "md") == 2
    err = capsys.readouterr().err
    assert "DB 를 읽지 못했습니다" in err and "건너뜁니다" not in err


def test_sqlite_error_is_reported(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(*_args: object) -> dict[int, list[str]]:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(briefing_export_cli, "load_summaries", locked)
    assert _run(corpus, tmp_path / "out", "--date", "2026-12-20") == 2
    err = capsys.readouterr().err
    assert "DB 를 읽지 못했습니다" in err and "database is locked" in err


def test_db_without_documents(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(BriefingCorpus(tmp_path), tmp_path / "out") == 3
    assert "임베딩" in capsys.readouterr().err


def test_output_folder_that_cannot_be_used(
    corpus: BriefingCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    taken = tmp_path / "file"
    taken.write_text("그대로", encoding="utf-8")
    assert _run(corpus, taken, "--date", "2026-12-20") == 2
    assert taken.read_text(encoding="utf-8") == "그대로" and "저장하지 못했습니다" in capsys.readouterr().err


def test_relative_paths_start_from_the_base_dir(corpus: BriefingCorpus, tmp_path: Path) -> None:
    args = ["--base-dir", str(tmp_path), "--db", corpus.db_path.name, "--output-dir", "out/here", "--date", "2026-12-20"]
    assert main(args, settings=replace(corpus.settings, db_path=tmp_path / "unused.db")) == 0
    assert len(_names(tmp_path / "out" / "here")) == 2


def test_db_is_not_changed(corpus: BriefingCorpus, tmp_path: Path) -> None:
    before = hashlib.sha256(corpus.db_path.read_bytes()).hexdigest()
    assert _run(corpus, tmp_path / "out", "--from", "2026-12-19", "--to", "2026-12-23") == 0
    assert hashlib.sha256(corpus.db_path.read_bytes()).hexdigest() == before


def test_script_runs_the_cli_without_the_gemini_fallback_key() -> None:
    assert stat.S_IMODE(SCRIPT.stat().st_mode) & 0o111 == 0o111
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in text
    assert "export GEMINI_FALLBACK_CONFIG_PATH=\n" in text
    assert '-m app.cli.briefing_export_cli --base-dir "${CALLER_DIR}" "$@"' in text
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, timeout=30).returncode == 0


def test_script_resolves_relative_paths_from_the_callers_folder(corpus: BriefingCorpus, tmp_path: Path) -> None:
    env = {**os.environ, "GEMINI_EMBEDDING_DIM": str(corpus.settings.gemini_embedding_dim)}
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    args = ["--db", corpus.db_path.name, "--output-dir", "out", "--date", "2026-12-20"]
    done = subprocess.run([str(SCRIPT), *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert len(_names(tmp_path / "out")) == 2
