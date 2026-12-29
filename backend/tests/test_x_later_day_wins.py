"""I3-3 follow-up: an X record from an earlier day's file does not replace what a later day's file gave.

The collector reads a timeline again the next day, so one post can be in the summarized_posts_agg.json of two days,
each with its own translation, title and summary. The body used to follow the file that was read last: when upstream
corrected an old day's file and only that file was read again, its older translation came back (2026-12-28: 1,150 of
the 2,361 re-embedded rows). Now a record from a day before the last day the row was collected in keeps the stored
translation, title and summary. It still adds a summary the row lacks, so the final row is the same whichever order
the two days are read in (one exception: a file title that the later day brought without a summary). The same day's
file and later days replace as before. Posts written in Korean are not covered: their body is the original, and their
title and summary follow the file read last as before. The tests named test_known_gap_* pin what the rule is known to
get wrong, so a change to it shows up there.
"""

from __future__ import annotations

import os
import json
import logging
import datetime as dt
from pathlib import Path
from dataclasses import replace

import pytest

from app.config import get_settings
from tests.fake_gcs import FakeStorageClient
from app.db.connection import db_session
from app.ingestion.normalizer import derive_short_title
from app.ingestion.sync_service import SyncService

URL = "https://x.com/SawyerMerritt/status/2100000000000000202"
CANON = URL.lower()
DAY1, DAY2 = "20261210", "20261211"
EN_TEXT = "Tesla has registered 99 more Cybercabs in Texas.\n\nPublic rides in Miami start this week."
KO_DAY1 = "테슬라가 텍사스에 사이버캐브를 99대 더 등록했습니다.\n\n마이애미 일반 탑승은 이번 주에 시작됩니다."
KO_DAY1_FIXED = "테슬라가 텍사스에 사이버캡을 99대 더 등록했습니다.\n\n마이애미 일반 탑승은 이번 주에 시작됩니다."
KO_DAY2 = "테슬라, 텍사스에서 사이버캡 99대를 추가로 등록.\n\n마이애미 일반 탑승은 이번 주 시작."
DAY1_EXTRA = {"title": "첫날 제목", "summary": "* 첫날 요약"}
DAY2_EXTRA = {"title": "둘째 날 제목", "summary": "* 둘째 날 요약"}

KO_URL = "https://x.com/DrNHJ/status/2100000000000000303"
KO_CANON = KO_URL.lower()
KO_TEXT = "메타가 새 데이터센터에 삼성전자 HBM을 쓰기로 했다는 보도가 나왔습니다. 물량은 내년 2분기부터 들어갑니다."


def _raw(translated: str | None, **extra) -> dict:
    raw = {"url": URL, "id": URL.rsplit("/", 1)[-1], "created_at": "2026-12-10T01:00:00.000Z", "text": EN_TEXT}
    if translated is not None:
        raw["translated_text"] = translated
    raw.update(extra)
    return raw


def _korean(title: str, summary: str) -> dict:
    return {
        "url": KO_URL,
        "id": KO_URL.rsplit("/", 1)[-1],
        "created_at": "2026-12-10T01:00:00.000Z",
        "text": KO_TEXT,
        "translated_text": "",
        "title": title,
        "summary": summary,
    }


def _settings(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return replace(
        get_settings(),
        storage_mode="local",  # type: ignore[arg-type]
        db_path=tmp_path / "search.db",
        mcp_local_data_dir=tmp_path / "mcp_data",
        telegram_local_data_dir=tmp_path / "telegram_data",
    )


def _sync_day(cfg, ymd: str, *records: dict):
    """Make the MCP folder hold that day's summarized_posts_agg.json alone, then sync it.

    The local loader takes a file's day from its modification time (UTC), as the GCS loader takes it from the folder.
    """
    cfg.mcp_local_data_dir.mkdir(parents=True, exist_ok=True)
    for old in cfg.mcp_local_data_dir.iterdir():
        old.unlink()
    path = cfg.mcp_local_data_dir / "summarized_posts_agg.json"
    path.write_text(json.dumps(list(records), ensure_ascii=False), encoding="utf-8")
    noon = dt.datetime.strptime(ymd, "%Y%m%d").replace(hour=12, tzinfo=dt.timezone.utc).timestamp()
    os.utime(path, (noon, noon))
    result = SyncService(cfg).sync_local(force=True, upload_snapshot=False)
    assert result.errors == []
    return result


def _row(cfg, canonical_url: str = CANON) -> dict:
    with db_session(cfg.db_path, settings=cfg) as conn:
        sql = "SELECT title, summary, clean_content, collected_ymd FROM contents WHERE canonical_url = ?"
        return dict(conn.execute(sql, (canonical_url,)).fetchone())


def _log_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("X later day wins:")]


def test_earlier_day_file_read_alone_keeps_the_later_translation(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    assert _sync_day(cfg, DAY1, _raw(KO_DAY1)).inserted_count == 1
    assert _sync_day(cfg, DAY2, _raw(KO_DAY2)).updated_count == 1
    later = {"title": derive_short_title(KO_DAY2), "summary": None, "clean_content": KO_DAY2, "collected_ymd": DAY2}
    assert _row(cfg) == later

    # Upstream corrects the first day's file and only that file is read again.
    again = _sync_day(cfg, DAY1, _raw(KO_DAY1_FIXED))
    assert (again.updated_count, again.unchanged_count) == (0, 1)
    assert _row(cfg) == later


def test_same_day_file_and_later_day_file_still_replace_the_translation(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY1, _raw(KO_DAY1))
    # The same day's file, corrected: the correction is stored.
    assert _sync_day(cfg, DAY1, _raw(KO_DAY1_FIXED)).updated_count == 1
    assert _row(cfg)["clean_content"] == KO_DAY1_FIXED
    assert _row(cfg)["title"] == derive_short_title(KO_DAY1_FIXED)
    # A later day: its translation replaces the stored one, and its own correction does too.
    assert _sync_day(cfg, DAY2, _raw(KO_DAY2)).updated_count == 1
    assert _row(cfg)["clean_content"] == KO_DAY2
    assert _sync_day(cfg, DAY2, _raw(KO_DAY2 + "\n\n(정정)")).updated_count == 1
    assert _row(cfg)["clean_content"] == KO_DAY2 + "\n\n(정정)"


def test_earlier_day_title_and_summary_do_not_replace_the_later_ones(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY1, _raw(KO_DAY1, **DAY1_EXTRA))
    _sync_day(cfg, DAY2, _raw(KO_DAY2, **DAY2_EXTRA))
    again = _sync_day(cfg, DAY1, _raw(KO_DAY1_FIXED, title="첫날 제목(고침)", summary="* 첫날 요약(고침)"))
    assert (again.updated_count, again.unchanged_count) == (0, 1)
    assert _row(cfg) == {"title": "둘째 날 제목", "summary": "* 둘째 날 요약", "clean_content": KO_DAY2, "collected_ymd": DAY2}


def test_earlier_day_record_adds_the_summary_and_file_title_a_row_lacks(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY2, _raw(KO_DAY2))
    assert _sync_day(cfg, DAY1, _raw(KO_DAY1, **DAY1_EXTRA)).updated_count == 1
    assert _row(cfg) == {"title": "첫날 제목", "summary": "* 첫날 요약", "clean_content": KO_DAY2, "collected_ymd": DAY2}


SHAPES = {
    "none/none": ({}, {}),
    "summary/none": (DAY1_EXTRA, {}),
    "none/summary": ({}, DAY2_EXTRA),
    "summary/summary": (DAY1_EXTRA, DAY2_EXTRA),
    "summary-without-file-title/none": ({"summary": "* 첫날 요약"}, {}),
    "file-title-without-summary/none": ({"title": "첫날 제목"}, {}),
}


@pytest.mark.parametrize("day1_extra, day2_extra", list(SHAPES.values()), ids=list(SHAPES))
def test_final_row_does_not_depend_on_the_order_the_two_days_are_read_in(
    tmp_path: Path, day1_extra: dict, day2_extra: dict
) -> None:
    forward, backward = _settings(tmp_path / "forward"), _settings(tmp_path / "backward")
    _sync_day(forward, DAY1, _raw(KO_DAY1, **day1_extra))
    _sync_day(forward, DAY2, _raw(KO_DAY2, **day2_extra))
    _sync_day(backward, DAY2, _raw(KO_DAY2, **day2_extra))
    _sync_day(backward, DAY1, _raw(KO_DAY1, **day1_extra))
    assert _row(backward) == _row(forward)
    assert _row(forward)["clean_content"] == KO_DAY2
    # Reading the earlier day once more changes nothing.
    again = _sync_day(backward, DAY1, _raw(KO_DAY1, **day1_extra))
    assert (again.updated_count, again.unchanged_count) == (0, 1)


def test_title_left_from_another_translation_is_remade_from_the_stored_translation(tmp_path: Path) -> None:
    # A row from before I3-3: the body is the later day's translation, the title is the first line of the earlier one.
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY1, _raw(KO_DAY1))
    _sync_day(cfg, DAY2, _raw(KO_DAY2))
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("UPDATE contents SET title = ? WHERE canonical_url = ?", (derive_short_title(KO_DAY1), CANON))
    assert _row(cfg)["title"] == derive_short_title(KO_DAY1) != derive_short_title(KO_DAY2)

    assert _sync_day(cfg, DAY1, _raw(KO_DAY1_FIXED)).updated_count == 1
    assert _row(cfg)["clean_content"] == KO_DAY2
    assert _row(cfg)["title"] == derive_short_title(KO_DAY2)
    again = _sync_day(cfg, DAY1, _raw(KO_DAY1_FIXED))
    assert (again.updated_count, again.unchanged_count) == (0, 1)


def test_summarized_row_keeps_its_file_title_when_an_earlier_day_comes(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY2, _raw(KO_DAY2, **DAY2_EXTRA))
    again = _sync_day(cfg, DAY1, _raw(KO_DAY1))
    assert (again.updated_count, again.unchanged_count) == (0, 1)
    assert _row(cfg)["title"] == "둘째 날 제목"


def test_row_without_a_translation_takes_one_from_an_earlier_day(tmp_path: Path) -> None:
    # The later day held the post without a translation (as a {user}_posts.json does): there is nothing to keep.
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY2, _raw(None))
    assert _row(cfg)["clean_content"] == EN_TEXT
    assert _sync_day(cfg, DAY1, _raw(KO_DAY1)).updated_count == 1
    assert _row(cfg) == {
        "title": derive_short_title(KO_DAY1), "summary": None, "clean_content": KO_DAY1, "collected_ymd": DAY2,
    }


def test_korean_original_row_is_not_covered_and_follows_the_file_read_last(tmp_path: Path) -> None:
    # Not changed by this item: a post written in Korean has no translation to keep, and its title and summary still
    # follow the file that was read last, also when that file is an earlier day's.
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY1, _korean("첫날 제목", "* 첫날 요약"))
    _sync_day(cfg, DAY2, _korean("둘째 날 제목", "* 둘째 날 요약"))
    assert _sync_day(cfg, DAY1, _korean("첫날 제목(고침)", "* 첫날 요약(고침)")).updated_count == 1
    assert _row(cfg, KO_CANON) == {
        "title": "첫날 제목(고침)", "summary": "* 첫날 요약(고침)", "clean_content": KO_TEXT, "collected_ymd": DAY2,
    }


def test_switch_off_brings_back_the_last_file_read_wins(tmp_path: Path) -> None:
    cfg = replace(_settings(tmp_path), sync_x_later_day_wins_enabled=False)
    _sync_day(cfg, DAY1, _raw(KO_DAY1))
    _sync_day(cfg, DAY2, _raw(KO_DAY2))
    assert _sync_day(cfg, DAY1, _raw(KO_DAY1_FIXED)).updated_count == 1
    assert _row(cfg) == {
        "title": derive_short_title(KO_DAY1_FIXED), "summary": None, "clean_content": KO_DAY1_FIXED, "collected_ymd": DAY2,
    }


def test_kept_records_are_logged_per_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY1, _raw(KO_DAY1))
    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        _sync_day(cfg, DAY2, _raw(KO_DAY2))
        # The earlier day's file with the same translation (the collector reused it): nothing is held back.
        _sync_day(cfg, DAY1, _raw(KO_DAY2))
        assert _log_lines(caplog) == []
        _sync_day(cfg, DAY1, _raw(KO_DAY1_FIXED))
    assert _log_lines(caplog) == ["X later day wins: file=local:mcp:summarized_posts_agg.json day=20261210 kept=1"]


def test_each_file_logs_its_own_count_in_one_run(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    # One GCS run over three day folders, each with its own translation of the post: every earlier day logs the
    # records of its own file (not a running total) and the last day, which kept nothing, logs no line.
    cfg = replace(_settings(tmp_path), gcs_bucket_name="test-bucket", gcs_news_data_prefix="news_data")
    client = FakeStorageClient()
    day0 = (dt.datetime.strptime(DAY1, "%Y%m%d") - dt.timedelta(days=1)).strftime("%Y%m%d")
    for ymd, translated in ((day0, "맨 앞날 번역"), (DAY1, KO_DAY1), (DAY2, KO_DAY2)):
        client.bucket("test-bucket").put_json(f"news_data/{ymd}/summarized_posts_agg.json", [_raw(translated)])
    service = SyncService(cfg, storage_client=client)
    service.sync_gcs(date_from=day0, date_to=DAY2, upload_snapshot=False)
    assert _row(cfg)["clean_content"] == KO_DAY2
    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        again = service.sync_gcs(date_from=day0, date_to=DAY2, upload_snapshot=False, force=True)
    assert again.errors == []
    assert (again.updated_count, again.unchanged_count) == (0, 3)
    assert _log_lines(caplog) == [
        f"X later day wins: file=gcs:news_data/{ymd}/summarized_posts_agg.json day={ymd} kept=1" for ymd in (day0, DAY1)
    ]


def test_switch_is_on_by_default_and_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SYNC_X_LATER_DAY_WINS_ENABLED", raising=False)
    assert get_settings().sync_x_later_day_wins_enabled is True
    monkeypatch.setenv("SYNC_X_LATER_DAY_WINS_ENABLED", "false")
    assert get_settings().sync_x_later_day_wins_enabled is False
    monkeypatch.setenv("SYNC_X_LATER_DAY_WINS_ENABLED", "maybe")
    with pytest.raises(ValueError):
        get_settings()


def test_earlier_day_record_without_a_translation_goes_the_old_way(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Not covered: such a record (a {user}_posts.json) only merges a longer original, as before. It does not remake
    # the title and is not counted as held back.
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY1, _raw(KO_DAY1))
    _sync_day(cfg, DAY2, _raw(KO_DAY2))
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("UPDATE contents SET title = ? WHERE canonical_url = ?", (derive_short_title(KO_DAY1), CANON))
    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        again = _sync_day(cfg, DAY1, _raw(None))
    assert (again.updated_count, again.unchanged_count) == (0, 1)
    assert _row(cfg)["title"] == derive_short_title(KO_DAY1)
    assert _log_lines(caplog) == []


def test_earlier_day_across_a_year_boundary_is_held_back_and_still_gives_its_longer_original(tmp_path: Path) -> None:
    # 20251231 is a day before 20260101 (the days are compared whole), and what is held back is the translation, title
    # and summary only: the longer original of the earlier record is merged as before.
    cfg = _settings(tmp_path)
    _sync_day(cfg, "20260101", _raw(KO_DAY2, **DAY2_EXTRA))
    longer = _raw(KO_DAY1_FIXED)
    longer["text"] += " More soon."
    assert _sync_day(cfg, "20251231", longer).updated_count == 1
    assert _row(cfg) == {
        "title": "둘째 날 제목", "summary": "* 둘째 날 요약", "clean_content": KO_DAY2, "collected_ymd": "20260101",
    }
    with db_session(cfg.db_path, settings=cfg) as conn:
        assert conn.execute("SELECT original_text FROM contents").fetchone()[0] == EN_TEXT + " More soon."


def test_known_gap_a_later_day_without_a_translation_still_holds_back_the_earlier_day(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # collected_ymd also rises when a later day holds the post without a translation, and the row does not record
    # which day gave its translation. A correction of the file that gave it is then held back (and counted in the log
    # line). Reading that day with the switch off takes it.
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY1, _raw(KO_DAY1))
    _sync_day(cfg, DAY2, _raw(None))
    stored = {"title": derive_short_title(KO_DAY1), "summary": None, "clean_content": KO_DAY1, "collected_ymd": DAY2}
    assert _row(cfg) == stored
    with caplog.at_level(logging.INFO, logger="app.ingestion.sync_service"):
        again = _sync_day(cfg, DAY1, _raw(KO_DAY1_FIXED))
    assert (again.updated_count, again.unchanged_count) == (0, 1)
    assert _row(cfg) == stored
    assert _log_lines(caplog) == [f"X later day wins: file=local:mcp:summarized_posts_agg.json day={DAY1} kept=1"]

    off = replace(cfg, sync_x_later_day_wins_enabled=False)
    assert _sync_day(off, DAY1, _raw(KO_DAY1_FIXED)).updated_count == 1
    assert _row(cfg)["clean_content"] == KO_DAY1_FIXED


def test_known_gap_summary_that_came_from_the_earlier_day_is_not_corrected_by_that_day(tmp_path: Path) -> None:
    # The later day brought a translation without a summary, so the summary and file title are the earlier day's. A
    # correction of them in the earlier day's file is held back like any other earlier-day record.
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY1, _raw(KO_DAY1, **DAY1_EXTRA))
    _sync_day(cfg, DAY2, _raw(KO_DAY2))
    stored = {"title": "첫날 제목", "summary": "* 첫날 요약", "clean_content": KO_DAY2, "collected_ymd": DAY2}
    assert _row(cfg) == stored
    again = _sync_day(cfg, DAY1, _raw(KO_DAY1, title="첫날 제목(고침)", summary="* 첫날 요약(고침)"))
    assert (again.updated_count, again.unchanged_count) == (0, 1)
    assert _row(cfg) == stored


def test_known_gap_file_title_without_a_summary_from_the_later_day_gives_way_to_the_first_line(tmp_path: Path) -> None:
    # A file title that came without a summary cannot be told from a title left over from another translation, so an
    # earlier day's record remakes it from the stored translation. For this shape the final title depends on the order
    # the two days are read in.
    cfg = _settings(tmp_path)
    _sync_day(cfg, DAY1, _raw(KO_DAY1))
    _sync_day(cfg, DAY2, _raw(KO_DAY2, title="둘째 날 제목"))
    assert _row(cfg)["title"] == "둘째 날 제목"
    assert _sync_day(cfg, DAY1, _raw(KO_DAY1)).updated_count == 1
    assert _row(cfg) == {
        "title": derive_short_title(KO_DAY2), "summary": None, "clean_content": KO_DAY2, "collected_ymd": DAY2,
    }
