"""I3-3: an X post's title made from its translation follows the translation when it is corrected.

Posts under 250 characters come without a title, so the first line of the translation becomes the title. When the
collector's stored translation is corrected later (a spelling unified across old files), a re-sync replaced the body
but kept the title, because only a summarized record could replace the title of an already translated row. The
collector makes a title only for the long posts it also summarizes, so the title of a row without a summary now
follows the incoming translated record, like the body does (this also repairs a title left over from an earlier
translation). A file title that arrives without a summary, after a failed summary request, is used as it is.
The title of a summarized row is kept, unless it is the first line of the stored body.
"""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import replace

from app.config import get_settings
from app.db.connection import db_session
from app.ingestion.normalizer import derive_short_title
from app.ingestion.sync_service import SyncService

URL = "https://x.com/SawyerMerritt/status/2100000000000000101"
CANON = URL.lower()
EN_TEXT = "Tesla has registered 99 more Cybercabs in Texas.\n\nPublic rides in Miami start this week."
OLD_KO = "테슬라가 텍사스에 사이버캐브를 99대 더 등록했습니다.\n\n마이애미 일반 탑승은 이번 주에 시작됩니다."
NEW_KO = "테슬라가 텍사스에 사이버캡을 99대 더 등록했습니다.\n\n마이애미 일반 탑승은 이번 주에 시작됩니다."
OTHER_KO = "테슬라, 텍사스에서 사이버캐브 99대를 추가로 등록.\n\n마이애미 일반 탑승은 이번 주 시작."
FILE_TITLE = "테슬라, 사이버캐브 99대 추가 등록"


def _raw(translated: str | None, **extra) -> dict:
    raw = {"url": URL, "id": URL.rsplit("/", 1)[-1], "created_at": "2026-12-10T01:00:00.000Z", "text": EN_TEXT}
    if translated is not None:
        raw["translated_text"] = translated
    raw.update(extra)
    return raw


def _settings(tmp_path: Path):
    return replace(
        get_settings(),
        storage_mode="local",  # type: ignore[arg-type]
        db_path=tmp_path / "search.db",
        mcp_local_data_dir=tmp_path / "mcp_data",
        telegram_local_data_dir=tmp_path / "telegram_data",
    )


def _sync_agg(cfg, *records: dict):
    """Replace the MCP folder with one summarized_posts_agg.json holding these records, then sync it."""
    cfg.mcp_local_data_dir.mkdir(parents=True, exist_ok=True)
    for old in cfg.mcp_local_data_dir.iterdir():
        old.unlink()
    (cfg.mcp_local_data_dir / "summarized_posts_agg.json").write_text(
        json.dumps(list(records), ensure_ascii=False), encoding="utf-8"
    )
    result = SyncService(cfg).sync_local(force=True, upload_snapshot=False)
    assert result.errors == []
    return result


def _row(cfg) -> dict:
    with db_session(cfg.db_path, settings=cfg) as conn:
        sql = "SELECT title, summary, clean_content FROM contents WHERE canonical_url = ?"
        return dict(conn.execute(sql, (CANON,)).fetchone())


def test_title_made_from_the_translation_follows_a_corrected_translation(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    assert _sync_agg(cfg, _raw(OLD_KO)).inserted_count == 1
    assert _row(cfg)["title"] == derive_short_title(OLD_KO)

    assert _sync_agg(cfg, _raw(NEW_KO)).updated_count == 1
    row = _row(cfg)
    assert row["clean_content"] == NEW_KO
    assert row["title"] == derive_short_title(NEW_KO) == "테슬라가 텍사스에 사이버캡을 99대 더 등록했습니다."

    # Reading the same file again changes nothing.
    again = _sync_agg(cfg, _raw(NEW_KO))
    assert (again.updated_count, again.unchanged_count) == (0, 1)


def test_file_title_is_kept_when_the_translation_is_corrected(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _sync_agg(cfg, _raw(OLD_KO, title=FILE_TITLE, summary="* 99대 추가 등록"))
    # A later record without title and summary (same post in another file) brings a corrected translation.
    assert _sync_agg(cfg, _raw(NEW_KO)).updated_count == 1
    row = _row(cfg)
    assert row["clean_content"] == NEW_KO
    assert row["title"] == FILE_TITLE
    assert row["summary"] == "* 99대 추가 등록"


def test_title_left_from_an_earlier_translation_is_remade_when_the_file_is_read_again(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    # Two files held different translations: the title is from the first, the body from the second.
    _sync_agg(cfg, _raw(OTHER_KO))
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute("UPDATE contents SET clean_content = ? WHERE canonical_url = ?", (OLD_KO, CANON))
    assert _row(cfg)["title"] == derive_short_title(OTHER_KO) != derive_short_title(OLD_KO)

    # The same translation again: only the title changes.
    assert _sync_agg(cfg, _raw(OLD_KO)).updated_count == 1
    row = _row(cfg)
    assert row["clean_content"] == OLD_KO
    assert row["title"] == derive_short_title(OLD_KO)
    again = _sync_agg(cfg, _raw(OLD_KO))
    assert (again.updated_count, again.unchanged_count) == (0, 1)


def test_title_of_a_row_without_a_summary_follows_the_last_translated_record(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _sync_agg(cfg, _raw(OLD_KO))
    # A file title without a summary replaces the title made from the translation ...
    assert _sync_agg(cfg, _raw(OLD_KO, title=FILE_TITLE)).updated_count == 1
    assert _row(cfg)["title"] == FILE_TITLE
    # ... and the next record without a title brings the first line of its translation again.
    assert _sync_agg(cfg, _raw(NEW_KO)).updated_count == 1
    assert _row(cfg)["title"] == derive_short_title(NEW_KO)


def test_summarized_row_whose_title_was_made_from_the_translation_follows_too(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    # Summary without a title in the file: the title is the first line of the translation.
    _sync_agg(cfg, _raw(OLD_KO, summary="* 99대 추가 등록"))
    assert _row(cfg)["title"] == derive_short_title(OLD_KO)
    assert _sync_agg(cfg, _raw(NEW_KO)).updated_count == 1
    row = _row(cfg)
    assert row["title"] == derive_short_title(NEW_KO)
    assert row["summary"] == "* 99대 추가 등록"


def test_title_follows_the_body_when_two_files_hold_different_translations(tmp_path: Path) -> None:
    # Two runs, as when two date files of the same post are read one after the other: the later translation is the
    # body, and so is the title.
    cfg = _settings(tmp_path)
    _sync_agg(cfg, _raw(OTHER_KO))
    _sync_agg(cfg, _raw(OLD_KO))
    row = _row(cfg)
    assert row["clean_content"] == OLD_KO
    assert row["title"] == derive_short_title(OLD_KO)


def test_record_without_a_translation_keeps_body_and_title(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _sync_agg(cfg, _raw(OLD_KO))
    before = _row(cfg)
    # "" (failed translation) and a missing key (posts-style record): the stored translation and its title stay.
    for translated in ("", None):
        result = _sync_agg(cfg, _raw(translated))
        assert (result.updated_count, result.unchanged_count) == (0, 1)
        assert _row(cfg) == before


def test_translation_equal_to_the_original_becomes_body_and_title(tmp_path: Path) -> None:
    # The collector sometimes returns the original as the "translation". The body already followed it; now the title
    # does too.
    cfg = _settings(tmp_path)
    _sync_agg(cfg, _raw(OLD_KO))
    assert _sync_agg(cfg, _raw(EN_TEXT)).updated_count == 1
    row = _row(cfg)
    assert row["clean_content"] == EN_TEXT
    assert row["title"] == derive_short_title(EN_TEXT) == "Tesla has registered 99 more Cybercabs in Texas."


def test_corrected_agg_file_is_read_alone_when_the_old_summary_file_is_untouched(tmp_path: Path) -> None:
    # Folders up to 20261224 also hold the collector's old summarized_posts.json, which is read after the agg file.
    # The collector no longer uploads or edits it, so a normal sync re-reads only the corrected agg file.
    cfg = _settings(tmp_path)
    cfg.mcp_local_data_dir.mkdir(parents=True)
    agg = cfg.mcp_local_data_dir / "summarized_posts_agg.json"
    old_file = cfg.mcp_local_data_dir / "summarized_posts.json"
    agg.write_text(json.dumps([_raw(OLD_KO)], ensure_ascii=False), encoding="utf-8")
    old_file.write_text(json.dumps([_raw(OLD_KO)], ensure_ascii=False), encoding="utf-8")
    first = SyncService(cfg).sync_local(upload_snapshot=False)
    assert (first.errors, first.processed_files, first.inserted_count) == ([], 2, 1)

    agg.write_text(json.dumps([_raw(NEW_KO)], ensure_ascii=False), encoding="utf-8")
    second = SyncService(cfg).sync_local(upload_snapshot=False)
    assert (second.errors, second.processed_files, second.skipped_files, second.updated_count) == ([], 1, 1, 1)
    row = _row(cfg)
    assert row["clean_content"] == NEW_KO
    assert row["title"] == derive_short_title(NEW_KO)


def test_corrected_file_title_with_summary_replaces_the_stored_file_title(tmp_path: Path) -> None:
    # A long post: the collector corrects translation, title and summary together, and all three are stored.
    cfg = _settings(tmp_path)
    _sync_agg(cfg, _raw(OLD_KO, title=FILE_TITLE, summary="* 옛 요약"))
    _sync_agg(cfg, _raw(NEW_KO, title="테슬라, 사이버캡 99대 추가 등록", summary="* 새 요약"))
    assert _row(cfg) == {"title": "테슬라, 사이버캡 99대 추가 등록", "summary": "* 새 요약", "clean_content": NEW_KO}


def test_file_title_without_summary_replaces_a_title_left_from_an_earlier_translation(tmp_path: Path) -> None:
    # The stored title is not the first line of the body (it is a file title), and the row has no summary.
    cfg = _settings(tmp_path)
    _sync_agg(cfg, _raw(OLD_KO, title=FILE_TITLE))
    _sync_agg(cfg, _raw(NEW_KO, title="다른 파일 제목"))
    assert _row(cfg)["title"] == "다른 파일 제목"


def test_long_first_line_of_a_summarized_row_counts_as_made_from_the_translation(tmp_path: Path) -> None:
    # A title made from the body is cut to 75 characters, so the stored title is not the raw first line.
    cfg = _settings(tmp_path)
    old, new = "옛 표기 " + "가나다 " * 30, "새 표기 " + "가나다 " * 30
    _sync_agg(cfg, _raw(old, summary="* 요약"))
    assert _row(cfg)["title"].endswith("…")
    _sync_agg(cfg, _raw(new))
    assert _row(cfg)["title"] == derive_short_title(new)


def test_untranslated_row_keeps_its_title_when_a_longer_original_comes(tmp_path: Path) -> None:
    # Not changed by I3-3: between records without a translation only the body follows a longer original.
    cfg = _settings(tmp_path)
    _sync_agg(cfg, _raw(None))
    longer = "Breaking: " + EN_TEXT
    _sync_agg(cfg, _raw(None, text=longer))
    assert _row(cfg)["clean_content"] == longer
    assert _row(cfg)["title"] == derive_short_title(EN_TEXT)


def test_title_follows_the_last_file_when_one_run_reads_two_files(tmp_path: Path) -> None:
    # One run reads the agg file and then the collector's old summarized_posts.json, which holds another translation.
    cfg = _settings(tmp_path)
    cfg.mcp_local_data_dir.mkdir(parents=True)
    agg = cfg.mcp_local_data_dir / "summarized_posts_agg.json"
    old_file = cfg.mcp_local_data_dir / "summarized_posts.json"
    agg.write_text(json.dumps([_raw(OTHER_KO)], ensure_ascii=False), encoding="utf-8")
    old_file.write_text(json.dumps([_raw(OLD_KO)], ensure_ascii=False), encoding="utf-8")
    result = SyncService(cfg).sync_local(upload_snapshot=False)
    assert (result.errors, result.processed_files, result.inserted_count, result.updated_count) == ([], 2, 1, 1)
    row = _row(cfg)
    assert row["clean_content"] == OLD_KO
    assert row["title"] == derive_short_title(OLD_KO)
