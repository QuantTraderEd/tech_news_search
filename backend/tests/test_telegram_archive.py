"""Tests for migrated Telegram channel archive date restoration, its sync integration, and CLI tools."""

from __future__ import annotations

import json
import datetime as dt
from pathlib import Path
from dataclasses import replace

import pytest

from app.ingestion import telegram_archive
from app.db.connection import db_session
from tests.test_sync_service import _make_settings, _FakeStorageClient
from app.ingestion.local_loader import classify_data_filename
from app.ingestion.sync_service import SyncService
from app.ingestion.telegram_archive import (
    ArchiveAnchor,
    ReferenceMessage,
    match_key,
    parse_anchor_payload,
    parse_archive_header,
    match_archive_anchors,
    split_archive_messages,
    normalize_archive_channel_messages,
)
from app.ingestion.telegram_archive_cli import build_overrides, reindex_channel

UTC = dt.timezone.utc


def _msg(msg_id: int, date: str, text: str, media_type: str | None = None, channel: str = "aethersemiconductor"):
    return {
        "id": msg_id,
        "date": date,
        "text": text,
        "views": msg_id,
        "forwards": 0,
        "url": f"https://t.me/{channel}/{msg_id}",
        "has_media": media_type is not None,
        "media_type": media_type,
    }


def _archive_payload() -> list[dict]:
    """Re-posted archive (ids 101-109, a few seconds apart) followed by a regular post; newest first."""
    messages = [
        _msg(101, "2026-11-06T00:00:01+00:00", "🗓 2026.01.13 원문\n\nJP모건) 일본 주식 전략\n\n1. 첫 문단"),
        _msg(102, "2026-11-06T00:00:03+00:00", "", "photo"),  # album sub-photo of 101
        _msg(103, "2026-11-06T00:00:05+00:00", "2. 이어지는 문단"),  # split chunk of 101
        _msg(104, "2026-11-06T00:00:08+00:00", "↪️ 딘스티커 Dean's Ticker 에서 전달 · 2026.01.13", "photo"),
        _msg(105, "2026-11-06T00:00:11+00:00", "🗓 2026.07.01 원문\n\n새벽 코멘트"),
        _msg(
            106,
            "2026-11-06T00:00:14+00:00",
            "↪️ 딘스티커 Dean's Ticker 에서 전달 · 2026.07.01\n\nAMD 수주 소식 정리 리포트",
        ),
        _msg(107, "2026-11-06T00:00:17+00:00", "🗓 2026.07.01 원문\n\n오후 시장 코멘트 정리입니다"),
        _msg(108, "2026-11-06T00:00:20+00:00", "🗓 2026.07.02 원문\n\n다음날 첫 글 시장 점검 노트"),
        _msg(109, "2026-11-06T00:00:23+00:00", "🗓 2026.07.02 원문\n\n다음날 두번째 글"),
        _msg(200, "2026-11-06T07:35:06+00:00", "채널 이전 공지\n\n새 채널로 옮겼습니다."),
    ]
    return list(reversed(messages))


_ANCHORS = {
    106: ArchiveAnchor(dt.datetime(2026, 7, 1, 5, 0, tzinfo=UTC), "https://t.me/aetherjapanresearch/5"),
    # KST date (07-05) does not match the header (07-02): must be ignored.
    108: ArchiveAnchor(dt.datetime(2026, 7, 5, 5, 0, tzinfo=UTC), "https://t.me/aetherjapanresearch/9"),
}


def test_parse_archive_header_variants() -> None:
    original = parse_archive_header("🗓 2026.01.13 원문\n\nJP모건) 일본 주식 전략")
    assert original is not None
    assert original.header_type == "original"
    assert original.archive_date == dt.date(2026, 1, 13)
    assert original.forwarded_from is None
    assert original.body == "JP모건) 일본 주식 전략"

    forward = parse_archive_header("↪️ 미국 주식 인사이더 🇺🇸 (US Stocks Insider) 에서 전달 · 2026.11.04\n\n본문")
    assert forward is not None
    assert forward.header_type == "forward"
    assert forward.forwarded_from == "미국 주식 인사이더 🇺🇸 (US Stocks Insider)"
    assert forward.archive_date == dt.date(2026, 11, 4)

    header_only = parse_archive_header("↪️ 에테르의 AI뉴스 에서 전달 · 2026.11.03")
    assert header_only is not None and header_only.body == ""

    assert parse_archive_header("🗓 도입 일정\n\n2027년 상반기") is None
    assert parse_archive_header("오늘의 코멘트 🗓 2026.01.13 원문") is None
    assert parse_archive_header("🗓 2026.02.30 원문\n\n잘못된 날짜") is None
    assert parse_archive_header("") is None


def test_split_merges_continuation_chunks_and_separates_regular_posts() -> None:
    split = split_archive_messages(_archive_payload())
    assert [post.message_ids for post in split.posts] == [[101, 103], [104], [105], [106], [107], [108], [109]]
    assert split.posts[0].body == "JP모건) 일본 주식 전략\n\n1. 첫 문단\n2. 이어지는 문단"
    assert split.continuation_count == 1
    assert split.empty_count == 1
    assert [raw["id"] for raw in split.regular] == [200]


def test_normalize_archive_restores_dates_titles_and_metadata() -> None:
    records, skipped = normalize_archive_channel_messages(
        _archive_payload(),
        channel_name="aethersemiconductor",
        collected_ymd="20261106",
        anchors=_ANCHORS,
    )
    assert skipped == 2  # empty album photo 102 + header-only post 104
    by_id = {rec.external_id: rec for rec in records}
    assert sorted(by_id) == ["101", "105", "106", "107", "108", "109", "200"]

    first = by_id["101"]
    assert first.published_date == "2026-01-13"
    assert first.published_at == "2026-01-13T03:00:00+00:00"  # KST noon placeholder
    assert first.title == "JP모건) 일본 주식 전략"  # no header / date prefix in the title
    assert first.clean_content == "JP모건) 일본 주식 전략\n\n1. 첫 문단\n2. 이어지는 문단"
    assert first.collected_ymd == "20261106"
    assert first.metadata == {
        "views": 101,
        "forwards": 0,
        "has_media": False,
        "date_source": "archive_header",
        "archive_header_type": "original",
        "archive_header_date": "2026-01-13",
        "archive_header_raw": "🗓 2026.01.13 원문",
        "migrated_at": "2026-11-06T00:00:01+00:00",
        "merged_message_ids": [103],
    }

    # Before the day's first exact anchor: between KST midnight and the anchor (UTC date is the day before).
    assert by_id["105"].published_at == "2026-06-30T22:00:00+00:00"
    assert by_id["105"].published_date == "2026-06-30"
    assert by_id["105"].metadata["date_source"] == "archive_interpolated"

    anchored = by_id["106"]
    assert anchored.published_at == "2026-07-01T05:00:00+00:00"
    assert anchored.metadata["date_source"] == "origin_match"
    assert anchored.metadata["origin_url"] == "https://t.me/aetherjapanresearch/5"
    assert anchored.metadata["forwarded_from"] == "딘스티커 Dean's Ticker"
    assert anchored.title == "AMD 수주 소식 정리 리포트"

    # After the last anchor: between the anchor and the end of the KST day.
    assert by_id["107"].published_at == "2026-07-01T09:59:59+00:00"

    # Anchor with a mismatching KST date is ignored; noon + sequence seconds keeps the in-day order.
    assert by_id["108"].published_at == "2026-07-02T03:00:00+00:00"
    assert by_id["108"].metadata["date_source"] == "archive_header"
    assert "origin_url" not in by_id["108"].metadata
    assert by_id["109"].published_at == "2026-07-02T03:00:01+00:00"

    regular = by_id["200"]
    assert regular.published_at == "2026-11-06T07:35:06+00:00"
    assert "date_source" not in regular.metadata


def test_normalize_archive_titles_skip_emoji_lines_and_join_byline_tags() -> None:
    """Archive bodies (header stripped) use the same cleaned-up title extraction as regular posts."""
    payload = [
        _msg(1, "2026-11-06T00:00:01+00:00", "🗓 2026.07.01 원문\n⚡️⚡️⚡️⚡️⚡️⚡️\nSK하이닉스, 인텔과 메모리 협력 논의"),
        _msg(
            2,
            "2026-11-06T00:00:02+00:00",
            "🗓 2026.07.01 원문\n[메리츠증권 반도체/디스플레이 김선우]\n\n▶ 반도체: 서버 DRAM 고정가 상방 압력\n- 세부",
        ),
        _msg(3, "2026-11-06T00:00:03+00:00", "🗓 2026.07.01 원문\n😉😉😉"),
    ]
    records, skipped = normalize_archive_channel_messages(
        payload, channel_name="aethersemiconductor", collected_ymd="20261106", anchors={}
    )
    assert skipped == 0
    titles = {rec.external_id: rec.title for rec in records}
    assert titles == {
        "1": "SK하이닉스, 인텔과 메모리 협력 논의",
        "2": "[메리츠증권 반도체/디스플레이 김선우] 반도체: 서버 DRAM 고정가 상방 압력",
        "3": "😉😉😉",  # emoji-only body falls back to its first line instead of being dropped
    }


def test_normalize_archive_titles_follow_emoji_tag_colon_and_date_line_rules() -> None:
    """Follow-up rules (pictograph before a byline, '종목(코드):' subtitle, date line after a tag) on archive bodies."""
    payload = [
        _msg(1, "2026-11-06T00:00:01+00:00", "🗓 2026.07.01 원문\n📮[메리츠증권 유틸리티/건설 문경원]\n▶ 유틸리티: 연료전지"),
        _msg(
            2,
            "2026-11-06T00:00:02+00:00",
            "🗓 2026.07.01 원문\n[메리츠증권 전기전자/IT부품 양승수]\n삼성전기(009150):\n길어지는 이익의 활주로\n- 세부",
        ),
        _msg(3, "2026-11-06T00:00:03+00:00", "🗓 2026.07.01 원문\n📮 [메리츠 투자전략 황수욱]\n2026.7.1\n하반기 전략"),
    ]
    records, skipped = normalize_archive_channel_messages(
        payload, channel_name="aethersemiconductor", collected_ymd="20261106", anchors={}
    )
    assert skipped == 0
    assert {rec.external_id: rec.title for rec in records} == {
        "1": "[메리츠증권 유틸리티/건설 문경원] 유틸리티: 연료전지",
        "2": "[메리츠증권 전기전자/IT부품 양승수] 삼성전기(009150): 길어지는 이익의 활주로",
        "3": "[메리츠 투자전략 황수욱] 하반기 전략",  # pictograph dropped, bare date line skipped
    }


def test_normalize_archive_drops_summary_of_dated_posts_but_keeps_regular_post_summary() -> None:
    """A dated archive post's body is joined from chunks, so the first message's summary must not be reused."""
    archive_summary = (
        "* 천지닝 상하이 전 당서기가 AI 정책 노선 갈등과 부패 혐의로 조사받고 실각\n"
        "* 중앙정부의 통제 전략과 달리 외국 자본 유치와 서방 교류를 추진한 상하이 AI 노선이 충돌 원인\n"
        "* 조사로 인해 미니맥스, 메타엑스, 비런테크놀로지 주가 급락 및 스텝펀 IPO 지연 발생"
    )
    regular_summary = (
        "* 글로벌 중앙은행들은 매파적 기조를 유지하며 높은 금리를 고수할 전망\n"
        "* 이번 주 일본은행은 25bp 금리 인상이 확실시되며 내년 추가 인상 예상\n"
        "* 엔화는 달러당 161.5엔으로 외환시장 개입 가능성이 높아지는 상황"
    )
    payload = _archive_payload()
    by_msg_id = {raw["id"]: raw for raw in payload}
    by_msg_id[101]["summary"] = archive_summary  # primary of a dated post with a continuation chunk
    by_msg_id[103]["summary"] = archive_summary  # the continuation chunk itself
    by_msg_id[107]["summary"] = archive_summary  # single-message dated post
    by_msg_id[200]["summary"] = regular_summary  # regular (non-archive) post
    before = json.loads(json.dumps(payload, ensure_ascii=False))

    records, skipped = normalize_archive_channel_messages(
        payload, channel_name="aethersemiconductor", collected_ymd="20261106", anchors=_ANCHORS
    )
    assert skipped == 2
    summaries = {rec.external_id: rec.summary for rec in records}
    assert summaries == {
        "101": None,
        "105": None,
        "106": None,
        "107": None,
        "108": None,
        "109": None,
        "200": regular_summary,
    }
    # The input messages are not mutated (normalization works on a copy of post.primary).
    assert payload == before

    # Apart from the summary, every record equals the one normalized without any summary keys.
    baseline, _ = normalize_archive_channel_messages(
        _archive_payload(), channel_name="aethersemiconductor", collected_ymd="20261106", anchors=_ANCHORS
    )
    assert [replace(rec, summary=None) for rec in records] == baseline


def test_match_archive_anchors_uses_kst_dates_priority_and_chronological_order() -> None:
    payload = [
        _msg(1, "2026-11-06T00:00:01+00:00", "🗓 2026.07.01 원문\n\nAAAA 첫번째 리포트 본문입니다"),
        _msg(2, "2026-11-06T00:00:02+00:00", "🗓 2026.07.01 원문\n\nBBBB 두번째 리포트 본문입니다"),
        _msg(3, "2026-11-06T00:00:03+00:00", "🗓 2026.07.01 원문\n\nCCCC 세번째 리포트 본문입니다"),
        _msg(4, "2026-11-06T00:00:04+00:00", "🗓 2026.07.01 원문\n\nFFFF 날짜가 다른 리포트입니다"),
        _msg(5, "2026-11-06T00:00:05+00:00", "🗓 2026.07.02 원문\n\nGGGG 자정 직후 리포트입니다"),
        _msg(6, "2026-11-06T00:00:06+00:00", "🗓 2026.07.02 원문\n\nDDDD 네번째 리포트 본문입니다"),
        _msg(7, "2026-11-06T00:00:07+00:00", "🗓 2026.07.02 원문\n\nㅋㅋ"),
        _msg(8, "2026-11-06T00:00:08+00:00", "🗓 2026.07.02 원문\n\nEEEE 원본이 없는 리포트입니다"),
    ]
    posts = split_archive_messages(payload).posts

    def ref(text: str, when: str, url: str, priority: int = 0) -> ReferenceMessage:
        return ReferenceMessage(match_key(text), dt.datetime.fromisoformat(when), url, priority)

    refs = [
        ref("AAAA 첫번째 리포트 본문입니다", "2026-07-01T02:00:00+00:00", "https://t.me/old/1"),
        ref("BBBB 두번째 리포트 본문입니다", "2026-07-01T03:00:00+00:00", "https://t.me/old/2"),
        ref("BBBB 두번째 리포트 본문입니다", "2026-07-01T04:00:00+00:00", "https://t.me/old/3"),
        ref("CCCC 세번째 리포트 본문입니다", "2026-07-01T01:30:00+00:00", "https://t.me/old/4"),
        ref("FFFF 날짜가 다른 리포트입니다", "2026-07-01T16:00:00+00:00", "https://t.me/old/5"),  # KST 07-02
        ref("GGGG 자정 직후 리포트입니다", "2026-07-01T15:30:00+00:00", "https://t.me/old/6"),  # KST 07-02
        ref("DDDD 네번째 리포트 본문입니다", "2026-07-02T05:00:00+00:00", "https://t.me/old/7"),
    ]
    report = match_archive_anchors(posts, refs)
    assert report.posts == 8
    assert report.ambiguous == 1  # post 2: two different originals on the same day
    assert report.date_mismatch == 1  # post 4: original falls on the next KST day
    assert report.short_body == 1  # post 7
    assert report.unmatched == 1  # post 8
    assert report.out_of_order == 1  # posts 1 and 3 cannot both keep their times
    assert report.matched == 3
    assert {5, 6} <= set(report.anchors) and len({1, 3} & set(report.anchors)) == 1
    assert report.anchors[5].published_at == dt.datetime(2026, 7, 1, 15, 30, tzinfo=UTC)

    # The previous channel (priority 0) wins over a source channel copy (priority 1).
    single = split_archive_messages(
        [_msg(1, "2026-11-06T00:00:01+00:00", "🗓 2026.07.01 원문\n\nAAAA 리포트 본문 내용")]
    )
    prioritized = match_archive_anchors(
        single.posts,
        [
            ref("AAAA 리포트 본문 내용", "2026-07-01T01:00:00+00:00", "https://t.me/d_ticker/1", priority=1),
            ref("AAAA 리포트 본문 내용", "2026-07-01T02:00:00+00:00", "https://t.me/old/1", priority=0),
        ],
    )
    assert prioritized.anchors[1].origin_url == "https://t.me/old/1"


def test_previous_channel_files_are_excluded_from_sync_discovery() -> None:
    assert classify_data_filename("telegram_aetherjapanresearch_20260701.json", default_ymd="20260701") is None
    assert classify_data_filename("telegram_AetherJapanResearch_20260701.json", default_ymd="20260701") is None
    assert classify_data_filename("telegram_aethersemiconductor_20261106.json", default_ymd="20261106") is not None


def _write_archive_fixture(cfg) -> Path:
    archive_dir = cfg.telegram_local_data_dir / "20261106"
    archive_dir.mkdir(parents=True)
    path = archive_dir / "telegram_aethersemiconductor_20261106.json"
    path.write_text(json.dumps(_archive_payload(), ensure_ascii=False), encoding="utf-8")

    old_dir = cfg.telegram_local_data_dir / "20260701"
    old_dir.mkdir(parents=True)
    (old_dir / "telegram_aetherjapanresearch_20260701.json").write_text(
        json.dumps(
            [_msg(5, "2026-07-01T05:00:00+00:00", "AMD 수주 소식 정리 리포트", channel="aetherjapanresearch")],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def test_sync_restores_archive_dates_and_force_resync_fixes_stale_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(telegram_archive, "load_archive_anchors", lambda channel: _ANCHORS)
    cfg = _make_settings(tmp_path)
    _write_archive_fixture(cfg)

    service = SyncService(cfg)
    result = service.sync_local(scope="telegram")
    assert result.errors == []
    assert result.scanned_files == 1  # previous channel file is not discovered
    assert result.inserted_count == 7
    assert result.skipped_records == 2

    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        sources = {row[0] for row in conn.execute("SELECT DISTINCT source FROM contents")}
        assert sources == {"aethersemiconductor"}
        row = conn.execute("SELECT * FROM contents WHERE external_id = '101'").fetchone()
        assert row["published_date"] == "2026-01-13"
        assert row["title"] == "JP모건) 일본 주식 전략"
        assert not row["clean_content"].startswith("🗓")
        assert conn.execute("SELECT COUNT(*) FROM contents WHERE external_id = '103'").fetchone()[0] == 0

        # Simulate a row ingested before date restoration existed.
        conn.execute(
            "UPDATE contents SET published_date = '2026-11-06', published_at = '2026-11-06T00:00:01+00:00' "
            "WHERE external_id = '101'"
        )

    forced = service.sync_local(scope="telegram", force=True)
    assert forced.updated_count == 1
    with db_session(cfg.db_path, settings=cfg) as conn:
        row = conn.execute("SELECT published_date, published_at FROM contents WHERE external_id = '101'").fetchone()
        assert (row["published_date"], row["published_at"]) == ("2026-01-13", "2026-01-13T03:00:00+00:00")


def test_reindex_channel_replaces_stale_rows_and_previous_channel_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(telegram_archive, "load_archive_anchors", lambda channel: _ANCHORS)
    cfg = _make_settings(tmp_path)
    _write_archive_fixture(cfg)
    SyncService(cfg).sync_local(scope="telegram")

    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        # Stale rows from the pre-restoration ingestion: a split chunk and a previous-channel post.
        for canonical, source, external_id in (
            ("https://t.me/aethersemiconductor/103", "aethersemiconductor", "103"),
            ("https://t.me/aetherjapanresearch/5", "aetherjapanresearch", "5"),
        ):
            conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, external_id, source_type, source, source_label, source_group,
                    categories, author, published_date, published_at, title, summary, clean_content,
                    original_text, image_urls, metadata, collected_ymd, created_at, updated_at
                ) VALUES (?, ?, ?, 'telegram', ?, ?, 'telegram', '[]', '', '2026-11-06',
                          '2026-11-06T00:00:05+00:00', '조각', NULL, '2. 이어지는 문단', '', '[]', '{}',
                          '20261106', '', '')
                """,
                (canonical, canonical, external_id, source, f"@{source}"),
            )

    dry = reindex_channel(cfg, "aethersemiconductor", dry_run=True)
    assert dry["rows_before"] == {"aethersemiconductor": 8, "aetherjapanresearch": 1}
    assert dry["synced_files_reset"] == ["local:telegram:20261106/telegram_aethersemiconductor_20261106.json"]
    with db_session(cfg.db_path, settings=cfg) as conn:
        assert conn.execute("SELECT COUNT(*) FROM contents").fetchone()[0] == 9

    summary = reindex_channel(cfg, "aethersemiconductor")
    assert summary["errors"] == []
    assert summary["processed_files"] == 1
    assert summary["rows_after"] == {"aethersemiconductor": 7}
    with db_session(cfg.db_path, settings=cfg) as conn:
        assert conn.execute("SELECT COUNT(*) FROM contents WHERE external_id IN ('103', '5')").fetchone()[0] == 0
        fts_hits = conn.execute(
            "SELECT COUNT(*) FROM contents_fts WHERE contents_fts MATCH '\"이어지는\"'"
        ).fetchone()[0]
        assert fts_hits == 1  # only the merged post 101 remains searchable for the chunk text


def test_build_overrides_matches_gcs_previous_channel_and_local_source_channels(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    _write_archive_fixture(cfg)
    local_ref_dir = cfg.telegram_local_data_dir / "20260702"
    local_ref_dir.mkdir(parents=True)
    (local_ref_dir / "telegram_d_ticker_20260702.json").write_text(
        json.dumps(
            [_msg(9, "2026-07-02T01:00:00+00:00", "다음날 첫 글 시장 점검 노트", channel="d_ticker")],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    fake_gcs = _FakeStorageClient()
    bucket = fake_gcs.bucket(cfg.gcs_bucket_name)
    bucket.put_json(
        "news_data/20260701/telegram_aetherjapanresearch_20260701.json",
        [
            _msg(5, "2026-07-01T05:00:00+00:00", "AMD 수주 소식 정리 리포트", channel="aetherjapanresearch"),
            _msg(6, "2026-07-01T08:00:00+00:00", "오후 시장 코멘트 정리입니다", channel="aetherjapanresearch"),
        ],
        md5_hash="old_v1",
    )
    bucket.put_json("news_data/20260701/telegram_bumgore_20260701.json", [], md5_hash="other")

    output = tmp_path / "overrides.json"
    summary = build_overrides(
        cfg,
        "aethersemiconductor",
        gcs_channels=["aetherjapanresearch"],
        output=output,
        storage_client=fake_gcs,
    )
    assert summary["archive_posts_with_body"] == 6
    assert summary["matched"] == 3
    assert summary["short_body"] == 2  # posts 105 and 109
    assert summary["references"] == [
        "gcs:telegram_aetherjapanresearch_*.json (1 files)",
        "local:TELEGRAM_LOCAL_DATA_DIR (2 files)",  # d_ticker + local copy of the previous channel
    ]

    anchors = parse_anchor_payload(json.loads(output.read_text(encoding="utf-8")))
    assert {msg_id: anchor.origin_url for msg_id, anchor in anchors.items()} == {
        106: "https://t.me/aetherjapanresearch/5",
        107: "https://t.me/aetherjapanresearch/6",
        108: "https://t.me/d_ticker/9",
    }
    assert anchors[108].published_at == dt.datetime(2026, 7, 2, 1, 0, tzinfo=UTC)

    dry = build_overrides(cfg, "aethersemiconductor", dry_run=True, output=tmp_path / "unused.json")
    assert dry["output"] is None
    assert not (tmp_path / "unused.json").exists()
