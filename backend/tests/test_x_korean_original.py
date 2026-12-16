"""F2-1 follow-up: X posts written in Korean keep their original text as the body.

The collector also fed Korean originals (``@DrNHJ``) to the translator, so ``translated_text`` held an English
translation, a refusal ("이미 한국어로 작성된 글입니다…") or a Korean rewrite. The original is the body for such
posts, both for new records and for rows already stored, whatever order the files are read in. Posts whose
original is not Korean keep the existing rules.
"""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import replace

import pytest

from app.config import get_settings
from app.db.connection import init_db, db_session
from app.ingestion.normalizer import is_korean_text, derive_short_title, normalize_twitter_post
from app.ingestion.sync_service import SyncService

KO_URL = "https://x.com/DrNHJ/status/2100000000000000001"
KO_CANON = "https://x.com/drnhj/status/2100000000000000001"
KO_TEXT = (
    "메타\n$META\n, 목표주가 상향\n\n모건스탠리, 메타 목표주가를 900달러로 올리고 비중확대 의견을 유지했습니다.\n"
    "AI 광고 효율 개선이 실적을 끌어올릴 것으로 봤습니다."
)
EN_TRANSLATION = (
    "Meta $META, price target raised\n\nMorgan Stanley raised its price target on Meta to $900 and kept "
    "Overweight, citing AI ad efficiency."
)
REFUSAL = "제공해주신 텍스트는 이미 자연스러운 한국어로 작성되어 있어 번역이 필요하지 않습니다."
REFUSAL_PLUS = "이 글은 이미 한국어로 작성되어 있습니다. 다듬은 버전은 다음과 같습니다:\n\n메타 목표주가 900달러로 상향"
KO_REWRITE = "모건스탠리가 메타($META)의 목표주가를 900달러로 상향 조정하며 비중확대를 유지했다."

EN_URL = "https://x.com/pequityresearch/status/2100000000000000002"
EN_CANON = "https://x.com/pequityresearch/status/2100000000000000002"
EN_TEXT = "Google TPU shipments are expected to double each year till 2028."
EN_KO_TRANSLATION = "구글 TPU 출하량은 2028년까지 매년 두 배 증가할 전망이다."

# Korean post with many tickers and English names: Hangul is below half of the letters but it is Korean.
TICKER_HEAVY_KO = (
    "$SKHY\n, Samsung, \n$MU\n, \n$SNDK\n[SK증권 반도체 한동희, 손 건]\n\n8월 반도체 수출액 잠정치\n\n"
    "DRAM 157.3억달러 (+16% MoM, +38% QoQ)\nDRAM 모듈 78.4억달러 (+2% MoM, +9% QoQ)\n"
    "NAND 28.6억달러 (-3% MoM, +11% QoQ)\nSSD 31.2억달러 (+5% MoM, +20% QoQ)"
)


KO2_URL = "https://x.com/DrNHJ/status/2100000000000000003"
KO2_CANON = KO2_URL.lower()
KO2_TEXT = "엔비디아 실적 발표 임박\n\n데이터센터 매출 컨센서스는 전분기 대비 15% 증가입니다."
# Data post whose Korean is only a label: below our ratio, so only the collector's "" marker makes it Korean.
CPI_URL = "https://x.com/DrNHJ/status/2100000000000000004"
CPI_TEXT = "미국 8월 CPI\n\nCPI 3.4% yoy (Est. 3.4%)\nCPI 0.4% mom (Est. 0.4%)\n\nCore CPI 2.4% yoy (Est. 2.4%)"
SHORT_URL = "https://x.com/DrNHJ/status/2100000000000000005"
SHORT_KO = "속보\nhttps://t.co/abc"
EN2_URL = "https://x.com/DrNHJ/status/2100000000000000006"
EN3_URL = "https://x.com/DrNHJ/status/2100000000000000007"
EN3_TEXT = "Source: Bloomberg reports record DRAM contract prices for December."
_POSTS = [
    (KO_URL, KO_TEXT),
    (KO2_URL, KO2_TEXT),
    (CPI_URL, CPI_TEXT),
    (SHORT_URL, SHORT_KO),
    (EN2_URL, EN_TEXT),
    (EN3_URL, EN3_TEXT),
]


def _raw(url: str, text: str, translated: str | None = None, **extra) -> dict:
    tweet_id = url.rsplit("/", 1)[-1]
    raw = {"url": url, "id": tweet_id, "created_at": "2026-12-10T01:00:00.000Z", "text": text}
    if translated is not None:
        raw["translated_text"] = translated
    raw.update(extra)
    return raw


# --------------------------------------------------------------------------------------------------------------
# Korean detection
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        KO_TEXT,
        TICKER_HEAVY_KO,
        "트럼프 연설 임박",
        "링크: \nvo.la/ihQ1B6Y",
        "본문: \nshorturl.at/Diksz",
        "buly.kr/DaReSse (링크)",
        "공시링크: \ndart.fss.or.kr/dsaf001/main.d\n…\nt.me/darthacking/15\n…",
        # Bilingual post (Korean first, the author's own English after it).
        "모건스탠리(Morgan Stanley), 앱러빈( $APP)에 대한 투자의견 '비중 확대(Overweight)'로 유지했으며, 목표 주가를 "
        "750달러에서 800달러로 상향\n\nMorgan Stanley maintained Applovin at 'overweight' with a price target of $800",
    ],
)
def test_korean_originals_are_detected(text: str) -> None:
    assert is_korean_text(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        None,
        EN_TEXT,
        "TSMC\n\nhttps://t.co/xyz",
        "https://t.co/abc https://x.com/a/status/1",
        "@DrNHJ $NVDA $MU",
        # English post quoting a Korean name: a few Hangul letters among many Latin ones.
        "Samsung Electronics (삼성전자) shares jumped 5% after HBM4 qualification at Nvidia.",
        "Korean exports hit a record in November: 반도체 수출 사상 최대, led by DRAM and SSD shipments.",
        "日本の半導体輸出が過去最高",
        "ㅋㅋㅋ $NVDA",
        # Data post whose Korean is only a label (documented false negative: the translation is kept).
        "미국 8월 CPI\n\nCPI 3.4% yoy (Est. 3.4%)\nCPI 0.4% mom (Est. 0.4%)\n\nCore CPI 2.4% yoy (Est. 2.4%)",
    ],
)
def test_non_korean_originals_are_not_detected(text: str | None) -> None:
    assert is_korean_text(text) is False


# --------------------------------------------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "translated",
    [EN_TRANSLATION, REFUSAL, REFUSAL_PLUS, KO_REWRITE, "", None],
    ids=["english", "refusal", "refusal-plus", "ko-rewrite", "empty", "missing"],
)
def test_korean_original_uses_the_original_whatever_the_translation(translated: str | None) -> None:
    post = normalize_twitter_post(_raw(KO_URL, KO_TEXT, translated), collected_ymd="20261210", file_username="DrNHJ")
    assert post is not None
    assert post.clean_content == KO_TEXT
    assert post.original_text == KO_TEXT
    assert post.is_translated is False
    assert post.title == derive_short_title(KO_TEXT) == "메타"
    assert post.source == "drnhj"


def test_korean_original_keeps_an_explicit_file_title_and_summary() -> None:
    post = normalize_twitter_post(
        _raw(KO_URL, KO_TEXT, EN_TRANSLATION, title="메타 목표주가 900달러", summary="* 모건스탠리 상향"),
        collected_ymd="20261210",
    )
    assert post is not None
    assert post.clean_content == KO_TEXT
    assert post.title == "메타 목표주가 900달러"
    assert post.summary == "* 모건스탠리 상향"


def test_ticker_heavy_korean_original_uses_the_original() -> None:
    post = normalize_twitter_post(
        _raw(KO_URL, TICKER_HEAVY_KO, "Here's the Korean translation:\n\n$SKHY, Samsung ... August chip exports"),
        collected_ymd="20261210",
        file_username="DrNHJ",
    )
    assert post is not None
    assert post.clean_content == TICKER_HEAVY_KO
    assert post.is_translated is False


def test_korean_link_only_post_is_still_kept_when_the_file_had_a_translation() -> None:
    # The record filter (link-only stub without translation/summary) looks at the file as before, so a record the
    # old code kept is still produced; only its body changes to the original.
    text = "본문: \nshorturl.at/Diksz"
    post = normalize_twitter_post(
        _raw(KO_URL, text, "본문:\n본문: https://shorturl.at/Diksz"), collected_ymd="20261210", file_username="DrNHJ"
    )
    assert post is not None
    assert post.clean_content == text
    assert post.is_translated is False
    # Without translation or summary the same stub is still dropped, exactly as before.
    assert normalize_twitter_post(_raw(KO_URL, "링크 https://t.co/x"), collected_ymd="20261210") is None


def test_non_korean_original_normalization_is_unchanged() -> None:
    post = normalize_twitter_post(_raw(EN_URL, EN_TEXT, EN_KO_TRANSLATION), collected_ymd="20261210")
    assert post is not None
    assert post.clean_content == EN_KO_TRANSLATION
    assert post.is_translated is True
    assert post.title == EN_KO_TRANSLATION

    untranslated = normalize_twitter_post(_raw(EN_URL, EN_TEXT, ""), collected_ymd="20261210")
    assert untranslated is not None
    assert untranslated.clean_content == EN_TEXT
    assert untranslated.is_translated is False


# --------------------------------------------------------------------------------------------------------------
# Merge through the real local sync path
# --------------------------------------------------------------------------------------------------------------


def _settings(tmp_path: Path):
    return replace(
        get_settings(),
        storage_mode="local",  # type: ignore[arg-type]
        db_path=tmp_path / "search.db",
        mcp_local_data_dir=tmp_path / "mcp_data",
        telegram_local_data_dir=tmp_path / "telegram_data",
    )


def _write(cfg, posts: list[dict] | None = None, agg: list[dict] | None = None, user: str = "DrNHJ") -> None:
    """Replace the MCP folder with exactly these files (posts file of ``user`` and/or summarized_posts_agg.json)."""
    cfg.mcp_local_data_dir.mkdir(parents=True, exist_ok=True)
    for old in cfg.mcp_local_data_dir.iterdir():
        old.unlink()
    if posts is not None:
        (cfg.mcp_local_data_dir / f"{user}_posts.json").write_text(
            json.dumps({"data": posts}, ensure_ascii=False), encoding="utf-8"
        )
    if agg is not None:
        (cfg.mcp_local_data_dir / "summarized_posts_agg.json").write_text(
            json.dumps(agg, ensure_ascii=False), encoding="utf-8"
        )


def _sync(cfg):
    result = SyncService(cfg).sync_local(force=True, upload_snapshot=False)
    assert result.errors == []
    return result


_STATE_COLUMNS = (
    "canonical_url, url, external_id, source_type, source, source_label, source_group, categories, author, "
    "published_date, published_at, title, summary, clean_content, original_text, image_urls, metadata, collected_ymd"
)


def _state(cfg) -> dict[str, dict]:
    with db_session(cfg.db_path, settings=cfg) as conn:
        return {
            row["canonical_url"]: dict(row)
            for row in conn.execute(f"SELECT {_STATE_COLUMNS} FROM contents ORDER BY canonical_url")
        }


def _row(cfg, canonical_url: str) -> dict:
    return _state(cfg)[canonical_url]


def _seed_broken_row(cfg, *, body: str, title: str | None = None, summary: str | None = None) -> None:
    """Store a Korean-original row the way the old code left it: body = the translator's output."""
    init_db(cfg.db_path, settings=cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            """
            INSERT INTO contents (
                canonical_url, url, external_id, source_type, source, source_label, source_group, categories,
                author, published_date, published_at, title, summary, clean_content, original_text, image_urls,
                metadata, collected_ymd, created_at, updated_at
            ) VALUES (?, ?, ?, 'twitter', 'drnhj', '@DrNHJ', '2nd', '[]', '@DrNHJ', '2026-12-10',
                      '2026-12-10T01:00:00Z', ?, ?, ?, ?, '[]', '{}', '20261210', 'x', 'x')
            """,
            (KO_CANON, KO_URL, KO_URL.rsplit("/", 1)[-1], title or derive_short_title(body), summary, body, KO_TEXT),
        )


@pytest.mark.parametrize(
    "translated",
    [EN_TRANSLATION, REFUSAL, REFUSAL_PLUS, KO_REWRITE, ""],
    ids=["english", "refusal", "refusal-plus", "ko-rewrite", "empty"],
)
def test_new_korean_row_stores_the_original(tmp_path: Path, translated: str) -> None:
    cfg = _settings(tmp_path)
    _write(cfg, posts=[_raw(KO_URL, KO_TEXT, translated)])
    assert _sync(cfg).inserted_count == 1
    row = _row(cfg, KO_CANON)
    assert row["clean_content"] == KO_TEXT
    assert row["title"] == "메타"


@pytest.mark.parametrize(
    "old_body", [EN_TRANSLATION, REFUSAL, REFUSAL_PLUS, KO_REWRITE], ids=["english", "refusal", "refusal-plus", "ko-rewrite"]
)
@pytest.mark.parametrize("file_translation", ["", None, "same-as-old-body"], ids=["fixed-empty", "fixed-missing", "old-file"])
def test_existing_korean_row_is_repaired_by_fixed_and_old_files(
    tmp_path: Path, old_body: str, file_translation: str | None
) -> None:
    cfg = _settings(tmp_path)
    _seed_broken_row(cfg, body=old_body)
    translated = old_body if file_translation == "same-as-old-body" else file_translation
    _write(cfg, posts=[_raw(KO_URL, KO_TEXT, translated)])

    first = _sync(cfg)
    assert first.updated_count == 1
    row = _row(cfg, KO_CANON)
    assert row["clean_content"] == KO_TEXT
    # The stored title is kept even though it was derived from the broken body (title rule unchanged).
    assert row["title"] == derive_short_title(old_body)

    second = _sync(cfg)
    assert (second.updated_count, second.unchanged_count) == (0, 1)


def test_existing_korean_row_keeps_its_summarizer_title_and_summary(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed_broken_row(cfg, body=EN_TRANSLATION, title="Meta price target raised to $900", summary="* MS raises Meta")
    _write(cfg, posts=[_raw(KO_URL, KO_TEXT, "")])
    _sync(cfg)
    row = _row(cfg, KO_CANON)
    assert row["clean_content"] == KO_TEXT
    # Explicit summarizer output is not repaired here (only a re-summarized file would change it).
    assert row["title"] == "Meta price target raised to $900"
    assert row["summary"] == "* MS raises Meta"


def test_explicit_file_title_replaces_a_derived_title_of_a_korean_row(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed_broken_row(cfg, body=EN_TRANSLATION)
    # Title without summary (explicit) replaces the title derived from the old body; a derived one would not.
    _write(cfg, agg=[_raw(KO_URL, KO_TEXT, "", title="메타 목표주가 상향", summary=None)])
    _sync(cfg)
    assert _row(cfg, KO_CANON)["title"] == "메타 목표주가 상향"
    # Later records without a title (posts file) keep it.
    _write(cfg, posts=[_raw(KO_URL, KO_TEXT)])
    assert _sync(cfg).updated_count == 0
    assert _row(cfg, KO_CANON)["title"] == "메타 목표주가 상향"


def test_english_original_keeps_its_good_translation(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _write(cfg, agg=[_raw(EN_URL, EN_TEXT, EN_KO_TRANSLATION, title="구글 TPU 출하량 급증", summary="* 두 배")])
    _sync(cfg)
    before = _row(cfg, EN_CANON)
    assert before["clean_content"] == EN_KO_TRANSLATION

    # A posts file without translation (empty or missing) never wipes the stored Korean translation.
    for translated in ("", None):
        _write(cfg, posts=[_raw(EN_URL, EN_TEXT, translated)], user="pequityresearch")
        result = _sync(cfg)
        assert (result.updated_count, result.unchanged_count) == (0, 1)
        assert _row(cfg, EN_CANON) == before


def test_collector_empty_marker_is_trusted_only_with_hangul() -> None:
    # Borderline data post: below our ratio, but the collector judged it Korean ("" marker) -> original.
    marked = normalize_twitter_post(_raw(KO_URL, CPI_TEXT, ""), collected_ymd="20261210")
    assert marked is not None and marked.korean_original is True
    assert marked.clean_content == CPI_TEXT and marked.is_translated is False
    # The same post with a translation (old file) or a missing key / null is not marked.
    for translated in (KO_REWRITE, None):
        rec = normalize_twitter_post(_raw(KO_URL, CPI_TEXT, translated), collected_ymd="20261210")
        assert rec is not None and rec.korean_original is False
    assert normalize_twitter_post(_raw(KO_URL, CPI_TEXT), collected_ymd="20261210").korean_original is False
    # English post without Hangul: "" means a failed translation, nothing changes.
    english = normalize_twitter_post(_raw(EN_URL, EN_TEXT, ""), collected_ymd="20261210")
    assert english is not None and english.korean_original is False and english.clean_content == EN_TEXT


def test_short_korean_post_marked_by_the_collector_is_not_dropped() -> None:
    marked = normalize_twitter_post(_raw(KO_URL, SHORT_KO, ""), collected_ymd="20261210", file_username="DrNHJ")
    assert marked is not None
    assert marked.clean_content == SHORT_KO
    assert marked.title == "속보"
    # Unchanged: without translation, summary or marker the stub is dropped (posts file: no translated_text key),
    # and a link-only post stays dropped even with the marker.
    assert normalize_twitter_post(_raw(KO_URL, SHORT_KO), collected_ymd="20261210") is None
    assert normalize_twitter_post(_raw(KO_URL, SHORT_KO, None), collected_ymd="20261210") is None
    assert normalize_twitter_post(_raw(KO_URL, "https://t.co/abc", ""), collected_ymd="20261210") is None


def test_english_row_keeps_its_translation_when_the_collector_sends_empty_or_null(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _write(cfg, agg=[_raw(EN_URL, EN_TEXT, EN_KO_TRANSLATION, title="구글 TPU 출하량 급증", summary="* 두 배")])
    _sync(cfg)
    before = _row(cfg, EN_CANON)
    for translated in ("", None):
        _write(cfg, agg=[_raw(EN_URL, EN_TEXT, translated, title=None, summary=None)])
        assert _sync(cfg).updated_count == 0
        assert _row(cfg, EN_CANON) == before


def test_new_format_with_blank_title_and_summary_keeps_the_stored_ones(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed_broken_row(cfg, body=REFUSAL, title="메타 목표주가 900달러", summary="* 모건스탠리 상향")
    _write(cfg, agg=[_raw(KO_URL, KO_TEXT, "", title="", summary=None)])
    _sync(cfg)
    row = _row(cfg, KO_CANON)
    assert row["clean_content"] == KO_TEXT
    assert row["title"] == "메타 목표주가 900달러"
    assert row["summary"] == "* 모건스탠리 상향"
    # A new row gets its title from the original.
    _write(cfg, agg=[_raw(KO2_URL, KO2_TEXT, "", title=None, summary=None)])
    _sync(cfg)
    assert _row(cfg, KO2_CANON)["title"] == derive_short_title(KO2_TEXT)


def _canon(url: str) -> str:
    return url.lower()


def _real_files(*, fixed: bool) -> tuple[list[dict], list[dict]]:
    """(DrNHJ_posts.json, summarized_posts_agg.json) records shaped like the collector's files.

    The posts file never has translated_text/title/summary keys. The agg file has the translation, title and summary:
    old format (fixed=False) with the translator's output for Korean posts too, new format (fixed=True) with "" for
    Korean posts. English posts are the same in both; a failed translation is null.
    """
    posts = [_raw(url, text) for url, text in _POSTS]
    agg = [
        _raw(KO_URL, KO_TEXT, "" if fixed else REFUSAL, title="메타 목표주가 900달러", summary="* 모건스탠리 상향"),
        _raw(KO2_URL, KO2_TEXT, "" if fixed else EN_TRANSLATION, title=None, summary=None),
        # Summarized but without a title: the title is derived, from the original whichever format came first.
        _raw(CPI_URL, CPI_TEXT, "" if fixed else KO_REWRITE, summary="* CPI 예상치 부합"),
        _raw(SHORT_URL, SHORT_KO, "" if fixed else "속보: 링크에서 확인하세요."),
        _raw(EN2_URL, EN_TEXT, EN_KO_TRANSLATION, title="구글 TPU", summary="* x"),
        _raw(EN3_URL, EN3_TEXT, None),
    ]
    return posts, agg


def _seed_all_broken(cfg) -> None:
    """Rows as the old code stored them from old-format files (body = translator output)."""
    init_db(cfg.db_path, settings=cfg)
    rows = [
        (KO_URL, KO_TEXT, REFUSAL, "메타 목표주가 900달러", "* 모건스탠리 상향"),
        (KO2_URL, KO2_TEXT, EN_TRANSLATION, derive_short_title(EN_TRANSLATION), None),
        (CPI_URL, CPI_TEXT, KO_REWRITE, derive_short_title(KO_REWRITE), None),
        (SHORT_URL, SHORT_KO, "속보: 링크에서 확인하세요.", "속보: 링크에서 확인하세요.", None),
        (EN2_URL, EN_TEXT, EN_KO_TRANSLATION, "구글 TPU", "* x"),
    ]
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for url, original, body, title, summary in rows:
            conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, external_id, source_type, source, source_label, source_group, categories,
                    author, published_date, published_at, title, summary, clean_content, original_text, image_urls,
                    metadata, collected_ymd, created_at, updated_at
                ) VALUES (?, ?, ?, 'twitter', 'drnhj', '@DrNHJ', '2nd', '[]', '@DrNHJ', '2026-12-10',
                          '2026-12-10T01:00:00Z', ?, ?, ?, ?, '[]', '{}', '20261210', 'x', 'x')
                """,
                (_canon(url), url, url.rsplit("/", 1)[-1], title, summary, body, original),
            )


@pytest.mark.parametrize("seeded", [False, True], ids=["new-rows", "existing-rows"])
@pytest.mark.parametrize(
    "steps",
    [
        # (fixed?, which files) per sync run; every sequence reads a new-format agg file at least once.
        [(True, "both")],
        [(False, "both"), (True, "both")],
        [(True, "both"), (False, "both")],
        [(True, "posts"), (True, "agg")],
        [(True, "agg"), (True, "posts")],
        [(True, "agg"), (False, "agg"), (False, "posts")],
        [(False, "posts"), (False, "agg"), (True, "agg"), (False, "agg")],
    ],
    ids=["new", "old-new", "new-old", "posts-agg", "agg-posts", "new-old-posts", "posts-old-new-old"],
)
def test_final_state_does_not_depend_on_file_order_and_rerun_is_a_no_op(tmp_path: Path, steps, seeded) -> None:
    cfg = _settings(tmp_path)
    if seeded:
        _seed_all_broken(cfg)
    for fixed, which in steps:
        posts, agg = _real_files(fixed=fixed)
        _write(cfg, posts=posts if which in ("both", "posts") else None, agg=agg if which in ("both", "agg") else None)
        _sync(cfg)
    state = _state(cfg)

    assert state[_canon(KO_URL)]["clean_content"] == KO_TEXT
    assert state[_canon(KO_URL)]["title"] == "메타 목표주가 900달러"
    assert state[_canon(KO_URL)]["summary"] == "* 모건스탠리 상향"
    assert state[_canon(KO2_URL)]["clean_content"] == KO2_TEXT
    assert state[_canon(CPI_URL)]["clean_content"] == CPI_TEXT
    assert state[_canon(SHORT_URL)]["clean_content"] == SHORT_KO
    if seeded:
        # Stored titles are kept, also those derived from the old body.
        assert state[_canon(KO2_URL)]["title"] == derive_short_title(EN_TRANSLATION)
        assert state[_canon(SHORT_URL)]["title"] == "속보: 링크에서 확인하세요."
    else:
        # New rows: the title comes from the original.
        assert state[_canon(KO2_URL)]["title"] == derive_short_title(KO2_TEXT)
        assert state[_canon(SHORT_URL)]["title"] == "속보"
    assert state[_canon(CPI_URL)]["title"] == "미국 8월 CPI"
    assert state[_canon(CPI_URL)]["summary"] == "* CPI 예상치 부합"
    assert state[_canon(EN2_URL)]["clean_content"] == EN_KO_TRANSLATION
    assert state[_canon(EN2_URL)]["title"] == "구글 TPU"
    assert state[_canon(EN3_URL)]["clean_content"] == EN3_TEXT

    # Reference: the same start read once with new-format files only.
    ref_cfg = _settings(tmp_path / "reference")
    if seeded:
        _seed_all_broken(ref_cfg)
    posts, agg = _real_files(fixed=True)
    _write(ref_cfg, posts=posts, agg=agg)
    _sync(ref_cfg)
    assert state == _state(ref_cfg)

    # Re-reading every file once more (old and new format) changes nothing.
    for fixed in (False, True):
        posts, agg = _real_files(fixed=fixed)
        _write(cfg, posts=posts, agg=agg)
        assert _sync(cfg).updated_count == 0
    assert _state(cfg) == state
