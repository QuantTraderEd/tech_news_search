"""X posts collected through X's auto-translation get their real original back.

The collector's browser showed Japanese posts (``@mems6934``, ``@semi_journal_jp``) auto-translated into English, so
``text`` held the English rendering. The collector later re-uploaded the files with the Japanese original, which is
shorter than the English text, and the "longer original wins" merge rule kept the English one. Between an original
written in Japanese/Chinese/Korean and a Latin-script one of the same post, the CJK one is the original, whatever
order the files are read in (an old ``summarized_posts.json`` with the English text is read after the corrected
files of the same folder). Two originals in the same script keep the "longer wins" rule.
"""

from __future__ import annotations

import json
import itertools
from pathlib import Path
from dataclasses import replace

import pytest

from app.config import get_settings
from app.db.connection import init_db, db_session
from app.ingestion.normalizer import is_cjk_text
from app.ingestion.sync_service import SyncService

USER = "mems6934"
URL = "https://x.com/mems6934/status/2127734480765116771"
JA_TEXT = (
    "村田製作所はMLCCやSAWフィルターの王者。同社が値上げすれば、競合メーカーも値上げできるし、その逆もしかり。"
    "中島社長が台頭する中国勢に対して「利益率下げてもボリュームゾーンで戦う」と宣言した際、それより相応に安くしか"
    "売れない中国メーカーは赤字に陥った。見よ、この写真のラスボス感を。"
)
EN_AUTO = (
    "Murata Manufacturing is the king of MLCCs and SAW filters. When it raises prices, rival manufacturers can raise "
    "theirs too, and vice versa. When President Nakajima declared that the company would “compete in the high-volume "
    "segment even if it means lower profit margins” in response to the rising Chinese players, Chinese manufacturers "
    "that could only sell at correspondingly lower prices fell into the red. Behold the final-boss energy of this photo."
)
OLD_KO = "무라타 제작소는 MLCC와 SAW 필터의 제왕이다. 무라타가 가격을 올리면 경쟁사들도 가격을 올릴 수 있다."
NEW_KO = "무라타제작소는 MLCC와 SAW 필터의 제왕이다. 이 회사가 가격을 올리면 경쟁사들도 가격을 올릴 수 있다."
TITLE = "무라타 제작소의 시장 지배력과 중국 경쟁사 견제"
SUMMARY = "* 무라타제작소는 MLCC와 SAW 필터 분야의 절대 강자입니다."

# A post written in Korean that was collected as its English auto-translation, then corrected.
KO_URL = "https://x.com/mems6934/status/2127734480765116772"
KO_ORIGINAL = "삼성전자가 HBM4 양산을 시작했다. 엔비디아 루빈용 물량이 먼저 나간다."
KO_EN_AUTO = (
    "Samsung Electronics has started mass production of HBM4. The first volumes are going to Nvidia for its Rubin "
    "platform, according to people familiar with the matter."
)

EN_URL = "https://x.com/mems6934/status/2127734480765116773"
EN_FULL = "Google TPU shipments are expected to double each year till 2028, according to the latest supply chain checks."


def _raw(url: str, text: str, translated: str | None = None, **extra) -> dict:
    raw = {"url": url, "id": url.rsplit("/", 1)[-1], "created_at": "2026-12-01T12:00:06.000Z", "text": text}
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


def _write(cfg, **files: list[dict]) -> None:
    """Replace the MCP folder with exactly these files: posts (``mems6934_posts.json``), agg, summary."""
    names = {"posts": f"{USER}_posts.json", "agg": "summarized_posts_agg.json", "summary": "summarized_posts.json"}
    cfg.mcp_local_data_dir.mkdir(parents=True, exist_ok=True)
    for old in cfg.mcp_local_data_dir.iterdir():
        old.unlink()
    for kind, records in files.items():
        payload = {"data": records} if kind == "posts" else records
        (cfg.mcp_local_data_dir / names[kind]).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _sync(cfg):
    result = SyncService(cfg).sync_local(force=True, upload_snapshot=False)
    assert result.errors == []
    return result


def _row(cfg, url: str = URL) -> dict:
    with db_session(cfg.db_path, settings=cfg) as conn:
        row = conn.execute(
            "SELECT title, summary, clean_content, original_text FROM contents WHERE canonical_url = ?", (url.lower(),)
        ).fetchone()
    return dict(row)


def _seed(cfg, url: str, *, original: str, body: str, title: str = TITLE, summary: str | None = SUMMARY) -> None:
    """Store a row the way an earlier sync left it."""
    init_db(cfg.db_path, settings=cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        conn.execute(
            """
            INSERT INTO contents (
                canonical_url, url, external_id, source_type, source, source_label, source_group, categories,
                author, published_date, published_at, title, summary, clean_content, original_text, image_urls,
                metadata, collected_ymd, created_at, updated_at
            ) VALUES (?, ?, ?, 'twitter', 'mems6934', '@mems6934', '2nd', '[]', '@mems6934', '2026-12-01',
                      '2026-12-01T12:00:06.000Z', ?, ?, ?, ?, '[]', '{}', '20261201', 'x', 'x')
            """,
            (url.lower(), url, url.rsplit("/", 1)[-1], title, summary, body, original),
        )


# The three files that hold the reported post: the corrected posts and agg files (Japanese original) and an old
# summarized_posts.json that still has the English auto-translation and the translation made from it.
_FILES = {
    "posts": [_raw(URL, JA_TEXT)],
    "agg": [_raw(URL, JA_TEXT, NEW_KO, title=TITLE, summary=SUMMARY)],
    "summary": [_raw(URL, EN_AUTO, OLD_KO, title=TITLE, summary=SUMMARY)],
}


# --------------------------------------------------------------------------------------------------------------
# CJK detection
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        JA_TEXT,
        KO_ORIGINAL,
        "台積電2奈米製程良率已達量產水準，預計明年第一季開始出貨。",
        # Japanese posts full of English names and a link: the lowest shares seen in the two accounts.
        "【半導体製造工程の概要】  出典：semi-journal semi-journal.jp",
        "AMECの創業者でCEOのGerald Yin博士は順にIntel、Lam Research、Applied Materialsに勤めました。",
    ],
    ids=["japanese", "korean", "chinese", "japanese-with-link", "japanese-with-english-names"],
)
def test_cjk_originals_are_detected(text: str) -> None:
    assert is_cjk_text(text)


@pytest.mark.parametrize(
    "text",
    [
        EN_AUTO,
        EN_FULL,
        # An English auto-translation that kept a Japanese name.
        "An article quoted by 情ポヨ says that a semiconductor factory in Gujarat, India, was approved last week.",
        "TSMC 台",
        "",
        None,
    ],
    ids=["auto-translation", "english", "english-with-japanese-name", "one-letter", "empty", "none"],
)
def test_latin_script_texts_are_not_detected(text: str | None) -> None:
    assert not is_cjk_text(text)


# --------------------------------------------------------------------------------------------------------------
# The reported case: a stored English auto-translation and a corrected (shorter) Japanese original
# --------------------------------------------------------------------------------------------------------------


def test_stored_english_auto_translation_is_replaced_by_the_shorter_japanese_original(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed(cfg, URL, original=EN_AUTO, body=OLD_KO)
    assert len(JA_TEXT) < len(EN_AUTO)

    _write(cfg, posts=_FILES["posts"])
    _sync(cfg)

    row = _row(cfg)
    assert row["original_text"] == JA_TEXT
    # The posts file has no translation: body, title and summary stay.
    assert (row["clean_content"], row["title"], row["summary"]) == (OLD_KO, TITLE, SUMMARY)


def test_corrected_summary_file_brings_the_japanese_original_and_its_translation(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed(cfg, URL, original=EN_AUTO, body=OLD_KO)

    _write(cfg, agg=_FILES["agg"])
    _sync(cfg)

    row = _row(cfg)
    assert row["original_text"] == JA_TEXT
    assert row["clean_content"] == NEW_KO


def test_japanese_original_is_kept_when_an_old_file_has_the_longer_english_auto_translation(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed(cfg, URL, original=JA_TEXT, body=NEW_KO)

    _write(cfg, summary=_FILES["summary"])
    _sync(cfg)

    assert _row(cfg)["original_text"] == JA_TEXT


@pytest.mark.parametrize("seeded", [False, True], ids=["new-row", "existing-row"])
@pytest.mark.parametrize("order", list(itertools.permutations(_FILES)), ids="-".join)
def test_original_does_not_depend_on_the_order_the_files_are_read_in(tmp_path: Path, order, seeded) -> None:
    cfg = _settings(tmp_path)
    if seeded:
        _seed(cfg, URL, original=EN_AUTO, body=OLD_KO)

    for kind in order:
        _write(cfg, **{kind: _FILES[kind]})
        _sync(cfg)

    assert _row(cfg)["original_text"] == JA_TEXT


def test_original_is_japanese_when_one_run_reads_all_three_files(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    _seed(cfg, URL, original=EN_AUTO, body=OLD_KO)

    _write(cfg, **_FILES)
    _sync(cfg)
    assert _row(cfg)["original_text"] == JA_TEXT

    # Reading the same files again leaves the row as it was.
    before = _row(cfg)
    _sync(cfg)
    assert _row(cfg) == before


# --------------------------------------------------------------------------------------------------------------
# A Korean post collected as its English auto-translation
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("order", [("posts", "agg"), ("agg", "posts")], ids="-".join)
def test_korean_post_stored_as_an_english_auto_translation_gets_its_original_as_body(tmp_path: Path, order) -> None:
    cfg = _settings(tmp_path)
    _seed(cfg, KO_URL, original=KO_EN_AUTO, body="삼성전자가 HBM4 양산을 시작했다고 한다.", summary=None)
    assert len(KO_ORIGINAL) < len(KO_EN_AUTO)
    files = {"posts": [_raw(KO_URL, KO_ORIGINAL)], "agg": [_raw(KO_URL, KO_ORIGINAL, "")]}

    for kind in order:
        _write(cfg, **{kind: files[kind]})
        _sync(cfg)

    row = _row(cfg, KO_URL)
    assert row["original_text"] == KO_ORIGINAL
    assert row["clean_content"] == KO_ORIGINAL


# --------------------------------------------------------------------------------------------------------------
# Two originals in the same script: the longer one wins, as before
# --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "full"), [(EN_URL, EN_FULL), (URL, JA_TEXT)], ids=["english", "japanese"]
)
def test_shorter_copy_in_the_same_script_does_not_replace_the_stored_original(tmp_path: Path, url, full) -> None:
    cfg = _settings(tmp_path)
    _seed(cfg, url, original=full, body="번역 본문")

    _write(cfg, posts=[_raw(url, full[: len(full) // 2])])
    _sync(cfg)

    assert _row(cfg, url)["original_text"] == full


@pytest.mark.parametrize(
    ("url", "full"), [(EN_URL, EN_FULL), (URL, JA_TEXT)], ids=["english", "japanese"]
)
def test_longer_original_in_the_same_script_replaces_the_stored_one(tmp_path: Path, url, full) -> None:
    cfg = _settings(tmp_path)
    _seed(cfg, url, original=full[: len(full) // 2], body="번역 본문")

    _write(cfg, posts=[_raw(url, full)])
    _sync(cfg)

    assert _row(cfg, url)["original_text"] == full
