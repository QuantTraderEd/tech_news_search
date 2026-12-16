"""I1 follow-up: excluded forms of dictionary terms ("애플" must not match "애플리케이션", "DRAM" not "dramatically")
in search, RAG, and snippets."""

from __future__ import annotations

import re
import sys
import json
import logging
import sqlite3
import subprocess
from typing import Any
from pathlib import Path
from dataclasses import replace

import pytest

import app.search.repository as repository_module
from app.config import get_settings
from app.db.connection import init_db, db_session
from app.rag.retriever import HybridRetriever, extract_rag_keywords
from app.search.synonyms import (
    SYNONYMS_PATH,
    DEFAULT_DICTIONARY,
    SynonymDictionaryError,
    parse_search_query,
    build_synonym_dictionary,
)
from app.search.repository import (
    SearchFilters,
    TermExclusion,
    SearchRepository,
    extract_snippet,
    whole_word_guard,
    _whole_word_guard,
    word_prefix_guard,
    _cover_tokens_expr,
    _classify_query_plan,
    dictionary_term_guard,
    resolve_exclusion_exprs,
)

# Terms chosen from the real-DB measurement in doc/plans/DEV_PLAN_I1_FOLLOWUP_SEARCH_DICT_BOUNDARY_20261209.md.
EXPECTED_EXCLUSION_TERMS = {"애플", "인텔", "메타", "삼성", "dram"}


def _doc(*groups: dict[str, Any], version: int = 3) -> dict[str, Any]:
    return {"version": version, "groups": list(groups)}


def _group(*terms: Any, **extra: Any) -> dict[str, Any]:
    return {"category": "company", "terms": list(terms), **extra}


# ---------------------------------------------------------------------------
# Dictionary format v3
# ---------------------------------------------------------------------------


def test_shipped_dictionary_declares_measured_exclusions() -> None:
    raw = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
    assert raw["version"] in (3, 4)  # v4 adds "input_aliases"
    assert set(DEFAULT_DICTIONARY.exclusions) == EXPECTED_EXCLUSION_TERMS
    assert DEFAULT_DICTIONARY.exclusions_for("애플")[0] == "애플리"
    assert DEFAULT_DICTIONARY.exclusions_for("인텔") == ("인텔리", "인텔렉")
    assert DEFAULT_DICTIONARY.exclusions_for(" DRAM ") == ("drama", "fedramp")
    assert "삼성증권" in DEFAULT_DICTIONARY.exclusions_for("삼성")
    # Measured as relevant: affiliates, particles, compounds and Meta's own products keep matching.
    for term, kept in (("삼성", "삼성전기"), ("삼성", "삼성sdi"), ("메타", "메타플랫폼스"), ("메타", "메타원"),
                       ("메타", "메타코드"), ("애플", "애플워치"), ("애플", "애플로부터"), ("인텔", "인텔3")):
        assert not any(kept.startswith(form) for form in DEFAULT_DICTIONARY.exclusions_for(term)), (term, kept)
    # Measured but held back (fewer than 5 group-level false positives): NAND, tickers, other Korean terms.
    for term in ("NAND", "낸드", "$CLS", "$VRT", "$ANT", "$MU", "$BE", "쿠다", "구글", "추론"):
        assert DEFAULT_DICTIONARY.exclusions_for(term) == (), term


def test_valid_v3_document_builds_exclusions_and_older_versions_still_load() -> None:
    dictionary = build_synonym_dictionary(
        _doc(
            _group("애플", "Apple", whole_word=["Apple"], exclude=["애플리", "애플턴"]),
            _group("디램", "DRAM", exclude=["DRAMA", "FedRAMP"]),
            _group("셀레스티카", "Celestica", "$CLS", exclude=["$CLSK"]),
        )
    )
    assert dictionary.exclusions == {"애플": ("애플리", "애플턴"), "dram": ("drama", "fedramp"), "$cls": ("$clsk",)}
    assert dictionary.exclusions_for("dram") == ("drama", "fedramp") and dictionary.exclusions_for("Apple") == ()
    for version, extra in ((1, {}), (2, {"whole_word": ["Apple"]})):
        legacy = build_synonym_dictionary(_doc(_group("애플", "Apple", **extra), version=version))
        assert legacy.exclusions == {}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_doc(_group("애플", "Apple", exclude=["애플리"]), version=2), "unknown keys ['exclude']"),
        (_doc(_group("애플", "Apple", exclude="애플리")), "'exclude' must be a non-empty list"),
        (_doc(_group("애플", "Apple", exclude=[])), "'exclude' must be a non-empty list"),
        (_doc(_group("애플", "Apple", exclude=[3])), "must be one word"),
        (_doc(_group("애플", "Apple", exclude=["애플 리"])), "must be one word"),
        (_doc(_group("애플", "Apple", exclude=["애플-리"])), "must be one word"),
        (_doc(_group("애플", "Apple", exclude=["애플리", "애플리"])), "duplicate exclude entry"),
        (_doc(_group("애플", "Apple", exclude=["apple"])), "is itself a term of the group"),
        # A 2-syllable Korean term is a token prefix query: an entry must start with it.
        (_doc(_group("삼성", "Samsung", exclude=["갤럭시삼성"])), "must start with a 2-syllable Korean term"),
        (_doc(_group("애플", "Apple", exclude=["구글리"])), "must start with a 2-syllable Korean term"),
        # Whole-word terms already have a boundary rule; multi-word terms are not one token.
        (_doc(_group("인텔", "Intel", whole_word=["Intel"], exclude=["Intelligence"])), "not whole_word"),
        (_doc(_group("젠슨 황", "Jensen Huang", exclude=["Jensen Huangs"])), "must be one word"),
    ],
)
def test_exclude_validation_rejects_invalid_entries(data: Any, message: str) -> None:
    with pytest.raises(SynonymDictionaryError, match=re.escape(message)):
        build_synonym_dictionary(data)


def test_module_import_fails_fast_on_invalid_exclude(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "synonyms.py").write_text(SYNONYMS_PATH.with_suffix(".py").read_text(encoding="utf-8"), encoding="utf-8")
    bad = _doc(_group("애플", "Apple", exclude=["구글리"]))
    (pkg_dir / "synonyms.json").write_text(json.dumps(bad), encoding="utf-8")
    code = f"import sys; sys.path.insert(0, {str(pkg_dir)!r}); import synonyms"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0
    assert "SynonymDictionaryError" in proc.stderr and "exclude" in proc.stderr


def test_parsed_query_carries_exclusions_with_or_without_expansion() -> None:
    assert parse_search_query("애플").exclusion_map == {"애플": DEFAULT_DICTIONARY.exclusions_for("애플")}
    assert parse_search_query("Apple").exclusion_map.keys() == {"애플"}
    assert parse_search_query("애플", expand_synonyms=False).exclusion_map.keys() == {"애플"}
    assert parse_search_query("DRAM 메타").exclusion_map.keys() == {"dram", "메타"}
    # Without expansion "Apple" never reaches "애플"; words outside the dictionary keep prefix/substring matching.
    assert parse_search_query("Apple", expand_synonyms=False).exclusions == ()
    assert parse_search_query("애플리케이션").exclusions == ()
    assert parse_search_query("삼성증권").exclusions == ()
    assert parse_search_query("엔비디아").exclusions == ()
    # Existing fields are untouched.
    assert parse_search_query("애플").expanded_terms == ("애플", "Apple", "AAPL")


# ---------------------------------------------------------------------------
# Token cover
# ---------------------------------------------------------------------------


def test_cover_expression_uses_shortest_prefixes_outside_excluded_forms() -> None:
    tokens = ["애플", "애플리케이션", "애플리케이션을", "애플워치", "애플워치의", "애플의", "애플턴"]
    assert _cover_tokens_expr("애플", tokens, ["애플리", "애플턴"]) == '"애플" OR "애플워"* OR "애플의"*'
    assert _cover_tokens_expr("애플", tokens, []) == '"애플"*'
    assert _cover_tokens_expr("애플", ["애플리케이션"], ["애플리"]) is None
    assert _cover_tokens_expr("애플", [], ["애플리"]) is None
    # A form that is a prefix of the term itself excludes everything; an unrelated form excludes nothing.
    assert _cover_tokens_expr("dram", ["dram", "drama"], ["dra"]) is None
    assert _cover_tokens_expr("dram", ["dram", "drama"], ["drama"]) == '"dram"'


# ---------------------------------------------------------------------------
# Seeded DB
# ---------------------------------------------------------------------------

_DOCS = [
    # key, source_type, title, body
    ("apple_particle", "news", "아이폰", "애플이 새 아이폰을 발표했다."),
    ("apple_watch", "telegram", "웨어러블", "애플워치 판매가 늘었다."),
    ("apple_en", "twitter", "Vision", "Apple Vision Pro shipments."),
    ("application", "news", "모바일", "모바일 애플리케이션 시장이 커졌다."),
    ("application_and_apple", "news", "협력", "애플리케이션 생태계에서 애플의 영향력이 크다."),
    ("dram", "news", "Memory", "DRAM prices rose 10%."),
    ("dram_dramatic", "twitter", "Memory", "DRAM contract prices rose dramatically."),
    ("sdram", "news", "Controller", "LPDDR5 SDRAM controller IP."),
    ("dramexchange", "telegram", "Price", "DRAMeXchange spot data."),
    ("drama", "news", "TV", "The drama series was dramatically popular."),
    ("fedramp", "news", "Cloud", "FedRAMP authorization for the cloud."),
    ("samsung_dong", "news", "행사", "서울 삼성동 코엑스에서 열렸다."),
    ("samsung_elec", "news", "실적", "삼성전자 실적이 개선됐다."),
    ("samsung_sec", "telegram", "리포트", "안녕하세요 삼성증권 이영진입니다. 엔비디아 리뷰."),
    ("samsung_plain", "news", "그룹", "삼성의 반도체 전략."),
]


def _seed(tmp_path: Path) -> tuple[SearchRepository, dict[str, int]]:
    cfg = replace(get_settings(), storage_mode="local", db_path=tmp_path / "exclude.db")
    init_db(cfg.db_path, settings=cfg)
    ids: dict[str, int] = {}
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for idx, (key, source_type, title, body) in enumerate(_DOCS, start=1):
            cur = conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, source_type, source, source_label, source_group, categories,
                    published_date, published_at, title, clean_content, original_text, image_urls, metadata,
                    collected_ymd, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, '', '[]', '{}', '20261201',
                          '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z')
                """,
                (
                    f"https://example.com/{idx}",
                    f"https://example.com/{idx}",
                    source_type,
                    key,
                    key,
                    "media" if source_type == "news" else source_type,
                    f"2026-11-{idx:02d}",
                    f"2026-11-{idx:02d}",
                    title,
                    body,
                ),
            )
            ids[key] = int(cur.lastrowid)
    return SearchRepository(settings=cfg), ids


def _keys(result: dict[str, Any]) -> set[str]:
    return {item["source"] for item in result["items"]}


APPLE_DOCS = {"apple_particle", "apple_watch", "apple_en", "application_and_apple"}
DRAM_DOCS = {"dram", "dram_dramatic", "sdram", "dramexchange"}


@pytest.mark.parametrize("query", ["애플", "Apple", "AAPL"])
def test_apple_search_excludes_application_but_keeps_particles_and_compounds(tmp_path: Path, query: str) -> None:
    repo, _ = _seed(tmp_path)
    res = repo.search(SearchFilters(q=query))
    assert _keys(res) == APPLE_DOCS
    assert res["total"] == res["facets"]["all"] == len(APPLE_DOCS)
    assert res["facets"] == {"all": 4, "news": 2, "twitter": 1, "telegram": 1}


def test_exclusions_apply_without_expansion_and_outside_words_are_unchanged(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    # unicode61-only mode (BM25 ranking) when the toggle is off.
    res = repo.search(SearchFilters(q="애플", expand_synonyms=False))
    assert _keys(res) == APPLE_DOCS - {"apple_en"} and res["query"]["sort"] == "relevance"
    # Words outside the dictionary keep the historical prefix / substring matching.
    assert _keys(repo.search(SearchFilters(q="애플리케이션"))) == {"application", "application_and_apple"}
    assert _keys(repo.search(SearchFilters(q="삼성증권"))) == {"samsung_sec"}
    assert _keys(repo.search(SearchFilters(q="drama"))) == {"drama", "dram_dramatic"}  # "dramatically"
    assert _keys(repo.search(SearchFilters(q="Apple", expand_synonyms=False))) == {"apple_en"}


@pytest.mark.parametrize("query", ["DRAM", "디램", "dram"])
def test_dram_search_keeps_prefixed_and_suffixed_forms_but_drops_drama(tmp_path: Path, query: str) -> None:
    repo, _ = _seed(tmp_path)
    res = repo.search(SearchFilters(q=query))
    assert _keys(res) == DRAM_DOCS
    assert res["total"] == res["facets"]["all"] == len(DRAM_DOCS)


def test_dram_in_trigram_mode_keeps_bm25_ranking(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    res = repo.search(SearchFilters(q="DRAM", expand_synonyms=False))
    assert _keys(res) == DRAM_DOCS
    parsed = parse_search_query("DRAM", expand_synonyms=False)
    with db_session(repo.db_path, settings=repo.settings) as conn:
        exclusions = resolve_exclusion_exprs(conn, parsed.exclusion_map)
    mode, fts_expr, clauses, params = _classify_query_plan(parsed, None, exclusions)
    assert mode == "trigram" and fts_expr == '("DRAM")' and len(clauses) == 1
    # Rescue tokens: vocabulary tokens starting with "dram" but not "drama" ("dram", "dramexchange").
    assert params == ['"DRAM"', '"drama" OR "fedramp"', '"dram" OR "drame"*']


def test_samsung_search_drops_place_and_broker_bylines_but_keeps_affiliates(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    assert _keys(repo.search(SearchFilters(q="삼성"))) == {"samsung_elec", "samsung_plain"}
    assert _keys(repo.search(SearchFilters(q="삼성 반도체"))) == {"samsung_plain"}


def test_pagination_and_latest_sort_stay_consistent(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    pages = [repo.search(SearchFilters(q="애플", size=3, page=page, sort="latest")) for page in (1, 2)]
    assert {res["total"] for res in pages} == {len(APPLE_DOCS)}
    seen = [item["source"] for res in pages for item in res["items"]]
    assert len(seen) == len(set(seen)) and set(seen) == APPLE_DOCS


def test_snippets_never_centre_on_an_excluded_form(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    for item in repo.search(SearchFilters(q="애플"))["items"] + repo.search(SearchFilters(q="DRAM"))["items"]:
        assert item["snippet"], item["source"]
    body = "모바일 애플리케이션 시장이 커지는 가운데 " + "가" * 200 + " 애플의 신제품이 공개됐다."
    snippet = extract_snippet(body, terms=("애플", "Apple"))
    assert "애플의" in snippet and "애플리케이션" not in snippet
    legacy = extract_snippet(body, terms=("애플", "Apple"), exclusions={})
    assert legacy.startswith("모바일 애플리케이션")
    text = "Shares moved dramatically. " + "x " * 120 + "DRAM contract prices rose."
    assert "DRAM contract" in extract_snippet(text, terms=("DRAM", "디램"))
    # A 1-2 character term with exclusions must start a token, like the unicode61 prefix query.
    assert "애플의" in extract_snippet("갤럭시애플 비교 " + "나" * 200 + " 애플의 발표", terms=("애플",))
    assert extract_snippet("실적_애플 발표", terms=("애플",)) == "실적_애플 발표"
    assert extract_snippet("FedRAMP and SDRAM", terms=("DRAM",)).startswith("FedRAMP and SDRAM")


def test_absent_or_fully_excluded_terms_match_nothing_instead_of_everything(tmp_path: Path) -> None:
    parsed = parse_search_query("애플", expand_synonyms=False)
    assert _classify_query_plan(parsed, None, {"애플": TermExclusion(None, forms_expr='"애플리"*')}) == (
        "unicode61", '("애플"*)', ["0"], []
    )
    parsed_group = parse_search_query("애플")
    mode, _expr, clauses, _params = _classify_query_plan(parsed_group, {"apple": None}, {"애플": TermExclusion(None)})
    assert (mode, clauses) == ("mixed", ["(c.id IN (SELECT rowid FROM contents_fts WHERE contents_fts MATCH ?))"])
    assert _whole_word_guard(["DRAM"], {}, {"dram": TermExclusion(None, '"drama"')}) == (
        "((c.id IN (SELECT rowid FROM contents_fts WHERE contents_fts MATCH ?) "
        "AND (c.id NOT IN (SELECT rowid FROM contents_fts WHERE contents_fts MATCH ?))))",
        ['"DRAM"', '"drama"'],
    )
    repo, _ = _seed(tmp_path)
    assert repo.search(SearchFilters(q="인텔"))["total"] == 0  # 인텔/Intel/INTC absent from the seed


def test_plan_without_exclusions_is_unchanged() -> None:
    for query in ("애플", "Apple", "삼성 반도체", "DRAM", "디램 HBM", "메타", "엔비디아", "$MU", "C++ 컴파일러"):
        for expand in (True, False):
            parsed = parse_search_query(query, expand_synonyms=expand)
            assert _classify_query_plan(parsed, None, {}) == _classify_query_plan(parsed), (query, expand)
            assert _classify_query_plan(parsed, {}, None) == _classify_query_plan(parsed), (query, expand)


def test_vocabulary_failure_falls_back_to_prefix_and_substring_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    repo, _ = _seed(tmp_path)

    def broken(conn: sqlite3.Connection, key: str) -> list[str]:
        raise sqlite3.OperationalError("no such module: fts5vocab")

    monkeypatch.setattr(repository_module, "_vocab_tokens", broken)
    with caplog.at_level(logging.WARNING, logger="app.search.repository"):
        assert _keys(repo.search(SearchFilters(q="애플", expand_synonyms=False))) == (
            APPLE_DOCS - {"apple_en"} | {"application"}
        )
        assert _keys(repo.search(SearchFilters(q="DRAM", expand_synonyms=False))) == DRAM_DOCS | {"drama", "fedramp"}
    assert "prefix/substring matching" in caplog.text


# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------


def test_rag_fts_candidates_apply_the_same_rule(tmp_path: Path) -> None:
    repo, ids = _seed(tmp_path)
    core, expanded = extract_rag_keywords("애플 신제품 알려줘")
    assert core[0] == "애플" and expanded[:3] == ["애플", "Apple", "AAPL"]

    retriever = HybridRetriever(settings=repo.settings, db_path=repo.db_path, embedder=object(), cache_enabled=False)
    by_id = {v: k for k, v in ids.items()}
    with db_session(repo.db_path, settings=repo.settings) as conn:
        apple = {by_id[i] for i in retriever._fts_candidates(conn, ["애플", "Apple", "AAPL"], [], [], 10)}
        assert apple == APPLE_DOCS
        dram = {by_id[i] for i in retriever._fts_candidates(conn, ["디램", "DRAM"], [], [], 10)}
        assert dram == DRAM_DOCS
        # Non-dictionary words keep the historical expressions and no guard.
        assert word_prefix_guard(conn, ["AI", "칩"]) is None
        guard = word_prefix_guard(conn, ["애플", "칩"])
        assert guard is not None and guard[0].startswith("c.id NOT IN")
        bad = guard[1][0]
        assert bad.startswith('("애플리"* OR ') and bad.endswith(' OR "칩"*)')
        assert dictionary_term_guard(conn, ["NVIDIA", "엔비디아"]) is None
        # whole_word_guard keeps its whole-word-only contract.
        assert whole_word_guard(conn, ["DRAM"]) is None
        assert dictionary_term_guard(conn, ["DRAM"]) is not None


def test_prefix_ranking_is_kept_and_only_excluded_only_docs_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, ids = _seed(tmp_path)
    after = [item["source"] for item in repo.search(SearchFilters(q="애플", expand_synonyms=False))["items"]]
    retriever = HybridRetriever(settings=repo.settings, db_path=repo.db_path, embedder=object(), cache_enabled=False)
    with db_session(repo.db_path, settings=repo.settings) as conn:
        rag_after = retriever._fts_candidates(conn, ["애플", "모바"], [], [], 10)
    monkeypatch.setattr(repository_module, "resolve_exclusion_exprs", lambda conn, exclusions: {})
    before = [item["source"] for item in repo.search(SearchFilters(q="애플", expand_synonyms=False))["items"]]
    with db_session(repo.db_path, settings=repo.settings) as conn:
        rag_before = retriever._fts_candidates(conn, ["애플", "모바"], [], [], 10)
    assert after == [key for key in before if key != "application"]
    # "application" also matches "모바"* ("모바일"), so the RAG OR-set keeps it, in the same BM25 order.
    assert rag_after == rag_before and ids["application"] in rag_after
