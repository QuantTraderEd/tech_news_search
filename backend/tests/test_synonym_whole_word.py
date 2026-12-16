"""I1-4 follow-up: whole-word dictionary terms ("Intel" must not match "intelligence") in search, RAG, and snippets."""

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
    SearchRepository,
    extract_snippet,
    whole_word_guard,
    _whole_word_guard,
    whole_word_tokens,
    _classify_query_plan,
    resolve_whole_word_exprs,
)

# Terms chosen from the real-DB measurement in doc/plans/DEV_PLAN_I1_4_SYNONYM_FALSE_POSITIVE_20261209.md §2.3,
# plus the bare Anthropic ticker ANT (doc/plans/DEV_PLAN_I1_4_ANTHROPIC_ALIASES_TICKER_20261216.md).
EXPECTED_WHOLE_WORD = {"Intel", "GOOGL", "Meta", "AWS", "Micron", "AMD", "EUV", "HPE", "Apple", "ANT"}


def _doc(*groups: dict[str, Any], version: int = 2) -> dict[str, Any]:
    return {"version": version, "groups": list(groups)}


def _group(*terms: Any, **extra: Any) -> dict[str, Any]:
    return {"category": "company", "terms": list(terms), **extra}


# ---------------------------------------------------------------------------
# Dictionary format v2
# ---------------------------------------------------------------------------


def test_shipped_dictionary_declares_measured_whole_word_terms() -> None:
    raw = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
    assert raw["version"] in (2, 3)  # v3 adds "exclude" (I1 follow-up: search dictionary boundaries)
    declared = [term for group in raw["groups"] for term in group.get("whole_word", [])]
    assert set(declared) == EXPECTED_WHOLE_WORD and len(declared) == len(EXPECTED_WHOLE_WORD)
    for group in raw["groups"]:
        for term in group.get("whole_word", []):
            assert term in group["terms"]
            assert DEFAULT_DICTIONARY.is_whole_word(term)
            assert DEFAULT_DICTIONARY.is_whole_word(term.upper()) and DEFAULT_DICTIONARY.is_whole_word(term.lower())
    # Cashtags, Korean names, and terms whose plural/compound forms are relevant stay substring matches.
    for term in ("$MU", "$GOOG", "인텔", "INTC", "HBM", "DRAM", "NAND", "Hyperscaler", "Google", "Samsung"):
        assert not DEFAULT_DICTIONARY.is_whole_word(term), term


def test_valid_v2_document_builds_whole_word_set_and_v1_still_loads() -> None:
    dictionary = build_synonym_dictionary(
        _doc(_group("인텔", "Intel", "INTC", whole_word=["Intel"]), _group("마이크론", "Micron", "$MU"))
    )
    assert dictionary.whole_word == frozenset({"intel"})
    assert dictionary.is_whole_word(" INTEL ") and not dictionary.is_whole_word("INTC")

    legacy = build_synonym_dictionary(_doc(_group("인텔", "Intel"), version=1))
    assert legacy.whole_word == frozenset()
    assert legacy.group_for("intel") == ("인텔", "Intel")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_doc(_group("인텔", "Intel", whole_word=["Intel"]), version=1), "unknown keys ['whole_word']"),
        (_doc(_group("인텔", "Intel", whole_word="Intel")), "'whole_word' must be a non-empty list"),
        (_doc(_group("인텔", "Intel", whole_word=[])), "'whole_word' must be a non-empty list"),
        (_doc(_group("인텔", "Intel", whole_word=["AMD"])), "must be one of the group's terms"),
        (_doc(_group("인텔", "Intel", whole_word=["intel"])), "must be one of the group's terms"),
        (_doc(_group("인텔", "Intel", whole_word=[3])), "must be one of the group's terms"),
        (_doc(_group("인텔", "Intel", whole_word=["인텔"])), "ASCII letters/digits only"),
        (_doc(_group("마이크론", "$MU", whole_word=["$MU"])), "ASCII letters/digits only"),
        (_doc(_group("젠슨 황", "Jensen Huang", whole_word=["Jensen Huang"])), "ASCII letters/digits only"),
        (_doc(_group("광패키징", "Co-packaged", whole_word=["Co-packaged"])), "ASCII letters/digits only"),
        (_doc(_group("인텔", "Intel", whole_word=["Intel", "Intel"])), "duplicate whole_word entry"),
        (_doc(_group("인텔", "Intel"), version=4), "unsupported version"),
        ({"version": True, "groups": [_group("인텔", "Intel")]}, "unsupported version"),
    ],
)
def test_whole_word_validation_rejects_invalid_entries(data: Any, message: str) -> None:
    with pytest.raises(SynonymDictionaryError, match=re.escape(message)):
        build_synonym_dictionary(data)


def test_module_import_fails_fast_on_invalid_whole_word(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "synonyms.py").write_text(SYNONYMS_PATH.with_suffix(".py").read_text(encoding="utf-8"), encoding="utf-8")
    bad = _doc(_group("인텔", "Intel", whole_word=["Intel Corp"]))
    (pkg_dir / "synonyms.json").write_text(json.dumps(bad), encoding="utf-8")
    code = f"import sys; sys.path.insert(0, {str(pkg_dir)!r}); import synonyms"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0
    assert "SynonymDictionaryError" in proc.stderr and "whole_word" in proc.stderr


def test_parsed_query_carries_whole_word_terms_with_or_without_expansion() -> None:
    assert parse_search_query("Intel").whole_word_terms == frozenset({"intel"})
    assert parse_search_query("인텔").whole_word_terms == frozenset({"intel"})
    assert parse_search_query("INTEL HBM").whole_word_terms == frozenset({"intel"})
    assert parse_search_query("intel", expand_synonyms=False).whole_word_terms == frozenset({"intel"})
    # Without expansion "인텔" never reaches the English term; words outside the dictionary stay substring.
    assert parse_search_query("인텔", expand_synonyms=False).whole_word_terms == frozenset()
    assert parse_search_query("intelligence").whole_word_terms == frozenset()
    assert parse_search_query("$MU 마이크론").whole_word_terms == frozenset({"micron"})
    # Existing fields are untouched.
    assert parse_search_query("인텔").expanded_terms == ("인텔", "Intel", "INTC")


# ---------------------------------------------------------------------------
# Seeded DB
# ---------------------------------------------------------------------------

_DOCS = [
    # key: (source_type, title, clean_content)
    ("intel_plain", "news", "Foundry update", "Intel announced 18A progress for its foundry."),
    ("intelligence", "twitter", "AI note", "Artificial intelligence is everywhere; superintelligence soon."),
    ("intel_particle", "news", "파운드리 흑자", "Intel의 파운드리 사업이 흑자 전환했다."),
    ("intel_possessive", "telegram", "Roadmap", "Intel's 14A node is on track."),
    ("intel_digit", "twitter", "Yields", "Intel18A yields are improving."),
    ("intel_korean", "news", "인텔 실적", "인텔이 4분기 실적을 발표했다."),
    ("laws", "news", "Policy", "New AI laws and flaws in lawsuits."),
    ("aws_particle", "news", "Trainium", "AWS에서 Trainium3를 발표했다."),
    ("aws_plain", "telegram", "Cloud", "AWS revenue grew 20%."),
    ("hbm4", "news", "Memory", "HBM4 and HBM3E shipments rose."),
    ("mu_cashtag", "twitter", "Ticker", "$MU guidance raised."),
    ("unimicron", "news", "Substrate", "Unimicron ABF substrate prices rose."),
    ("micron_plain", "news", "Capex", "Micron expands Idaho fab."),
]


def _seed(tmp_path: Path, docs: list[tuple[str, str, str, str]] = _DOCS) -> tuple[SearchRepository, dict[str, int]]:
    cfg = replace(get_settings(), storage_mode="local", db_path=tmp_path / "whole_word.db")
    init_db(cfg.db_path, settings=cfg)
    ids: dict[str, int] = {}
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for idx, (key, source_type, title, body) in enumerate(docs, start=1):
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


INTEL_DOCS = {"intel_plain", "intel_particle", "intel_possessive", "intel_digit", "intel_korean"}


@pytest.mark.parametrize("query", ["Intel", "INTEL", "intel", "인텔", "INTC"])
def test_intel_search_excludes_intelligence_but_keeps_word_variants(tmp_path: Path, query: str) -> None:
    repo, _ = _seed(tmp_path)
    res = repo.search(SearchFilters(q=query))
    assert _keys(res) == INTEL_DOCS
    assert res["total"] == res["facets"]["all"] == len(INTEL_DOCS)
    assert res["facets"]["news"] == 3 and res["facets"]["telegram"] == 1 and res["facets"]["twitter"] == 1


def test_whole_word_applies_without_expansion_and_substring_search_is_unchanged(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    assert _keys(repo.search(SearchFilters(q="Intel", expand_synonyms=False))) == INTEL_DOCS - {"intel_korean"}
    # Words outside the dictionary keep trigram substring matching.
    assert _keys(repo.search(SearchFilters(q="intelligence"))) == {"intelligence"}
    assert _keys(repo.search(SearchFilters(q="intell"))) == {"intelligence"}
    assert _keys(repo.search(SearchFilters(q="aws"))) == {"aws_particle", "aws_plain"}
    assert "laws" in _keys(repo.search(SearchFilters(q="laws")))


def test_trigram_mode_group_keeps_bm25_plan_and_drops_substring_hits(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    parsed = parse_search_query("AWS")
    with db_session(repo.db_path, settings=repo.settings) as conn:
        exprs = resolve_whole_word_exprs(conn, parsed.whole_word_terms)
    assert exprs == {"aws": '"aws" OR "aws에서"'}
    mode, fts_expr, clauses, params = _classify_query_plan(parsed, exprs)
    legacy = _classify_query_plan(parsed)
    # Same ranked trigram MATCH as before plus one guard clause.
    assert mode == legacy[0] == "trigram" and fts_expr == legacy[1]
    assert legacy[2:] == ([], [])
    assert len(clauses) == 1 and "contents_fts_word MATCH ?" in clauses[0]
    assert params == ['"아마존" OR "Amazon" OR "AMZN"', '"aws" OR "aws에서"']

    for query in ("AWS", "아마존", "amazon"):
        res = repo.search(SearchFilters(q=query))
        assert _keys(res) == {"aws_particle", "aws_plain"}, query
        assert res["total"] == 2 and res["query"]["sort"] == "relevance"


def test_micron_hbm_and_cashtag_behaviour(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    assert _keys(repo.search(SearchFilters(q="마이크론"))) == {"micron_plain", "mu_cashtag"}
    assert _keys(repo.search(SearchFilters(q="$MU"))) == {"micron_plain", "mu_cashtag"}
    assert _keys(repo.search(SearchFilters(q="$MU", expand_synonyms=False))) == {"mu_cashtag"}
    # HBM is not whole-word: suffix variants such as HBM4/HBM3E still match.
    assert _keys(repo.search(SearchFilters(q="HBM"))) == {"hbm4"}


def test_multi_token_and_pagination_stay_consistent(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    assert _keys(repo.search(SearchFilters(q="Intel 파운드리"))) == {"intel_plain", "intel_particle"}

    pages = [repo.search(SearchFilters(q="Intel", size=2, page=page, sort="latest")) for page in (1, 2, 3)]
    assert {res["total"] for res in pages} == {len(INTEL_DOCS)}
    assert [res["total_pages"] for res in pages] == [3, 3, 3]
    seen = [item["source"] for res in pages for item in res["items"]]
    assert len(seen) == len(set(seen)) and set(seen) == INTEL_DOCS


def test_whole_word_tokens_follow_token_rule(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path)
    with db_session(repo.db_path, settings=repo.settings) as conn:
        assert whole_word_tokens(conn, "Intel") == ["intel", "intel18a", "intel의"]
        assert whole_word_tokens(conn, "micron") == ["micron"]
        assert whole_word_tokens(conn, "EUV") == []
        # Read-only connections work too: the vocabulary table lives in the temp schema.
    with db_session(repo.db_path, settings=repo.settings, read_only=True) as conn:
        assert whole_word_tokens(conn, "aws") == ["aws", "aws에서"]


def test_absent_whole_word_term_matches_nothing_instead_of_everything(tmp_path: Path) -> None:
    assert _whole_word_guard(["EUV"], {"euv": None}) == ("0", [])
    assert _whole_word_guard(["극자외선", "EUV"], {"euv": None}) == (
        "(c.id IN (SELECT rowid FROM contents_fts WHERE contents_fts MATCH ?))",
        ['"극자외선"'],
    )
    assert _whole_word_guard(["NVIDIA", "NVDA"], {"euv": None}) is None

    parsed = parse_search_query("Meta")  # mixed mode: ("Meta", "메타")
    mode, _expr, clauses, _params = _classify_query_plan(parsed, {"meta": None})
    assert mode == "mixed" and len(clauses) == 1 and "contents_fts_word" in clauses[0]
    parsed_en = replace(parsed, token_groups=(("Meta",),), expanded_terms=("Meta",))
    mode, _expr, clauses, params = _classify_query_plan(parsed_en, {"meta": None})
    assert (mode, clauses, params) == ("trigram", ["0"], [])

    repo, _ = _seed(tmp_path)
    assert repo.search(SearchFilters(q="EUV"))["total"] == 0


def test_vocabulary_failure_falls_back_to_substring_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    repo, _ = _seed(tmp_path)

    def broken(conn: sqlite3.Connection, term: str) -> list[str]:
        raise sqlite3.OperationalError("no such module: fts5vocab")

    monkeypatch.setattr(repository_module, "whole_word_tokens", broken)
    with caplog.at_level(logging.WARNING, logger="app.search.repository"):
        res = repo.search(SearchFilters(q="AWS"))
    assert _keys(res) == {"aws_particle", "aws_plain", "laws"}
    assert "substring matching" in caplog.text


def test_plan_without_whole_word_terms_is_unchanged() -> None:
    for query in ("엔비디아", "SK하이닉스 HBM", "AI 반도체", "$MU", "C++ 컴파일러"):
        parsed = parse_search_query(query)
        assert _classify_query_plan(parsed, {}) == _classify_query_plan(parsed)


# ---------------------------------------------------------------------------
# RAG and snippets
# ---------------------------------------------------------------------------


def test_rag_fts_candidates_drop_substring_only_hits(tmp_path: Path) -> None:
    repo, ids = _seed(tmp_path)
    core, expanded = extract_rag_keywords("Intel 실적 알려줘")
    assert core == ["Intel", "실적"]
    assert expanded == ["Intel", "인텔", "INTC", "실적"]

    retriever = HybridRetriever(settings=repo.settings, db_path=repo.db_path, embedder=object(), cache_enabled=False)
    by_id = {v: k for k, v in ids.items()}
    with db_session(repo.db_path, settings=repo.settings) as conn:
        found = {by_id[i] for i in retriever._fts_candidates(conn, ["Intel", "INTC", "laws"], [], [], 10)}
        assert found == {"intel_plain", "intel_particle", "intel_possessive", "intel_digit", "laws"}
        aws = {by_id[i] for i in retriever._fts_candidates(conn, ["AWS", "Amazon"], [], [], 10)}
        assert aws == {"aws_particle", "aws_plain"}
        assert whole_word_guard(conn, ["NVIDIA", "엔비디아"]) is None


def test_snippet_centres_on_whole_word_occurrence() -> None:
    body = "Artificial intelligence " + "filler text " * 30 + "Intel announced 18A yields."
    snippet = extract_snippet(body, terms=("Intel", "인텔"))
    assert "Intel announced" in snippet
    # Callers can still opt out (legacy substring behaviour).
    legacy = extract_snippet(body, terms=("Intel", "인텔"), whole_word_terms=())
    assert "intelligence" in legacy and "Intel announced" not in legacy
    # Hangul particles and digits after the term still count; a Hangul prefix does not.
    assert extract_snippet("Intel의 실적", terms=("Intel",)).startswith("Intel의")
    text = "x" * 300 + " 미국Intel " + "y" * 300 + " Intel18A done"
    assert "Intel18A" in extract_snippet(text, terms=("Intel",))


# ---------------------------------------------------------------------------
# Bare Anthropic ticker "ANT" (doc/plans/DEV_PLAN_I1_4_ANTHROPIC_ALIASES_TICKER_20261216.md)
# ---------------------------------------------------------------------------

_ANT_DOCS = [
    ("ant_plain", "twitter", "IPO", "ANT shares jumped after the listing."),
    ("ant_particle", "news", "상장 첫날", "ANT로 자금이 몰렸다."),
    ("ant_paren", "news", "공모가 확정", "신규 상장 종목(ANT) 공모가가 확정됐다."),
    ("ant_cashtag", "telegram", "Ticker", "$ANT opened above the IPO price."),
    ("ensseu", "news", "엔쓰로픽 IPO", "엔쓰로픽이 공모가를 확정했다."),
    ("entro", "news", "엔트로픽 상장", "엔트로픽이 나스닥에 상장했다."),
    ("anthropic_en", "twitter", "Model", "Anthropic released a new Claude model."),
    # Accepted noise: digits after the term still count, like Intel18A (monitor model name in the real DB).
    ("ant_model", "news", "Monitor", "ANT272TUE monitor review."),
    ("quantum", "news", "Quantum", "Quantum computing is important for Cognizant."),
    ("want", "twitter", "Note", "We want more tenants."),
    ("anta", "twitter", "Ticker", "$ANTA Antalpha rallied."),
]
ANTHROPIC_DOCS = {"ant_plain", "ant_particle", "ant_paren", "ant_cashtag", "ensseu", "entro", "anthropic_en", "ant_model"}
ANT_ONLY_DOCS = {"ant_plain", "ant_particle", "ant_paren", "ant_cashtag", "ant_model"}


@pytest.mark.parametrize("query", ["ANT", "ant", "앤스로픽", "Anthropic", "엔쓰로픽", "엔트로픽", "안트로픽"])
def test_anthropic_queries_match_bare_ant_as_a_whole_word_only(tmp_path: Path, query: str) -> None:
    repo, _ = _seed(tmp_path, _ANT_DOCS)
    res = repo.search(SearchFilters(q=query))
    assert _keys(res) == ANTHROPIC_DOCS
    assert res["total"] == res["facets"]["all"] == len(ANTHROPIC_DOCS)


def test_bare_ant_without_expansion_and_cashtag_query(tmp_path: Path) -> None:
    repo, _ = _seed(tmp_path, _ANT_DOCS)
    assert _keys(repo.search(SearchFilters(q="ANT", expand_synonyms=False))) == ANT_ONLY_DOCS
    assert _keys(repo.search(SearchFilters(q="ANT 공모가"))) == {"ant_paren", "ensseu"}
    # A typed "$ANT" keeps its own trigram substring match next to the group, so it still reaches "$ANTA"
    # (search logic is unchanged; the dictionary no longer lists "$ANT", so other Anthropic queries do not).
    assert _keys(repo.search(SearchFilters(q="$ANT"))) == ANTHROPIC_DOCS | {"anta"}
    assert _keys(repo.search(SearchFilters(q="$ANT", expand_synonyms=False))) == {"ant_cashtag", "anta"}
    # Words outside the dictionary keep substring matching.
    assert _keys(repo.search(SearchFilters(q="quant"))) == {"quantum"}


def test_rag_keywords_and_fts_candidates_apply_the_bare_ant_rule(tmp_path: Path) -> None:
    repo, ids = _seed(tmp_path, _ANT_DOCS)
    core, expanded = extract_rag_keywords("ANT 주가 전망")
    assert core[0] == "ANT" and {"앤스로픽", "엔쓰로픽", "Anthropic"} <= set(expanded)
    core, expanded = extract_rag_keywords("엔쓰로픽은 왜 상장했어?")
    assert core[0] == "엔쓰로픽" and {"앤스로픽", "Anthropic", "ANT"} <= set(expanded)
    assert "$ANT" not in expanded

    retriever = HybridRetriever(settings=repo.settings, db_path=repo.db_path, embedder=object(), cache_enabled=False)
    by_id = {v: k for k, v in ids.items()}
    with db_session(repo.db_path, settings=repo.settings) as conn:
        found = {by_id[i] for i in retriever._fts_candidates(conn, expanded[:9], [], [], 20)}
        assert found == ANTHROPIC_DOCS
        assert {by_id[i] for i in retriever._fts_candidates(conn, ["ANT"], [], [], 20)} == ANT_ONLY_DOCS


def test_snippet_centres_on_whole_word_ant() -> None:
    body = "We want important Quantum work at Cognizant " + "filler text " * 30 + "ANT shares jumped."
    assert "ANT shares" in extract_snippet(body, terms=("ANT", "앤스로픽"))
