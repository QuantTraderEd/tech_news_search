"""I1-4 follow-up: input aliases (format version 4). Typing an alias reaches a group; aliases never join other expansions.

See doc/plans/DEV_PLAN_I1_4_ANTHROPIC_ALIASES_TICKER_20261216.md.
"""

from __future__ import annotations

import copy
import json
from typing import Any
from pathlib import Path
from dataclasses import replace

import pytest

from app.config import get_settings
from app.rag.excerpt import _synonym_groups
from app.db.connection import init_db, db_session
from app.rag.retriever import HybridRetriever, extract_rag_keywords
from app.search.synonyms import (
    SYNONYMS_PATH,
    DEFAULT_DICTIONARY,
    SynonymDictionaryError,
    parse_search_query,
    build_synonym_dictionary,
)
from app.search.repository import SearchFilters, SearchRepository

ANTHROPIC = ("앤스로픽", "앤트로픽", "Anthropic", "$ANT")
KOREAN_ALIASES = ("엔트로픽", "엔쓰로픽", "앤쓰로픽", "엔스로픽", "안트로픽")
CASHTAG_EXPANSION = ("$ANT", "앤스로픽", "앤트로픽", "Anthropic")


def _doc(*groups: dict[str, Any], version: int = 4) -> dict[str, Any]:
    return {"version": version, "groups": list(groups)}


def _group(*terms: Any, **extra: Any) -> dict[str, Any]:
    return {"category": "company", "terms": list(terms), **extra}


# ---------------------------------------------------------------------------
# Shipped dictionary
# ---------------------------------------------------------------------------


def test_shipped_dictionary_declares_only_the_anthropic_aliases() -> None:
    raw = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
    assert raw["version"] == 4
    with_aliases = [group for group in raw["groups"] if "input_aliases" in group]
    assert len(with_aliases) == 1
    assert tuple(with_aliases[0]["terms"]) == ANTHROPIC
    assert with_aliases[0]["input_aliases"] == [*KOREAN_ALIASES, "ANT"]
    assert "whole_word" not in with_aliases[0]
    # Aliases are not group terms: no lookup entry, no whole-word rule.
    for alias in (*KOREAN_ALIASES, "ANT"):
        assert DEFAULT_DICTIONARY.lookup.get(alias.lower()) is None
        assert DEFAULT_DICTIONARY.group_for(alias) is None
        assert not DEFAULT_DICTIONARY.is_whole_word(alias)


def _queries_for(term: str) -> list[str]:
    quoted = f'"{term}"' if " " in term else term
    return [quoted, quoted.lower(), quoted.upper()]


def test_every_dictionary_term_parses_exactly_as_without_aliases() -> None:
    raw = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
    stripped = copy.deepcopy(raw)
    stripped["version"] = 3
    for group in stripped["groups"]:
        group.pop("input_aliases", None)
    baseline = build_synonym_dictionary(stripped)
    assert baseline.groups == DEFAULT_DICTIONARY.groups
    for group in DEFAULT_DICTIONARY.groups:
        for term in group:
            for query in _queries_for(term):
                for expand in (True, False):
                    got = parse_search_query(query, expand_synonyms=expand)
                    want = parse_search_query(query, expand_synonyms=expand, dictionary=baseline)
                    assert got == want, (query, expand)


# ---------------------------------------------------------------------------
# Expansion rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alias", KOREAN_ALIASES)
def test_korean_alias_keeps_the_typed_word_and_adds_the_group(alias: str) -> None:
    parsed = parse_search_query(alias)
    assert parsed.tokens == (alias,)
    assert parsed.expanded_terms == (alias, *ANTHROPIC)
    assert parsed.token_groups == ((alias, *ANTHROPIC),)
    assert parse_search_query(f'"{alias}"').expanded_terms == (alias, *ANTHROPIC)
    # Expansion off: the alias is searched as typed, like any other word.
    assert parse_search_query(alias, expand_synonyms=False).expanded_terms == (alias,)


@pytest.mark.parametrize("query", ["ANT", "ant", "Ant", '"ANT"'])
def test_bare_ant_is_read_as_the_cashtag_and_never_searched_bare(query: str) -> None:
    parsed = parse_search_query(query)
    cashtag = parse_search_query("$ANT")
    assert parsed.tokens == (query.strip('"'),)
    assert parsed.expanded_terms == cashtag.expanded_terms == CASHTAG_EXPANSION
    assert parsed.token_groups == cashtag.token_groups
    assert parsed.whole_word_terms == frozenset() and parsed.exclusions == ()
    assert parse_search_query(query, expand_synonyms=False).expanded_terms == (query.strip('"'),)


def test_group_terms_never_expand_to_aliases() -> None:
    for term in ANTHROPIC:
        assert parse_search_query(term).expanded_terms == (term, *(t for t in ANTHROPIC if t != term))


def test_multi_word_queries_resolve_each_token() -> None:
    parsed = parse_search_query("ANT 주가")
    assert parsed.tokens == ("ANT", "주가")
    assert parsed.token_groups == (CASHTAG_EXPANSION, ("주가",))
    parsed = parse_search_query("엔쓰로픽 IPO")
    assert parsed.token_groups == (("엔쓰로픽", *ANTHROPIC), ("IPO",))
    assert parse_search_query("엔쓰로픽 IPO", expand_synonyms=False).token_groups == (("엔쓰로픽",), ("IPO",))


def test_rag_keywords_and_excerpt_groups_use_the_aliases() -> None:
    core, expanded = extract_rag_keywords("ANT 주가 전망")
    assert core[0] == "ANT"
    assert expanded[:4] == list(CASHTAG_EXPANSION) and "ANT" not in expanded
    core, expanded = extract_rag_keywords("엔쓰로픽은 왜 상장했어?")
    assert core[0] == "엔쓰로픽"
    assert expanded[:5] == ["엔쓰로픽", *ANTHROPIC]
    # The excerpt matcher re-parses each expanded keyword: the alias and the group terms land in one group.
    roots = _synonym_groups(["엔쓰로픽", *ANTHROPIC, "상장"])
    assert len(set(roots[:5])) == 1 and roots[5] != roots[0]


# ---------------------------------------------------------------------------
# Seeded DB
# ---------------------------------------------------------------------------

_DOCS = [
    ("ant_cashtag", "telegram", "Ticker", "$ANT opened above the IPO price."),
    ("anthropic_ko", "news", "공모가 확정", "앤스로픽이 공모가를 확정했다."),
    ("anthropic_en", "twitter", "Model", "Anthropic released a new Claude model."),
    ("ensseu", "news", "상장", "엔쓰로픽이 나스닥에 상장했다."),
    ("bare_ant", "twitter", "IPO", "ANT shares jumped after the listing."),
    ("quantum", "news", "Quantum", "Quantum computing is important."),
    # "$ANT" is a trigram substring of "$ANTA": the develop behaviour of every Anthropic query, unchanged here.
    ("anta", "twitter", "Ticker", "$ANTA Antalpha rallied."),
]
GROUP_DOCS = {"ant_cashtag", "anthropic_ko", "anthropic_en", "anta"}


def _seed(tmp_path: Path) -> SearchRepository:
    cfg = replace(get_settings(), storage_mode="local", db_path=tmp_path / "aliases.db")
    init_db(cfg.db_path, settings=cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for idx, (key, source_type, title, body) in enumerate(_DOCS, start=1):
            conn.execute(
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
    return SearchRepository(settings=cfg)


def _keys(result: dict[str, Any]) -> set[str]:
    return {item["source"] for item in result["items"]}


@pytest.mark.parametrize("query", ["앤스로픽", "Anthropic", "$ANT", "ANT", "ant"])
def test_group_queries_and_bare_ant_find_the_same_documents(tmp_path: Path, query: str) -> None:
    repo = _seed(tmp_path)
    res = repo.search(SearchFilters(q=query))
    assert _keys(res) == GROUP_DOCS
    assert res["total"] == res["facets"]["all"] == len(GROUP_DOCS)


def test_korean_alias_adds_its_own_spelling_and_expansion_off_is_unchanged(tmp_path: Path) -> None:
    repo = _seed(tmp_path)
    assert _keys(repo.search(SearchFilters(q="엔쓰로픽"))) == GROUP_DOCS | {"ensseu"}
    assert _keys(repo.search(SearchFilters(q="엔쓰로픽 상장"))) == {"ensseu"}
    assert _keys(repo.search(SearchFilters(q="ANT IPO"))) == {"ant_cashtag"}
    # Expansion off: plain substring search as before (bare "ANT" also hits Anthropic/important).
    assert _keys(repo.search(SearchFilters(q="엔쓰로픽", expand_synonyms=False))) == {"ensseu"}
    assert _keys(repo.search(SearchFilters(q="ANT", expand_synonyms=False))) == {
        "ant_cashtag", "anthropic_en", "bare_ant", "quantum", "anta",
    }


def test_rag_fts_candidates_for_alias_questions(tmp_path: Path) -> None:
    repo = _seed(tmp_path)
    retriever = HybridRetriever(settings=repo.settings, db_path=repo.db_path, embedder=object(), cache_enabled=False)
    with db_session(repo.db_path, settings=repo.settings) as conn:
        by_id = {int(r["id"]): r["source"] for r in conn.execute("SELECT id, source FROM contents")}
        for question, extra in (("ANT 주가 전망", set()), ("엔쓰로픽은 왜 상장했어?", {"ensseu"})):
            _core, expanded = extract_rag_keywords(question)
            group_terms = [t for t in expanded if t not in ("주가", "상장했어")]
            found = {by_id[i] for i in retriever._fts_candidates(conn, group_terms, [], [], 20)}
            assert found == GROUP_DOCS | extra, question


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_valid_v4_document_and_older_versions_still_load() -> None:
    dictionary = build_synonym_dictionary(
        _doc(_group("앤스로픽", "Anthropic", "$ANT", input_aliases=["엔쓰로픽", "ant"]), _group("클로드", "Claude"))
    )
    assert parse_search_query("엔쓰로픽", dictionary=dictionary).expanded_terms == ("엔쓰로픽", "앤스로픽", "Anthropic", "$ANT")
    assert parse_search_query("ANT", dictionary=dictionary).expanded_terms == ("$ANT", "앤스로픽", "Anthropic")
    assert parse_search_query("Claude", dictionary=dictionary).expanded_terms == ("Claude", "클로드")
    for version in (1, 2, 3):
        legacy = build_synonym_dictionary(_doc(_group("앤스로픽", "Anthropic", "$ANT"), version=version))
        assert parse_search_query("ANT", dictionary=legacy).expanded_terms == ("ANT",)


@pytest.mark.parametrize(
    ("group_extra", "message"),
    [
        ({"input_aliases": "엔쓰로픽"}, "non-empty list"),
        ({"input_aliases": []}, "non-empty list"),
        ({"input_aliases": [3]}, "must be a string"),
        ({"input_aliases": ["앤"]}, "shorter than 3"),
        ({"input_aliases": ['엔쓰"로픽']}, "quote"),
        ({"input_aliases": ["$ANT"]}, "bare ticker"),
        ({"input_aliases": ["ANTH"]}, r"'\$ANTH'"),
        ({"input_aliases": ["Anthropics"]}, r"'\$ANTHROPICS'"),
        ({"input_aliases": ["앤스로픽"]}, "already a term"),
        ({"input_aliases": ["클로드"]}, "already a term"),
        ({"input_aliases": ["엔쓰로픽", "엔쓰로픽"]}, "duplicate input alias"),
        ({"input_aliases": ["ANT", "ant"]}, "duplicate input alias"),
    ],
)
def test_input_alias_validation_rejects_invalid_entries(group_extra: dict[str, Any], message: str) -> None:
    with pytest.raises(SynonymDictionaryError, match=message):
        build_synonym_dictionary(_doc(_group("앤스로픽", "Anthropic", "$ANT", **group_extra), _group("클로드", "Claude")))


def test_input_alias_shared_by_two_groups_and_old_versions_are_rejected() -> None:
    with pytest.raises(SynonymDictionaryError, match="duplicate input alias"):
        build_synonym_dictionary(
            _doc(_group("앤스로픽", "Anthropic", input_aliases=["엔쓰로픽"]), _group("클로드", "Claude", input_aliases=["엔쓰로픽"]))
        )
    for version in (1, 2, 3):
        with pytest.raises(SynonymDictionaryError, match="unknown keys"):
            build_synonym_dictionary(_doc(_group("앤스로픽", "Anthropic", input_aliases=["엔쓰로픽"]), version=version))
