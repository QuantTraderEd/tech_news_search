"""I1-4: external synonym/ticker dictionary (synonyms.json) loading, validation, ticker rules, and search wiring."""

from __future__ import annotations

import re
import sys
import json
import shutil
import subprocess
from typing import Any
from pathlib import Path
from dataclasses import replace

import pytest

import app.search.synonyms as synonyms_module
from app.config import get_settings
from app.db.connection import init_db, db_session
from app.rag.retriever import HybridRetriever, extract_rag_keywords
from app.search.synonyms import (
    SYNONYMS_PATH,
    SYNONYM_GROUPS,
    VALID_CATEGORIES,
    DEFAULT_DICTIONARY,
    ParsedQuery,
    SynonymDictionary,
    SynonymDictionaryError,
    parse_search_query,
    load_synonym_dictionary,
    build_synonym_dictionary,
)
from app.search.repository import SearchFilters, SearchRepository, _classify_query_plan
from tests.test_deployment_configs import BACKEND_DOCKERIGNORE, _is_docker_ignored, _dockerignore_patterns

# The 32 groups that were hard-coded in synonyms.py before I1-4 (regression baseline).
LEGACY_GROUPS: tuple[tuple[str, ...], ...] = (
    ("엔비디아", "NVIDIA", "NVDA"),
    ("티에스엠씨", "TSMC"),
    ("삼성전자", "Samsung Electronics"),
    ("삼성", "Samsung"),
    ("SK하이닉스", "에스케이하이닉스", "하이닉스", "SK Hynix", "Hynix"),
    ("마이크론", "Micron"),
    ("인텔", "Intel", "INTC"),
    ("에이엠디", "AMD"),
    ("브로드컴", "Broadcom", "AVGO"),
    ("퀄컴", "Qualcomm", "QCOM"),
    ("오픈AI", "오픈에이아이", "OpenAI"),
    ("챗GPT", "ChatGPT"),
    ("앤스로픽", "앤트로픽", "Anthropic"),
    ("클로드", "Claude"),
    ("제미나이", "Gemini"),
    ("구글", "Google"),
    ("알파벳", "Alphabet", "GOOGL"),
    ("메타", "Meta"),
    ("마이크로소프트", "Microsoft", "MSFT"),
    ("아마존", "Amazon", "AWS"),
    ("애플", "Apple", "AAPL"),
    ("테슬라", "Tesla", "TSLA"),
    ("디램", "DRAM"),
    ("낸드", "NAND"),
    ("에이치비엠", "HBM", "고대역폭메모리"),
    ("파운드리", "Foundry"),
    ("에이에스엠엘", "ASML"),
    ("극자외선", "EUV"),
    ("코워스", "CoWoS"),
    ("젠슨 황", "Jensen Huang"),
    ("일론 머스크", "Elon Musk"),
    ("샘 올트먼", "Sam Altman"),
)


def _doc(*groups: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"version": 1, "groups": list(groups)}
    data.update(overrides)
    return data


def _group(*terms: Any, category: str = "company", **extra: Any) -> dict[str, Any]:
    return {"category": category, "terms": list(terms), **extra}


def _expanded(q: str, **kwargs: Any) -> tuple[str, ...]:
    return parse_search_query(q, **kwargs).expanded_terms


# ---------------------------------------------------------------------------
# Shipped dictionary
# ---------------------------------------------------------------------------


def test_shipped_dictionary_loads_and_matches_module_constants() -> None:
    assert SYNONYMS_PATH.name == "synonyms.json"
    assert SYNONYMS_PATH.parent == Path(synonyms_module.__file__).parent
    reloaded = load_synonym_dictionary(SYNONYMS_PATH)
    assert reloaded.groups == DEFAULT_DICTIONARY.groups == SYNONYM_GROUPS
    assert len(SYNONYM_GROUPS) >= len(LEGACY_GROUPS) + 60
    raw = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
    # v2 adds "whole_word" (I1-4 follow-up), v3 adds "exclude" (I1 follow-up: search dictionary boundaries),
    # v4 adds "input_aliases" (I1-4 follow-up: Anthropic aliases)
    assert raw["version"] == synonyms_module.SUPPORTED_VERSION == 4
    assert all(group["category"] in synonyms_module.VALID_CATEGORIES for group in raw["groups"])


@pytest.mark.parametrize("legacy_group", LEGACY_GROUPS, ids=lambda g: g[0])
def test_legacy_groups_are_preserved_as_supersets(legacy_group: tuple[str, ...]) -> None:
    target = DEFAULT_DICTIONARY.group_for(legacy_group[0])
    assert target is not None
    lowered = {term.lower() for term in target}
    for term in legacy_group:
        # Every legacy term still resolves to the same group, and that group still contains every legacy term.
        assert DEFAULT_DICTIONARY.group_for(term) is target
        assert term.lower() in lowered
        expanded = _expanded(f'"{term}"' if " " in term else term)
        assert expanded[0] == term
        assert {t.lower() for t in legacy_group} <= {t.lower() for t in expanded}


def test_shipped_dictionary_terms_route_to_safe_fts_indexes() -> None:
    """Every term must land in trigram (>= 3 chars) or be a 2-syllable Korean unicode61 prefix word."""
    for group in SYNONYM_GROUPS:
        for term in group:
            if term.startswith("$"):
                assert re.fullmatch(r"\$[A-Z]{2,6}", term), term
            if len(term) < 3:
                assert re.fullmatch(r"[가-힣]{2}", term), term
        parsed = ParsedQuery(raw_q=group[0], tokens=(group[0],), token_groups=(group,), expanded_terms=group)
        mode, _expr, clauses, params = _classify_query_plan(parsed)
        if mode == "mixed":
            # LIKE fallback is reserved for user-typed symbol tokens; dictionary terms never trigger it.
            assert all("LIKE" not in clause for clause in clauses), (group, clauses, params)


def test_shipped_dictionary_never_lists_ambiguous_bare_tickers() -> None:
    ambiguous_bare = {"MU", "ARM", "LITE", "CLS", "VRT", "TSM", "BE", "ANT", "TER", "STX", "DELL", "AMAT", "IREN"}
    all_terms = {term.upper() for group in SYNONYM_GROUPS for term in group}
    assert not (ambiguous_bare & all_terms)
    for ticker in ("$MU", "$ARM", "$LITE", "$CLS", "$VRT", "$TSM", "$COHR", "$MRVL"):
        assert DEFAULT_DICTIONARY.group_for(ticker) is not None, ticker


def test_dictionary_is_not_excluded_from_backend_docker_context() -> None:
    patterns = _dockerignore_patterns(BACKEND_DOCKERIGNORE)
    assert not _is_docker_ignored("app/search/synonyms.json", patterns)


# ---------------------------------------------------------------------------
# Ticker expansion rules
# ---------------------------------------------------------------------------


def test_cashtag_expands_to_company_names_but_names_never_expand_to_bare_short_ticker() -> None:
    assert _expanded("$MU") == ("$MU", "마이크론", "Micron")
    assert _expanded("$mu") == ("$mu", "마이크론", "Micron")
    assert _expanded("마이크론") == ("마이크론", "Micron", "$MU")
    assert _expanded("Micron") == ("Micron", "마이크론", "$MU")
    assert "MU" not in _expanded("마이크론")
    # Bare ambiguous tickers stay unexpanded (legacy behaviour).
    assert _expanded("MU") == ("MU",)
    assert _expanded("ARM") == ("ARM",)
    assert _expanded("$ARM") == ("$ARM", "Arm Holdings", "ARM홀딩스", "암홀딩스")


def test_cashtag_resolves_to_group_of_precise_bare_ticker() -> None:
    assert _expanded("$NVDA") == ("$NVDA", "엔비디아", "NVIDIA", "NVDA")
    assert _expanded("$nvda")[1:] == ("엔비디아", "NVIDIA", "NVDA")
    assert _expanded("$AMD") == ("$AMD", "에이엠디", "AMD")
    assert _expanded("$META") == ("$META", "메타", "Meta")
    assert _expanded("MRVL") == ("MRVL", "마벨", "Marvell")
    assert _expanded("$MRVL") == ("$MRVL", "마벨", "Marvell", "MRVL")
    # Unknown or malformed cashtags are left as-is.
    assert _expanded("$ZZZZ") == ("$ZZZZ",)
    assert _expanded("$") == ("$",)
    assert _expanded("$M") == ("$M",)
    assert _expanded("$엔비디아") == ("$엔비디아",)


def test_new_technology_groups_expand_bilingually() -> None:
    assert "Glass Substrate" in _expanded("유리기판")
    assert "유리기판" in _expanded('"glass substrate"')
    assert set(_expanded("CPO")) >= {"Co-packaged", "광패키징"}
    assert _expanded("블랙웰") == ("블랙웰", "Blackwell")
    assert set(_expanded("Rubin")) >= {"루빈", "베라루빈"}
    assert _expanded("딥시크") == ("딥시크", "DeepSeek")
    assert _expanded("추론") == ("추론", "Inference")
    assert "Leading-edge" in _expanded("선단공정")
    # Quoted phrase lookups still work for multi-word terms.
    assert "Glass Substrate" in _expanded('"유리 기판"')
    assert _expanded("유리기판", expand_synonyms=False) == ("유리기판",)


def test_parse_search_query_accepts_custom_dictionary() -> None:
    custom = build_synonym_dictionary(_doc(_group("가나다", "ABC")))
    assert _expanded("가나다", dictionary=custom) == ("가나다", "ABC")
    assert _expanded("마이크론", dictionary=custom) == ("마이크론",)


# ---------------------------------------------------------------------------
# Validation & fail-fast loading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "top level must be a JSON object"),
        (_doc(_group("가나다", "ABC"), extra=1), "unknown top-level keys"),
        (_doc(_group("가나다", "ABC"), version=5), "unsupported version"),
        ({"version": 1, "groups": []}, "non-empty list"),
        (_doc("not-an-object"), "group must be an object"),
        (_doc({"category": "company", "terms": ["가나다", "ABC"], "tags": []}), "unknown keys"),
        (_doc(_group("가나다", "ABC", category="stock")), "category must be one of"),
        (_doc({"terms": ["가나다", "ABC"]}), "category must be one of"),
        (_doc(_group("가나다", "ABC", note=3)), "note must be a string"),
        (_doc(_group("가나다")), "at least 2 terms"),
        (_doc({"category": "company", "terms": "가나다"}), "at least 2 terms"),
        (_doc(_group("가나다", 7)), "term must be a string"),
        (_doc(_group("가나다", "")), "empty or has leading/trailing whitespace"),
        (_doc(_group("가나다", " ABC")), "empty or has leading/trailing whitespace"),
        (_doc(_group("가나다", "A" * 65)), "longer than"),
        (_doc(_group("가나다", 'A"BC')), "quote, control character, or double space"),
        (_doc(_group("가나다", "AB\tC")), "quote, control character, or double space"),
        (_doc(_group("가나다", "AB  C")), "quote, control character, or double space"),
        (_doc(_group("마이크론", "$mu")), "must look like '$ABC'"),
        (_doc(_group("가나다", "$M")), "must look like '$ABC'"),
        (_doc(_group("가나다", "$MU1")), "must look like '$ABC'"),
        (_doc(_group("가나다", "$ABCDEFG")), "must look like '$ABC'"),
        (_doc(_group("가나다", "A$B")), "only allowed as a ticker prefix"),
        (_doc(_group("마이크론", "MU")), "shorter than 3 characters"),
        (_doc(_group("가나다", "AI")), "shorter than 3 characters"),
        (_doc(_group("암", "Arm Holdings")), "shorter than 3 characters"),
        (_doc(_group("가나다", "C+")), "shorter than 3 characters"),
        (_doc(_group("가나다", "ABC", "abc")), "duplicate term 'abc' (within the same group"),
        (_doc(_group("가나다", "ABC"), _group("라마바", "Abc")), "duplicate term 'Abc' (also in groups[0]"),
        (_doc(_group("엔비디아", "NVDA", "$NVDA")), "conflicts with bare 'NVDA'"),
        (_doc(_group("엔비디아", "NVDA"), _group("가나다", "$NVDA")), "conflicts with bare 'NVDA' in groups[0]"),
    ],
)
def test_build_synonym_dictionary_rejects_invalid_documents(data: Any, message: str) -> None:
    with pytest.raises(SynonymDictionaryError, match=re.escape(message)):
        build_synonym_dictionary(data)


def test_valid_minimal_dictionary_builds_lookup() -> None:
    dictionary = build_synonym_dictionary(
        _doc(_group("마이크론", "Micron", "$MU", note="ok"), _group("삼성", "Samsung", category="company")),
        source="mini",
    )
    assert isinstance(dictionary, SynonymDictionary)
    assert dictionary.term_count == 5
    assert dictionary.group_for("micron") == ("마이크론", "Micron", "$MU")
    assert dictionary.group_for(" $mu ") == ("마이크론", "Micron", "$MU")
    assert dictionary.group_for("MU") is None


def test_load_synonym_dictionary_reports_missing_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(SynonymDictionaryError, match="cannot read synonym dictionary"):
        load_synonym_dictionary(tmp_path / "missing.json")

    broken = tmp_path / "broken.json"
    broken.write_text('{"version": 1, "groups": [', encoding="utf-8")
    with pytest.raises(SynonymDictionaryError, match="invalid JSON"):
        load_synonym_dictionary(broken)

    not_utf8 = tmp_path / "latin1.json"
    not_utf8.write_bytes(b'{"version": 1, "groups": ["\xff"]}')
    with pytest.raises(SynonymDictionaryError, match="cannot read synonym dictionary"):
        load_synonym_dictionary(not_utf8)

    duplicate = tmp_path / "dup.json"
    duplicate.write_text(json.dumps(_doc(_group("가나다", "ABC"), _group("라마바", "abc"))), encoding="utf-8")
    with pytest.raises(SynonymDictionaryError, match=re.escape(str(duplicate))):
        load_synonym_dictionary(duplicate)


@pytest.mark.parametrize("variant", ["missing", "malformed", "invalid"])
def test_module_import_fails_fast_when_bundled_dictionary_is_broken(tmp_path: Path, variant: str) -> None:
    """A broken bundled synonyms.json must abort process startup (no silent fallback)."""
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    shutil.copy(SYNONYMS_PATH.with_suffix(".py"), pkg_dir / "synonyms.py")
    if variant == "malformed":
        (pkg_dir / "synonyms.json").write_text("{not json", encoding="utf-8")
    elif variant == "invalid":
        (pkg_dir / "synonyms.json").write_text(json.dumps(_doc(_group("마이크론", "MU"))), encoding="utf-8")

    code = f"import sys; sys.path.insert(0, {str(pkg_dir)!r}); import synonyms"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0
    assert "SynonymDictionaryError" in proc.stderr

    shutil.copy(SYNONYMS_PATH, pkg_dir / "synonyms.json")
    ok = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert ok.returncode == 0, ok.stderr


# ---------------------------------------------------------------------------
# Search & RAG wiring on a seeded DB
# ---------------------------------------------------------------------------


_TICKER_DOCS = [
    # (source_type, source, title, clean_content)
    ("twitter", "semianalysis_", "Memory update", "$MU guidance raised on HBM4 demand."),
    ("news", "zdnet", "마이크론 실적 발표", "마이크론이 HBM4 공급 확대를 발표했다."),
    ("news", "thelec", "Micron capex", "Micron expands Idaho fab for DRAM."),
    ("telegram", "d_ticker", "multi-chip music", "Multi-user music streaming mutual fund update."),
    ("telegram", "bumgore", "pharma rally", "Pharma stocks warm up as the alarm fades."),
    ("twitter", "pequityresearch", "Arm royalty", "Arm Holdings raises royalty rates. $ARM up 5%."),
]


def _seed_ticker_db(tmp_path: Path) -> SearchRepository:
    cfg = replace(get_settings(), storage_mode="local", db_path=tmp_path / "ticker.db")
    init_db(cfg.db_path, settings=cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for idx, (source_type, source, title, body) in enumerate(_TICKER_DOCS, start=1):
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
                    source,
                    source,
                    "media" if source_type == "news" else source_type,
                    f"2026-12-{idx:02d}",
                    f"2026-12-{idx:02d}",
                    title,
                    body,
                ),
            )
    return SearchRepository(settings=cfg)


def _sources(result: dict[str, Any]) -> set[str]:
    return {item["source"] for item in result["items"]}


def test_ticker_search_precision_on_dual_fts(tmp_path: Path) -> None:
    repo = _seed_ticker_db(tmp_path)

    # "$MU" -> trigram "$mu" + company names; never the unicode61 prefix "mu*" (music/multi/mutual).
    res = repo.search(SearchFilters(q="$MU"))
    assert _sources(res) == {"semianalysis_", "zdnet", "thelec"}
    assert repo.search(SearchFilters(q="$MU", expand_synonyms=False))["total"] == 1

    # "마이크론" now also finds the English-only cashtag tweet, still without the "MU" false positive.
    assert _sources(repo.search(SearchFilters(q="마이크론"))) == {"semianalysis_", "zdnet", "thelec"}
    assert _sources(repo.search(SearchFilters(q="micron"))) == {"semianalysis_", "zdnet", "thelec"}

    # Bare "MU" keeps the legacy (unexpanded) unicode61 prefix behaviour; documented false-positive risk.
    assert "d_ticker" in _sources(repo.search(SearchFilters(q="MU")))

    # "$ARM" matches the cashtag & company name, not pharma/warm/alarm substrings.
    assert _sources(repo.search(SearchFilters(q="$ARM"))) == {"pequityresearch"}
    assert "bumgore" in _sources(repo.search(SearchFilters(q="ARM", expand_synonyms=False)))

    # Snippets centre on the first expanded term found, including the cashtag.
    tweet = next(item for item in res["items"] if item["source"] == "semianalysis_")
    assert "$MU" in tweet["snippet"]


def test_rag_keywords_keep_cashtag_and_fts_candidates_use_it(tmp_path: Path) -> None:
    repo = _seed_ticker_db(tmp_path)
    core, expanded = extract_rag_keywords("마이크론($MU) HBM4 실적 전망 알려줘")
    assert "$MU" in core and "마이크론" in core
    assert {"$MU", "마이크론", "Micron", "HBM4"} <= set(expanded)
    assert "MU" not in expanded

    retriever = HybridRetriever(settings=repo.settings, db_path=repo.db_path, embedder=object(), cache_enabled=False)
    with db_session(repo.db_path, settings=repo.settings) as conn:
        ids = retriever._fts_candidates(conn, ["$MU", "마이크론", "Micron"], [], [], 10)
        sources = {
            row["source"]
            for row in conn.execute(
                f"SELECT source FROM contents WHERE id IN ({','.join('?' * len(ids))})", ids
            ).fetchall()
        }
    assert sources == {"semianalysis_", "zdnet", "thelec"}


# ---------------------------------------------------------------------------
# Group/category lookup (F1-2)
# ---------------------------------------------------------------------------


def test_entity_for_resolves_terms_aliases_and_tickers() -> None:
    d = DEFAULT_DICTIONARY
    samsung = d.entity_for("삼성전자")
    assert samsung is not None and samsung[1] == "company"
    assert d.entity_for("Samsung Electronics") == samsung == d.entity_for("  samsung electronics ")
    assert d.entity_for("삼성") not in (None, samsung)  # 다른 그룹
    assert d.entity_for("$NVDA") == d.entity_for("NVDA") == d.entity_for("엔비디아")
    assert d.entity_for("엔쓰로픽") == d.entity_for("ANT") == d.entity_for("앤스로픽")  # 입력 별칭
    assert d.entity_for("DRAM")[1] == "technology"
    assert d.entity_for("$MU") is not None and d.entity_for("MU") is None  # 사전에는 `$MU`만 있다
    assert d.entity_for("없는낱말") is None and d.entity_for("") is None


def test_entities_cover_every_term_and_alias() -> None:
    d = DEFAULT_DICTIONARY
    assert set(d.entities) == set(d.lookup) | set(d.aliases)
    for key, (index, category) in d.entities.items():
        assert category in VALID_CATEGORIES
        assert d.groups[index] == (d.lookup.get(key) or d.aliases[key][1])
    # 기존 조회는 그대로다
    assert d.group_for("$NVDA") == d.group_for("엔비디아") and d.alias_for("ANT") is not None


def test_entity_for_returns_group_index_and_category() -> None:
    d = build_synonym_dictionary(
        _doc(
            _group("가나다", "ABC"),
            _group("라마바", "$DEF", category="technology", input_aliases=["라마사", "DEF"]),
            _group("사아자", "GHI", category="product"),
            version=4,
        )
    )
    assert d.entity_for("가나다") == d.entity_for("abc") == d.entity_for("$ABC") == (0, "company")
    assert d.entity_for("라마바") == d.entity_for("라마사") == d.entity_for("DEF") == d.entity_for("$def") == (1, "technology")
    assert d.entity_for("GHI") == (2, "product")
