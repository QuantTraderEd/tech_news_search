"""Dual-FTS5 (trigram + unicode61) search, 3-source filtering, facets, and stats repository."""

from __future__ import annotations

import os
import re
import copy
import json
import math
import time
import bisect
import logging
import sqlite3
import functools
import threading
from typing import Any, Literal, ClassVar
from pathlib import Path
from contextlib import AbstractContextManager
from dataclasses import dataclass
from collections.abc import Mapping, Callable, Iterable, Sequence, Collection

from app.config import Settings, get_settings
from app.db.retention import read_state, state_summary
from app.db.connection import db_session
from app.search.synonyms import DEFAULT_DICTIONARY, ParsedQuery, SynonymDictionary, parse_search_query

logger = logging.getLogger(__name__)

SortOption = Literal["relevance", "latest", "oldest", "views", "forwards"]
_TELEGRAM_ENGAGEMENT_JSON_PATHS: Mapping[str, str] = {
    "views": "$.views",
    "forwards": "$.forwards",
}

_VALID_SOURCE_TYPES = ("news", "twitter", "telegram")
_WORD_CHAR_RE = re.compile(r"[\w가-힣]+", re.UNICODE)

# Per-connection temp view of the unicode61 index vocabulary (whole-word token lookup). Lives in the connection's
# temp schema, so it never writes to the database file and works on read-only connections.
_WORD_VOCAB_TABLE = "temp.contents_fts_word_vocab"
_ASCII_LOWER_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz")
# Highest code point: key + this sorts after every token that starts with key (UTF-8 order = code point order).
_MAX_CHAR = "\U0010ffff"

# Opens a connection for one repository call (see SearchRepository's session_factory).
SessionFactory = Callable[[], AbstractContextManager[sqlite3.Connection]]

# term (lower-cased) -> unicode61 MATCH expression of its whole-word tokens, or None when the corpus has none.
WholeWordExprs = Mapping[str, str | None]


@dataclass(frozen=True)
class TermExclusion:
    """Query-time form of a dictionary term's excluded forms (built by ``resolve_exclusion_exprs``).

    2-syllable Korean (unicode61 prefix) term: ``word_expr`` covers exactly its allowed vocabulary tokens (None: the
    corpus has none) and ``forms_expr`` ORs its excluded forms as unicode61 prefixes. Trigram term:
    ``trigram_expr`` ORs its excluded forms and ``word_expr`` covers the unicode61 tokens that prove a non-excluded
    occurrence (None: no such token).
    """

    word_expr: str | None
    trigram_expr: str | None = None
    forms_expr: str | None = None


# term (lower-cased) -> how its excluded forms are enforced.
ExclusionExprs = Mapping[str, TermExclusion]


@dataclass(frozen=True)
class SearchFilters:
    """Query & multi-source filter criteria for unified content search."""

    q: str = ""
    source_type: str = "all"
    media: str = "all"
    twitter_user: str = "all"
    telegram_channel: str = "all"
    category: str = "all"
    date_from: str | None = None
    date_to: str | None = None
    has_summary: bool = False
    has_images: bool = False
    expand_synonyms: bool = True
    sort: SortOption | None = None
    page: int = 1
    size: int = 20


def _parse_filter_csv(raw: str | None, *, lower: bool = False, strip_at: bool = False) -> list[str]:
    val = (raw or "").strip()
    if not val or val.lower() == "all":
        return []
    out: list[str] = []
    seen: set[str] = set()
    for part in val.split(","):
        token = part.strip()
        if strip_at:
            token = token.lstrip("@")
        if lower:
            token = token.lower()
        if token and token not in seen:
            seen.add(token)
            out.append(token)
    return out


def _escape_fts_literal(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _can_use_word_fts(term: str) -> bool:
    """Return True if term consists purely of unicode61 word characters (letters/digits/Korean)."""
    return bool(_WORD_CHAR_RE.fullmatch(term))


def _build_like_clause(term: str) -> tuple[str, list[Any]]:
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    pattern = f"%{escaped}%"
    sql = (
        "(c.title LIKE ? ESCAPE '\\' OR COALESCE(c.summary, '') LIKE ? ESCAPE '\\' "
        "OR c.clean_content LIKE ? ESCAPE '\\' OR c.original_text LIKE ? ESCAPE '\\')"
    )
    return sql, [pattern, pattern, pattern, pattern]


# ----------------------------------------------------------------------------------------------
# Whole-word dictionary terms (I1-4 follow-up)
# ----------------------------------------------------------------------------------------------
#
# Trigram matching is substring matching, so "Intel" also hit "intelligence". Dictionary terms flagged
# "whole_word" keep the trigram MATCH (a superset that still drives BM25 ranking) and add a guard that keeps
# only documents with a matching unicode61 token: one that starts with the term and continues, if at all, with a
# non-ASCII-letter ("intel", "intel의", "intel18a"; not "intelligence"). The allowed tokens come from the index
# vocabulary at query time (one range scan per term, well under 1ms), so counts, facets and pages stay consistent.


def _vocab_tokens(conn: sqlite3.Connection, key: str) -> list[str]:
    """unicode61 vocabulary tokens starting with ``key`` (lower-cased), in index order."""
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {_WORD_VOCAB_TABLE} USING fts5vocab(main, contents_fts_word, row)"
    )
    rows = conn.execute(
        f"SELECT term FROM {_WORD_VOCAB_TABLE} WHERE term >= ? AND term < ?", (key, key + _MAX_CHAR)
    ).fetchall()
    return [str(row[0]) for row in rows]


def whole_word_tokens(conn: sqlite3.Connection, term: str) -> list[str]:
    """unicode61 vocabulary tokens that count as a whole-word occurrence of ``term``."""
    key = term.strip().lower()
    tokens = _vocab_tokens(conn, key)
    return [tok for tok in tokens if len(tok) == len(key) or tok[len(key)] not in _ASCII_LOWER_LETTERS]


def resolve_whole_word_exprs(conn: sqlite3.Connection, terms: Iterable[str]) -> dict[str, str | None]:
    """Map each whole-word term (lower-cased) to the unicode61 MATCH expression of its allowed tokens.

    Returns an empty mapping when the vocabulary cannot be read, which makes the plan fall back to the
    historical substring matching instead of failing the search.
    """
    exprs: dict[str, str | None] = {}
    try:
        for term in terms:
            key = term.strip().lower()
            if key and key not in exprs:
                tokens = whole_word_tokens(conn, key)
                exprs[key] = " OR ".join(_escape_fts_literal(tok) for tok in tokens) or None
    except sqlite3.Error as exc:
        logger.warning("Whole-word vocabulary lookup failed; using substring matching: %s", exc)
        return {}
    return exprs


# ----------------------------------------------------------------------------------------------
# Excluded forms of dictionary terms (I1 follow-up: search dictionary boundaries)
# ----------------------------------------------------------------------------------------------
#
# A 2-syllable Korean term is the unicode61 prefix query "애플"*, which also hit "애플리케이션". Its allowed tokens
# (vocabulary tokens starting with the term but not with an excluded form) are covered by a few prefix/exact
# queries ("애플" OR "애플의" OR "애플워"* ...), so particles and compounds keep matching and new tokens of an
# allowed branch match without a vocabulary refresh. A trigram term ("DRAM") keeps documents without any excluded
# form ("dramatically") plus documents that also have a unicode61 token starting with the term ("DRAM",
# "DRAMeXchange"), which trigram matching alone cannot tell apart.


def _cover_tokens_expr(key: str, tokens: Sequence[str], forms: Sequence[str]) -> str | None:
    """unicode61 MATCH expression matching exactly the ``tokens`` (all starting with ``key``) that start with no
    excluded form, using the shortest prefixes whose subtree holds no excluded form; None if none remain."""
    ordered = sorted(tok for tok in tokens if tok.startswith(key))
    parts: list[str] = []

    def walk(prefix: str) -> None:
        if any(prefix.startswith(form) for form in forms):
            return
        if not any(form.startswith(prefix) for form in forms):
            parts.append(f"{_escape_fts_literal(prefix)}*")
            return
        # Only nodes on the path of an excluded form are expanded; each child is found by one bisect jump.
        index = bisect.bisect_left(ordered, prefix)
        end = bisect.bisect_left(ordered, prefix + _MAX_CHAR, index)
        if index < end and ordered[index] == prefix:
            parts.append(_escape_fts_literal(prefix))
            index += 1
        while index < end:
            child = ordered[index][: len(prefix) + 1]
            walk(child)
            index = bisect.bisect_left(ordered, child + _MAX_CHAR, index, end)

    walk(key)
    return " OR ".join(parts) or None


def exclusion_for_term(conn: sqlite3.Connection, term: str, forms: Sequence[str]) -> TermExclusion:
    """Resolve one term's excluded forms against the unicode61 vocabulary (raises sqlite3.Error)."""
    key = term.strip().lower()
    lowered = [form.lower() for form in forms]
    if len(key) < 3:
        return TermExclusion(
            word_expr=_cover_tokens_expr(key, _vocab_tokens(conn, key), lowered),
            forms_expr=" OR ".join(f"{_escape_fts_literal(form)}*" for form in lowered),
        )
    word_key = key.lstrip("$")
    word_forms = [form.lstrip("$") for form in lowered if form.startswith(key)]
    rescue = _cover_tokens_expr(word_key, _vocab_tokens(conn, word_key), word_forms) if word_forms else (
        f"{_escape_fts_literal(word_key)}*"
    )
    excluded = " OR ".join(_escape_fts_literal(form) for form in lowered)
    return TermExclusion(word_expr=rescue, trigram_expr=excluded)


def resolve_exclusion_exprs(
    conn: sqlite3.Connection, exclusions: Mapping[str, Sequence[str]]
) -> dict[str, TermExclusion]:
    """Map each term with excluded forms (lower-cased) to its query-time form.

    Returns an empty mapping when the vocabulary cannot be read, so the plan falls back to the historical
    matching (prefix / substring) instead of failing the search.
    """
    result: dict[str, TermExclusion] = {}
    try:
        for term, forms in exclusions.items():
            key = term.strip().lower()
            if key and forms and key not in result:
                result[key] = exclusion_for_term(conn, key, forms)
    except sqlite3.Error as exc:
        logger.warning("Excluded-form vocabulary lookup failed; using prefix/substring matching: %s", exc)
        return {}
    return result


def _word_prefix_parts(terms: Iterable[str], exclusions: ExclusionExprs) -> list[str]:
    """unicode61 MATCH parts for 1-2 character terms: ``"term"*``, or the allowed-token cover of excluded terms."""
    parts: list[str] = []
    for term in terms:
        excl = exclusions.get(term.lower())
        if excl is None:
            parts.append(f"{_escape_fts_literal(term)}*")
        elif excl.word_expr:
            parts.append(excl.word_expr)
    return parts


def _excluded_trigram_branch(term: str, excl: TermExclusion) -> tuple[str, list[Any]]:
    """(SQL, params) selecting docs where trigram ``term`` occurs outside every excluded form (see section note):
    docs with the term and either no excluded form or a rescue token. Measured ~2x cheaper on the real DB than
    ``"T" NOT (forms)`` OR-ed with a rescue intersection (one fewer IN probe per row)."""
    rescue = ""
    if excl.word_expr:
        rescue = " OR c.id IN (SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH ?)"
    sql = (
        "(c.id IN (SELECT rowid FROM contents_fts WHERE contents_fts MATCH ?) "
        f"AND (c.id NOT IN (SELECT rowid FROM contents_fts WHERE contents_fts MATCH ?){rescue}))"
    )
    params: list[Any] = [_escape_fts_literal(term), excl.trigram_expr]
    if excl.word_expr:
        params.append(excl.word_expr)
    return sql, params


def _word_prefix_guard(terms: Sequence[str], exclusions: ExclusionExprs) -> tuple[str, list[Any]] | None:
    """Filter for an OR-set of 1-2 character prefix terms: None when none has excluded forms, else a clause dropping
    the docs whose only matching tokens are excluded forms. The BM25 MATCH itself stays the plain prefix query, so
    ranking is unchanged apart from the removed docs (scoring the token cover instead re-weights every token by its
    own IDF and reordered the real-DB RAG candidates). ``NOT IN (forms NOT allowed)`` keeps the materialized set
    small: ~10ms cheaper than ``IN (allowed)`` when a broad prefix such as "AI"* is in the same OR-set."""
    forms = [excl.forms_expr for term in terms if (excl := exclusions.get(term.lower())) and excl.forms_expr]
    if not forms:
        return None
    parts = _word_prefix_parts(terms, exclusions)
    if not parts:
        return "0", []
    bad = f"({' OR '.join(forms)}) NOT ({' OR '.join(parts)})"
    return "c.id NOT IN (SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH ?)", [bad]


def word_prefix_guard(
    conn: sqlite3.Connection,
    word_terms: Sequence[str],
    *,
    dictionary: SynonymDictionary | None = None,
) -> tuple[str, list[Any]] | None:
    """WHERE clause (and params) restricting ``contents_fts_word MATCH <word_terms as prefixes, OR-ed>`` hits to
    docs where some term occurs outside its excluded forms (``"애플"*`` without ``애플리케이션``); None when no term
    has excluded forms (query left unchanged). Used by the RAG FTS candidate query."""
    synonyms = dictionary if dictionary is not None else DEFAULT_DICTIONARY
    wanted = {term.lower(): forms for term in word_terms if (forms := synonyms.exclusions_for(term))}
    exclusions = resolve_exclusion_exprs(conn, wanted) if wanted else {}
    return _word_prefix_guard(word_terms, exclusions)


def _whole_word_branch(terms: Iterable[str], exprs: WholeWordExprs) -> tuple[str, str] | None:
    """(SQL, MATCH param) selecting docs that contain any of ``terms`` as a whole word; None if none can match."""
    parts = [expr for term in terms if (expr := exprs.get(term.lower()))]
    if not parts:
        return None
    return "c.id IN (SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH ?)", " OR ".join(parts)


def _whole_word_guard(
    terms: Sequence[str],
    exprs: WholeWordExprs,
    exclusions: ExclusionExprs | None = None,
) -> tuple[str, list[Any]] | None:
    """Guard for an OR-set of trigram terms: None when none is whole-word or has excluded forms, else a clause that
    keeps only docs matching a plain term as a substring, a whole-word term as a whole word, or a term with excluded
    forms outside them."""
    excl_map: ExclusionExprs = exclusions or {}
    whole = [term for term in terms if term.lower() in exprs]
    excluded = [term for term in terms if term.lower() not in exprs and term.lower() in excl_map]
    if not whole and not excluded:
        return None
    substring = [term for term in terms if term.lower() not in exprs and term.lower() not in excl_map]
    branches: list[str] = []
    params: list[Any] = []
    if substring:
        branches.append("c.id IN (SELECT rowid FROM contents_fts WHERE contents_fts MATCH ?)")
        params.append(" OR ".join(_escape_fts_literal(term) for term in substring))
    word_branch = _whole_word_branch(whole, exprs)
    if word_branch is not None:
        branches.append(word_branch[0])
        params.append(word_branch[1])
    for term in excluded:
        excl_sql, excl_params = _excluded_trigram_branch(term, excl_map[term.lower()])
        branches.append(excl_sql)
        params.extend(excl_params)
    if not branches:
        return "0", []
    return "(" + " OR ".join(branches) + ")", params


def whole_word_guard(
    conn: sqlite3.Connection,
    trigram_terms: Sequence[str],
    *,
    dictionary: SynonymDictionary | None = None,
) -> tuple[str, list[Any]] | None:
    """WHERE clause (and params) restricting ``contents_fts MATCH <trigram_terms OR-ed>`` hits to whole-word
    occurrences of the dictionary's whole-word terms; None when no term needs it (query left unchanged).

    Used by the RAG FTS candidate query, which ORs every expanded keyword into one trigram MATCH.
    """
    synonyms = dictionary if dictionary is not None else DEFAULT_DICTIONARY
    whole = [term for term in trigram_terms if synonyms.is_whole_word(term)]
    if not whole:
        return None
    exprs = resolve_whole_word_exprs(conn, whole)
    return _whole_word_guard(trigram_terms, exprs) if exprs else None


def dictionary_term_guard(
    conn: sqlite3.Connection,
    trigram_terms: Sequence[str],
    *,
    dictionary: SynonymDictionary | None = None,
) -> tuple[str, list[Any]] | None:
    """Like ``whole_word_guard`` but also enforces excluded forms of trigram terms ("DRAM" not in "dramatically");
    None when no term needs either (query left unchanged). Used by the RAG FTS candidate query."""
    synonyms = dictionary if dictionary is not None else DEFAULT_DICTIONARY
    whole = [term for term in trigram_terms if synonyms.is_whole_word(term)]
    wanted = {term.lower(): forms for term in trigram_terms if (forms := synonyms.exclusions_for(term))}
    if not whole and not wanted:
        return None
    exprs = resolve_whole_word_exprs(conn, whole) if whole else {}
    exclusions = resolve_exclusion_exprs(conn, wanted) if wanted else {}
    if not exprs and not exclusions:
        return None
    return _whole_word_guard(trigram_terms, exprs, exclusions)


def _classify_query_plan(
    parsed: ParsedQuery,
    whole_word_exprs: WholeWordExprs | None = None,
    exclusion_exprs: ExclusionExprs | None = None,
) -> tuple[Literal["none", "trigram", "unicode61", "mixed"], str | None, list[str], list[Any]]:
    """Build SQL query plan across dual FTS5 indexes with safe fallback for symbol-only short tokens.

    ``whole_word_exprs`` (from ``resolve_whole_word_exprs``) restricts those terms to whole-word matches; without
    it every term matches as before (whole-word terms then degrade to substring matching). ``exclusion_exprs``
    (from ``resolve_exclusion_exprs``) likewise drops the excluded forms of those terms; without it they match as
    plain prefixes / substrings.

    Returns (mode, primary_fts_match_expr, extra_where_clauses, extra_params). In "trigram" and "unicode61" mode the
    extra clauses are whole-word / excluded-form guards to AND with the primary MATCH; in "mixed" mode they are the
    whole filter.
    """
    if parsed.is_empty:
        return "none", None, [], []
    exprs: WholeWordExprs = whole_word_exprs or {}
    excl: ExclusionExprs = exclusion_exprs or {}

    # Check if every expanded term in every group is eligible for pure trigram (>= 3 chars)
    all_trigram = all(all(len(term) >= 3 for term in group) for group in parsed.token_groups)
    if all_trigram:
        group_exprs = [
            "(" + " OR ".join(_escape_fts_literal(term) for term in group) + ")"
            for group in parsed.token_groups
        ]
        guards: list[str] = []
        guard_params: list[Any] = []
        for group in parsed.token_groups:
            guard = _whole_word_guard(group, exprs, excl)
            if guard is not None:
                guards.append(guard[0])
                guard_params.extend(guard[1])
        return "trigram", " AND ".join(group_exprs), guards, guard_params

    # Check if every expanded term is a clean 1-2 char unicode61 word token
    all_word = all(
        all(0 < len(term) < 3 and _can_use_word_fts(term) for term in group)
        for group in parsed.token_groups
    )
    if all_word:
        group_exprs = [
            "(" + " OR ".join(f"{_escape_fts_literal(term)}*" for term in group) + ")"
            for group in parsed.token_groups
        ]
        # Excluded forms filter the BM25-ranked prefix MATCH instead of replacing it (see _word_prefix_guard).
        word_guards: list[str] = []
        word_guard_params: list[Any] = []
        for group in parsed.token_groups:
            word_guard = _word_prefix_guard(group, excl)
            if word_guard is not None:
                word_guards.append(word_guard[0])
                word_guard_params.extend(word_guard[1])
        return "unicode61", " AND ".join(group_exprs), word_guards, word_guard_params

    # Mixed mode: combine trigram FTS5, unicode61 prefix FTS5, and LIKE fallback cleanly per OR group.
    clauses: list[str] = []
    params: list[Any] = []
    for group in parsed.token_groups:
        long_terms = [term for term in group if len(term) >= 3]
        tri_terms = [term for term in long_terms if term.lower() not in exprs and term.lower() not in excl]
        whole_terms = [term for term in long_terms if term.lower() in exprs]
        excl_terms = [term for term in long_terms if term.lower() not in exprs and term.lower() in excl]
        word_terms = [term for term in group if 0 < len(term) < 3 and _can_use_word_fts(term)]
        like_terms = [term for term in group if 0 < len(term) < 3 and not _can_use_word_fts(term)]

        or_branches: list[str] = []
        if tri_terms:
            expr = " OR ".join(_escape_fts_literal(term) for term in tri_terms)
            or_branches.append("c.id IN (SELECT rowid FROM contents_fts WHERE contents_fts MATCH ?)")
            params.append(expr)
        word_branch = _whole_word_branch(whole_terms, exprs)
        if word_branch is not None:
            or_branches.append(word_branch[0])
            params.append(word_branch[1])
        for term in excl_terms:
            excl_sql, excl_params = _excluded_trigram_branch(term, excl[term.lower()])
            or_branches.append(excl_sql)
            params.extend(excl_params)
        word_parts = _word_prefix_parts(word_terms, excl)
        if word_parts:
            or_branches.append("c.id IN (SELECT rowid FROM contents_fts_word WHERE contents_fts_word MATCH ?)")
            params.append(" OR ".join(word_parts))
        for lterm in like_terms:
            like_sql, like_params = _build_like_clause(lterm)
            or_branches.append(like_sql)
            params.extend(like_params)

        # A group left without branches (only whole-word / excluded terms absent from the corpus) matches nothing;
        # dropping the clause instead would match everything.
        clauses.append("(" + " OR ".join(or_branches) + ")" if or_branches else "0")

    return "mixed", None, clauses, params


def _build_type_branch(
    source_type: str,
    *,
    media_list: list[str],
    twitter_list: list[str],
    telegram_list: list[str],
    category_list: list[str],
) -> tuple[str, list[Any]]:
    parts = ["c.source_type = ?"]
    params: list[Any] = [source_type]

    if source_type == "news":
        if media_list:
            placeholders = ", ".join("?" for _ in media_list)
            parts.append(f"c.source IN ({placeholders})")
            params.extend(media_list)
        if category_list:
            placeholders = ", ".join("?" for _ in category_list)
            parts.append(
                f"EXISTS (SELECT 1 FROM json_each(c.categories) WHERE json_each.value IN ({placeholders}))"
            )
            params.extend(category_list)
    elif source_type == "twitter":
        if twitter_list:
            placeholders = ", ".join("?" for _ in twitter_list)
            parts.append(f"c.source IN ({placeholders})")
            params.extend(twitter_list)
    elif source_type == "telegram":
        if telegram_list:
            placeholders = ", ".join("?" for _ in telegram_list)
            parts.append(f"c.source IN ({placeholders})")
            params.extend(telegram_list)

    return "(" + " AND ".join(parts) + ")", params


def _resolve_target_types(filters: SearchFilters) -> list[str]:
    """Resolve the effective source_type list for a search request (single source of truth for WHERE and sort)."""
    explicit_types = _parse_filter_csv(filters.source_type, lower=True)
    selected_types = [t for t in explicit_types if t in _VALID_SOURCE_TYPES]
    if selected_types:
        return selected_types

    # In 'all' mode: if user chose specific sub-filters, narrow to the union of those filtered types.
    implied: list[str] = []
    if _parse_filter_csv(filters.media, lower=True) or _parse_filter_csv(filters.category, lower=False):
        implied.append("news")
    if _parse_filter_csv(filters.twitter_user, lower=True, strip_at=True):
        implied.append("twitter")
    if _parse_filter_csv(filters.telegram_channel, lower=True, strip_at=True):
        implied.append("telegram")
    return implied if implied else list(_VALID_SOURCE_TYPES)


def _build_engagement_order_sql(sort_key: Literal["views", "forwards"]) -> str:
    """Build a safe SQLite ORDER BY clause for numeric Telegram engagement metrics (F2-4)."""
    json_path = _TELEGRAM_ENGAGEMENT_JSON_PATHS[sort_key]
    metric_expr = (
        "CASE WHEN json_valid(c.metadata) "
        f"AND json_type(c.metadata, '{json_path}') IN ('integer', 'real') "
        f"THEN json_extract(c.metadata, '{json_path}') END"
    )
    return f"ORDER BY {metric_expr} DESC NULLS LAST, c.published_date DESC, c.published_at DESC, c.id DESC"


def _build_source_where(
    filters: SearchFilters,
    *,
    apply_source_type_filter: bool,
) -> tuple[list[str], list[Any]]:
    """Build SQL WHERE clauses for source_type, media, twitter_user, telegram_channel, category, date, summary."""
    where_clauses: list[str] = []
    params: list[Any] = []

    media_list = _parse_filter_csv(filters.media, lower=True)
    twitter_list = _parse_filter_csv(filters.twitter_user, lower=True, strip_at=True)
    telegram_list = _parse_filter_csv(filters.telegram_channel, lower=True, strip_at=True)
    category_list = _parse_filter_csv(filters.category, lower=False)

    if apply_source_type_filter:
        target_types = _resolve_target_types(filters)
    else:
        # For cross-tab facet counts, evaluate all 3 types while keeping each type's own sub-filters.
        target_types = list(_VALID_SOURCE_TYPES)

    if len(target_types) == len(_VALID_SOURCE_TYPES) and not (
        media_list or twitter_list or telegram_list or category_list
    ):
        pass  # No source filter needed
    else:
        branches: list[str] = []
        branch_params: list[Any] = []
        for st in target_types:
            sql, p = _build_type_branch(
                st,
                media_list=media_list,
                twitter_list=twitter_list,
                telegram_list=telegram_list,
                category_list=category_list,
            )
            branches.append(sql)
            branch_params.extend(p)
        where_clauses.append("(" + " OR ".join(branches) + ")")
        params.extend(branch_params)

    if filters.date_from:
        where_clauses.append("c.published_date >= ?")
        params.append(filters.date_from)
    if filters.date_to:
        where_clauses.append("c.published_date <= ?")
        params.append(filters.date_to)
    if filters.has_summary:
        where_clauses.append("c.summary IS NOT NULL AND TRIM(c.summary) != ''")

    return where_clauses, params


_X_HAS_IMAGES_SQL = "(c.source_type <> 'twitter' OR c.image_urls <> '[]')"


def _build_search_where(filters: SearchFilters, *, apply_source_type_filter: bool) -> tuple[list[str], list[Any]]:
    """``_build_source_where`` plus the conditions only the keyword search applies."""
    where_clauses, params = _build_source_where(filters, apply_source_type_filter=apply_source_type_filter)
    if filters.has_images:
        where_clauses.append(_X_HAS_IMAGES_SQL)
    return where_clauses, params


@functools.lru_cache(maxsize=256)
def _whole_word_pattern(lower_term: str) -> re.Pattern[str]:
    """Regex twin of the whole-word token rule on lower-cased text: not preceded by a letter/digit of any script
    (a unicode61 token character), not followed by an ASCII letter."""
    return re.compile(r"(?<![^\W_])" + re.escape(lower_term) + r"(?![a-z])")


def _find_outside_excluded(low: str, term: str, forms: Sequence[str]) -> int:
    """First position of ``term`` in lower-cased ``low`` that is not inside one of the excluded ``forms``; a
    1-2 character (unicode61 prefix) term must also start a token. -1 when there is none."""
    token_start = len(term) < 3
    offsets = [(form, k) for form in forms for k in range(len(form)) if form.startswith(term, k)]
    pos = low.find(term)
    while pos != -1:
        # unicode61 token characters are letters/digits of any script ("_" separates tokens, as in "실적_애플").
        if not (token_start and pos > 0 and low[pos - 1].isalnum()) and not any(
            pos >= k and low.startswith(form, pos - k) for form, k in offsets
        ):
            return pos
        pos = low.find(term, pos + 1)
    return -1


def extract_snippet(
    clean_content: str,
    *,
    original_text: str = "",
    summary: str | None = None,
    terms: tuple[str, ...] = (),
    window: int = 180,
    whole_word_terms: Collection[str] | None = None,
    exclusions: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Extract a contextual text excerpt centered around the first matching search term.

    Terms in ``whole_word_terms`` (default: the dictionary's whole-word terms) are located only as whole words,
    so an "Intel" snippet centres on "Intel" rather than on an earlier "intelligence". Terms in ``exclusions``
    (default: the dictionary's excluded forms) skip occurrences inside those forms ("애플" in "애플리케이션").
    """
    candidates = [clean_content or "", original_text or "", summary or ""]

    if terms:
        lower_terms = [t.lower() for t in terms if t]
        if whole_word_terms is None:
            whole = {lt for lt in lower_terms if DEFAULT_DICTIONARY.is_whole_word(lt)}
        else:
            whole = {t.lower() for t in whole_word_terms}
        patterns = {lt: _whole_word_pattern(lt) for lt in lower_terms if lt in whole}
        if exclusions is None:
            excluded = {lt: forms for lt in lower_terms if (forms := DEFAULT_DICTIONARY.exclusions_for(lt))}
        else:
            excluded = {t.lower(): tuple(f.lower() for f in forms) for t, forms in exclusions.items() if forms}
        for text in candidates:
            if not text:
                continue
            flat = re.sub(r"\s+", " ", text).strip()
            low = flat.lower()
            best_pos = -1
            best_len = 0
            for lt in lower_terms:
                pattern = patterns.get(lt)
                if lt in excluded and pattern is None:
                    pos = _find_outside_excluded(low, lt, excluded[lt])
                elif pattern is None:
                    pos = low.find(lt)
                else:
                    found = pattern.search(low)
                    pos = found.start() if found else -1
                if pos != -1 and (best_pos == -1 or pos < best_pos):
                    best_pos = pos
                    best_len = len(lt)
            if best_pos != -1:
                half = max((window - best_len) // 2, 40)
                start = max(best_pos - half, 0)
                end = min(best_pos + best_len + half, len(flat))
                # Snap cleanly to nearby whitespace when truncating.
                if start > 0:
                    sp = flat.find(" ", start, best_pos)
                    if sp != -1 and sp - start < 20:
                        start = sp + 1
                if end < len(flat):
                    sp = flat.rfind(" ", best_pos + best_len, end)
                    if sp != -1 and end - sp < 20:
                        end = sp
                prefix = "..." if start > 0 else ""
                suffix = "..." if end < len(flat) else ""
                return f"{prefix}{flat[start:end].strip()}{suffix}"

    primary = re.sub(r"\s+", " ", clean_content or summary or original_text or "").strip()
    if len(primary) <= window:
        return primary
    return primary[: window - 1].rstrip() + "…"


def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [str(x) for x in data]
    except ValueError:
        pass
    return []


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    return {}


_FileStat = tuple[int, int, int, int, int]
_DbFingerprint = tuple[str, _FileStat, _FileStat | None]


@dataclass(frozen=True)
class _CacheEntry:
    fingerprint: _DbFingerprint
    value: dict[str, Any]


def _stat_signature(path: str) -> tuple[_FileStat, int] | None:
    """Return ((dev, ino, size, mtime_ns, ctime_ns), mtime_ns) for path, or None if it is missing."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns), st.st_mtime_ns


def _query_totals(conn: sqlite3.Connection) -> dict[str, int]:
    """Per-source-type content counts (covering index scan) plus embedded vector count."""
    totals = {"all": 0, "news": 0, "twitter": 0, "telegram": 0, "embedded": 0}
    for row in conn.execute(
        "SELECT source_type, COUNT(*) AS cnt FROM contents GROUP BY source_type"
    ).fetchall():
        st = row["source_type"]
        cnt = int(row["cnt"])
        if st in totals:
            totals[st] = cnt
            totals["all"] += cnt
    totals["embedded"] = int(conn.execute("SELECT COUNT(*) FROM content_embeddings").fetchone()[0])
    return totals


def _query_last_synced_at(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT synced_at FROM sync_history ORDER BY id DESC LIMIT 1").fetchone()
    return row["synced_at"] if row else None


class SearchRepository:
    """Encapsulates all read queries against SQLite contents, dual FTS5, and sync stats.

    ``get_stats()`` / ``get_health()`` results are cached in memory and keyed by a filesystem
    fingerprint of the database file and its ``-wal`` sidecar, so any commit (from this process,
    the CLI, ``SyncService`` or tests) and any snapshot file replacement triggers a re-aggregation.
    """

    # Files modified within this window of the fingerprint capture are "racy": their mtime may
    # share a coarse timestamp tick with a later same-size write, so results are not cached.
    RACY_WINDOW_NS: ClassVar[int] = 2_000_000_000

    def __init__(
        self,
        settings: Settings | None = None,
        db_path: Path | str | None = None,
        *,
        cache_enabled: bool = True,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path if db_path is not None else self.settings.db_path
        self.cache_enabled = cache_enabled
        # None (the app): db_session() per call. A tool that must not touch the database file (e.g. the read-only
        # usage digest CLI) passes its own opener; it is called with no arguments and used as a context manager.
        self._session_factory = session_factory
        self._cache: dict[str, _CacheEntry] = {}
        self._cache_generation = 0
        self._cache_lock = threading.Lock()
        self._compute_locks = {"stats": threading.Lock(), "health": threading.Lock()}

    def _session(self) -> AbstractContextManager[sqlite3.Connection]:
        if self._session_factory is not None:
            return self._session_factory()
        return db_session(self.db_path, settings=self.settings)

    # ------------------------------------------------------------------------------------------
    # Change-detection cache
    # ------------------------------------------------------------------------------------------

    def invalidate_cache(self) -> None:
        """Drop cached stats/health so the next call re-aggregates (also discards in-flight results)."""
        with self._cache_lock:
            self._cache.clear()
            self._cache_generation += 1

    def _capture_fingerprint(self) -> tuple[_DbFingerprint | None, bool]:
        """Return (fingerprint, cacheable). fingerprint is None when the DB is not a regular file."""
        if not self.cache_enabled:
            return None, False
        raw = str(self.db_path)
        if raw == ":memory:" or raw.startswith("file:"):
            return None, False
        path = str(Path(raw).expanduser())
        now_ns = time.time_ns()
        main = _stat_signature(path)
        if main is None:
            return None, False
        wal = _stat_signature(path + "-wal")
        if wal is not None and wal[0][2] == 0:
            # An empty WAL holds no frames: same data as no WAL (readers create/remove it freely).
            wal = None
        newest_mtime = max(main[1], wal[1] if wal else main[1])
        cacheable = newest_mtime < now_ns - self.RACY_WINDOW_NS
        return (path, main[0], wal[0] if wal else None), cacheable

    def _cache_get(self, kind: str, fingerprint: _DbFingerprint | None) -> dict[str, Any] | None:
        if fingerprint is None:
            return None
        with self._cache_lock:
            entry = self._cache.get(kind)
        if entry is not None and entry.fingerprint == fingerprint:
            return entry.value
        return None

    def _cache_put(
        self,
        values: dict[str, dict[str, Any]],
        fingerprint: _DbFingerprint | None,
        cacheable: bool,
        generation: int,
    ) -> None:
        if fingerprint is None or not cacheable:
            return
        with self._cache_lock:
            if generation != self._cache_generation:
                return
            for kind, value in values.items():
                self._cache[kind] = _CacheEntry(fingerprint, value)

    def _health_payload(self, totals: dict[str, int], last_synced_at: str | None) -> dict[str, Any]:
        return {
            "status": "ok",
            "storage_mode": self.settings.storage_mode,
            "totals": dict(totals),
            "last_synced_at": last_synced_at,
        }

    def _cached_health(self, fingerprint: _DbFingerprint | None) -> dict[str, Any] | None:
        cached = self._cache_get("health", fingerprint)
        if cached is not None:
            return cached
        stats = self._cache_get("stats", fingerprint)
        if stats is not None:
            return self._health_payload(stats["totals"], stats["last_synced_at"])
        return None

    def search(self, filters: SearchFilters) -> dict[str, Any]:
        """Execute dual-FTS5 unified search with source filtering, facets, and pagination."""
        started = time.perf_counter()
        parsed = parse_search_query(filters.q, expand_synonyms=filters.expand_synonyms)
        with self._session() as conn:
            # Whole-word dictionary terms need the unicode61 vocabulary, so the plan is built on the connection.
            whole_word_exprs = (
                resolve_whole_word_exprs(conn, sorted(parsed.whole_word_terms)) if parsed.whole_word_terms else None
            )
            exclusion_exprs = resolve_exclusion_exprs(conn, parsed.exclusion_map) if parsed.exclusions else None
            mode, fts_expr, query_clauses, query_params = _classify_query_plan(
                parsed, whole_word_exprs, exclusion_exprs
            )

            is_telegram_only = _resolve_target_types(filters) == ["telegram"]
            default_sort: SortOption = "latest" if parsed.is_empty else "relevance"
            effective_sort: SortOption = filters.sort or default_sort
            if parsed.is_empty and effective_sort == "relevance":
                effective_sort = "latest"
            if effective_sort in _TELEGRAM_ENGAGEMENT_JSON_PATHS and not is_telegram_only:
                effective_sort = default_sort

            page = max(int(filters.page), 1)
            size = min(max(int(filters.size), 1), 100)
            offset = (page - 1) * size

            # CROSS JOIN keeps the FTS table as the outer loop: SQLite never reorders the tables of a CROSS JOIN. With a
            # plain JOIN and a single source type, the COUNT(*) below is planned with idx_contents_type_source_date as
            # the outer loop, which re-runs the MATCH once per row of that source type (seconds to over a minute).
            # The item query below got the same bad plan when filtered to exactly one source (media outlet, X account or
            # Telegram channel) plus a date range.
            if mode == "trigram":
                from_sql = "FROM contents_fts CROSS JOIN contents c ON c.id = contents_fts.rowid"
                # query_clauses: whole-word guards narrowing the substring MATCH (empty for most queries).
                base_query_where = ["contents_fts MATCH ?", *query_clauses]
                base_query_params: list[Any] = [fts_expr, *query_params]
                score_expr = "bm25(contents_fts, 10.0, 4.0, 1.5, 1.0)"
            elif mode == "unicode61":
                from_sql = "FROM contents_fts_word CROSS JOIN contents c ON c.id = contents_fts_word.rowid"
                # query_clauses: excluded-form guards narrowing the prefix MATCH (empty for most queries).
                base_query_where = ["contents_fts_word MATCH ?", *query_clauses]
                base_query_params = [fts_expr, *query_params]
                score_expr = "bm25(contents_fts_word, 10.0, 4.0, 1.5, 1.0)"
            else:
                from_sql = "FROM contents c"
                base_query_where = list(query_clauses)
                base_query_params = list(query_params)
                score_expr = None

            filter_where, filter_params = _build_search_where(filters, apply_source_type_filter=True)
            facet_where, facet_params = _build_search_where(filters, apply_source_type_filter=False)

            full_where = base_query_where + filter_where
            full_params = base_query_params + filter_params
            where_sql = ("WHERE " + " AND ".join(full_where)) if full_where else ""

            facet_full_where = base_query_where + facet_where
            facet_full_params = base_query_params + facet_params
            facet_where_sql = ("WHERE " + " AND ".join(facet_full_where)) if facet_full_where else ""

            # Build ORDER BY clause (engagement branches precede latest/parsed.is_empty so empty-q Telegram sorts hold)
            order_params: list[Any] = []
            if effective_sort in ("views", "forwards"):
                order_sql = _build_engagement_order_sql(effective_sort)
            elif effective_sort == "oldest":
                order_sql = "ORDER BY c.published_date ASC, c.published_at ASC, c.id ASC"
            elif effective_sort == "latest" or parsed.is_empty:
                order_sql = "ORDER BY c.published_date DESC, c.published_at DESC, c.id DESC"
            elif score_expr is not None:
                order_sql = f"ORDER BY {score_expr} ASC, c.published_date DESC, c.published_at DESC"
            else:
                # Mixed-mode relevance ranking: prioritize title match -> summary match -> newest date.
                title_hits: list[str] = []
                summary_hits: list[str] = []
                for term in parsed.expanded_terms[:6]:
                    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    pat = f"%{escaped}%"
                    title_hits.append("c.title LIKE ? ESCAPE '\\'")
                    order_params.append(pat)
                for term in parsed.expanded_terms[:6]:
                    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    pat = f"%{escaped}%"
                    summary_hits.append("COALESCE(c.summary, '') LIKE ? ESCAPE '\\'")
                    order_params.append(pat)
                title_case = f"CASE WHEN ({' OR '.join(title_hits)}) THEN 0 ELSE 1 END"
                summary_case = f"CASE WHEN ({' OR '.join(summary_hits)}) THEN 0 ELSE 1 END"
                order_sql = (
                    f"ORDER BY {title_case} ASC, {summary_case} ASC, c.published_date DESC, c.published_at DESC"
                )

            total = int(
                conn.execute(f"SELECT COUNT(*) {from_sql} {where_sql}", full_params).fetchone()[0]
            )

            # Compute cross-tab facet counts cleanly
            facet_rows = conn.execute(
                f"SELECT c.source_type, COUNT(*) AS cnt {from_sql} {facet_where_sql} GROUP BY c.source_type",
                facet_full_params,
            ).fetchall()
            facets = {"all": 0, "news": 0, "twitter": 0, "telegram": 0}
            for row in facet_rows:
                st = row["source_type"]
                cnt = int(row["cnt"])
                if st in facets:
                    facets[st] = cnt
                    facets["all"] += cnt

            item_rows = conn.execute(
                f"""
                SELECT
                    c.id, c.source_type, c.source, c.source_label, c.source_group,
                    c.categories, c.author, c.published_date, c.published_at,
                    c.title, c.url, c.summary, c.clean_content, c.original_text,
                    c.image_urls, c.metadata
                {from_sql}
                {where_sql}
                {order_sql}
                LIMIT ? OFFSET ?
                """,
                full_params + order_params + [size, offset],
            ).fetchall()

        items: list[dict[str, Any]] = []
        for row in item_rows:
            images = _parse_json_list(row["image_urls"])
            summary = row["summary"]
            items.append(
                {
                    "id": int(row["id"]),
                    "source_type": row["source_type"],
                    "source": row["source"],
                    "source_label": row["source_label"],
                    "source_group": row["source_group"],
                    "categories": _parse_json_list(row["categories"]),
                    "author": row["author"],
                    "published_date": row["published_date"],
                    "published_at": row["published_at"],
                    "title": row["title"],
                    "url": row["url"],
                    "snippet": extract_snippet(
                        row["clean_content"],
                        original_text=row["original_text"],
                        summary=summary,
                        terms=parsed.expanded_terms,
                        whole_word_terms=parsed.whole_word_terms,
                        exclusions=parsed.exclusion_map,
                    ),
                    "has_summary": bool(summary and summary.strip()),
                    "summary": summary,
                    "image_count": len(images),
                    "metadata": _parse_json_dict(row["metadata"]),
                }
            )

        total_pages = math.ceil(total / size) if total > 0 else 0
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return {
            "total": total,
            "facets": facets,
            "page": page,
            "size": size,
            "total_pages": total_pages,
            "query": {
                "q": parsed.raw_q,
                "expanded_terms": list(parsed.expanded_terms),
                "source_type": filters.source_type,
                "media": filters.media,
                "twitter_user": filters.twitter_user,
                "telegram_channel": filters.telegram_channel,
                "category": filters.category,
                "date_from": filters.date_from,
                "date_to": filters.date_to,
                "has_summary": filters.has_summary,
                "has_images": filters.has_images,
                "expand_synonyms": filters.expand_synonyms,
                "sort": effective_sort,
            },
            "elapsed_ms": elapsed_ms,
            "items": items,
        }

    def get_content_by_id(self, content_id: int) -> dict[str, Any] | None:
        """Fetch full detail for a single content item by ID."""
        with self._session() as conn:
            row = conn.execute(
                """
                SELECT
                    id, canonical_url, url, external_id, source_type, source, source_label,
                    source_group, categories, author, published_date, published_at,
                    title, summary, clean_content, original_text, image_urls, metadata,
                    collected_ymd, created_at, updated_at
                FROM contents
                WHERE id = ?
                """,
                (content_id,),
            ).fetchone()

        if row is None:
            return None

        summary = row["summary"]
        return {
            "id": int(row["id"]),
            "canonical_url": row["canonical_url"],
            "url": row["url"],
            "external_id": row["external_id"],
            "source_type": row["source_type"],
            "source": row["source"],
            "source_label": row["source_label"],
            "source_group": row["source_group"],
            "categories": _parse_json_list(row["categories"]),
            "author": row["author"],
            "published_date": row["published_date"],
            "published_at": row["published_at"],
            "title": row["title"],
            "has_summary": bool(summary and summary.strip()),
            "summary": summary,
            "clean_content": row["clean_content"],
            "original_text": row["original_text"],
            "image_urls": _parse_json_list(row["image_urls"]),
            "metadata": _parse_json_dict(row["metadata"]),
            "collected_ymd": row["collected_ymd"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_stats(self) -> dict[str, Any]:
        """Return aggregated counts per source type, media, Twitter user, Telegram channel, category, and date range.

        Served from the in-memory cache while the database files are unchanged.
        """
        fingerprint, _ = self._capture_fingerprint()
        cached = self._cache_get("stats", fingerprint)
        if cached is not None:
            return copy.deepcopy(cached)

        with self._compute_locks["stats"]:
            # Re-capture: another thread may have filled the cache, or the DB changed meanwhile.
            with self._cache_lock:
                generation = self._cache_generation
            fingerprint, cacheable = self._capture_fingerprint()
            cached = self._cache_get("stats", fingerprint)
            if cached is not None:
                return copy.deepcopy(cached)

            stats = self._query_stats()
            health = self._health_payload(stats["totals"], stats["last_synced_at"])
            self._cache_put({"stats": stats, "health": health}, fingerprint, cacheable, generation)
            return copy.deepcopy(stats)

    def _query_stats(self) -> dict[str, Any]:
        with self._session() as conn:
            totals = _query_totals(conn)

            news_sources = [
                {
                    "source": row["source"],
                    "label": row["source_label"],
                    "count": int(row["cnt"]),
                }
                for row in conn.execute(
                    """
                    SELECT source, source_label, COUNT(*) AS cnt
                    FROM contents
                    WHERE source_type = 'news'
                    GROUP BY source, source_label
                    ORDER BY cnt DESC, source ASC
                    """
                ).fetchall()
            ]

            twitter_users = [
                {
                    "source": row["source"],
                    "label": row["source_label"],
                    "group": row["source_group"],
                    "count": int(row["cnt"]),
                }
                for row in conn.execute(
                    """
                    SELECT source, source_label, source_group, COUNT(*) AS cnt
                    FROM contents
                    WHERE source_type = 'twitter'
                    GROUP BY source, source_label, source_group
                    ORDER BY cnt DESC, source ASC
                    """
                ).fetchall()
            ]

            telegram_channels = [
                {
                    "source": row["source"],
                    "label": row["source_label"],
                    "count": int(row["cnt"]),
                }
                for row in conn.execute(
                    """
                    SELECT source, source_label, COUNT(*) AS cnt
                    FROM contents
                    WHERE source_type = 'telegram'
                    GROUP BY source, source_label
                    ORDER BY cnt DESC, source ASC
                    """
                ).fetchall()
            ]

            categories = [
                {
                    "category": str(row["cat"]),
                    "count": int(row["cnt"]),
                }
                for row in conn.execute(
                    """
                    SELECT json_each.value AS cat, COUNT(*) AS cnt
                    FROM contents, json_each(contents.categories)
                    WHERE contents.source_type = 'news'
                    GROUP BY json_each.value
                    ORDER BY cnt DESC, cat ASC
                    """
                ).fetchall()
            ]

            date_row = conn.execute(
                "SELECT MIN(published_date) AS min_date, MAX(published_date) AS max_date FROM contents"
            ).fetchone()
            last_synced_at = _query_last_synced_at(conn)
            # I5-6: None without a floor, and with RETENTION_ENABLED=false (the floor is then not enforced).
            retention = state_summary(read_state(conn)) if self.settings.retention_enabled else None

        return {
            "totals": totals,
            "news_sources": news_sources,
            "twitter_users": twitter_users,
            "telegram_channels": telegram_channels,
            "categories": categories,
            "date_range": {
                "min_date": date_row["min_date"] if date_row else None,
                "max_date": date_row["max_date"] if date_row else None,
            },
            "last_synced_at": last_synced_at,
            "retention": retention,
        }

    def get_health(self) -> dict[str, Any]:
        """Return lightweight health & index status payload (totals + last sync only).

        Never runs the per-source / category aggregation of ``get_stats()``: it reuses a fresh
        cached stats result when available, otherwise runs three index-only queries.
        """
        fingerprint, _ = self._capture_fingerprint()
        cached = self._cached_health(fingerprint)
        if cached is not None:
            return copy.deepcopy(cached)

        with self._compute_locks["health"]:
            with self._cache_lock:
                generation = self._cache_generation
            fingerprint, cacheable = self._capture_fingerprint()
            cached = self._cached_health(fingerprint)
            if cached is not None:
                return copy.deepcopy(cached)

            with self._session() as conn:
                totals = _query_totals(conn)
                last_synced_at = _query_last_synced_at(conn)
            health = self._health_payload(totals, last_synced_at)
            self._cache_put({"health": health}, fingerprint, cacheable, generation)
            return copy.deepcopy(health)
