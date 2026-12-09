"""Korean/English tech keyword synonym dictionary and query tokenizer/expander.

The synonym groups live in ``synonyms.json`` next to this module (shipped inside the container image by
``COPY app ./app``). The file is loaded and validated once at import time; a missing or invalid file raises
:class:`SynonymDictionaryError` so the process fails fast at startup instead of silently serving degraded search.

Ticker handling (see ``doc/plans/DEV_PLAN_I1_4_SYNONYM_TICKER_DICT_20261209.md``):

* ``$TICKER`` terms (``$MU``, ``$ARM``) are always >= 3 characters, so they route to the trigram index, which keeps
  ``$`` and therefore matches only cashtag mentions. The unicode61 index drops ``$``, so a 2-character bare ticker
  (``MU``) would degrade into the prefix query ``mu*``; such ASCII terms are rejected by the validator.
* A bare ticker (``NVDA``) is listed only when it is precise as a substring in the real corpus. A query ``$NVDA``
  resolves to the group that lists the bare ``NVDA``, so a dictionary never lists both ``X`` and ``$X``.
* Expansion is symmetric inside a group, and bare ambiguous tickers (``MU``, ``ARM``) are simply not in any group:
  ``마이크론`` expands to ``$MU`` but never to ``MU``, and a query ``MU`` is left unexpanded.

Whole-word terms (format version 2, see ``doc/plans/DEV_PLAN_I1_4_SYNONYM_FALSE_POSITIVE_20261209.md``):

* The trigram index matches every ASCII term as a substring, so ``Intel`` also hit ``intelligence`` and ``AWS`` hit
  ``laws``. A group may list some of its plain ASCII alphanumeric terms under ``whole_word``; those match only where
  a unicode61 token starts with the term and the next character is not an ASCII letter (``Intel``, ``Intel's``,
  ``Intel의``, ``Intel18A`` match; ``intelligence`` does not). The search layer enforces it with the unicode61 index.
* It is a property of the term, so it applies whether or not synonym expansion is on. Words outside the dictionary
  keep plain substring matching.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SYNONYMS_PATH = Path(__file__).with_name("synonyms.json")

# Version of the bundled file. Version 1 documents (no "whole_word") are still accepted.
SUPPORTED_VERSION = 2
SUPPORTED_VERSIONS = (1, 2)
VALID_CATEGORIES = frozenset({"company", "product", "technology", "person"})
MAX_TERM_LENGTH = 64

_TOP_LEVEL_KEYS = frozenset({"version", "description", "groups"})
_GROUP_KEYS_BY_VERSION = {
    1: frozenset({"category", "terms", "note"}),
    2: frozenset({"category", "terms", "note", "whole_word"}),
}
# Whole-word terms must be a single unicode61 token (ASCII letters/digits) of >= 3 chars, so the trigram substring
# match stays a superset of the whole-word match and "$TICKER" terms can never be listed.
_WHOLE_WORD_TERM_RE = re.compile(r"[A-Za-z0-9]{3,}")

# Canonical dictionary ticker form: "$" + 2-6 uppercase ASCII letters (>= 3 chars -> trigram index).
_DICT_TICKER_RE = re.compile(r"\$[A-Z]{2,6}")
# Query-side cashtag form accepted for "$X" -> bare "X" group resolution (case-insensitive).
_QUERY_TICKER_RE = re.compile(r"\$[A-Za-z]{2,6}")
# Short (< 3 chars) terms are only safe as 2-syllable Korean words (unicode61 prefix query, e.g. "삼성*").
_SHORT_TERM_RE = re.compile(r"[가-힣]{2}")
_CONTROL_OR_TAB_RE = re.compile(r"[\x00-\x1f\x7f]")

# Tokenize preserving quoted phrases ("젠슨 황") or single whitespace-separated terms.
_QUERY_TOKEN_RE = re.compile(r'"([^"]+)"|(\S+)')


class SynonymDictionaryError(ValueError):
    """Raised when the synonym dictionary file is missing, unreadable, or fails validation."""


@dataclass(frozen=True)
class SynonymDictionary:
    """Validated synonym groups plus a case-insensitive term -> group lookup."""

    groups: tuple[tuple[str, ...], ...]
    lookup: Mapping[str, tuple[str, ...]]
    # Lower-cased terms that match only as a whole word (see module docstring).
    whole_word: frozenset[str] = frozenset()

    def group_for(self, token: str) -> tuple[str, ...] | None:
        """Return the synonym group for a query token, resolving ``$X`` to the group of bare ``X``."""
        key = token.strip().lower()
        group = self.lookup.get(key)
        if group is None and _QUERY_TICKER_RE.fullmatch(key):
            group = self.lookup.get(key[1:])
        return group

    def is_whole_word(self, term: str) -> bool:
        """True when ``term`` is a dictionary term that must match as a whole word (case-insensitive)."""
        return term.strip().lower() in self.whole_word

    @property
    def term_count(self) -> int:
        return sum(len(group) for group in self.groups)


def _validate_term(term: Any, where: str) -> str:
    if not isinstance(term, str):
        raise SynonymDictionaryError(f"{where}: term must be a string, got {type(term).__name__}")
    if not term or term != term.strip():
        raise SynonymDictionaryError(f"{where}: term {term!r} is empty or has leading/trailing whitespace")
    if len(term) > MAX_TERM_LENGTH:
        raise SynonymDictionaryError(f"{where}: term {term!r} is longer than {MAX_TERM_LENGTH} characters")
    if '"' in term or _CONTROL_OR_TAB_RE.search(term) or "  " in term:
        raise SynonymDictionaryError(f"{where}: term {term!r} contains a quote, control character, or double space")
    if term.startswith("$"):
        if not _DICT_TICKER_RE.fullmatch(term):
            raise SynonymDictionaryError(f"{where}: ticker {term!r} must look like '$ABC' (2-6 uppercase letters)")
    elif "$" in term:
        raise SynonymDictionaryError(f"{where}: '$' is only allowed as a ticker prefix, got {term!r}")
    elif len(term) < 3 and not _SHORT_TERM_RE.fullmatch(term):
        raise SynonymDictionaryError(
            f"{where}: term {term!r} is shorter than 3 characters; only 2-syllable Korean words are allowed "
            "(short ASCII terms become unicode61 prefix queries such as 'mu*')"
        )
    return term


def _validate_whole_word(raw: Any, group: tuple[str, ...], where: str) -> set[str]:
    """Validate a group's ``whole_word`` list and return its lower-cased terms."""
    if not isinstance(raw, list) or not raw:
        raise SynonymDictionaryError(f"{where}: 'whole_word' must be a non-empty list of terms")
    keys: set[str] = set()
    for term in raw:
        if not isinstance(term, str) or term not in group:
            raise SynonymDictionaryError(f"{where}: whole_word entry {term!r} must be one of the group's terms")
        if not _WHOLE_WORD_TERM_RE.fullmatch(term):
            raise SynonymDictionaryError(
                f"{where}: whole_word entry {term!r} must be ASCII letters/digits only (one unicode61 token)"
            )
        if term.lower() in keys:
            raise SynonymDictionaryError(f"{where}: duplicate whole_word entry {term!r}")
        keys.add(term.lower())
    return keys


def build_synonym_dictionary(data: Any, *, source: str = "<synonyms>") -> SynonymDictionary:
    """Validate a decoded synonym JSON document and build the lookup table."""
    if not isinstance(data, dict):
        raise SynonymDictionaryError(f"{source}: top level must be a JSON object")
    unknown = set(data) - _TOP_LEVEL_KEYS
    if unknown:
        raise SynonymDictionaryError(f"{source}: unknown top-level keys {sorted(unknown)}")
    version = data.get("version")
    # bool is an int subclass: reject true/false explicitly so "version": true is not read as version 1.
    if isinstance(version, bool) or version not in SUPPORTED_VERSIONS:
        raise SynonymDictionaryError(f"{source}: unsupported version {version!r}")
    group_keys = _GROUP_KEYS_BY_VERSION[version]
    raw_groups = data.get("groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise SynonymDictionaryError(f"{source}: 'groups' must be a non-empty list")

    groups: list[tuple[str, ...]] = []
    owner: dict[str, tuple[int, str]] = {}
    whole_word: set[str] = set()
    for index, raw_group in enumerate(raw_groups):
        where = f"{source}: groups[{index}]"
        if not isinstance(raw_group, dict):
            raise SynonymDictionaryError(f"{where}: group must be an object")
        unknown = set(raw_group) - group_keys
        if unknown:
            raise SynonymDictionaryError(f"{where}: unknown keys {sorted(unknown)} (format version {version})")
        if raw_group.get("category") not in VALID_CATEGORIES:
            raise SynonymDictionaryError(
                f"{where}: category must be one of {sorted(VALID_CATEGORIES)}, got {raw_group.get('category')!r}"
            )
        if "note" in raw_group and not isinstance(raw_group["note"], str):
            raise SynonymDictionaryError(f"{where}: note must be a string")
        terms = raw_group.get("terms")
        if not isinstance(terms, list) or len(terms) < 2:
            raise SynonymDictionaryError(f"{where}: 'terms' must be a list of at least 2 terms")

        group = tuple(_validate_term(term, where) for term in terms)
        for term in group:
            key = term.lower()
            if key in owner:
                other_index, other_term = owner[key]
                scope = "within the same group" if other_index == index else f"also in groups[{other_index}]"
                raise SynonymDictionaryError(f"{where}: duplicate term {term!r} ({scope} as {other_term!r})")
            owner[key] = (index, term)
        if "whole_word" in raw_group:
            whole_word.update(_validate_whole_word(raw_group["whole_word"], group, where))
        groups.append(group)

    # "$X" and bare "X" must not coexist: bare "X" already matches "$X" as a trigram substring and a query "$X"
    # resolves to the bare term's group, so both would be redundant (same group) or conflicting (two groups).
    for key, (index, term) in owner.items():
        if key.startswith("$") and key[1:] in owner:
            other_index, other_term = owner[key[1:]]
            raise SynonymDictionaryError(
                f"{source}: groups[{index}] ticker {term!r} conflicts with bare {other_term!r} in "
                f"groups[{other_index}]; keep only one form"
            )

    lookup = {key: groups[index] for key, (index, _term) in owner.items()}
    return SynonymDictionary(groups=tuple(groups), lookup=lookup, whole_word=frozenset(whole_word))


def load_synonym_dictionary(path: Path | str = SYNONYMS_PATH) -> SynonymDictionary:
    """Read, decode, and validate a synonym dictionary JSON file (raises SynonymDictionaryError)."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SynonymDictionaryError(f"cannot read synonym dictionary {file_path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SynonymDictionaryError(f"invalid JSON in synonym dictionary {file_path}: {exc}") from exc
    return build_synonym_dictionary(data, source=str(file_path))


# Fail fast at import (= process startup): a broken bundled file is a build defect that CI tests catch, and a
# Cloud Run revision that cannot start never receives traffic, so the previous revision keeps serving.
DEFAULT_DICTIONARY = load_synonym_dictionary()
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = DEFAULT_DICTIONARY.groups


@dataclass(frozen=True)
class ParsedQuery:
    """Structured query tokens and synonym-expanded OR groups."""

    raw_q: str
    tokens: tuple[str, ...]
    token_groups: tuple[tuple[str, ...], ...]
    expanded_terms: tuple[str, ...]
    # Lower-cased terms of token_groups that the dictionary marks whole-word (set even without expansion).
    whole_word_terms: frozenset[str] = frozenset()

    @property
    def is_empty(self) -> bool:
        return len(self.token_groups) == 0


def _dedup_case_preserving(terms: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for term in terms:
        cleaned = term.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def parse_search_query(
    raw_q: str | None,
    *,
    expand_synonyms: bool = True,
    dictionary: SynonymDictionary | None = None,
) -> ParsedQuery:
    """Parse raw search text into AND-ed token groups with optional bilingual synonym expansion."""
    cleaned_q = (raw_q or "").strip()
    if not cleaned_q:
        return ParsedQuery(raw_q="", tokens=(), token_groups=(), expanded_terms=())

    synonyms = dictionary if dictionary is not None else DEFAULT_DICTIONARY
    tokens: list[str] = []
    for match in _QUERY_TOKEN_RE.finditer(cleaned_q):
        token = (match.group(1) if match.group(1) is not None else match.group(2) or "").strip()
        if token:
            tokens.append(token)

    unique_tokens = _dedup_case_preserving(tokens)
    token_groups: list[tuple[str, ...]] = []
    all_expanded: list[str] = []

    for token in unique_tokens:
        group = synonyms.group_for(token) if expand_synonyms else None
        # Keep user's original token first followed by its synonyms.
        expanded = _dedup_case_preserving([token, *group]) if group is not None else [token]
        token_groups.append(tuple(expanded))
        all_expanded.extend(expanded)

    return ParsedQuery(
        raw_q=cleaned_q,
        tokens=tuple(unique_tokens),
        token_groups=tuple(token_groups),
        expanded_terms=tuple(_dedup_case_preserving(all_expanded)),
        whole_word_terms=frozenset(term.lower() for term in all_expanded if synonyms.is_whole_word(term)),
    )
