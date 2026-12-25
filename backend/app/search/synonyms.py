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

Excluded forms (format version 3, see ``doc/plans/DEV_PLAN_I1_FOLLOWUP_SEARCH_DICT_BOUNDARY_20261209.md``):

* A 2-syllable Korean term is a unicode61 prefix query, so ``애플`` also hit ``애플리케이션`` and ``인텔`` hit
  ``인텔리전스``. A group may list longer words under ``exclude``; an occurrence of a term that is the start of one of
  those words does not count. For a 2-syllable Korean term the entry must start with the term and is matched against
  index tokens (``애플리`` drops ``애플리케이션``, ``애플리케이션을``; ``애플의``, ``애플워치`` still match).
* For a trigram term (>= 3 characters, one word, not whole-word) the entry must contain the term (``DRAMA`` and
  ``FedRAMP`` for ``DRAM``). Trigram matching has no word boundaries, so a document with an excluded form still
  matches when it also has a unicode61 token that starts with the term and not with an excluded form.
* Like ``whole_word`` it is a property of the term and applies whether or not synonym expansion is on.

Input aliases (format version 4, see ``doc/plans/DEV_PLAN_I1_4_ANTHROPIC_ALIASES_TICKER_20261216.md``):

* A group may list ``input_aliases``: words that reach the group when typed but are not group terms, so they never
  join the expansion of another query and never change its matching or BM25 ranking (``앤스로픽`` expands exactly as
  without aliases). Rare spellings (``엔쓰로픽``) and bare tickers that are ambiguous as a substring (``ANT``) go here.
* A non-ASCII alias is searched as typed plus the group: ``엔쓰로픽`` -> ``엔쓰로픽``, ``앤스로픽``, ...
* An ASCII alias must be a bare ticker ``X`` whose cashtag ``$X`` is a term of the group; a query ``X`` is read as
  ``$X``, so the bare ``X`` is never searched (``ANT`` would hit ``important``/``Quantum`` as a substring).
* Aliases apply only with synonym expansion on, and must not collide with any term or other alias.
"""

from __future__ import annotations

import re
import json
from typing import Any
from pathlib import Path
from dataclasses import field, dataclass
from collections.abc import Mapping

SYNONYMS_PATH = Path(__file__).with_name("synonyms.json")

# Version of the bundled file. Version 1 (no "whole_word"), version 2 (no "exclude") and version 3 (no "input_aliases")
# documents are still accepted.
SUPPORTED_VERSION = 4
SUPPORTED_VERSIONS = (1, 2, 3, 4)
VALID_CATEGORIES = frozenset({"company", "product", "technology", "person"})
MAX_TERM_LENGTH = 64

_TOP_LEVEL_KEYS = frozenset({"version", "description", "groups"})
_GROUP_KEYS_BY_VERSION = {
    1: frozenset({"category", "terms", "note"}),
    2: frozenset({"category", "terms", "note", "whole_word"}),
    3: frozenset({"category", "terms", "note", "whole_word", "exclude"}),
    4: frozenset({"category", "terms", "note", "whole_word", "exclude", "input_aliases"}),
}
# Whole-word terms must be a single unicode61 token (ASCII letters/digits) of >= 3 chars, so the trigram substring
# match stays a superset of the whole-word match and "$TICKER" terms can never be listed.
_WHOLE_WORD_TERM_RE = re.compile(r"[A-Za-z0-9]{3,}")
# Excluded forms and the trigram terms that may carry them: one unicode61 token (letters/digits of any script), with
# an optional leading "$" for cashtags (dropped by unicode61, kept by trigram).
_EXCLUDE_FORM_RE = re.compile(r"\$?[^\W_]+")

# Canonical dictionary ticker form: "$" + 2-6 uppercase ASCII letters (>= 3 chars -> trigram index).
_DICT_TICKER_RE = re.compile(r"\$[A-Z]{2,6}")
# Query-side cashtag form accepted for "$X" -> bare "X" group resolution (case-insensitive).
_QUERY_TICKER_RE = re.compile(r"\$[A-Za-z]{2,6}")
# Short (< 3 chars) terms are only safe as 2-syllable Korean words (unicode61 prefix query, e.g. "삼성*").
_SHORT_TERM_RE = re.compile(r"[가-힣]{2}")
# An all-ASCII input alias must be a bare ticker (its cashtag "$X" must be a term of the group).
_ASCII_ALIAS_RE = re.compile(r"[\x00-\x7f]+")
_BARE_TICKER_ALIAS_RE = re.compile(r"[A-Za-z]{2,6}")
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
    # Lower-cased term -> lower-cased longer words whose occurrences of the term do not count (see module docstring).
    exclusions: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Lower-cased input alias -> (cashtag term to search instead, or None to search the typed word; its group).
    aliases: Mapping[str, tuple[str | None, tuple[str, ...]]] = field(default_factory=dict)
    # Lower-cased term or input alias -> (index of its group in ``groups``, the group's category).
    entities: Mapping[str, tuple[int, str]] = field(default_factory=dict)

    def group_for(self, token: str) -> tuple[str, ...] | None:
        """Return the synonym group for a query token, resolving ``$X`` to the group of bare ``X``."""
        key = token.strip().lower()
        group = self.lookup.get(key)
        if group is None and _QUERY_TICKER_RE.fullmatch(key):
            group = self.lookup.get(key[1:])
        return group

    def alias_for(self, token: str) -> tuple[str, tuple[str, ...]] | None:
        """(term to search for the typed token, its group) when ``token`` is an input alias, else None."""
        entry = self.aliases.get(token.strip().lower())
        if entry is None:
            return None
        rewrite, group = entry
        return (rewrite if rewrite is not None else token.strip()), group

    def entity_for(self, token: str) -> tuple[int, str] | None:
        """(group index, category) of a term or input alias, resolving ``$X`` like :meth:`group_for`."""
        key = token.strip().lower()
        entity = self.entities.get(key)
        if entity is None and _QUERY_TICKER_RE.fullmatch(key):
            entity = self.entities.get(key[1:])
        return entity

    def is_whole_word(self, term: str) -> bool:
        """True when ``term`` is a dictionary term that must match as a whole word (case-insensitive)."""
        return term.strip().lower() in self.whole_word

    def exclusions_for(self, term: str) -> tuple[str, ...]:
        """Lower-cased excluded forms of a dictionary term (empty for other terms; case-insensitive)."""
        return self.exclusions.get(term.strip().lower(), ())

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


def _validate_exclude(raw: Any, group: tuple[str, ...], whole_word: set[str], where: str) -> dict[str, list[str]]:
    """Validate a group's ``exclude`` list and return {lower-cased term: [lower-cased forms]}."""
    if not isinstance(raw, list) or not raw:
        raise SynonymDictionaryError(f"{where}: 'exclude' must be a non-empty list of words")
    group_keys = {term.lower() for term in group}
    result: dict[str, list[str]] = {}
    seen: set[str] = set()
    for form in raw:
        if not isinstance(form, str) or not _EXCLUDE_FORM_RE.fullmatch(form):
            raise SynonymDictionaryError(
                f"{where}: exclude entry {form!r} must be one word of letters/digits (optionally starting with '$')"
            )
        key = form.lower()
        if key in seen:
            raise SynonymDictionaryError(f"{where}: duplicate exclude entry {form!r}")
        if key in group_keys:
            raise SynonymDictionaryError(f"{where}: exclude entry {form!r} is itself a term of the group")
        seen.add(key)
        owners = []
        for term in group:
            low = term.lower()
            if len(key) <= len(low):
                continue
            if _SHORT_TERM_RE.fullmatch(term):
                # unicode61 prefix query: only tokens that start with the term are matched at all.
                if key.startswith(low):
                    owners.append(low)
            elif low not in whole_word and _EXCLUDE_FORM_RE.fullmatch(term) and low in key:
                owners.append(low)
        if not owners:
            raise SynonymDictionaryError(
                f"{where}: exclude entry {form!r} must start with a 2-syllable Korean term of the group or contain "
                "a one-word trigram term of the group that is not whole_word"
            )
        for owner in owners:
            result.setdefault(owner, []).append(key)
    return result


def _validate_input_aliases(raw: Any, group: tuple[str, ...], where: str) -> list[tuple[str, str | None]]:
    """Validate a group's ``input_aliases`` and return [(lower-cased alias, cashtag term or None)]."""
    if not isinstance(raw, list) or not raw:
        raise SynonymDictionaryError(f"{where}: 'input_aliases' must be a non-empty list of words")
    result: list[tuple[str, str | None]] = []
    for alias in raw:
        if isinstance(alias, str) and alias.startswith("$"):
            raise SynonymDictionaryError(
                f"{where}: input alias {alias!r} must be a bare ticker or a word; a query '$X' already reaches "
                "the group of '$X' or bare 'X'"
            )
        if isinstance(alias, str) and _ASCII_ALIAS_RE.fullmatch(alias):
            cashtag = "$" + alias.upper()
            if not _BARE_TICKER_ALIAS_RE.fullmatch(alias) or cashtag not in group:
                raise SynonymDictionaryError(
                    f"{where}: ASCII input alias {alias!r} must be a bare ticker whose cashtag {cashtag!r} is a term "
                    "of the group"
                )
            result.append((alias.lower(), cashtag))
            continue
        # Searched as typed, so it must be a valid (non-ticker) term.
        result.append((_validate_term(alias, f"{where}: input_aliases").lower(), None))
    return result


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
    exclusions: dict[str, tuple[str, ...]] = {}
    raw_aliases: list[tuple[int, str, str | None]] = []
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
        group_whole_word: set[str] = set()
        if "whole_word" in raw_group:
            group_whole_word = _validate_whole_word(raw_group["whole_word"], group, where)
            whole_word.update(group_whole_word)
        if "exclude" in raw_group:
            for term, forms in _validate_exclude(raw_group["exclude"], group, group_whole_word, where).items():
                exclusions[term] = tuple(forms)
        if "input_aliases" in raw_group:
            for alias, rewrite in _validate_input_aliases(raw_group["input_aliases"], group, where):
                raw_aliases.append((index, alias, rewrite))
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

    # Aliases are checked after every group is known: an alias must not shadow a term or another alias anywhere.
    aliases: dict[str, tuple[str | None, tuple[str, ...]]] = {}
    alias_owner: dict[str, int] = {}
    for index, alias, rewrite in raw_aliases:
        where = f"{source}: groups[{index}]"
        if alias in owner:
            other_index, other_term = owner[alias]
            raise SynonymDictionaryError(
                f"{where}: input alias {alias!r} is already a term of groups[{other_index}] ({other_term!r})"
            )
        if alias in alias_owner:
            raise SynonymDictionaryError(
                f"{where}: duplicate input alias {alias!r} (also in groups[{alias_owner[alias]}])"
            )
        alias_owner[alias] = index
        aliases[alias] = (rewrite, groups[index])

    lookup = {key: groups[index] for key, (index, _term) in owner.items()}
    entities = {key: (index, raw_groups[index]["category"]) for key, (index, _term) in owner.items()}
    entities.update((alias, (index, raw_groups[index]["category"])) for index, alias, _rewrite in raw_aliases)
    return SynonymDictionary(
        groups=tuple(groups),
        lookup=lookup,
        whole_word=frozenset(whole_word),
        exclusions=exclusions,
        aliases=aliases,
        entities=entities,
    )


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
    # (lower-cased term, lower-cased excluded forms) for terms of token_groups with dictionary exclusions.
    exclusions: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def exclusion_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.exclusions)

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
        search_token = token
        if group is None and expand_synonyms and (alias := synonyms.alias_for(token)) is not None:
            # Input alias: reaches the group; a bare ticker alias is searched as its cashtag ("ANT" -> "$ANT").
            search_token, group = alias
        # Keep user's original token first followed by its synonyms.
        expanded = _dedup_case_preserving([search_token, *group]) if group is not None else [token]
        token_groups.append(tuple(expanded))
        all_expanded.extend(expanded)

    return ParsedQuery(
        raw_q=cleaned_q,
        tokens=tuple(unique_tokens),
        token_groups=tuple(token_groups),
        expanded_terms=tuple(_dedup_case_preserving(all_expanded)),
        whole_word_terms=frozenset(term.lower() for term in all_expanded if synonyms.is_whole_word(term)),
        exclusions=tuple(
            (key, forms)
            for key in dict.fromkeys(term.lower() for term in all_expanded)
            if (forms := synonyms.exclusions_for(key))
        ),
    )
