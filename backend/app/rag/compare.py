"""RAG subject comparison (F1-2): pure helpers, no DB access and no model calls.

A question such as "엔비디아 블랙웰 vs 구글 TPU 성능 비교" is detected by rules, in this order: an explicit connector
token (vs / versus / 대), "A와 B … 비교", and two or three dictionary terms of one category next to a comparison word.
Detection yields the compared sides and, per side, a search text made of the side plus the topic words shared by all
sides. A question that does not qualify gets the reason instead, and is answered like any other question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.retriever import (
    _MONTH_RE,
    _QUARTER_EN_RE,
    _QUARTER_KO_RE,
    _KOREAN_STOPWORDS,
    _ENGLISH_STOPWORDS,
    strip_time_phrases,
    extract_rag_keywords,
)
from app.search.synonyms import DEFAULT_DICTIONARY, SynonymDictionary

COMPARE_MAX_SIDES = 3
COMPARE_MAX_SIDE_TOKENS = 3
COMPARE_MAX_SIDE_CHARS = 40

_SPLIT_RE = re.compile(r"[\s,·:;()\[\]{}<>「」『』\"'“”‘’?!]+")
_CONNECTORS = frozenset({"vs", "vs.", "versus", "대"})
# Comparison cue anywhere in the question (connector tokens are found separately).
_CUE_RE = re.compile(r"비교|차이|(?<![A-Za-z])(?:vs\.?|versus)(?![A-Za-z])", re.IGNORECASE)
# Words that ask for the comparison itself: never part of a side or of the shared topic text.
_FILLERS = frozenset(
    {
        "비교", "비교해", "비교해줘", "비교해주세요", "비교분석", "비교하면", "비교표", "차이", "차이점", "차이는", "차이를",
        "분석", "분석해줘", "정리", "정리해줘", "정리해", "알려줘", "알려주세요", "설명해줘", "해줘", "해주세요", "줘",
        "어때", "어떤가", "중", "누가", "어디가", "뭐가", "무엇이", "더", "각각", "간", "및",
    }
)
_FILLER_PARTICLES = ("를", "을", "은", "는", "만", "도")
_PARTICLES = ("에서의", "으로", "에서", "이랑", "하고", "와", "과", "랑", "의", "은", "는", "이", "가", "을", "를", "간", "도")
_JOIN_PARTICLES = ("이랑", "하고", "와", "과", "랑")
_ENTITY_CHARS_RE = re.compile(r"[A-Za-z0-9]")
# Period wording on the sides ("지난달 … vs 이번 주 …") means the user compares publication periods, which the subject
# rules cannot do. Generic recency words ("최근", "현황") and bare years ("2027년") are not period wording.
_PERIOD_WORD_RE = re.compile(
    r"지난\s*(?:주|달|해|분기)|이번\s*(?:주|달|분기)|금주|금월|전월|전주|작년|올해|내년|전년|어제|오늘|"
    r"상반기|하반기|\d+\s*(?:일|주|개월|달|년)\s*전|(?:this|last|past)\s+(?:week|month|quarter|year)|yesterday|today",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Detection:
    """Outcome of :func:`detect_comparison`; the texts are filled only when ``applied``."""

    applied: bool
    reason: str  # the rule that fired (vs_connector | join_particle | dictionary), or why none applied
    sides: tuple[str, ...] = ()
    shared: str = ""
    side_texts: tuple[str, ...] = ()  # search text per side: "{side} {shared}"


def strip_particle(token: str, dictionary: SynonymDictionary) -> str:
    """Token without a trailing Korean particle when the remainder is a dictionary term or has Latin/digits."""
    if dictionary.entity_for(token) is not None:
        return token
    for suffix in _PARTICLES:
        if token.endswith(suffix) and len(token) > len(suffix):
            base = token[: -len(suffix)]
            if _entity_like(base, dictionary):
                return base
    return token


def has_period_expression(text: str) -> bool:
    return bool(
        _PERIOD_WORD_RE.search(text)
        or _MONTH_RE.search(text)
        or _QUARTER_KO_RE.search(text)
        or _QUARTER_EN_RE.search(text)
    )


def _entity_like(token: str, dictionary: SynonymDictionary) -> bool:
    return dictionary.entity_for(token) is not None or bool(_ENTITY_CHARS_RE.search(token))


def _is_filler(token: str) -> bool:
    low = token.lower()
    if low in _FILLERS:
        return True
    return any(low.endswith(suffix) and low[: -len(suffix)] in _FILLERS for suffix in _FILLER_PARTICLES)


def _is_stopword(token: str) -> bool:
    """Retriever stopwords ("최근", "전망", "현황", ...) never belong to a side; they stay in the shared text."""
    low = token.lower()
    return low in _KOREAN_STOPWORDS or low in _ENGLISH_STOPWORDS


def _is_connector_at(tokens: list[str], i: int, dictionary: SynonymDictionary) -> bool:
    """`대` also counts units ("TC본더 30 대 수주"): it joins two sides only between two entity-like tokens."""
    if tokens[i] != "대":
        return True
    if i == 0 or i == len(tokens) - 1:
        return False
    before, after = strip_particle(tokens[i - 1], dictionary), strip_particle(tokens[i + 1], dictionary)
    return not before[0].isdigit() and _entity_like(before, dictionary) and _entity_like(after, dictionary)


def _finish(rule: str, sides: list[str], shared_tokens: list[str], dictionary: SynonymDictionary) -> Detection:
    """Checks common to all rules, then the shared text and the search text of each side."""
    sides = [side.strip() for side in sides]
    if any(not side for side in sides):
        return Detection(False, "empty_side")
    if any(len(side) > COMPARE_MAX_SIDE_CHARS for side in sides):
        return Detection(False, "side_too_long")
    keys: list[tuple[str, int | str]] = []
    for side in sides:
        entity = dictionary.entity_for(side)
        keys.append(("group", entity[0]) if entity is not None else ("text", side.lower()))
    if len(set(keys)) != len(keys):
        return Detection(False, "same_side")
    if any(has_period_expression(side) for side in sides):
        return Detection(False, "time_expression")
    seen: set[str] = set()
    kept: list[str] = []
    for token in shared_tokens:
        low = token.lower()
        if _is_filler(token) or low in _CONNECTORS or low in seen:
            continue
        seen.add(low)
        kept.append(token)
    shared = " ".join(kept)
    side_texts = tuple(f"{side} {shared}".strip() for side in sides)
    for text in side_texts:
        core, _ = extract_rag_keywords(strip_time_phrases(text))
        if not core:
            return Detection(False, "no_keywords")
    return Detection(True, rule, tuple(sides), shared, side_texts)


def detect_comparison(question: str, *, dictionary: SynonymDictionary | None = None) -> Detection:
    """Rule-based subject comparison detection (``dictionary`` defaults to the bundled synonym dictionary)."""
    if dictionary is None:
        dictionary = DEFAULT_DICTIONARY
    text = (question or "").strip()
    tokens = [tok for tok in _SPLIT_RE.split(text) if tok]
    # Rule 1: explicit connector tokens (vs / versus / 대); a connector is itself a cue.
    cuts = [
        i for i, tok in enumerate(tokens) if tok.lower() in _CONNECTORS and _is_connector_at(tokens, i, dictionary)
    ]
    if not text or not (cuts or _CUE_RE.search(text)):
        return Detection(False, "no_cue")
    if len(tokens) < 2:
        return Detection(False, "not_detected")

    if cuts:
        if len(cuts) > COMPARE_MAX_SIDES - 1:
            return Detection(False, "too_many_sides")
        raw_parts: list[list[str]] = []
        start = 0
        for cut in [*cuts, len(tokens)]:
            raw_parts.append(tokens[start:cut])
            start = cut + 1
        parts: list[list[str]] = []  # side candidates: no fillers, no stopwords
        shared: list[str] = []
        for raw_part in raw_parts:
            words = [strip_particle(tok, dictionary) for tok in raw_part if not _is_filler(tok)]
            parts.append([tok for tok in words if not _is_stopword(tok)])
            shared.extend(tok for tok in words if _is_stopword(tok))
        # Period wording on two or more sides of the connector ("지난달 … vs 이번 주 …") = a period comparison.
        if sum(has_period_expression(" ".join(raw_part)) for raw_part in raw_parts) >= 2:
            return Detection(False, "time_expression")
        if any(not part for part in parts):
            return Detection(False, "empty_side")
        first, *middle, last = parts
        if any(len(part) > COMPARE_MAX_SIDE_TOKENS for part in middle):
            return Detection(False, "side_too_long")
        n = min(COMPARE_MAX_SIDE_TOKENS, *(len(part) for part in parts))
        first_side, prefix = first[-n:], first[:-n]
        last_side, suffix_tokens = last[:n], last[n:]
        if n == 1 and len(first) > 1:
            # "삼성전자 파운드리 vs TSMC": the side is the token of the same dictionary category as the other side.
            other = dictionary.entity_for(last_side[0])
            if other is not None:
                same = [
                    i
                    for i, tok in enumerate(first)
                    if (entity := dictionary.entity_for(tok)) is not None and entity[1] == other[1]
                ]
                if len(same) == 1 and same[0] != len(first) - 1:
                    first_side = [first[same[0]]]
                    prefix = [tok for i, tok in enumerate(first) if i != same[0]]
        sides = [" ".join(side) for side in (first_side, *middle, last_side)]
        # Stopwords first ("최근"), then the non-side tokens around the sides in reading order.
        return _finish("vs_connector", sides, [*shared, *prefix, *suffix_tokens], dictionary)

    # Rule 2: "A와 B(의) ... 비교|차이" with entity-like A and B.
    for i, tok in enumerate(tokens[:-1]):
        for suffix in _JOIN_PARTICLES:
            if tok.endswith(suffix) and len(tok) > len(suffix):
                a = tok[: -len(suffix)]
                b = strip_particle(tokens[i + 1], dictionary)
                if (
                    _entity_like(a, dictionary)
                    and _entity_like(b, dictionary)
                    and not _is_filler(b)
                    and not _is_stopword(b)
                ):
                    rest = [strip_particle(t, dictionary) for j, t in enumerate(tokens) if j not in (i, i + 1)]
                    return _finish("join_particle", [a, b], rest, dictionary)
                break

    # Rule 3: two or three dictionary entities of one category + a cue ("삼성전자 SK하이닉스 HBM4 경쟁력 비교").
    stripped = [strip_particle(tok, dictionary) for tok in tokens]
    by_category: dict[str, dict[int, int]] = {}  # category -> group index -> first position
    for position, tok in enumerate(stripped):
        entity = dictionary.entity_for(tok)
        if entity is not None:
            by_category.setdefault(entity[1], {}).setdefault(entity[0], position)
    multi = [groups for groups in by_category.values() if len(groups) >= 2]
    if len(multi) > 1:
        return Detection(False, "ambiguous_categories")
    if not multi:
        return Detection(False, "not_detected")
    positions = sorted(multi[0].values())
    if len(positions) > COMPARE_MAX_SIDES:
        return Detection(False, "too_many_sides")
    rest = [tok for position, tok in enumerate(stripped) if position not in positions]
    return _finish("dictionary", [stripped[position] for position in positions], rest, dictionary)
