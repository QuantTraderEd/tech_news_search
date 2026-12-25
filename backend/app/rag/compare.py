"""RAG subject comparison (F1-2): pure helpers, no DB access and no model calls.

A question such as "엔비디아 블랙웰 vs 구글 TPU 성능 비교" is detected by rules, in this order: an explicit connector
token (vs / versus / 대), "A와 B(와 C) … 비교", and two or three dictionary terms of one category next to a comparison
word. Detection yields the compared sides and, per side, a search text made of the side plus the topic words shared by
all sides. A question that does not qualify gets the reason instead, and is answered like any other question.

An applied comparison is searched once per group: one group per side, then a joint group that uses the whole question.
This module also holds that plan, the round-robin merge of the groups' result lists, the comparison prompt and the
``comparison`` echo of the response.
"""

from __future__ import annotations

import re
from typing import Any
from dataclasses import dataclass
from collections.abc import Sequence

from app.rag.excerpt import EXCERPT_NOTE, KeywordMatcher
from app.rag.followup import RenderBlock
from app.rag.retriever import (
    _MONTH_RE,
    _QUARTER_EN_RE,
    _QUARTER_KO_RE,
    _KOREAN_STOPWORDS,
    _ENGLISH_STOPWORDS,
    RetrievedDoc,
    strip_time_phrases,
    extract_rag_keywords,
)
from app.search.synonyms import DEFAULT_DICTIONARY, SynonymDictionary

COMPARE_MAX_SIDES = 3
COMPARE_MAX_SIDE_TOKENS = 3
COMPARE_MAX_SIDE_CHARS = 40

KIND_SUBJECT = "subject"
JOINT_KEY = "joint"
JOINT_NAME = "공통"
GROUP_KEYS = ("A", "B", "C")

_TOKEN_RE = re.compile(r"[^\s,·:;()\[\]{}<>「」『』\"'“”‘’?!]+")
_LIST_SEPARATOR_RE = re.compile(r"\s*[,·]\s*")  # the whole text between two tokens of a list ("B, C")
_CONNECTORS = frozenset({"vs", "vs.", "versus", "대"})
# Comparison cue anywhere in the question (connector tokens are found separately).
_CUE_RE = re.compile(r"비교|차이|(?<![A-Za-z])(?:vs\.?|versus)(?![A-Za-z])", re.IGNORECASE)
# Words that ask for the comparison itself: never part of a side or of the shared topic text.
_FILLERS = frozenset(
    {
        "비교", "비교해", "비교해줘", "비교해주세요", "비교분석", "비교하면", "비교표", "차이", "차이점", "차이는", "차이를",
        "분석", "분석해줘", "정리", "정리해줘", "정리해", "알려줘", "알려주세요", "설명해줘", "해줘", "해주세요", "줘",
        "어때", "어떤가", "중", "누가", "어디가", "뭐가", "무엇이", "더", "각각", "간", "및",
        "주세요", "줄래", "부탁해", "뭐야", "뭔가요", "비교해서", "비교하고", "비교한", "차이가",
    }
)
_FILLER_PARTICLES = ("를", "을", "은", "는", "만", "도")
_PARTICLES = ("에서의", "으로", "에서", "이랑", "하고", "와", "과", "랑", "의", "은", "는", "이", "가", "을", "를", "간", "도")
_JOIN_PARTICLES = ("이랑", "하고", "와", "과", "랑")
_ENTITY_CHARS_RE = re.compile(r"[A-Za-z0-9]")
# A quantity before the counter `대`: a number, also after a sign or a quantity prefix ("30", "$30", "약30"). Other
# leading letters make it a name ("B200", "제미나이3").
_QUANTITY_RE = re.compile(r"(?:[$₩€¥+\-~]|약|총|최대|최소|각|연)*\d")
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
    return not _QUANTITY_RE.match(before) and _entity_like(before, dictionary) and _entity_like(after, dictionary)


def _join_base(token: str, dictionary: SynonymDictionary) -> str | None:
    """Entity-like token without its join particle ("SK하이닉스와" -> "SK하이닉스"); None for any other token."""
    for suffix in _JOIN_PARTICLES:
        if token.endswith(suffix) and len(token) > len(suffix):
            base = token[: -len(suffix)]
            return base if _entity_like(base, dictionary) else None
    return None


def _tokenize(text: str) -> tuple[list[str], set[int]]:
    """Tokens of the question, and the positions of those that a list separator joins to the token before."""
    tokens: list[str] = []
    listed: set[int] = set()
    end = 0
    for match in _TOKEN_RE.finditer(text):
        if _LIST_SEPARATOR_RE.fullmatch(text, end, match.start()):
            listed.add(len(tokens))
        tokens.append(match.group())
        end = match.end()
    return tokens, listed


def _joined_sides(tokens: list[str], listed: set[int], dictionary: SynonymDictionary) -> tuple[int, list[str]]:
    """First run of adjacent sides: "A와 B", continued by particles or list separators ("A와 B와 C", "A와 B, C").

    Returns the position of its first token and the sides. A dictionary term further on is the topic, not a side
    ("SK하이닉스와 마이크론의 엔비디아 HBM 공급 비중").
    """
    for start, token in enumerate(tokens):
        first = _join_base(token, dictionary)
        if first is None:
            continue
        sides = [first]
        for position in range(start + 1, len(tokens)):
            side = strip_particle(tokens[position], dictionary)
            if not _entity_like(side, dictionary) or _is_filler(side) or _is_stopword(side):
                break
            sides.append(side)
            if _join_base(tokens[position], dictionary) != side and position + 1 not in listed:
                break
        if len(sides) > 1:
            return start, sides
    return 0, []


def _mixes_categories(sides: list[str], dictionary: SynonymDictionary) -> bool:
    """True when the dictionary terms among the sides belong to different categories ("삼성전자와 HBM")."""
    entities = [dictionary.entity_for(side) for side in sides]
    return len({entity[1] for entity in entities if entity is not None}) > 1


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
        if _is_filler(token) or low in seen:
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
    tokens, listed = _tokenize(text)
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

    # Rule 2: "A와 B(의) ... 비교|차이", "A와 B와 C ..." or "A와 B, C ..." with entity-like sides.
    start, joined = _joined_sides(tokens, listed, dictionary)
    if len(joined) > COMPARE_MAX_SIDES:
        return Detection(False, "too_many_sides")
    if joined and not _mixes_categories(joined, dictionary):
        outside = [tok for i, tok in enumerate(tokens) if not start <= i < start + len(joined)]
        return _finish("join_particle", joined, [strip_particle(tok, dictionary) for tok in outside], dictionary)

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


# Appended to the system instruction of an applied comparison; the numbering continues the base rules (1-5).
COMPARE_RULES = """

비교 분석 규칙:
6. 이 요청은 비교 분석입니다. '비교 대상'의 대상들을 같은 항목으로 나란히 비교하세요. 핵심 차이를 표(| 항목 | 대상별 열 |)로 먼저 정리한 뒤 공통점, 차이점, 시사점을 쓰세요.
7. 참고 문서는 비교 대상별 묶음과 '공통' 묶음으로 나뉘어 있지만 한 문서가 여러 대상을 다룰 수 있습니다. 묶음과 관계없이 문서 내용이 뒷받침하는 대상의 근거로 인용하세요.
8. 한쪽 대상의 근거가 부족하면 그 사실을 분명히 적고 표의 해당 칸은 '근거 없음'으로 두세요. 발행 시점이 다른 수치를 비교할 때는 각 수치의 날짜를 함께 적으세요."""


@dataclass(frozen=True)
class CompareInput:
    """The request's ``compare`` object; it has no fields yet, its presence turns the detection on."""


@dataclass(frozen=True)
class CompareGroup:
    key: str  # one of GROUP_KEYS, or JOINT_KEY
    name: str
    query: str  # search text of the group


@dataclass(frozen=True)
class ComparePlan:
    applied: bool
    kind: str | None
    reason: str  # the detection rule that fired, or why the comparison is not applied
    groups: tuple[CompareGroup, ...] = ()  # sides in question order, then the joint group


@dataclass(frozen=True)
class MergedGroups:
    numbered: tuple[tuple[int, int, int], ...]  # (ref_index, group index, contents.id), ascending ref_index

    def ref_indices(self, group: int) -> list[int]:
        return [number for number, owner, _ in self.numbered if owner == group]


def plan_comparison(
    question: str, *, top_k: int, first_turn: bool, dictionary: SynonymDictionary | None = None
) -> ComparePlan:
    """Search groups of a comparison question, or the reason why it is answered like any other question."""
    if not first_turn:
        return ComparePlan(False, None, "followup_turn")
    detection = detect_comparison(question, dictionary=dictionary)
    if not detection.applied:
        return ComparePlan(False, None, detection.reason)
    groups = [
        CompareGroup(key, name, query)
        for key, name, query in zip(GROUP_KEYS, detection.sides, detection.side_texts, strict=False)
    ]
    groups.append(CompareGroup(JOINT_KEY, JOINT_NAME, question))
    if top_k < 2 * len(groups):
        return ComparePlan(False, None, "top_k_too_small")
    return ComparePlan(True, KIND_SUBJECT, detection.reason, tuple(groups))


def merge_groups(group_ids: Sequence[Sequence[int]], top_k: int) -> MergedGroups:
    """Pick up to ``top_k`` unique ids by taking the next unused id of each group in turn (A, B, joint, A, ...).

    A document belongs to the group that picked it first. A group that runs out leaves its share to the others.
    Numbers run 1..K without gaps, group by group.
    """
    cursors = [0] * len(group_ids)
    chosen: set[int] = set()
    picked: list[list[int]] = [[] for _ in group_ids]
    progressed = True
    while len(chosen) < top_k and progressed:
        progressed = False
        for group, ids in enumerate(group_ids):
            if len(chosen) >= top_k:
                break
            while cursors[group] < len(ids) and ids[cursors[group]] in chosen:
                cursors[group] += 1
            if cursors[group] < len(ids):
                doc_id = ids[cursors[group]]
                chosen.add(doc_id)
                picked[group].append(doc_id)
                cursors[group] += 1
                progressed = True
    owners = [(group, doc_id) for group, ids in enumerate(picked) for doc_id in ids]
    return MergedGroups(tuple((number, group, doc_id) for number, (group, doc_id) in enumerate(owners, start=1)))


def _span(numbers: Sequence[int]) -> str:
    return f"[{numbers[0]}]" if len(numbers) == 1 else f"[{numbers[0]}]~[{numbers[-1]}]"


def build_compare_user_prompt(
    question: str,
    plan: ComparePlan,
    grouped_docs: Sequence[Sequence[tuple[int, RetrievedDoc]]],
    keywords_by_group: Sequence[Sequence[str]],
    head_extra: int,
    render_block: RenderBlock,
) -> str:
    """User prompt of an applied comparison: what is compared, then the numbered documents group by group.

    ``grouped_docs`` and ``keywords_by_group`` follow ``plan.groups``; excerpts focus on the keywords of their group.
    """
    head = [f"질문: {question}", "", "=== 비교 대상 ==="]
    doc_blocks: list[str] = []
    any_excerpted = False
    for group, docs, keywords in zip(plan.groups, grouped_docs, keywords_by_group, strict=True):
        joint = group.key == JOINT_KEY
        label = f"{group.name}: 질문 전체로 찾은 문서" if joint else f"{group.key}: {group.name} 관련 문서"
        if not docs:
            head.append(f"{label} 없음")
            continue
        note = " (여러 대상을 함께 다룬 문서일 수 있음)" if joint else ""
        head.append(f"{label} {_span([number for number, _ in docs])}{note}")
        doc_blocks.append(f"--- {label} ---")
        matcher = KeywordMatcher.from_keywords(keywords)
        for number, doc in docs:
            block, excerpted = render_block(number, doc, matcher, head_extra)
            any_excerpted = any_excerpted or excerpted
            doc_blocks.append(block)
    blocks = ["\n".join(head), "=== 참고 문서 목록 ==="]
    if any_excerpted:
        blocks.append(EXCERPT_NOTE)
    blocks.extend(doc_blocks)
    blocks.append("\n위 참고 문서만을 근거로 [번호]를 인용하여 비교 대상을 비교 분석해 주세요.")
    return "\n\n".join(blocks)


def comparison_echo(plan: ComparePlan, merged: MergedGroups | None, found: Sequence[int]) -> dict[str, Any]:
    """The response's ``comparison`` object; ``found`` is the number of documents each group's search returned."""
    groups: list[dict[str, Any]] = []
    if plan.applied and merged is not None:
        groups = [
            {
                "key": group.key,
                "name": group.name,
                "query": group.query,
                "ref_indices": merged.ref_indices(index),
                "found": count,
            }
            for index, (group, count) in enumerate(zip(plan.groups, found, strict=True))
        ]
    return {"applied": plan.applied, "kind": plan.kind, "reason": plan.reason, "groups": groups}
