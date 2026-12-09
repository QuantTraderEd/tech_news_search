"""Query-focused excerpts of long documents for the RAG prompt (I1-1).

The prompt used to carry only ``clean_content[:1100]``. When the paragraph that answers the question sits
past that point the retriever finds the right document but the LLM never sees the relevant part.

For texts longer than the budget we instead send ``head + gap marker + keyword window``:

- head: the first ``head_chars`` (snapped back to a sentence/word boundary) for who/what/when context;
- window: the span of the remaining budget holding the most distinct query keyword groups (synonyms such as
  ``HBM`` / ``에이치비엠`` / ``고대역폭메모리`` count once), then the most hits (capped per group), snapped to
  sentence boundaries.

The excerpt is used only when it covers strictly more keyword groups/hits than the plain prefix; otherwise the
historical ``text[:budget]`` is returned unchanged, so texts within the budget, docs without keyword hits past the
prefix and calls without keywords produce exactly the same prompt as before.

When an excerpt fires, the fixed budget drops the part between the head and the window (often the lead's
figures). ``head_extra`` (I1 follow-up, ``RAG_EXCERPT_HEAD_EXTRA_*``) lets the head of an excerpted text run on for
up to that many more chars, never past the historical prefix end, closing the gap entirely when it comes within
``MIN_GAP_CHARS`` of the window. The firing decision and the window are unchanged, so texts that are not excerpted
render exactly as before and ``head_extra=0`` reproduces the fixed-budget layout.

Cost: one ``str.find`` sweep per keyword over a lower-cased copy of each long text plus an O(matches) two-pointer
scan: ~0.15ms per long document on average and 3~5ms for the largest (132,547-char) X article in the DB.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from app.search.synonyms import parse_search_query

# Body (clean_content) budget: same as the historical [:1100] prefix.
BODY_EXCERPT_CHARS = 1100
BODY_HEAD_CHARS = 350
# English original_text (X posts): same as the historical [:450] prefix.
ORIGINAL_EXCERPT_CHARS = 450
ORIGINAL_HEAD_CHARS = 150

# A gap shorter than this is kept instead of being replaced by a marker (the excerpt becomes one contiguous span).
MIN_GAP_CHARS = 100
# How far a cut point may move to land on a sentence boundary (falls back to whitespace, then a hard cut).
SNAP_CHARS = 120
# Hits of one keyword group beyond this count add nothing to a window score (prevents one-term spam winning).
HIT_CAP_PER_GROUP = 3
# Shorter keywords (single Hangul syllables) would match almost anywhere.
MIN_TERM_CHARS = 2

GAP_MARKER = "(…중략…)"
TAIL_MARKER = "(…후략…)"
EXCERPT_NOTE = (
    "※ '본문(발췌)'·'원문(영문, 발췌)' 항목은 장문 문서의 도입부와 질문 관련 구간만 옮긴 것입니다. "
    f"{GAP_MARKER}·{TAIL_MARKER}는 시스템이 생략 위치를 표시한 것이며 원문 내용이 아닙니다."
)

_SENTENCE_BREAK_RE = re.compile(r"[.!?。]\s+|\n\s*")
_WHITESPACE_RE = re.compile(r"\s")


@dataclass(frozen=True)
class _Match:
    start: int
    end: int
    group: int


@dataclass(frozen=True)
class Excerpt:
    """Prompt text for one document field; ``excerpted`` is False for the unchanged historical prefix."""

    text: str
    excerpted: bool


class KeywordMatcher:
    """Case-insensitive matcher of expanded query keywords, each mapped to a synonym group id.

    Uses ``str.find`` on a lower-cased copy (C speed) instead of one alternation regex, which took 27~53ms on the
    largest (132K-char) X article; overlapping hits resolve leftmost-longest like a regex alternation would.
    """

    def __init__(self, terms: Sequence[tuple[str, int, bool, bool]]) -> None:
        # (lower-cased term, group id, needs left ASCII boundary, needs right ASCII-letter boundary)
        self._terms = tuple(terms)

    @classmethod
    def from_keywords(cls, keywords: Iterable[str]) -> KeywordMatcher | None:
        """Build a matcher; returns None when no usable keyword remains (excerpting is then skipped)."""
        terms: list[str] = []
        seen: set[str] = set()
        for raw in keywords:
            term = (raw or "").strip()
            key = _fold(term)
            if len(term) < MIN_TERM_CHARS or key in seen:
                continue
            seen.add(key)
            terms.append(term)
        if not terms:
            return None

        groups = _synonym_groups(terms)
        compiled: list[tuple[str, int, bool, bool]] = []
        for term, group in zip(terms, groups):
            # ASCII terms get word-ish boundaries: "AI" must not match "said", while "HBM" may match "HBM4".
            left = _is_ascii_alnum(term[0])
            right = len(term) <= 3 and term.isascii() and term[-1].isalpha()
            compiled.append((_fold(term), group, left, right))
        return cls(compiled)

    def find(self, text: str) -> list[_Match]:
        """Non-overlapping keyword hits ordered by position (longest term wins at the same start)."""
        low = _fold(text)
        size = len(low)
        hits: list[tuple[int, int, int]] = []
        for term, group, left, right in self._terms:
            pos = low.find(term)
            while pos != -1:
                end = pos + len(term)
                if not (left and pos > 0 and _is_ascii_alnum(low[pos - 1])) and not (
                    right and end < size and low[end].isascii() and low[end].isalpha()
                ):
                    hits.append((pos, -end, group))
                pos = low.find(term, pos + 1)
        hits.sort()
        matches: list[_Match] = []
        last_end = 0
        for pos, neg_end, group in hits:
            if pos >= last_end:
                matches.append(_Match(pos, -neg_end, group))
                last_end = -neg_end
        return matches


def _fold(text: str) -> str:
    """Lower-case without shifting offsets (the rare chars whose lower form is longer, e.g. 'İ', stay as-is)."""
    low = text.lower()
    if len(low) == len(text):
        return low
    return "".join(lc if len(lc := ch.lower()) == 1 else ch for ch in text)


def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _synonym_groups(terms: Sequence[str]) -> list[int]:
    """Union-find over keywords that expand to one another through the synonym dictionary."""
    parent = list(range(len(terms)))
    index = {_fold(term): i for i, term in enumerate(terms)}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, term in enumerate(terms):
        query = f'"{term}"' if '"' not in term else term
        for synonym in parse_search_query(query, expand_synonyms=True).expanded_terms:
            j = index.get(_fold(synonym))
            if j is not None:
                parent[root(j)] = root(i)
    return [root(i) for i in range(len(terms))]


def _score(matches: Iterable[_Match]) -> tuple[int, int]:
    """(distinct keyword groups, hits capped per group)."""
    counts: dict[int, int] = {}
    for m in matches:
        counts[m.group] = counts.get(m.group, 0) + 1
    return len(counts), sum(min(c, HIT_CAP_PER_GROUP) for c in counts.values())


def _best_cluster(matches: Sequence[_Match], span: int, head_groups: set[int]) -> tuple[int, int] | None:
    """Two-pointer scan for the match run [i, j) fitting in ``span`` chars with the best window score.

    Score = (groups not already in the head, distinct groups, capped hits); ties keep the earliest run.
    """
    counts: dict[int, int] = {}
    new_groups = distinct = capped = 0
    best: tuple[int, int] | None = None
    best_score = (0, 0, 0)
    j = 0
    for i in range(len(matches)):
        while j < len(matches) and (j <= i or matches[j].end - matches[i].start <= span):
            g = matches[j].group
            counts[g] = counts.get(g, 0) + 1
            if counts[g] == 1:
                distinct += 1
                new_groups += g not in head_groups
            if counts[g] <= HIT_CAP_PER_GROUP:
                capped += 1
            j += 1
        score = (new_groups, distinct, capped)
        if score > best_score:
            best_score, best = score, (i, j)
        g = matches[i].group
        if counts[g] <= HIT_CAP_PER_GROUP:
            capped -= 1
        counts[g] -= 1
        if counts[g] == 0:
            distinct -= 1
            new_groups -= g not in head_groups
    return best


def _snap_end(text: str, target: int, floor: int) -> int:
    """Cut position <= target ending on a sentence break (else whitespace) within [floor, target]."""
    lo = max(floor, target - SNAP_CHARS)
    last = -1
    for m in _SENTENCE_BREAK_RE.finditer(text, lo, target):
        last = m.end()
    if last > lo:
        return last
    for pos in range(target, lo, -1):
        if text[pos - 1].isspace():
            return pos
    return target


def _snap_start(text: str, target: int, floor: int, ceil: int) -> int:
    """Start position in [floor, ceil] right after the sentence break (else whitespace) nearest to ``target``."""
    lo, hi = max(floor, target - SNAP_CHARS), min(ceil, target + SNAP_CHARS)
    if lo >= hi:
        return target
    breaks = [m.end() for m in _SENTENCE_BREAK_RE.finditer(text, lo, hi) if m.end() <= hi]
    if breaks:
        return min(breaks, key=lambda pos: abs(pos - target))
    m = _WHITESPACE_RE.search(text, target, hi)
    return m.end() if m else target


def _extend_head(text: str, head_end: int, win_start: int, extra: int, limit: int) -> int:
    """Head end moved forward by up to ``extra`` chars toward the window, never past ``limit``.

    Returns ``win_start`` (no gap left) when the extended head would end within ``MIN_GAP_CHARS`` of the window,
    otherwise a sentence (else whitespace) boundary at or before the target. ``extra <= 0`` keeps ``head_end``.
    """
    if extra <= 0 or win_start - head_end < MIN_GAP_CHARS:
        return head_end
    target = min(head_end + extra, limit, win_start)
    if win_start - target < MIN_GAP_CHARS:
        return win_start
    if target <= head_end:
        return head_end
    end = _snap_end(text, target, floor=head_end + 1)
    # ". " after a list number ("**2. ...") also reads as a sentence break: don't end on a bare "**2." line.
    line_start = text.rfind("\n", head_end, end)
    if line_start != -1:
        last_line = text[line_start:end].strip()
        if last_line and len(last_line) <= 6 and not any(ch.isalpha() for ch in last_line):
            return line_start
    return end


def _render(text: str, head_end: int, win_start: int, win_end: int) -> str:
    """``head + gap marker + window (+ tail marker)``, or one span when the gap is shorter than ``MIN_GAP_CHARS``."""
    if win_start - head_end < MIN_GAP_CHARS:
        body = text[:win_end].strip()
    else:
        body = f"{text[:head_end].strip()}\n{GAP_MARKER}\n{text[win_start:win_end].strip()}"
    if win_end < len(text):
        body += f"\n{TAIL_MARKER}"
    return body


def _check_layout(budget: int, head_chars: int, head_extra: int) -> None:
    if not 0 <= head_chars < budget:
        raise ValueError(f"head_chars must be in [0, budget): head_chars={head_chars}, budget={budget}")
    if head_extra < 0:
        raise ValueError(f"head_extra must be >= 0: head_extra={head_extra}")


def query_focused_excerpt(
    text: str | None,
    matcher: KeywordMatcher | None,
    *,
    budget: int = BODY_EXCERPT_CHARS,
    head_chars: int = BODY_HEAD_CHARS,
    head_extra: int = 0,
) -> Excerpt:
    """Return the prompt excerpt of ``text``: the historical prefix, or head + keyword-densest window.

    ``head_extra`` > 0 lengthens the head of a fired excerpt toward the window (see ``_extend_head``); it never changes
    whether the excerpt fires nor which window is chosen.
    """
    _check_layout(budget, head_chars, head_extra)
    cleaned = (text or "").strip()
    prefix = cleaned[:budget]
    if len(cleaned) <= budget or matcher is None:
        return Excerpt(prefix, False)
    matches = matcher.find(cleaned)
    if not matches:
        return Excerpt(prefix, False)

    head_end = _snap_end(cleaned, head_chars, floor=1) if head_chars > 0 else 0
    window_len = budget - head_end
    head_matches = [m for m in matches if m.end <= head_end]
    body_matches = [m for m in matches if m.start >= head_end]
    head_groups = {m.group for m in head_matches}
    cluster = _best_cluster(body_matches, window_len, head_groups)
    if cluster is None:
        return Excerpt(prefix, False)

    first, last = body_matches[cluster[0]], body_matches[cluster[1] - 1]
    lead = (window_len - (last.end - first.start)) // 3  # some context before the first hit, more after
    target = min(max(first.start - lead, head_end), max(len(cleaned) - window_len, head_end))
    # floor keeps the whole run inside the window even when snapping moves the start backwards.
    win_start = _snap_start(cleaned, target, floor=max(head_end, last.end - window_len), ceil=first.start)
    win_end = min(win_start + window_len, len(cleaned))
    if win_end < len(cleaned):
        win_end = _snap_end(cleaned, win_end, floor=last.end)

    contiguous = win_start - head_end < MIN_GAP_CHARS
    kept = [m for m in matches if m.end <= head_end or (win_start <= m.start and m.end <= win_end)]
    if contiguous:
        kept = [m for m in matches if m.end <= win_end]
    if _score(kept) <= _score(m for m in matches if m.end <= budget):
        return Excerpt(prefix, False)

    head_end = _extend_head(cleaned, head_end, win_start, head_extra, budget)
    return Excerpt(_render(cleaned, head_end, win_start, win_end), True)


def span_excerpt(
    text: str | None,
    start: int,
    end: int,
    *,
    budget: int = BODY_EXCERPT_CHARS,
    head_chars: int = BODY_HEAD_CHARS,
    head_extra: int = 0,
) -> Excerpt:
    """Head + the window starting at ``text[start:end]`` (I1-1 phase 2: the chunk that matched the query vector).

    ``start``/``end`` are offsets into the raw ``text`` (``content_chunks`` stores offsets into clean_content). The
    window keeps the head/window split and markers of ``query_focused_excerpt`` and fills the rest of ``budget`` from
    the span start (snapped back to a sentence end); a span that already lies inside the historical prefix, or a
    text within ``budget``, returns the unchanged prefix. ``head_extra`` works as in ``query_focused_excerpt``.
    """
    _check_layout(budget, head_chars, head_extra)
    raw = text or ""
    cleaned = raw.strip()
    prefix = cleaned[:budget]
    lead = len(raw) - len(raw.lstrip())
    span_start = min(max(int(start) - lead, 0), len(cleaned))
    span_end = min(max(int(end) - lead, span_start), len(cleaned))
    if len(cleaned) <= budget or span_end <= budget or span_end <= span_start:
        return Excerpt(prefix, False)

    head_end = _snap_end(cleaned, head_chars, floor=1) if head_chars > 0 else 0
    window_len = budget - head_end
    win_start = max(span_start, head_end)
    win_end = min(win_start + window_len, len(cleaned))
    if win_end < len(cleaned):
        win_end = _snap_end(cleaned, win_end, floor=min(span_end, win_end))

    head_end = _extend_head(cleaned, head_end, win_start, head_extra, budget)
    return Excerpt(_render(cleaned, head_end, win_start, win_end), True)
