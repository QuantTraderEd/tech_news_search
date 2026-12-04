"""Korean/English tech keyword synonym dictionary and query tokenizer/expander."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Curated bilingual tech/semiconductor/AI synonym groups (matched case-insensitively).
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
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

_SYNONYM_LOOKUP: dict[str, tuple[str, ...]] = {}
for _group in SYNONYM_GROUPS:
    for _term in _group:
        _SYNONYM_LOOKUP[_term.lower()] = _group

# Tokenize preserving quoted phrases ("젠슨 황") or single whitespace-separated terms.
_QUERY_TOKEN_RE = re.compile(r'"([^"]+)"|(\S+)')


@dataclass(frozen=True)
class ParsedQuery:
    """Structured query tokens and synonym-expanded OR groups."""

    raw_q: str
    tokens: tuple[str, ...]
    token_groups: tuple[tuple[str, ...], ...]
    expanded_terms: tuple[str, ...]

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


def parse_search_query(raw_q: str | None, *, expand_synonyms: bool = True) -> ParsedQuery:
    """Parse raw search text into AND-ed token groups with optional bilingual synonym expansion."""
    cleaned_q = (raw_q or "").strip()
    if not cleaned_q:
        return ParsedQuery(raw_q="", tokens=(), token_groups=(), expanded_terms=())

    tokens: list[str] = []
    for match in _QUERY_TOKEN_RE.finditer(cleaned_q):
        token = (match.group(1) if match.group(1) is not None else match.group(2) or "").strip()
        if token:
            tokens.append(token)

    unique_tokens = _dedup_case_preserving(tokens)
    token_groups: list[tuple[str, ...]] = []
    all_expanded: list[str] = []

    for token in unique_tokens:
        if expand_synonyms:
            group = _SYNONYM_LOOKUP.get(token.lower())
            if group is not None:
                # Keep user's original token first followed by its synonyms.
                expanded = _dedup_case_preserving([token, *group])
            else:
                expanded = [token]
        else:
            expanded = [token]
        token_groups.append(tuple(expanded))
        all_expanded.extend(expanded)

    return ParsedQuery(
        raw_q=cleaned_q,
        tokens=tuple(unique_tokens),
        token_groups=tuple(token_groups),
        expanded_terms=tuple(_dedup_case_preserving(all_expanded)),
    )
