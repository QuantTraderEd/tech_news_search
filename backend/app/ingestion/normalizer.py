"""Text normalizers and URL/source canonicalizers for News, X(Twitter), and Telegram."""

from __future__ import annotations

import re
import datetime as dt
import unicodedata
from typing import Any, Literal
from dataclasses import field, dataclass
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse

from app.config import (
    resolve_news_source,
    resolve_twitter_source,
    resolve_telegram_source,
)

SourceType = Literal["news", "twitter", "telegram"]

_TRACKING_QUERY_PREFIXES = ("utm_",)
_TRACKING_QUERY_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "s", "t"}

# ZDNet title trailing "기자<time/date>" marker, e.g. "기자6시간 전", "기자2026.11.14"
_ZDNET_REPORTER_TAIL_RE = re.compile(
    r"\s*기자\s*(?:\d+\s*(?:초|분|시간|일|주|개월)\s*전|\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2})\s*$"
)
_ZDNET_TRAILING_NAME_RE = re.compile(r"(?:^|[\s\"'”’\])])(?P<author>[가-힣]{2,4})\s*$")

# Trailing reporter signatures in ZDNet / ETNews bodies
_ZDNET_BODY_BYLINE_RE = re.compile(r"(?P<author>[가-힣]{2,5})\s*기자\s*기자\s*페이지\s*구독")
_ETNEWS_BYLINE_RE = re.compile(
    r"(?:^|\s)(?:[가-힣]{2,4}=)?(?P<author>[가-힣]{2,5})\s*기자\s+[A-Za-z0-9._%+-]+@etnews\.com\s*$"
)

# Boilerplate UI lines scraped from ZDNet / TheElec pages
_NEWS_BOILERPLATE_SUBSTRINGS = (
    "이전 기사보기 다음 기사보기",
    "기사의 본문 내용은 이 글자크기로 변경됩니다",
    "스크롤 이동 상태바",
    "기자 페이지 구독",
    "삭제한 댓글은 다시 복구할 수 없습니다",
    "댓글 수정은 작성 후 1분내에만 가능합니다",
)

# Twitter / Gemini translation noise patterns (Korean and English preambles)
_GEMINI_TRANSLATION_PREAMBLE_RE = re.compile(
    r"^\s*(?:(?:다음은|아래는)[^\n]{0,80}?번역[^\n]{0,40}?입니다[.:\s]*|"
    r"here\s+is\s+(?:the\s+)?[^\n]{0,80}?translation[^\n]{0,40}?[:.\s]*)"
    r"\n+(?:[-*_]{3,}\s*\n+)*",
    re.IGNORECASE,
)
_DUP_TAG_RE = re.compile(r"^\s*\[중복\]\s*")

# F2-1 follow-up: Korean-original detection for X posts (see is_korean_text). URLs (also bare "t.me/x"
# style links), @mentions, #hashtags and $tickers are removed before counting letters.
_KOREAN_IGNORE_RE = re.compile(
    r"https?://\S+|www\.\S+|\b[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}/\S*|[@#$][A-Za-z_][\w.]*",
    re.IGNORECASE,
)
_HANGUL_SYLLABLE_RE = re.compile(r"[가-힣]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
KOREAN_MIN_HANGUL = 2
KOREAN_MIN_RATIO = 0.2
# X original-text merge (see is_cjk_text): kana, CJK ideographs (with extension A) and Hangul syllables.
_CJK_LETTER_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff가-힣]")
CJK_MIN_LETTERS = 2
CJK_MIN_RATIO = 0.2

_URL_ONLY_RE = re.compile(r"https?://\S+|(?:www\.)?[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/\S*", re.IGNORECASE)
_TWEET_URL_PATH_RE = re.compile(r"^/([^/]+)/status/(\d+)")

# Telegram headline extraction helpers
_TELEGRAM_ARCHIVE_DATE_RE = re.compile(
    r"^\s*[🗓📅📆]?\s*(?P<date>\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2})\s*원문\s*$"
)
_PURE_DIVIDER_RE = re.compile(r"^[\s\-_=*~·•▶▷■□◆◇★☆=|/\\]+$")
# SMS/messenger forwarding markers that carry no content (e.g. '[Web발신]', '(광고)').
_TELEGRAM_FORWARD_MARKER_RE = re.compile(
    r"^[\[(]\s*(?:web\s*발신|국제\s*발신|국외\s*발신|해외\s*발신|광고)\s*[\])]$",
    re.IGNORECASE,
)
# '제목 [삼성증권]': a forwarded-message subject consisting only of a sender tag.
_TELEGRAM_SUBJECT_TAG_ONLY_RE = re.compile(r"^제목\s*\[[^\[\]]*\]$")
# '제목 테슬라': a forwarded-message subject line (skipped only when a forward marker follows).
_TELEGRAM_SUBJECT_LINE_RE = re.compile(r"^제목\s+\S")
# Greeting / short self-introduction only (e.g. '안녕하세요? 삼성 모빌리티 임은영입니다.').
_TELEGRAM_GREETING_RE = re.compile(
    r"^(?:안녕하세요|안녕하십니까)[\s?.!,~]*(?:.{0,40}?입니다[\s.!~]*)?$"
)
# Any line opening with a greeting; only skipped while looking for the topic after a standalone tag.
_TELEGRAM_GREETING_PREFIX_RE = re.compile(r"^(?:안녕하세요|안녕하십니까)")
# A line made up of a single bracketed tag (e.g. '[Japan Market Comment]').
_TELEGRAM_STANDALONE_TAG_RE = re.compile(r"^\[\s*(?P<inner>[^\[\]]+?)\s*\]$")
# Broker/analyst byline keywords; '증권' must end a token ('메리츠증권 ') so that
# '도쿄증권거래소' or '증권신고서' inside a bracketed headline do not match. A strategist byline without a
# broker keyword ('[메리츠 선진국 투자전략 황수욱]') must end with '(투자)전략 <name>'.
_TELEGRAM_BYLINE_KEYWORD_RE = re.compile(
    r"증권(?=[\s,/]|$)|리서치|연구원|애널리스트|research|securities|(?<!\S)(?:투자)?전략\s[가-힣]{2,4}$",
    re.IGNORECASE,
)
# Hangul name-like tokens of a byline tag ('김선우', '양승수'), used to recognise the analyst's self-introduction.
_TELEGRAM_TAG_NAME_TOKEN_RE = re.compile(r"(?<![가-힣])[가-힣]{2,4}(?![가-힣])")
# A short self-introduction such as '메리츠증권 양승수 연구원입니다.' (the name must appear in the byline tag).
_TELEGRAM_SELF_INTRO_NAME_RE = re.compile(
    r"(?P<name>[가-힣]{2,4})\s*(?:연구원|애널리스트)?\s*입니다[\s.!~]*$"
)
_TELEGRAM_SELF_INTRO_MAX_LEN = 30
# A line that is only a date or a date-time stamp ('2026.9.7', '2026.10.15(목)', '2026.12.09 07:53:51');
# skipped only while looking for the topic after a standalone tag.
_TELEGRAM_DATE_ONLY_RE = re.compile(
    r"^\d{4}\s?[.\-/]\s?\d{1,2}\s?[.\-/]\s?\d{1,2}\.?(?:\s?\([월화수목금토일]\))?(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$"
)
# '삼성전기(009150):' — a stock name + ticker line that introduces the report subtitle on the next line.
_TELEGRAM_STOCK_CODE_COLON_RE = re.compile(r"^[^\[\]()]{1,30}\((?:[0-9][0-9A-Z]{5}|\d{4}-?\.[A-Z]{1,2})\)\s*:$")
_TELEGRAM_BYLINE_FORBIDDEN_CHARS = frozenset("\"'“”‘’…:")
_TELEGRAM_CORNER_FORBIDDEN_CHARS = frozenset("\"'“”‘’…:,?!·")
_TELEGRAM_BYLINE_MAX_LEN = 45
_TELEGRAM_CORNER_MAX_LEN = 20
_TELEGRAM_CORNER_MAX_WORDS = 3
_TELEGRAM_CORNER_TOPIC_MIN_LEN = 4
_TELEGRAM_HEADLINE_MAX_LEN = 60
# Lines starting like bullets, notes, numbered items or parentheses are body details, not headlines.
_TELEGRAM_NON_HEADLINE_START_RE = re.compile(
    r"^(?:[-*•·ㆍ※:;(<>▶▷►■□◆◇●○→➤✔✅☑+=#①-⑳]|\d+[.)]\s|https?://)",
    re.IGNORECASE,
)
_TELEGRAM_LEADING_DECORATION_RE = re.compile(r"^[\s\-*•·ㆍ▶▷►■□◆◇●○★☆→➤\ufe0f]+")
_URL_ANYWHERE_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
# Contact-only line such as '(kh.hyung@sks.co.kr/3773-9997)'.
_TELEGRAM_CONTACT_LINE_RE = re.compile(r"^\(?\s*[\w.+-]+@[\w-]+(?:\.[\w-]+)+[\s/\d\-]*\)?$")
_TELEGRAM_TITLE_LOOKAHEAD = 12

_API_ERROR_MARKERS = (
    "Error during API call.",
    "요약 실패:",
)


@dataclass
class NormalizedContent:
    """Canonical unified content record ready for database upsert."""

    canonical_url: str
    url: str
    external_id: str | None
    source_type: SourceType
    source: str
    source_label: str
    source_group: str
    categories: list[str]
    author: str
    published_date: str
    published_at: str
    title: str
    summary: str | None
    clean_content: str
    original_text: str = ""
    image_urls: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    collected_ymd: str = ""
    is_translated: bool = True
    # X only (F2-1 follow-up): the post was written in Korean, so its original is the body (see is_korean_text and
    # the collector's "" marker in normalize_twitter_post). Not stored; read by the sync merge.
    korean_original: bool = False


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"[ \t\r\f\v]+", " ", text.replace("\xa0", " ")).strip()


def _is_api_error_text(text: str | None) -> bool:
    if not text:
        return True
    stripped = text.strip()
    if not stripped:
        return True
    return any(stripped.startswith(marker) or stripped == marker for marker in _API_ERROR_MARKERS)


def _extract_iso_date(raw_dt: str | None, fallback_ymd: str = "") -> tuple[str, str]:
    """Return (YYYY-MM-DD, published_at_iso) from ISO datetime or YYYY-MM-DD string."""
    value = (raw_dt or "").strip()
    if value:
        if re.match(r"^\d{4}-\d{2}-\d{2}$", value):
            return value, value
        try:
            parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed.strftime("%Y-%m-%d"), value
        except ValueError:
            m = re.search(r"(\d{4})[-./](\d{2})[-./](\d{2})", value)
            if m:
                d = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                return d, value

    if re.match(r"^\d{8}$", fallback_ymd):
        d = f"{fallback_ymd[:4]}-{fallback_ymd[4:6]}-{fallback_ymd[6:8]}"
        return d, d

    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    return today, today


def normalize_news_url(url: str) -> str:
    """Normalize a news article URL by stripping fragments and tracking query params."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parts = urlparse(raw)
    scheme = (parts.scheme or "https").lower()
    netloc = parts.netloc.lower()
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_QUERY_KEYS
        and not any(k.lower().startswith(p) for p in _TRACKING_QUERY_PREFIXES)
    ]
    clean_path = parts.path or "/"
    return urlunparse((scheme, netloc, clean_path, "", urlencode(filtered_query), ""))


def normalize_twitter_url(
    url: str,
    *,
    fallback_handle: str = "",
    fallback_id: str | None = None,
) -> tuple[str, str, str | None, str]:
    """Return (canonical_url_lower, display_url, tweet_id, extracted_handle)."""
    raw = (url or "").strip()
    handle = fallback_handle.strip().lstrip("@")
    tweet_id = str(fallback_id).strip() if fallback_id else None

    if raw:
        parts = urlparse(raw)
        match = _TWEET_URL_PATH_RE.match(parts.path or "")
        if match:
            handle = match.group(1)
            tweet_id = match.group(2)

    if handle and tweet_id:
        source_lower, _, canonical_handle, _ = resolve_twitter_source(handle)
        canonical_url = f"https://x.com/{source_lower}/status/{tweet_id}"
        display_url = f"https://x.com/{canonical_handle}/status/{tweet_id}"
        return canonical_url, display_url, tweet_id, handle

    normalized = normalize_news_url(raw)
    return normalized.lower(), normalized, tweet_id, handle


def normalize_telegram_url(
    url: str,
    *,
    channel: str,
    message_id: str | int | None,
) -> tuple[str, str, str | None]:
    """Return (canonical_url_lower, display_url, str_message_id)."""
    source_lower, _, canonical_channel = resolve_telegram_source(channel)
    msg_id = str(message_id).strip() if message_id is not None and str(message_id).strip() else None

    if not msg_id and url:
        m = re.search(r"/(\d+)/?$", urlparse(url).path or "")
        if m:
            msg_id = m.group(1)

    if source_lower and msg_id:
        canonical_url = f"https://t.me/{source_lower}/{msg_id}"
        display_url = f"https://t.me/{canonical_channel}/{msg_id}"
        return canonical_url, display_url, msg_id

    normalized = normalize_news_url(url)
    return normalized.lower(), normalized, msg_id


def _dedup_doubled_title(text: str) -> str | None:
    """If text is an exact ABAB repetition (optionally separated by space), return AB; else None."""
    n = len(text)
    if n >= 8 and n % 2 == 0 and text[: n // 2] == text[n // 2 :]:
        return text[: n // 2].strip()
    if n >= 10:
        half = n // 2
        left = text[:half].strip()
        right = text[half:].strip()
        if left and left == right:
            return left
    return None


def clean_zdnet_title(raw_title: str) -> tuple[str, str]:
    """Restore doubled ZDNet titles (ABAB -> AB) and extract trailing reporter name."""
    title = _normalize_whitespace(raw_title or "")
    if not title:
        return "", ""

    author = ""
    tail_match = _ZDNET_REPORTER_TAIL_RE.search(title)
    if tail_match:
        before_reporter = title[: tail_match.start()].rstrip()
        # Try 3-, 2-, 4-syllable Korean reporter names and check if remaining text is an exact ABAB double.
        matched_double = False
        for name_len in (3, 2, 4):
            if len(before_reporter) <= name_len + 4:
                continue
            cand_author = before_reporter[-name_len:]
            if not re.fullmatch(r"[가-힣]+", cand_author):
                continue
            cand_body = before_reporter[:-name_len].rstrip()
            deduped = _dedup_doubled_title(cand_body)
            if deduped is not None:
                return deduped, cand_author

        # Not a doubled title: extract reporter name cleanly at whitespace/punctuation boundary, else 3 chars.
        if not matched_double:
            m_name = _ZDNET_TRAILING_NAME_RE.search(before_reporter)
            if m_name:
                author = m_name.group("author")
                title = before_reporter[: m_name.start("author")].strip()
            elif len(before_reporter) > 3 and re.fullmatch(r"[가-힣]{3}", before_reporter[-3:]):
                author = before_reporter[-3:]
                title = before_reporter[:-3].strip()
            else:
                title = before_reporter

    deduped = _dedup_doubled_title(title)
    if deduped is not None:
        title = deduped

    return title, author


def _is_news_boilerplate_line(line: str, cleaned_title: str) -> bool:
    if not line:
        return True
    if cleaned_title and line == cleaned_title:
        return True
    if line in ("가 가", "가", "비밀번호"):
        return True
    if any(marker in line for marker in _NEWS_BOILERPLATE_SUBSTRINGS):
        return True
    return False


def _drop_nested_wrapper_lines(lines: list[str]) -> list[str]:
    """Remove outer DOM container lines that merely concatenate 2+ child paragraph lines."""
    if len(lines) < 3:
        return lines

    # Candidate child paragraphs that are long enough to reliably indicate containment.
    child_candidates = [line for line in lines if len(line) >= 20]
    if len(child_candidates) < 2:
        return lines

    filtered: list[str] = []
    for line in lines:
        contained_children = 0
        for child in child_candidates:
            if child != line and len(line) > len(child) and child in line:
                contained_children += 1
                if contained_children >= 2:
                    break
        if contained_children < 2:
            filtered.append(line)

    return filtered or lines


def clean_news_content(
    raw_content: str,
    *,
    media_code: str = "",
    cleaned_title: str = "",
) -> tuple[str, str]:
    """Remove crawled DOM wrapper duplicates and UI boilerplate from news article body.

    Returns (cleaned_content, extracted_author).
    """
    if not raw_content:
        return "", ""
    if raw_content.strip().startswith("네트워크 오류:"):
        return "", ""

    extracted_author = ""
    # Extract author hints before removing boilerplate lines.
    zdnet_byline = _ZDNET_BODY_BYLINE_RE.search(raw_content)
    if zdnet_byline:
        extracted_author = zdnet_byline.group("author").strip()

    raw_lines = [_normalize_whitespace(line) for line in raw_content.splitlines()]

    # Deduplicate exact lines while preserving order.
    deduped: list[str] = []
    seen: set[str] = set()
    for line in raw_lines:
        if not line or line in seen:
            continue
        seen.add(line)
        deduped.append(line)

    # First eliminate wrapper <div> lines that concatenate multiple <p> children.
    unwrapped = _drop_nested_wrapper_lines(deduped)

    # Now drop UI boilerplate lines and standalone title repeats.
    clean_lines: list[str] = []
    for line in unwrapped:
        if _is_news_boilerplate_line(line, cleaned_title):
            continue
        if not extracted_author and media_code == "etnews":
            m = _ETNEWS_BYLINE_RE.search(line)
            if m:
                extracted_author = m.group("author").strip()
        clean_lines.append(line)

    # Second pass in case removing boilerplate exposed another wrapper line.
    clean_lines = _drop_nested_wrapper_lines(clean_lines)

    return "\n".join(clean_lines).strip(), extracted_author


def clean_news_summary(raw_summary: str | None) -> str | None:
    """Clean Gemini news summary, returning None for empty or API error messages."""
    if _is_api_error_text(raw_summary):
        return None
    assert raw_summary is not None
    cleaned = raw_summary.replace("\xa0", " ").strip()
    return cleaned or None


def clean_telegram_summary(raw_summary: Any) -> str | None:
    """Clean the collector's AI summary of a long Telegram post.

    Non-string values, blank strings, and API error placeholders become None. Otherwise only
    non-breaking spaces are replaced and surrounding whitespace is stripped; line markers
    (``* ``) and line breaks are kept as-is.
    """
    if not isinstance(raw_summary, str):
        return None
    return clean_news_summary(raw_summary)


def clean_tweet_translation(raw_text: str | None) -> str | None:
    """Strip Gemini translation preambles, [중복] tags, and invalid error placeholders."""
    if _is_api_error_text(raw_text):
        return None
    assert raw_text is not None
    text = raw_text.replace("\xa0", " ").strip()
    text = _DUP_TAG_RE.sub("", text).strip()
    text = _GEMINI_TRANSLATION_PREAMBLE_RE.sub("", text).strip()
    # Remove trailing markdown divider if Gemini appended one.
    text = re.sub(r"\n+[-*_]{3,}\s*$", "", text).strip()
    if _is_api_error_text(text):
        return None
    return text


def is_korean_text(text: str | None) -> bool:
    """True when an X post was written in Korean (F2-1 follow-up), so its original is the body.

    Counts Hangul syllables (h) and Latin letters (l) after dropping URLs, @mentions, #hashtags and $tickers:
    Korean when h >= KOREAN_MIN_HANGUL and h / (h + l) >= KOREAN_MIN_RATIO. A Hangul syllable carries about as
    much as three Latin letters, so a Korean post with the author's own English version lands near 0.25 and
    Korean posts full of English names stay above 0.2, while an English post quoting a Korean name stays well
    below. Borderline data posts whose Korean is only a label (e.g. "미국 8월 CPI" + English figures) fall
    below on purpose: there the stored translation is kept.
    """
    hangul, latin = _hangul_latin_counts(text)
    if hangul < KOREAN_MIN_HANGUL:
        return False
    return hangul / (hangul + latin) >= KOREAN_MIN_RATIO


def has_korean_letters(text: str | None) -> bool:
    """True when the text (without URLs, @mentions, #hashtags, $tickers) has at least KOREAN_MIN_HANGUL syllables.

    The weaker test behind the collector's ``translated_text == ""`` marker and behind keeping an original body once
    it is stored for such a post (see sync_service._upsert_content).
    """
    return _hangul_latin_counts(text)[0] >= KOREAN_MIN_HANGUL


def _hangul_latin_counts(text: str | None) -> tuple[int, int]:
    if not text:
        return 0, 0
    stripped = _KOREAN_IGNORE_RE.sub(" ", text)
    return len(_HANGUL_SYLLABLE_RE.findall(stripped)), len(_LATIN_LETTER_RE.findall(stripped))


def is_cjk_text(text: str | None) -> bool:
    """True when an X post's text is written in Japanese, Chinese or Korean rather than in a Latin script.

    The collector's browser used to show such posts auto-translated into English, so one post can come with an
    English ``text`` in one file and its real original in another (see sync_service._prefers_incoming_original).
    Counts kana, CJK ideographs and Hangul (c) and Latin letters (l) after dropping URLs, @mentions, #hashtags and
    $tickers, like is_korean_text: CJK when c >= CJK_MIN_LETTERS and c / (c + l) >= CJK_MIN_RATIO. Measured on
    ``@mems6934`` and ``@semi_journal_jp`` (2026-12-19): Japanese originals are at 0.33 or more, also those full of
    English names, and English auto-translations that kept a Japanese name are at 0.01 or less.
    """
    if not text:
        return False
    stripped = _KOREAN_IGNORE_RE.sub(" ", text)
    cjk, latin = len(_CJK_LETTER_RE.findall(stripped)), len(_LATIN_LETTER_RE.findall(stripped))
    if cjk < CJK_MIN_LETTERS:
        return False
    return cjk / (cjk + latin) >= CJK_MIN_RATIO


def clean_tweet_title_or_summary(raw_value: str | None) -> str | None:
    """Strip [중복] tag and filter out Gemini API error strings."""
    if _is_api_error_text(raw_value):
        return None
    assert raw_value is not None
    cleaned = _DUP_TAG_RE.sub("", raw_value.replace("\xa0", " ").strip()).strip()
    if _is_api_error_text(cleaned):
        return None
    return cleaned


def derive_short_title(text: str, *, max_len: int = 75) -> str:
    """Derive a clean single-line headline from body text when no explicit title exists."""
    if not text:
        return ""
    first_line = ""
    for line in text.splitlines():
        candidate = _normalize_whitespace(line)
        if candidate and not _PURE_DIVIDER_RE.match(candidate):
            first_line = candidate
            break
    if not first_line:
        first_line = _normalize_whitespace(text)
    if len(first_line) <= max_len:
        return first_line
    return first_line[: max_len - 1].rstrip() + "…"


def _title_line(raw_line: str) -> str:
    """Collapse every kind of whitespace (incl. U+3000 ideographic space) into single spaces."""
    return " ".join(raw_line.replace("\xa0", " ").split())


def _has_meaningful_char(line: str) -> bool:
    """True when the line has at least one letter/digit (Hangul, CJK, Latin, digits ...).

    Emoji-only, arrow/symbol-only, punctuation-only and divider lines return False.
    """
    return any(ch.isalnum() for ch in line)


def _is_telegram_preamble(line: str, next_line: str | None) -> bool:
    """Forwarding boilerplate / greeting lines that carry no headline information."""
    if _TELEGRAM_FORWARD_MARKER_RE.match(line):
        return True
    if _TELEGRAM_SUBJECT_TAG_ONLY_RE.match(line):
        return True
    if (
        _TELEGRAM_SUBJECT_LINE_RE.match(line)
        and next_line is not None
        and _TELEGRAM_FORWARD_MARKER_RE.match(next_line)
    ):
        return True
    return bool(_TELEGRAM_GREETING_RE.match(line))


def _skip_telegram_preamble(lines: list[str], start: int, *, after_tag: bool = False) -> int:
    """Return the index of the first non-preamble line at or after ``start``.

    With ``after_tag`` (looking for the topic of a standalone tag that already gives context) any
    greeting-led line (e.g. '안녕하세요. 삼성증권 리서치센터에서 … 확인 부탁드립니다.') and a bare date line
    ('2026.9.7', '2026.10.15(목)') are skipped too.
    """
    idx = start
    while idx < len(lines):
        line = lines[idx]
        next_line = lines[idx + 1] if idx + 1 < len(lines) else None
        if _is_telegram_preamble(line, next_line):
            idx += 1
        elif after_tag and (_TELEGRAM_GREETING_PREFIX_RE.match(line) or _TELEGRAM_DATE_ONLY_RE.match(line)):
            idx += 1
        else:
            break
    return idx


def _classify_standalone_tag(line: str) -> Literal["byline", "corner"] | None:
    """Classify a line consisting only of one '[...]' tag.

    - 'byline': broker/analyst byline such as '[메리츠증권 반도체/디스플레이 김선우]'.
    - 'corner': short fixed corner name such as '[Japan Market Comment]'.
    - None: not a standalone tag, or a bracketed headline ('[미 하원, 중국 AI칩 수출허가 공개…]').
    """
    match = _TELEGRAM_STANDALONE_TAG_RE.match(line)
    if not match:
        return None
    inner = match.group("inner")
    chars = set(inner)
    if (
        len(inner) <= _TELEGRAM_BYLINE_MAX_LEN
        and _TELEGRAM_BYLINE_KEYWORD_RE.search(inner)
        and not chars & _TELEGRAM_BYLINE_FORBIDDEN_CHARS
    ):
        return "byline"
    # '[ 구글 나노바나나2 공개 ]' (space-padded brackets) is a headline style, not a corner name.
    padded = line[1].isspace() or line[-2].isspace()
    if (
        not padded
        and len(inner) <= _TELEGRAM_CORNER_MAX_LEN
        and len(inner.split()) <= _TELEGRAM_CORNER_MAX_WORDS
        and not chars & _TELEGRAM_CORNER_FORBIDDEN_CHARS
    ):
        return "corner"
    return None


def _is_headline_like(line: str) -> bool:
    """A short line that reads like a topic headline rather than a bullet/note/sentence detail."""
    return len(line) <= _TELEGRAM_HEADLINE_MAX_LEN and not _TELEGRAM_NON_HEADLINE_START_RE.match(line)


def _strip_leading_emoji(line: str) -> str:
    """Drop pictographs (and a following space) in front of a bracket: '📮 [메리츠 …]' -> '[메리츠 …]'.

    Only symbol characters (Unicode category So/Sk, variation selector, ZWJ) are removed, so bullets such as
    '* [tag]' or '- [tag]' are kept as they are.
    """
    idx = 0
    while idx < len(line) and (
        unicodedata.category(line[idx]) in ("So", "Sk") or line[idx] in "\ufe0f\u200d"
    ):
        idx += 1
    if idx == 0:
        return line
    rest = line[idx:].lstrip()
    return rest if rest.startswith("[") else line


def _tag_name_tokens(tag_line: str) -> set[str]:
    """Hangul name-like tokens inside a standalone tag ('[메리츠증권 IT 김선우/양승수]' -> {'김선우', '양승수'})."""
    return set(_TELEGRAM_TAG_NAME_TOKEN_RE.findall(tag_line))


def _self_intro_name(text: str) -> str | None:
    """Name in a short self-introduction ending the text ('메리츠증권 양승수 연구원입니다' -> '양승수')."""
    if len(text) > _TELEGRAM_SELF_INTRO_MAX_LEN:
        return None
    match = _TELEGRAM_SELF_INTRO_NAME_RE.search(text)
    return match.group("name") if match else None


def _strip_self_intro(line: str, names: set[str]) -> str:
    """Drop the analyst's own short self-introduction that follows a byline tag.

    Returns '' when the whole line is the introduction ('메리츠증권 김선우입니다.'), the remainder when the
    line opens with it ('메리츠 김선우입니다. 메모리 산업에 …'), or the line unchanged otherwise. The introduced
    name must be one of the tag's names, so ordinary sentences ending in '…입니다' are never touched.
    """
    if not names:
        return line
    if _self_intro_name(line) in names:
        return ""
    head, sep, rest = line.partition("입니다")
    if not sep:
        return line
    rest = rest.lstrip()
    if not rest.startswith((".", "!", "~")):
        return line
    rest = rest.lstrip(".!~ ")
    if _has_meaningful_char(rest) and _self_intro_name(head + sep) in names:
        return rest
    return line


def _pick_telegram_headline(lines: list[str]) -> str:
    """Pick the headline from meaningful lines: skip preambles, join a standalone tag with its topic."""
    idx = _skip_telegram_preamble(lines, 0)
    if idx >= len(lines):
        return ""
    head = lines[idx]
    # '📮 [메리츠증권 …]': a pictograph in front of the tag does not make it a headline.
    tag_line = _strip_leading_emoji(head)
    tag_kind = _classify_standalone_tag(tag_line)
    if tag_kind is None:
        return _append_colon_subtitle(head, lines, idx) if _TELEGRAM_STOCK_CODE_COLON_RE.match(head) else head

    names = _tag_name_tokens(tag_line) if tag_kind == "byline" else set()
    nxt_idx = idx + 1
    nxt = ""
    while True:
        nxt_idx = _skip_telegram_preamble(lines, nxt_idx, after_tag=True)
        while nxt_idx < len(lines) and _TELEGRAM_CONTACT_LINE_RE.match(lines[nxt_idx]):
            nxt_idx += 1
        if nxt_idx >= len(lines):
            return head
        nxt = _strip_self_intro(lines[nxt_idx], names)
        if nxt:
            break
        nxt_idx += 1
    if _URL_ANYWHERE_RE.search(nxt):
        return head
    if tag_kind == "corner" and not _is_headline_like(nxt):
        return head
    topic = _TELEGRAM_LEADING_DECORATION_RE.sub("", nxt).strip()
    if not _has_meaningful_char(topic):
        return head
    # A corner tag may itself name the topic; a tiny fragment ('가격') would only add noise.
    if tag_kind == "corner" and len(topic.replace(" ", "")) < _TELEGRAM_CORNER_TOPIC_MIN_LEN:
        return head
    joined = f"{tag_line} {topic}"
    if tag_kind == "byline" and topic.endswith(":"):
        return _append_colon_subtitle(joined, lines, nxt_idx)
    return joined


def _append_colon_subtitle(headline: str, lines: list[str], topic_idx: int) -> str:
    """'… 삼성전기(009150):' + next line 'CPU의 아래에는 ABF, 옆에는 MLCC' -> one headline.

    The next line is appended only when it reads like a headline (short, not a bullet/note, no URL).
    """
    if topic_idx + 1 >= len(lines):
        return headline
    subtitle = lines[topic_idx + 1]
    if _URL_ANYWHERE_RE.search(subtitle) or not _is_headline_like(subtitle):
        return headline
    subtitle = _TELEGRAM_LEADING_DECORATION_RE.sub("", subtitle).strip()
    if not _has_meaningful_char(subtitle):
        return headline
    return f"{headline} {subtitle}"


def extract_telegram_title(text: str, *, max_len: int = 80) -> str:
    """Extract a representative headline from Telegram analysis/news text.

    Rules (in order):
    1. Lines without any letter/digit (emoji-only like '⚡️⚡️⚡️⚡️⚡️⚡️', symbols, dividers) are skipped.
    2. An archive date header (e.g. '🗓 2026.01.13 원문') is turned into a '[2026.01.13] ' prefix
       for the headline picked from the remaining lines.
    3. Forwarding boilerplate ('[Web발신]', '(광고)', '제목 [삼성증권]', '제목 XXX' right before
       '[Web발신]') and greeting/self-introduction lines are skipped.
    4. A first line made only of a broker byline tag ('[메리츠증권 반도체/디스플레이 김선우]') or a short
       corner tag ('[Japan Market Comment]'), optionally after a pictograph ('📮 [메리츠 투자전략 황수욱]',
       dropped from the title), is joined with the next headline line as '[tag] headline'. Bare date lines
       ('2026.8.10') and, after a byline, the analyst's own short self-introduction ('메리츠 김선우입니다.')
       are skipped when looking for that headline line.
       Lines such as '[속보] 제목' (text after the closing bracket) are kept as they are.
    5. A byline topic ending with ':' or a first line '삼성전기(009150):' gets the next headline-like line
       (the report subtitle) appended: '… 삼성전기(009150): CPU의 아래에는 ABF, 옆에는 MLCC'.
    6. If nothing is left, the original first non-empty line is used so the title is never empty
       for non-blank text.
    """
    first_line = ""
    meaningful_lines: list[str] = []
    for raw_line in text.splitlines():
        line = _title_line(raw_line)
        if not line:
            continue
        first_line = first_line or line
        if _has_meaningful_char(line):
            meaningful_lines.append(line)
            if len(meaningful_lines) >= _TELEGRAM_TITLE_LOOKAHEAD:
                break

    if not first_line:
        return ""

    combined = ""
    if meaningful_lines:
        date_match = _TELEGRAM_ARCHIVE_DATE_RE.match(meaningful_lines[0])
        if date_match:
            headline = _pick_telegram_headline(meaningful_lines[1:])
            combined = f"[{date_match.group('date')}] {headline}" if headline else meaningful_lines[0]
        else:
            combined = _pick_telegram_headline(meaningful_lines)
    if not combined:
        combined = meaningful_lines[0] if meaningful_lines else first_line

    if len(combined) <= max_len:
        return combined
    return combined[: max_len - 1].rstrip() + "…"


def normalize_news_article(
    raw: dict[str, Any],
    *,
    media_code: str,
    category: str,
    collected_ymd: str,
) -> NormalizedContent | None:
    """Normalize a single news article dictionary from *_articles.json."""
    raw_url = str(raw.get("url") or "").strip()
    canonical_url = normalize_news_url(raw_url)
    if not canonical_url:
        return None

    source, source_label = resolve_news_source(media_code)
    raw_title = str(raw.get("title") or "").strip()
    author = _normalize_whitespace(str(raw.get("author") or ""))

    if source == "zdnet":
        title, title_author = clean_zdnet_title(raw_title)
        if not author and title_author:
            author = title_author
    else:
        title = _normalize_whitespace(raw_title)

    raw_content = str(raw.get("content") or "")
    clean_content, body_author = clean_news_content(
        raw_content,
        media_code=source,
        cleaned_title=title,
    )
    if not author and body_author:
        author = body_author

    if not title and not clean_content:
        return None
    if not title:
        title = derive_short_title(clean_content)
    if not clean_content:
        clean_content = title

    published_date, published_at = _extract_iso_date(raw.get("published_date"), fallback_ymd=collected_ymd)
    categories = [category] if category else []

    return NormalizedContent(
        canonical_url=canonical_url,
        url=canonical_url,
        external_id=None,
        source_type="news",
        source=source,
        source_label=source_label,
        source_group="media",
        categories=categories,
        author=author,
        published_date=published_date,
        published_at=published_at,
        title=title,
        summary=clean_news_summary(raw.get("summary")),
        clean_content=clean_content,
        original_text="",
        image_urls=[],
        metadata={},
        collected_ymd=collected_ymd,
        is_translated=True,
    )


def normalize_news_summary_record(
    raw: dict[str, Any],
    *,
    collected_ymd: str,
) -> NormalizedContent | None:
    """Normalize an entry from summarized_news.json for merge/upsert."""
    raw_url = str(raw.get("url") or "").strip()
    canonical_url = normalize_news_url(raw_url)
    if not canonical_url:
        return None

    summary = clean_news_summary(raw.get("summary"))
    host = urlparse(canonical_url).netloc.lower()
    if "zdnet" in host:
        media_code = "zdnet"
    elif "thelec" in host:
        media_code = "thelec"
    elif "etnews" in host:
        media_code = "etnews"
    else:
        media_code = "news"

    source, source_label = resolve_news_source(media_code)
    raw_title = str(raw.get("title") or "").strip()
    author = ""
    if source == "zdnet":
        title, author = clean_zdnet_title(raw_title)
    else:
        title = _normalize_whitespace(raw_title)

    if not title and not summary:
        return None

    published_date, published_at = _extract_iso_date(raw.get("date"), fallback_ymd=collected_ymd)
    return NormalizedContent(
        canonical_url=canonical_url,
        url=canonical_url,
        external_id=None,
        source_type="news",
        source=source,
        source_label=source_label,
        source_group="media",
        categories=[],
        author=author,
        published_date=published_date,
        published_at=published_at,
        title=title or derive_short_title(summary or ""),
        summary=summary,
        clean_content=summary or title,
        original_text="",
        image_urls=[],
        metadata={},
        collected_ymd=collected_ymd,
        is_translated=True,
    )


def normalize_twitter_post(
    raw: dict[str, Any],
    *,
    collected_ymd: str,
    file_username: str | None = None,
) -> NormalizedContent | None:
    """Normalize a tweet entry from {username}_posts.json or summarized_posts_agg.json."""
    raw_url = str(raw.get("url") or "").strip()
    raw_id = raw.get("id")
    canonical_url, display_url, tweet_id, url_handle = normalize_twitter_url(
        raw_url,
        fallback_handle=file_username or "",
        fallback_id=str(raw_id) if raw_id is not None else None,
    )
    if not canonical_url:
        return None

    original_text = str(raw.get("text") or "").replace("\xa0", " ").strip()
    if original_text.lower() == "ft timeout":
        return None

    raw_translated = raw.get("translated_text")
    translated_text = clean_tweet_translation(raw_translated)
    title = clean_tweet_title_or_summary(raw.get("title"))
    summary = clean_tweet_title_or_summary(raw.get("summary"))

    # F2-1 follow-up: the fixed collector writes translated_text == "" (key present, exactly empty) when it judged the
    # original to be Korean. A missing key or null keeps its old meaning (no translation / translation failed). The
    # marker is trusted only when the original has Hangul, so an English post with a failed translation is unaffected.
    collector_marked_korean = raw_translated == "" and has_korean_letters(original_text)
    korean_original = collector_marked_korean or is_korean_text(original_text)

    # Filter out empty or link-only stubs when no translation/summary exists. A short Korean post the collector marked
    # (e.g. "속보" + link) passes, as it did while the collector still sent a translation for it.
    meaningful_orig = _URL_ONLY_RE.sub("", original_text).strip(" \n\t….-–—")
    if not translated_text and not summary and not collector_marked_korean and len(meaningful_orig) < 5:
        return None

    # Use tracked file_username if provided (preserving subscribed account ownership), else URL handle.
    primary_handle = (file_username or "").strip() or url_handle
    source, source_label, _, source_group = resolve_twitter_source(primary_handle)
    _, author_label, _, _ = resolve_twitter_source(url_handle or primary_handle)

    # F2-1 follow-up: a post written in Korean is its own body. The collector used to translate Korean originals too
    # (English text, refusals, rewrites), so an old file's translated_text is ignored for them. The stub filter above
    # still looks at the file's translation, so an old file yields the same records as before.
    if korean_original:
        translated_text = None

    is_translated = bool(translated_text)
    clean_content = translated_text or original_text
    if not title:
        title = derive_short_title(clean_content)

    raw_images = raw.get("image_urls")
    image_urls: list[str] = []
    if isinstance(raw_images, list):
        for img in raw_images:
            if isinstance(img, str) and img.strip() and img.strip() not in image_urls:
                image_urls.append(img.strip())

    published_date, published_at = _extract_iso_date(raw.get("created_at"), fallback_ymd=collected_ymd)

    return NormalizedContent(
        canonical_url=canonical_url,
        url=display_url,
        external_id=tweet_id,
        source_type="twitter",
        source=source,
        source_label=source_label,
        source_group=source_group,
        categories=[],
        author=author_label,
        published_date=published_date,
        published_at=published_at,
        title=title,
        summary=summary,
        clean_content=clean_content,
        original_text=original_text,
        image_urls=image_urls,
        metadata={},
        collected_ymd=collected_ymd,
        is_translated=is_translated,
        korean_original=korean_original,
    )


def normalize_telegram_message(
    raw: dict[str, Any],
    *,
    channel_name: str,
    collected_ymd: str,
) -> NormalizedContent | None:
    """Normalize a Telegram channel message from telegram_{channel}_{YYYYMMDD}.json."""
    text = str(raw.get("text") or "").replace("\xa0", " ").strip()
    if not text:
        # Exclude empty multi-photo album sub-messages.
        return None

    msg_id = raw.get("id")
    raw_url = str(raw.get("url") or "").strip()
    canonical_url, display_url, str_msg_id = normalize_telegram_url(
        raw_url,
        channel=channel_name,
        message_id=msg_id,
    )
    if not canonical_url:
        return None

    source, source_label, canonical_channel = resolve_telegram_source(channel_name)
    title = extract_telegram_title(text)
    if not title:
        return None

    published_date, published_at = _extract_iso_date(raw.get("date"), fallback_ymd=collected_ymd)

    metadata: dict[str, Any] = {}
    if raw.get("views") is not None:
        metadata["views"] = int(raw["views"])
    if raw.get("forwards") is not None:
        metadata["forwards"] = int(raw["forwards"])
    if raw.get("has_media") is not None:
        metadata["has_media"] = bool(raw["has_media"])
    if raw.get("media_type") is not None:
        metadata["media_type"] = str(raw["media_type"])

    return NormalizedContent(
        canonical_url=canonical_url,
        url=display_url,
        external_id=str_msg_id,
        source_type="telegram",
        source=source,
        source_label=source_label,
        source_group="telegram",
        categories=[],
        author=f"@{canonical_channel}",
        published_date=published_date,
        published_at=published_at,
        title=title,
        summary=clean_telegram_summary(raw.get("summary")),
        clean_content=text,
        original_text="",
        image_urls=[],
        metadata=metadata,
        collected_ymd=collected_ymd,
        is_translated=True,
    )
