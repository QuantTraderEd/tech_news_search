"""Unit tests for News, X(Twitter), and Telegram text normalizers and URL canonicalizers."""

from __future__ import annotations

from dataclasses import replace

from app.ingestion.normalizer import (
    clean_zdnet_title,
    clean_news_content,
    clean_news_summary,
    clean_telegram_summary,
    extract_telegram_title,
    normalize_news_article,
    normalize_twitter_post,
    clean_tweet_translation,
    normalize_telegram_message,
    clean_tweet_title_or_summary,
)
from app.ingestion.local_loader import classify_data_filename


def test_zdnet_title_dedup_and_author_extraction() -> None:
    raw_rel = '최태원, \'AI 플라이휠\' 전략 주문…"모든 멤버사, 새 역할 찾아야"최태원, \'AI 플라이휠\' 전략 주문…"모든 멤버사, 새 역할 찾아야"장경윤 기자6시간 전'
    title, author = clean_zdnet_title(raw_rel)
    assert title == '최태원, \'AI 플라이휠\' 전략 주문…"모든 멤버사, 새 역할 찾아야"'
    assert author == "장경윤"

    raw_date = "CSOT, '청색인광 적용' 등 4서브픽셀 듀얼모드 OLED 전시CSOT, '청색인광 적용' 등 4서브픽셀 듀얼모드 OLED 전시이기종 기자2026.11.14"
    title2, author2 = clean_zdnet_title(raw_date)
    assert title2 == "CSOT, '청색인광 적용' 등 4서브픽셀 듀얼모드 OLED 전시"
    assert author2 == "이기종"

    # Normal single ZDNet title remains untouched.
    title3, author3 = clean_zdnet_title("[글로벌 줍줍] GTA6 하라고 모두 쉬라는 회사 어디?")
    assert title3 == "[글로벌 줍줍] GTA6 하라고 모두 쉬라는 회사 어디?"
    assert author3 == ""


def test_thelec_and_zdnet_wrapper_and_boilerplate_cleanup() -> None:
    thelec_raw = "\n".join(
        [
            "이전 기사보기 다음 기사보기 아이언디바이스, 3분기 매출 전년비 60% 증가 가 가 기사의 본문 내용은 이 글자크기로 변경됩니다. 혼성신호 반도체 팹리스 업체\xa0아이언디바이스가 실적을 발표했다. 아이언디바이스는 13일 올해 3분기 실적을 발표했다.",
            "이전 기사보기 다음 기사보기 아이언디바이스, 3분기 매출 전년비 60% 증가",
            "아이언디바이스, 3분기 매출 전년비 60% 증가",
            "가 가 기사의 본문 내용은 이 글자크기로 변경됩니다.",
            "혼성신호 반도체 팹리스 업체\xa0아이언디바이스가 실적을 발표했다. 아이언디바이스는 13일 올해 3분기 실적을 발표했다. 3분기 누적 매출액은 154억원으로 크게 늘었다.",
            "혼성신호 반도체 팹리스 업체\xa0아이언디바이스가 실적을 발표했다.",
            "아이언디바이스는 13일 올해 3분기 실적을 발표했다.",
            "3분기 누적 매출액은 154억원으로 크게 늘었다.",
            "삭제한 댓글은 다시 복구할 수 없습니다. 그래도 삭제하시겠습니까? 비밀번호",
            "댓글 수정은 작성 후 1분내에만 가능합니다.",
        ]
    )
    cleaned, _ = clean_news_content(
        thelec_raw,
        media_code="thelec",
        cleaned_title="아이언디바이스, 3분기 매출 전년비 60% 증가",
    )
    assert cleaned.splitlines() == [
        "혼성신호 반도체 팹리스 업체 아이언디바이스가 실적을 발표했다.",
        "아이언디바이스는 13일 올해 3분기 실적을 발표했다.",
        "3분기 누적 매출액은 154억원으로 크게 늘었다.",
    ]

    zdnet_raw = (
        "첫 번째 문단은 충분히 긴 본문입니다. 두 번째 문단 역시 충분히 긴 본문입니다. 장경윤 기자 기자 페이지 구독\n"
        "첫 번째 문단은 충분히 긴 본문입니다.\n"
        "두 번째 문단 역시 충분히 긴 본문입니다.\n"
        "장경윤 기자 기자 페이지 구독\n"
        "장경윤 기자 기자 페이지 구독"
    )
    zdnet_clean, author = clean_news_content(zdnet_raw, media_code="zdnet")
    assert zdnet_clean == "첫 번째 문단은 충분히 긴 본문입니다.\n두 번째 문단 역시 충분히 긴 본문입니다."
    assert author == "장경윤"

    err_clean, _ = clean_news_content("네트워크 오류: HTTPSConnectionPool(host='www.thelec.kr')", media_code="thelec")
    assert err_clean == ""


def test_etnews_article_and_summary_error_filtering() -> None:
    article = normalize_news_article(
        {
            "title": "경기도 반도체 기술센터 운영 확대",
            "url": "https://etnews.com/20261115000111?utm_source=rss",
            "published_date": "2026-11-15",
            "content": "경기도가 반도체 기술센터 운영을 확대한다.\n수원=김동성 기자 estar@etnews.com",
            "summary": "요약 실패: 429 RESOURCE_EXHAUSTED",
        },
        media_code="etnews",
        category="IT",
        collected_ymd="20261115",
    )
    assert article is not None
    assert article.canonical_url == "https://etnews.com/20261115000111"
    assert article.source == "etnews"
    assert article.source_label == "전자신문"
    assert article.author == "김동성"
    assert article.categories == ["IT"]
    assert article.summary is None
    assert clean_news_summary("요약 실패: timeout") is None
    assert clean_news_summary("- 정상 요약") == "- 정상 요약"


def test_twitter_normalization_case_unification_and_noise_stripping() -> None:
    raw_translation = (
        "다음은 요청하신 텍스트의 자연스러운 한국어 번역입니다.\n\n"
        "---\n\n"
        "메모리 칩이 중국 3분기 GDP 성장의 6.9%를 차지했다."
    )
    assert clean_tweet_translation(raw_translation) == "메모리 칩이 중국 3분기 GDP 성장의 6.9%를 차지했다."
    assert (
        clean_tweet_translation("다음은 번역된 텍스트입니다:\n\n---\nPhonic의 강점은 에이전틱 통화 기능입니다.")
        == "Phonic의 강점은 에이전틱 통화 기능입니다."
    )
    assert (
        clean_tweet_translation("Here is the natural Korean translation of the text:\n\n---\n씨티, DRAM 계약가격 전망 상향")
        == "씨티, DRAM 계약가격 전망 상향"
    )
    assert clean_tweet_translation("[중복] 젠슨이 돌아왔다...") == "젠슨이 돌아왔다..."
    assert clean_tweet_translation("Error during API call.") is None
    assert clean_tweet_title_or_summary("[중복] 메모리 수입 급증") == "메모리 수입 급증"
    assert clean_tweet_title_or_summary("Error during API call.") is None

    # URL has lowercase 'Omercheema' while canonical handle is 'OmerCheema'.
    post = normalize_twitter_post(
        {
            "url": "https://twitter.com/Omercheema/status/2124863967549948108?s=20",
            "id": "2124863967549948108",
            "created_at": "2026-11-23T13:53:42.000Z",
            "text": "Just a week ago, people mentioned decline in memory pricing.",
            "translated_text": "[중복] 불과 일주일 전만 해도 메모리 반도체 가격 하락이 언급됐다.",
            "image_urls": ["https://pbs.twimg.com/media/abc?format=jpg&name=large"],
        },
        collected_ymd="20261124",
    )
    assert post is not None
    assert post.canonical_url == "https://x.com/omercheema/status/2124863967549948108"
    assert post.url == "https://x.com/OmerCheema/status/2124863967549948108"
    assert post.source == "omercheema"
    assert post.source_label == "@OmerCheema"
    assert post.source_group == "1st"
    assert post.is_translated is True
    assert post.title == "불과 일주일 전만 해도 메모리 반도체 가격 하락이 언급됐다."
    assert post.image_urls == ["https://pbs.twimg.com/media/abc?format=jpg&name=large"]

    # Timeout and link-only stubs are filtered out.
    assert (
        normalize_twitter_post(
            {"url": "https://x.com/pequityresearch/status/1", "text": "ft timeout"},
            collected_ymd="20261203",
        )
        is None
    )
    assert (
        normalize_twitter_post(
            {"url": "https://x.com/pequityresearch/status/2", "text": "TSMC\n\nhttps://t.co/xyz"},
            collected_ymd="20261203",
        )
        is None
    )


def test_telegram_normalization_empty_skip_and_archive_header_title() -> None:
    # Empty multi-photo album sub-message must be skipped.
    assert (
        normalize_telegram_message(
            {
                "id": 18485,
                "date": "2026-11-06T00:00:05+00:00",
                "text": "   ",
                "views": 3,
                "forwards": 1,
                "url": "https://t.me/aethersemiconductor/18485",
                "has_media": True,
                "media_type": "photo",
            },
            channel_name="aethersemiconductor",
            collected_ymd="20261106",
        )
        is None
    )

    # Archive date header on line 1 combines cleanly with line 2 headline.
    archive_title = extract_telegram_title(
        "🗓 2026.01.13 원문\n\nJP모건) 일본 주식 전략; 사나에노믹스\n\n1. 세부 내용..."
    )
    assert archive_title == "[2026.01.13] JP모건) 일본 주식 전략; 사나에노믹스"

    msg = normalize_telegram_message(
        {
            "id": 4699,
            "date": "2026-10-01T21:33:25+00:00",
            "text": "앤스로픽, 11월 중순 IPO 추진\n\n: 밸류에이션 1.8~2조 달러 거론",
            "views": 18408,
            "forwards": 236,
            "url": "https://t.me/Samsung_Global_AI_SW/4699",
            "has_media": True,
            "media_type": "photo",
        },
        channel_name="Samsung_Global_AI_SW",
        collected_ymd="20261001",
    )
    assert msg is not None
    assert msg.canonical_url == "https://t.me/samsung_global_ai_sw/4699"
    assert msg.url == "https://t.me/Samsung_Global_AI_SW/4699"
    assert msg.source == "samsung_global_ai_sw"
    assert msg.source_label == "Samsung Global AI/SW (@Samsung_Global_AI_SW)"
    assert msg.title == "앤스로픽, 11월 중순 IPO 추진"
    assert msg.published_date == "2026-10-01"
    assert msg.metadata == {
        "views": 18408,
        "forwards": 236,
        "has_media": True,
        "media_type": "photo",
    }


def test_telegram_ahnttena_channel_label_and_digest_title() -> None:
    # Daily digest post (shape of https://t.me/ahnttena/226): the '출근길 안테나 | MM.DD 요일' line is the title.
    digest = normalize_telegram_message(
        {
            "id": 226,
            "date": "2026-11-16T22:14:02+00:00",
            "text": (
                "출근길 안테나 | 11.17 화요일 \n\n① 미국, 해외 데이터센터 통한 중국의 AI 칩 접근 차단\n\n"
                "미국 상무부가 첨단 AI 칩 수출통제 강화 조치를 발표.\n\n"
                "📡 안테나 텔레그램 구독하기: https://t.me/ahnttena"
            ),
            "views": 1500,
            "forwards": 12,
            "url": "https://t.me/ahnttena/226",
            "has_media": True,
            "media_type": "web link",
            "message_ids": [226],
            "photo_urls": [],
        },
        channel_name="ahnttena",
        collected_ymd="20261116",
    )
    assert digest is not None
    assert digest.canonical_url == "https://t.me/ahnttena/226"
    assert digest.source == "ahnttena"
    assert digest.source_label == "안테나 (@ahnttena)"
    assert digest.author == "@ahnttena"
    assert digest.title == "출근길 안테나 | 11.17 화요일"
    assert digest.published_date == "2026-11-16"
    assert digest.metadata == {"views": 1500, "forwards": 12, "has_media": True, "media_type": "web link"}

    # Photo-only post without text is not indexed.
    assert (
        normalize_telegram_message(
            {"id": 294, "date": "2026-12-03T23:18:00+00:00", "text": "", "url": "https://t.me/ahnttena/294",
             "has_media": True, "media_type": "photo", "message_ids": [294], "photo_urls": []},
            channel_name="ahnttena",
            collected_ymd="20261203",
        )
        is None
    )


def test_telegram_meritz_tech_mixed_case_channel_label_and_titles() -> None:
    # The collector file name keeps the mixed-case handle; the channel name is taken as is.
    classified = classify_data_filename("telegram_merITz_tech_20261210.json", default_ymd="20261210")
    assert classified is not None
    assert classified[0] == "telegram"
    assert classified[3] == "20261210"
    assert classified[6] == "merITz_tech"

    def _msg(msg_id: int, text: str, **extra) -> dict:
        return {
            "id": msg_id,
            "date": "2026-12-10T22:05:55+00:00",
            "text": text,
            "views": 9991,
            "forwards": 38,
            "url": f"https://t.me/merITz_tech/{msg_id}",
            "has_media": False,
            "media_type": None,
            "message_ids": [msg_id],
            "photo_urls": [],
            **extra,
        }

    # Broker byline tag on its own line + '▶ topic' (shape of https://t.me/merITz_tech/19881).
    byline_post = normalize_telegram_message(
        _msg(
            19881,
            "[메리츠증권 전기전자/IT부품 양승수, 김지오]\n\n"
            "▶ 11월 대만 AP/ASIC 업체 MediaTek 매출액 발표\n\n"
            "- AI ASIC의 본격적인 양산 출하에 힘입어 월간 매출액 기준 사상 최고치를 경신",
        ),
        channel_name="merITz_tech",
        collected_ymd="20261210",
    )
    assert byline_post is not None
    # Lowercase source / canonical URL (dedup key), real handle in the label, author and t.me link.
    assert byline_post.source == "meritz_tech"
    assert byline_post.source_label == "메리츠 Tech (@merITz_tech)"
    assert byline_post.author == "@merITz_tech"
    assert byline_post.canonical_url == "https://t.me/meritz_tech/19881"
    assert byline_post.url == "https://t.me/merITz_tech/19881"
    assert byline_post.external_id == "19881"
    assert byline_post.title == "[메리츠증권 전기전자/IT부품 양승수, 김지오] 11월 대만 AP/ASIC 업체 MediaTek 매출액 발표"
    assert byline_post.published_date == "2026-12-10"

    # A lowercase channel name (e.g. an older file name) resolves to the same document key and display values.
    lower = normalize_telegram_message(
        _msg(19881, byline_post.clean_content), channel_name="meritz_tech", collected_ymd="20261210"
    )
    assert lower is not None
    assert (lower.canonical_url, lower.url, lower.source_label, lower.author) == (
        byline_post.canonical_url,
        byline_post.url,
        byline_post.source_label,
        byline_post.author,
    )

    # Daily morning note: the first line is the title, the byline below it is body text.
    overnight = normalize_telegram_message(
        _msg(
            19884,
            "Meritz Overnight Tech 2026. 12. 11 (금)\n\n[메리츠증권 반도체/디스플레이 김선우]\n\n★ 메모리 스팟가격",
        ),
        channel_name="merITz_tech",
        collected_ymd="20261210",
    )
    assert overnight is not None
    assert overnight.title == "Meritz Overnight Tech 2026. 12. 11 (금)"

    # A bracketed headline that is not a byline stays the whole title.
    buyback = normalize_telegram_message(
        _msg(19885, "[SK하이닉스 자사주 매매 현황]\n\n-전일(12/10) SK하이닉스의 자사주 매매 체결내역입니다."),
        channel_name="merITz_tech",
        collected_ymd="20261210",
    )
    assert buyback is not None
    assert buyback.title == "[SK하이닉스 자사주 매매 현황]"

    # The chart album posted right after a text post has no text and is not indexed.
    assert (
        normalize_telegram_message(
            _msg(19882, "", has_media=True, media_type="photo", message_ids=[19882, 19883]),
            channel_name="merITz_tech",
            collected_ymd="20261210",
        )
        is None
    )


def test_telegram_title_skips_emoji_only_lines_and_falls_back() -> None:
    # Emoji-only first line (breaking-news marker) is skipped; the next line is the headline.
    assert (
        extract_telegram_title(
            "⚡️⚡️⚡️⚡️⚡️⚡️\n앤트로픽이 기업공개(IPO)를 앞두고 새로운 AI 모델 출시를 검토 중.\n\n세부 내용"
        )
        == "앤트로픽이 기업공개(IPO)를 앞두고 새로운 AI 모델 출시를 검토 중."
    )
    assert extract_telegram_title("❤️❤️❤️\n\n코스피 신고가") == "코스피 신고가"
    assert extract_telegram_title("⚠️⚡️⚡️⚡️⚡️⚡️⚡️⚠️\n[속보] DMZ서 폭발") == "[속보] DMZ서 폭발"
    assert extract_telegram_title("🚨🚨\n→ ➡️ ...\n----\n미 중부사령부, 이란 공격 시작 발표") == (
        "미 중부사령부, 이란 공격 시작 발표"
    )

    # Emoji glued to real text is a normal headline and stays untouched.
    assert extract_telegram_title("🎯 뉴욕증시\n\n- 다우 +0.5%") == "🎯 뉴욕증시"
    assert extract_telegram_title("⚡️⚡️⚡️ 트럼프 “이란 문제 결정 단계”\n\n본문") == "⚡️⚡️⚡️ 트럼프 “이란 문제 결정 단계”"
    # A keycap digit counts as a meaningful character.
    assert extract_telegram_title("1️⃣\n둘째 줄") == "1️⃣"

    # A post with nothing but emoji/symbols falls back to its first non-empty line (never "").
    assert extract_telegram_title("\n  ❤️❤️❤️  \n😉😉😉\n") == "❤️❤️❤️"
    assert extract_telegram_title("?????") == "?????"
    assert extract_telegram_title("   \n\n ") == ""

    msg = normalize_telegram_message(
        {
            "id": 1,
            "date": "2026-11-06T00:00:05+00:00",
            "text": "😭😭😭😭",
            "url": "https://t.me/one_going/1",
        },
        channel_name="one_going",
        collected_ymd="20261106",
    )
    assert msg is not None
    assert msg.title == "😭😭😭😭"
    assert msg.clean_content == "😭😭😭😭"


def test_telegram_title_archive_date_header_with_emoji_line() -> None:
    # Date header -> emoji-only line -> real headline (3-line structure).
    assert (
        extract_telegram_title("🗓 2026.01.13 원문\n⚡️⚡️⚡️⚡️⚡️⚡️\n\nSK하이닉스, 인텔과 미국 내 메모리 생산 협력 논의\n본문")
        == "[2026.01.13] SK하이닉스, 인텔과 미국 내 메모리 생산 협력 논의"
    )
    # Date header followed by a byline tag combines all three parts.
    assert (
        extract_telegram_title("🗓 2026.01.13 원문\n[SK증권 반도체 한동희]\n7월 반도체 수출액 잠정치")
        == "[2026.01.13] [SK증권 반도체 한동희] 7월 반도체 수출액 잠정치"
    )
    # Header only (or header + emoji only) keeps the header line.
    assert extract_telegram_title("🗓 2026.01.13 원문") == "🗓 2026.01.13 원문"
    assert extract_telegram_title("🗓 2026.01.13 원문\n⚡️⚡️⚡️") == "🗓 2026.01.13 원문"


def test_telegram_title_skips_forwarding_preamble() -> None:
    # '제목 [삼성증권]' -> '[Web발신]' -> actual report title (s_esthermobility).
    assert (
        extract_telegram_title(
            "제목 [삼성증권]\n[Web발신]\n[HL만도 2Q26Review: 2027년에 확인될 신규수주] \n\n- 2분기에 역대 최대 매출 달성."
        )
        == "[HL만도 2Q26Review: 2027년에 확인될 신규수주]"
    )
    # '제목 XXX' is skipped only because '[Web발신]' follows it.
    assert (
        extract_telegram_title("제목 테슬라 \n[Web발신] \n[테슬라 3Q26Preview: 벌여 놓은 일은 많은데]\n- 3분기 판매")
        == "[테슬라 3Q26Preview: 벌여 놓은 일은 많은데]"
    )
    assert extract_telegram_title("[Web발신]\n[현대위아: 두번째 전성기 개막]\n- 본문") == "[현대위아: 두번째 전성기 개막]"
    # Forward marker + greeting + self-introduction lines are all skipped.
    assert (
        extract_telegram_title("[Web발신]\n안녕하십니까\n=버블 형성 3단계=\n\n* 본문")
        == "=버블 형성 3단계="
    )
    assert extract_telegram_title("(광고)\n[국제발신]\n신규 펀드 출시 안내") == "신규 펀드 출시 안내"
    assert (
        extract_telegram_title("안녕하세요? 삼성 모빌리티 임은영입니다.\n하반기 전망자료를 발간했습니다.")
        == "하반기 전망자료를 발간했습니다."
    )

    # Ordinary lines that merely contain '제목'/'광고'/'안녕하세요' are kept.
    assert extract_telegram_title("제목) 트럼프는 되고 왜 나는 안되는건데\n본문") == "제목) 트럼프는 되고 왜 나는 안되는건데"
    assert extract_telegram_title("제목 현대차\n본문 첫 줄") == "제목 현대차"
    assert extract_telegram_title("(광고 아님)\n본문") == "(광고 아님)"
    assert extract_telegram_title("안녕하세요 책 발간합니다\n본문") == "안녕하세요 책 발간합니다"

    # Only boilerplate: fall back to the first line instead of an empty title.
    assert extract_telegram_title("[Web발신]") == "[Web발신]"
    assert extract_telegram_title("제목 [삼성증권]\n[Web발신]") == "제목 [삼성증권]"


def test_telegram_title_standalone_tag_combination() -> None:
    # Broker/analyst byline + next headline (leading ▶ decoration stripped).
    assert (
        extract_telegram_title(
            "[메리츠증권 반도체/디스플레이 김선우] \n\n▶ SK하이닉스 청주 공장서 화재…\"불길 잡혀\"\n\n- 1일 오전 화재 발생"
        )
        == '[메리츠증권 반도체/디스플레이 김선우] SK하이닉스 청주 공장서 화재…"불길 잡혀"'
    )
    assert (
        extract_telegram_title("[메리츠증권 반도체/디스플레이 김선우]\n\n[DRAMeXchange 11월 PC DRAM 고정가 발표]\n- 내용")
        == "[메리츠증권 반도체/디스플레이 김선우] [DRAMeXchange 11월 PC DRAM 고정가 발표]"
    )
    # Byline + greeting line + headline: the greeting is skipped.
    assert (
        extract_telegram_title(
            "[교보증권 음식료/화장품 권우정]\n안녕하세요, 금일 코스맥스 2Q26 리뷰 발간했습니다. 전 법인이 호조\n코스맥스(192820)"
        )
        == "[교보증권 음식료/화장품 권우정] 코스맥스(192820)"
    )
    # Corner tag + greeting (skipped) + short headline line.
    assert (
        extract_telegram_title(
            "[Japan Market Comment]\n\n안녕하세요. 삼성증권 리서치센터에서 일본 주식시장을 담당하고 있는 이창희입니다. "
            "오늘의 일본 소식 공유해 드리오니 아래 내용 확인 부탁드립니다.\n\nTOPIX　　　4,096.78　　-0.34%"
        )
        == "[Japan Market Comment] TOPIX 4,096.78 -0.34%"
    )
    assert extract_telegram_title("[Official]\nKevin Warsh 차기 연준 의장으로 지명") == (
        "[Official] Kevin Warsh 차기 연준 의장으로 지명"
    )

    # Corner tag followed by a bullet / numbered section / note is not joined.
    assert extract_telegram_title("[Memory]\n* 피어슨 ceo 코멘트 기다리는 중") == "[Memory]"
    assert extract_telegram_title("[Japan Market Comment]\n① Market & Company News\n■ 내용") == "[Japan Market Comment]"
    assert extract_telegram_title("[10월 FOMC 의사록]\n■ 통화정책\n• 대부분 동결 지지") == "[10월 FOMC 의사록]"
    # Corner tag followed by a long paragraph keeps the tag (the tag itself carries the topic).
    long_para = "역시나 문제는 에너지. 9월 CPI는 전월 대비 0.6% 상승했고 전년 대비로는 3.7%를 기록. 근원은 전월 대비 0.3%로 예상치를 웃돌았음."
    assert extract_telegram_title(f"[9월 CPI와 인플레 세부 흐름]\n{long_para}") == "[9월 CPI와 인플레 세부 흐름]"
    # A URL or a too-short fragment is never joined.
    assert extract_telegram_title("[SK증권 해외주식 박제민]\nhttps://example.com/report.pdf") == "[SK증권 해외주식 박제민]"
    assert extract_telegram_title("[Apple 이슈]\n가격") == "[Apple 이슈]"
    # ...but a byline tag has no topic of its own, so even a short report title is joined.
    assert extract_telegram_title("[SK증권 반도체 한동희, 손 건]\n되돌림\n코어위브에서 확인된 우려의 완화") == (
        "[SK증권 반도체 한동희, 손 건] 되돌림"
    )

    # '[속보] 제목' already has a headline after the closing bracket: not joined.
    assert extract_telegram_title("[속보] 엔비디아 차세대 루빈 공개\n\n엔비디아가 오늘 발표했다.") == "[속보] 엔비디아 차세대 루빈 공개"
    # Bracketed headlines (commas, quotes, ellipsis, colon, padded, '증권' inside words) are not tags.
    assert (
        extract_telegram_title("[미 하원, 중국 AI칩 수출허가 공개…엔비디아·AMD 88만개 승인]\n*미국 정부, 87만9,000개 승인")
        == "[미 하원, 중국 AI칩 수출허가 공개…엔비디아·AMD 88만개 승인]"
    )
    assert (
        extract_telegram_title("[메타 3분기 실적 예상 상회, 광고 성장 지속과 AI 투자 확대]\n3분기 주요 실적")
        == "[메타 3분기 실적 예상 상회, 광고 성장 지속과 AI 투자 확대]"
    )
    assert (
        extract_telegram_title("[Kioxia(285A·도쿄증권거래소) — 매도 주문 집중에 따른 거래 미체결]\n키옥시아에 매도 주문 집중")
        == "[Kioxia(285A·도쿄증권거래소) — 매도 주문 집중에 따른 거래 미체결]"
    )
    assert extract_telegram_title("[ 구글 나노바나나2 공개 ]\n새벽에 공개된 소식입니다") == "[ 구글 나노바나나2 공개 ]"

    # A standalone tag with nothing else (short post) falls back to the tag itself.
    assert extract_telegram_title("[코스피 매수 사이드카 발동 🚨]") == "[코스피 매수 사이드카 발동 🚨]"
    assert extract_telegram_title("[메리츠증권 반도체/디스플레이 김선우]\n⚡️⚡️⚡️") == "[메리츠증권 반도체/디스플레이 김선우]"
    assert extract_telegram_title("[SK증권 반도체 한동희]\n안녕하세요, SK증권 반도체 한동희입니다.") == "[SK증권 반도체 한동희]"


def test_telegram_title_byline_stock_code_colon_appends_report_subtitle() -> None:
    # Byline + '종목(코드):' topic: the report subtitle on the next line is appended (I3-1 follow-up).
    assert (
        extract_telegram_title(
            "[메리츠증권 전기전자/IT부품 양승수] \n\n삼성전기(009150): \nCPU의 아래에는 ABF, 옆에는 MLCC\n\n"
            "▶ 3Q26 Preview: 환율을 이기는 업황 \n\n- 3Q26 실적은 매출액 3.82조원"
        )
        == "[메리츠증권 전기전자/IT부품 양승수] 삼성전기(009150): CPU의 아래에는 ABF, 옆에는 MLCC"
    )
    # A space before the colon and overseas tickers ('5706.JP', '2327.TT') work the same way.
    assert (
        extract_telegram_title("[메리츠증권 전기전자/IT부품 양승수]\n코리아써키트(007810) : \nSoCAMM이 틔워줄 숨통\n▶ 3Q26 Preview")
        == "[메리츠증권 전기전자/IT부품 양승수] 코리아써키트(007810) : SoCAMM이 틔워줄 숨통"
    )
    assert (
        extract_telegram_title("[메리츠증권 전기전자/IT부품 양승수]\nYageo (2327.TT):\n수동부품, 계절성이 사라지다\n- 내용")
        == "[메리츠증권 전기전자/IT부품 양승수] Yageo (2327.TT): 수동부품, 계절성이 사라지다"
    )
    # Without a byline, a first line that is exactly '종목(코드):' gets its subtitle too.
    assert extract_telegram_title("해성디에스(195870): \n마지막 약점을 채우다 \n\n▶ 3Q26 Preview: 리드프레임") == (
        "해성디에스(195870): 마지막 약점을 채우다"
    )
    # The appended part is still subject to the 80-char limit.
    long_sub = extract_telegram_title(
        "[메리츠증권 전기전자/IT부품 양승수]\nMitsui Kinzoku(5706.JP):\n‘HVLP 동박’ FY2027 판매 목표 FY2025년 조기 달성 예상\n- 내용"
    )
    assert long_sub == "[메리츠증권 전기전자/IT부품 양승수] Mitsui Kinzoku(5706.JP): ‘HVLP 동박’ FY2027 판매 목표 FY2025년 조…"

    # Not appended: the next line is a bullet / section marker / URL, or there is no next line.
    assert extract_telegram_title("[메리츠증권 전기전자/IT부품 양승수]\n심텍(222800):\n▶ 신규시설 투자 공시") == (
        "[메리츠증권 전기전자/IT부품 양승수] 심텍(222800):"
    )
    assert extract_telegram_title("[메리츠증권 전기전자/IT부품 양승수]\n심텍(222800):\n- 8월 25일 심텍은 투자를 발표") == (
        "[메리츠증권 전기전자/IT부품 양승수] 심텍(222800):"
    )
    assert extract_telegram_title("[메리츠증권 전기전자/IT부품 양승수]\n심텍(222800):\nhttps://example.com/r.pdf") == (
        "[메리츠증권 전기전자/IT부품 양승수] 심텍(222800):"
    )
    assert extract_telegram_title("[메리츠증권 전기전자/IT부품 양승수]\n심텍(222800):") == (
        "[메리츠증권 전기전자/IT부품 양승수] 심텍(222800):"
    )
    # Speaker / section lines ending in ':' without a byline or a ticker keep the first line (unchanged rule).
    assert extract_telegram_title("트럼프:\n이란과 관련해 우리가 하던 일을 끝까지 마무리해야 할 수도 있다.") == "트럼프:"
    assert extract_telegram_title("립 부 탄(인텔 CEO) : \n\n현재 AI의 가장 큰 제약은 메모리") == "립 부 탄(인텔 CEO) :"
    assert extract_telegram_title("ASML 2025년 4분기 실적:\n• 매출: 97억 2천만 유로") == "ASML 2025년 4분기 실적:"
    # A corner tag topic ending in ':' is not extended (only bylines are).
    assert extract_telegram_title("[기타]\n인버터, 컨버터 등의 전력:\n루빈 파워랙 등장") == "[기타] 인버터, 컨버터 등의 전력:"
    # A ticker line followed by a headline that already continues on the same line stays as is.
    assert extract_telegram_title("[메리츠증권 전기전자/IT부품 양승수]\n비에이치 (090460) : 2026년을 향한 성장 궤도 유지") == (
        "[메리츠증권 전기전자/IT부품 양승수] 비에이치 (090460) : 2026년을 향한 성장 궤도 유지"
    )


def test_telegram_title_emoji_prefixed_byline_tag_is_joined() -> None:
    # '📮 [byline]' is treated like a bare byline tag; the pictograph is dropped from the title.
    assert (
        extract_telegram_title("📮[메리츠증권 자동차 김준성]\n엔비디아 박민우, 현대차 차기 AVP 본부장 내정\nhttps://m.mk.co.kr/news/1")
        == "[메리츠증권 자동차 김준성] 엔비디아 박민우, 현대차 차기 AVP 본부장 내정"
    )
    assert (
        extract_telegram_title("🎯 [지엘리서치 공지사항]\n3분기 실적 시즌 대응 등으로 주간 정기 리포트 발간은 한 주 쉬어갑니다.")
        == "[지엘리서치 공지사항] 3분기 실적 시즌 대응 등으로 주간 정기 리포트 발간은 한 주 쉬어갑니다."
    )
    # A short corner tag after a pictograph follows the corner rule (headline-like next line only).
    assert extract_telegram_title("🎯 [KOSDAQ CONNECT 2026]\n코스닥시장 개설 30주년 기념행사 DAY 2 참석\n· 내용") == (
        "[KOSDAQ CONNECT 2026] 코스닥시장 개설 30주년 기념행사 DAY 2 참석"
    )
    # Strategist byline '(투자)전략 <name>' without a broker keyword; a bare date line is skipped.
    assert (
        extract_telegram_title("📮 [메리츠 선진국 투자전략 황수욱]\n2025.8.28\n엔비디아 2Q25 실적발표\n(자료) https://tinyurl.com/x")
        == "[메리츠 선진국 투자전략 황수욱] 엔비디아 2Q25 실적발표"
    )
    assert extract_telegram_title("📮 [메리츠 투자전략 황수욱]\n2026.8.10\n미국 S/W 실적 특이점과 수혜 산업") == (
        "[메리츠 투자전략 황수욱] 미국 S/W 실적 특이점과 수혜 산업"
    )
    assert (
        extract_telegram_title("📮[메리츠증권 이차전지/석유화학 노우호]\n2026.10.15(목)\n<LG에너지솔루션: Long Trading 구간>")
        == "[메리츠증권 이차전지/석유화학 노우호] <LG에너지솔루션: Long Trading 구간>"
    )
    # The analyst's own self-introduction after a byline is skipped (whole line or leading sentence).
    assert (
        extract_telegram_title(
            "📮 [메리츠증권 반도체/디스플레이 김선우]\n메리츠 김선우입니다. 메모리 산업에 찾아온 AI 수요 둔화 우려에도 견조한 수급"
        )
        == "[메리츠증권 반도체/디스플레이 김선우] 메모리 산업에 찾아온 AI 수요 둔화 우려에도 견조한 수급"
    )
    assert (
        extract_telegram_title("[메리츠증권 전기전자/IT부품 양승수]\n안녕하세요.\n메리츠증권 양승수 연구원입니다.\n\n경쟁사 코멘트 공유드립니다.")
        == "[메리츠증권 전기전자/IT부품 양승수] 경쟁사 코멘트 공유드립니다."
    )
    assert (
        extract_telegram_title("[메리츠증권 IT 소재장비 김동관]\n메리츠증권 IT 소재장비 김동관입니다.\n금일 2027년 전망 자료를 발간했습니다.")
        == "[메리츠증권 IT 소재장비 김동관] 금일 2027년 전망 자료를 발간했습니다."
    )
    # ...but a '…입니다' sentence that does not introduce the tag's analyst is the topic itself.
    assert (
        extract_telegram_title("[메리츠증권 IT 소재장비 김동관]\nAI 인프라 투자 확장은 여전히 강세입니다. 반도체 성장도 의심의 여지가 없습니다.")
        == "[메리츠증권 IT 소재장비 김동관] AI 인프라 투자 확장은 여전히 강세입니다. 반도체 성장도 의심의 여지가 없습니다."
    )
    assert extract_telegram_title("[메리츠증권 반도체/디스플레이 김선우]\n박선우입니다. 오늘의 코멘트") == (
        "[메리츠증권 반도체/디스플레이 김선우] 박선우입니다. 오늘의 코멘트"
    )

    # Unchanged: no topic line (URL only) keeps the original line with its pictograph.
    assert extract_telegram_title("📮 [메리츠 투자전략 황수욱]\nhttps://tinyurl.com/x") == "📮 [메리츠 투자전략 황수욱]"
    # Unchanged: a pictograph before a bracketed headline / long notice, or a bullet before a tag.
    assert extract_telegram_title("📌 [투자 면책 및 이용 안내]\n본 채널은 정보 제공 목적으로 운영됩니다.") == "📌 [투자 면책 및 이용 안내]"
    assert extract_telegram_title("🎯 [주간 증시 전망_ 8월 2주차]\n주요 경제지표 발표, 이벤트 일정 및 투자전략") == (
        "🎯 [주간 증시 전망_ 8월 2주차]"
    )
    assert extract_telegram_title("* [Memory]\n피어슨 CEO 코멘트") == "* [Memory]"
    # Unchanged: a pictograph followed by text (not a lone tag) is a headline in its own right.
    assert extract_telegram_title("🎯 뉴욕증시\n다우 +0.5%") == "🎯 뉴욕증시"
    # Unchanged: a bracketed headline ending in '전략' is not a strategist byline.
    assert extract_telegram_title("[AI 추론 시대 새로운 메모리 계층 선점 전략]\n내용이 이어진다") == (
        "[AI 추론 시대 새로운 메모리 계층 선점 전략]"
    )


def test_telegram_title_date_line_is_skipped_only_after_a_tag() -> None:
    # After a standalone tag a bare date line names no topic and is skipped (corner tags too).
    assert extract_telegram_title("[Weekly Note]\n2026.9.7\n메모리 주가 반등 시사점") == "[Weekly Note] 메모리 주가 반등 시사점"
    assert extract_telegram_title("[메리츠 투자전략 황수욱]\n2026.10.15(목)\n급락 코멘트와 대응 전략") == (
        "[메리츠 투자전략 황수욱] 급락 코멘트와 대응 전략"
    )
    # A tag followed only by a date keeps the tag.
    assert extract_telegram_title("[메리츠 투자전략 황수욱]\n2026.9.7") == "[메리츠 투자전략 황수욱]"

    # Unchanged: a first line that is a date / time stamp stays the title. Disclosure-bot forwards
    # ('2026.12.09 07:53:51' + '기업명: …') would otherwise all collapse to '기업명: 회사(시가총액 …)' and
    # same-day disclosures of one company would share a title (I1-3 near-duplicate suppression uses titles).
    bot = "2026.12.09 07:53:51\n기업명: 삼성전자(시가총액: 1,088조 5,771억) A005930\n보고서명: 타법인주식및출자증권취득결정"
    assert extract_telegram_title(bot) == "2026.12.09 07:53:51"
    assert extract_telegram_title("2026.01.12\nLFUS (LITTELFUSE, INC) :\nNVIDIA 800V DC Power 수혜") == "2026.01.12"
    # Unchanged: a date followed by text on the same line, and the archive header rule.
    overnight = "Meritz Overnight Tech 2026. 12. 11 (금)"
    assert extract_telegram_title(f"{overnight}\n내용") == overnight
    assert extract_telegram_title("2026.7.27 (월) 장 마감 코멘트\n내용") == "2026.7.27 (월) 장 마감 코멘트"
    assert extract_telegram_title("🗓 2026.01.13 원문\n헤드라인") == "[2026.01.13] 헤드라인"

    # The real ingestion path uses the same title (body is stored unchanged).
    raw = {
        "id": 18378,
        "date": "2026-08-27T22:10:00+00:00",
        "text": "📮 [메리츠 투자전략 황수욱]\n2026.8.27\n엔비디아 2Q26 실적발표\n(자료) https://tinyurl.com/46rp85zz",
        "url": "https://t.me/merITz_tech/18378",
    }
    rec = normalize_telegram_message(raw, channel_name="merITz_tech", collected_ymd="20260828")
    assert rec is not None
    assert rec.title == "[메리츠 투자전략 황수욱] 엔비디아 2Q26 실적발표"
    assert rec.clean_content.startswith("📮 [메리츠 투자전략 황수욱]")


def test_telegram_title_max_len_truncation() -> None:
    long_line = "가" * 100
    title = extract_telegram_title(long_line)
    assert len(title) == 80
    assert title == "가" * 79 + "…"

    # Exactly max_len is kept as is.
    assert extract_telegram_title("나" * 80) == "나" * 80

    # The joined '[tag] headline' is truncated as a whole, with trailing spaces stripped before '…'.
    joined = extract_telegram_title(
        "[메리츠증권 전기전자/IT부품 양승수]\n어제 장 초반 두산 전자BG가 북미 NV사 공급망에서 탈락하고, 중국 CCL 업체가 해당 물량을 독점 공급한다는 내용이 확산"
    )
    assert joined == (
        "[메리츠증권 전기전자/IT부품 양승수] 어제 장 초반 두산 전자BG가 북미 NV사 공급망에서 탈락하고, 중국 CCL 업체가 해당 물량을 독점…"
    )
    assert len(joined) <= 80
    assert not joined[:-1].endswith(" ")

    assert extract_telegram_title("⚡️⚡️⚡️\n" + "다" * 30, max_len=10) == "다" * 9 + "…"


def test_filename_classification_edge_cases() -> None:
    # SemiAnalysis_ ends with an underscore -> SemiAnalysis__posts.json
    semi = classify_data_filename("SemiAnalysis__posts.json", default_ymd="20261117")
    assert semi is not None
    assert semi[0] == "twitter"
    assert semi[1] == "twitter_posts"
    assert semi[6] == "SemiAnalysis_"

    # summarized_posts.json must NOT be classified as a user's _posts.json
    summ = classify_data_filename("summarized_posts.json", default_ymd="20261117")
    assert summ is not None
    assert summ[1] == "twitter_summary"
    assert summ[6] is None

    # Underscores inside Telegram channel name parse accurately
    tele = classify_data_filename("telegram_Samsung_Global_AI_SW_20261003.json", default_ymd="20261001")
    assert tele is not None
    assert tele[0] == "telegram"
    assert tele[3] == "20261003"
    assert tele[6] == "Samsung_Global_AI_SW"

    assert classify_data_filename("login_error_page_0512.html", default_ymd="20261117") is None


# Real collector output (tech_news_telegram, bornlupin #21577 on 2026-12-13): three "* " lines.
TELEGRAM_SUMMARY_SAMPLE = (
    "* TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정\n"
    "* 리얼텍 등 IC 설계 업체들, 원가 상승 반영해 고객사 대상 공급가 인상 계획\n"
    "* 한국 파운드리 생산 축소와 주문 이동으로 성숙 공정 수급이 빠듯해진 상황"
)


def _telegram_long_post(**extra: object) -> dict:
    raw: dict = {
        "id": 21577,
        "date": "2026-12-13T23:26:09+00:00",
        "text": "파운드리·IC 설계 단가 내년 1분기에도 인상… 반도체 시장 수요 여전\n\n가격 인상 동향 및 시장 의미",
        "views": 6943,
        "forwards": 53,
        "url": "https://t.me/bornlupin/21577",
        "has_media": True,
        "media_type": "web link",
        "message_ids": [21577],
        "photo_urls": [],
    }
    raw.update(extra)
    return raw


def test_clean_telegram_summary_table() -> None:
    # Missing / null / non-string values never raise and become None.
    assert clean_telegram_summary(None) is None
    for bad in (["* a", "* b"], 3, 1.5, True, {"text": "* a"}, b"* a"):
        assert clean_telegram_summary(bad) is None
    # Blank strings.
    assert clean_telegram_summary("") is None
    assert clean_telegram_summary("   \n\t ") is None
    assert clean_telegram_summary("\xa0\xa0") is None
    # API error placeholders (shared _is_api_error_text filter).
    assert clean_telegram_summary("Error during API call.") is None
    assert clean_telegram_summary("  Error during API call. 429 quota") is None
    assert clean_telegram_summary("요약 실패: timeout") is None
    # Valid summaries keep line markers and line breaks; only NBSP and outer whitespace change.
    assert clean_telegram_summary(TELEGRAM_SUMMARY_SAMPLE) == TELEGRAM_SUMMARY_SAMPLE
    assert clean_telegram_summary(f"\n  {TELEGRAM_SUMMARY_SAMPLE}  \n") == TELEGRAM_SUMMARY_SAMPLE
    assert clean_telegram_summary("* 첫\xa0줄\n- 둘째 줄\n\n3. 셋째 줄 ") == "* 첫 줄\n- 둘째 줄\n\n3. 셋째 줄"
    # No line-count / format validation.
    assert clean_telegram_summary("한 줄짜리 요약") == "한 줄짜리 요약"
    # Matches clean_news_summary for string input.
    for value in ("", " x ", "Error during API call.", TELEGRAM_SUMMARY_SAMPLE):
        assert clean_telegram_summary(value) == clean_news_summary(value)


def test_normalize_telegram_message_passes_collector_summary() -> None:
    with_summary = normalize_telegram_message(
        _telegram_long_post(summary=TELEGRAM_SUMMARY_SAMPLE), channel_name="bornlupin", collected_ymd="20261213"
    )
    assert with_summary is not None
    assert with_summary.summary == TELEGRAM_SUMMARY_SAMPLE

    missing = normalize_telegram_message(_telegram_long_post(), channel_name="bornlupin", collected_ymd="20261213")
    null = normalize_telegram_message(
        _telegram_long_post(summary=None), channel_name="bornlupin", collected_ymd="20261213"
    )
    broken = normalize_telegram_message(
        _telegram_long_post(summary=["* a"]), channel_name="bornlupin", collected_ymd="20261213"
    )
    assert missing is not None and null is not None and broken is not None
    assert missing.summary is None and null.summary is None and broken.summary is None
    # The summary is the only field that differs; everything else matches the summary-less record.
    assert replace(with_summary, summary=None) == missing == null == broken
