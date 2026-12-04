"""Unit tests for News, X(Twitter), and Telegram text normalizers and URL canonicalizers."""

from __future__ import annotations

from app.ingestion.local_loader import classify_data_filename
from app.ingestion.normalizer import (
    clean_news_content,
    clean_news_summary,
    clean_tweet_title_or_summary,
    clean_tweet_translation,
    clean_zdnet_title,
    extract_telegram_title,
    normalize_news_article,
    normalize_telegram_message,
    normalize_twitter_post,
)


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
