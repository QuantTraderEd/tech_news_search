"""F1-2 RAG subject comparison ("A vs B"): detection, plan, merge, prompt, echo, query-vector injection and service.

No Gemini call: temporary DBs, fake embedders and generators, and a scripted retriever for the service tests.
"""

from __future__ import annotations

import random
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest

from app.config import DEFAULT_RAG_COMPARE_JOINT_EXTRA_DOCS, Settings, get_settings
from tests.test_rag import _seed_rag_db, _topic_embed_fn
from app.api.schemas import RagConversation
from app.rag.compare import (
    COMPARE_RULES,
    Detection,
    ComparePlan,
    CompareInput,
    MergedGroups,
    merge_groups,
    comparison_echo,
    plan_comparison,
    detect_comparison,
    build_compare_user_prompt,
)
from app.rag.excerpt import EXCERPT_NOTE
from app.rag.service import _NO_DOCS_MESSAGE, _SYSTEM_INSTRUCTION, RagService
from app.rag.embedder import GeminiEmbedder
from app.rag.followup import ConversationInput, topic_text, validate_conversation
from app.rag.retriever import EMBED_QUESTION, RetrievedDoc, HybridRetriever
from app.search.synonyms import DEFAULT_DICTIONARY, build_synonym_dictionary
from app.search.repository import SearchFilters
from tests.test_rag_followup import TURN1, LEDGER, DEVELOP_LOG_RE, _conv, _events, _service, _strip_elapsed
from app.cli.usage_digest_cli import parse_question_text

# (질문, 규칙, 대상, 대상별 검색 글). `대` 보정을 넣은 시제품의 출력 그대로다(2026-12-25, develop 5e9fe0f).
POSITIVE = [
    ("CoWoS vs EMIB", "vs_connector", ("CoWoS", "EMIB"), ("CoWoS", "EMIB")),
    ("CoWoS vs EMIB 생산량 비교", "vs_connector", ("CoWoS", "EMIB"), ("CoWoS 생산량", "EMIB 생산량")),
    ("엔비디아 블랙웰 vs 구글 TPU 성능 비교", "vs_connector", ("엔비디아 블랙웰", "구글 TPU"), ("엔비디아 블랙웰 성능", "구글 TPU 성능")),
    ("삼성전자 SK하이닉스 HBM4 경쟁력 비교", "dictionary", ("삼성전자", "SK하이닉스"), ("삼성전자 HBM4 경쟁력", "SK하이닉스 HBM4 경쟁력")),
    ("삼성전자 vs SK하이닉스 HBM4 경쟁력 비교", "vs_connector", ("삼성전자", "SK하이닉스"), ("삼성전자 HBM4 경쟁력", "SK하이닉스 HBM4 경쟁력")),
    ("삼성전자와 SK하이닉스의 HBM4 경쟁력 비교", "join_particle", ("삼성전자", "SK하이닉스"), ("삼성전자 HBM4 경쟁력", "SK하이닉스 HBM4 경쟁력")),
    ("HBM4 수율 삼성전자 vs SK하이닉스", "vs_connector", ("삼성전자", "SK하이닉스"), ("삼성전자 HBM4 수율", "SK하이닉스 HBM4 수율")),
    ("삼성전자 HBM4 vs SK하이닉스 HBM4", "vs_connector", ("삼성전자 HBM4", "SK하이닉스 HBM4"), ("삼성전자 HBM4", "SK하이닉스 HBM4")),
    ("DRAM 가격 vs NAND 가격 전망", "vs_connector", ("DRAM 가격", "NAND 가격"), ("DRAM 가격 전망", "NAND 가격 전망")),
    ("삼성전자 파운드리 vs TSMC", "vs_connector", ("삼성전자", "TSMC"), ("삼성전자 파운드리", "TSMC 파운드리")),
    ("엔비디아 vs AMD AI 가속기 점유율", "vs_connector", ("엔비디아", "AMD"), ("엔비디아 AI 가속기 점유율", "AMD AI 가속기 점유율")),
    ("TSMC N2 vs 삼성 2나노 수율 비교", "vs_connector", ("TSMC N2", "삼성 2나노"), ("TSMC N2 수율", "삼성 2나노 수율")),
    ("TSMC 대 삼성 파운드리 2나노", "vs_connector", ("TSMC", "삼성"), ("TSMC 파운드리 2나노", "삼성 파운드리 2나노")),
    ("TSMC와 인텔 파운드리 비교", "join_particle", ("TSMC", "인텔"), ("TSMC 파운드리", "인텔 파운드리")),
    ("CoWoS와 EMIB 차이", "join_particle", ("CoWoS", "EMIB"), ("CoWoS", "EMIB")),
    ("DDR4와 DDR5 가격 차이", "join_particle", ("DDR4", "DDR5"), ("DDR4 가격", "DDR5 가격")),
    ("HBM3E랑 HBM4 차이점 알려줘", "join_particle", ("HBM3E", "HBM4"), ("HBM3E", "HBM4")),
    ("DRAM NAND 가격 전망 비교", "dictionary", ("DRAM", "NAND"), ("DRAM 가격 전망", "NAND 가격 전망")),
    ("엔비디아 AMD 브로드컴 AI 칩 매출 비교", "dictionary", ("엔비디아", "AMD", "브로드컴"), ("엔비디아 AI 칩 매출", "AMD AI 칩 매출", "브로드컴 AI 칩 매출")),
    ("삼성전자 vs SK하이닉스 vs 마이크론 HBM 점유율", "vs_connector", ("삼성전자", "SK하이닉스", "마이크론"), ("삼성전자 HBM 점유율", "SK하이닉스 HBM 점유율", "마이크론 HBM 점유율")),
    ("TSMC vs 삼성 vs 인텔 2나노급 공정 비교", "vs_connector", ("TSMC", "삼성", "인텔"), ("TSMC 2나노급 공정", "삼성 2나노급 공정", "인텔 2나노급 공정")),
    ("오픈AI vs 앤스로픽 매출", "vs_connector", ("오픈AI", "앤스로픽"), ("오픈AI 매출", "앤스로픽 매출")),
    ("클로드와 제미나이 코딩 성능 비교", "join_particle", ("클로드", "제미나이"), ("클로드 코딩 성능", "제미나이 코딩 성능")),
    ("Blackwell versus TPU", "vs_connector", ("Blackwell", "TPU"), ("Blackwell", "TPU")),
    ("$MU vs $SNDK 실적", "vs_connector", ("$MU", "$SNDK"), ("$MU 실적", "$SNDK 실적")),
    ("구글과 메타의 AI 인프라 투자 비교해줘", "join_particle", ("구글", "메타"), ("구글 AI 인프라 투자", "메타 AI 인프라 투자")),
    ("마이크론 vs 인텔 실적 비교", "vs_connector", ("마이크론", "인텔"), ("마이크론 실적", "인텔 실적")),
    ("애플 vs 메타 AI 전략 비교", "vs_connector", ("애플", "메타"), ("애플 AI 전략", "메타 AI 전략")),
    ("한미반도체 vs 한화세미텍 TC본더", "vs_connector", ("한미반도체", "한화세미텍"), ("한미반도체 TC본더", "한화세미텍 TC본더")),
    # 알려진 한계: 기대는 ("유리기판", "실리콘 인터포저")지만 양쪽 토큰 수를 맞추는 규칙이 B를 한 토큰으로 자른다.
    ("유리기판 vs 실리콘 인터포저 장단점 비교", "vs_connector", ("유리기판", "실리콘"), ("유리기판 인터포저 장단점", "실리콘 인터포저 장단점")),
    ("엔비디아 블랙웰 현황 vs 구글 TPU 현황", "vs_connector", ("엔비디아 블랙웰", "구글 TPU"), ("엔비디아 블랙웰 현황", "구글 TPU 현황")),
    ("2026년 vs 2027년 HBM 수요 전망", "vs_connector", ("2026년", "2027년"), ("2026년 전망 HBM 수요", "2027년 전망 HBM 수요")),
    ("최근 삼성전자 vs SK하이닉스 HBM4 수율", "vs_connector", ("삼성전자", "SK하이닉스"), ("삼성전자 최근 HBM4 수율", "SK하이닉스 최근 HBM4 수율")),
    ("지난달 삼성전자 vs SK하이닉스 실적", "vs_connector", ("삼성전자", "SK하이닉스"), ("삼성전자 지난달 실적", "SK하이닉스 지난달 실적")),
    # 대소문자, 쉼표, 화면 예시 칩, `대` 보정을 통과하는 문장
    ("삼성전자 VS SK하이닉스", "vs_connector", ("삼성전자", "SK하이닉스"), ("삼성전자", "SK하이닉스")),
    ("삼성전자, SK하이닉스 비교", "dictionary", ("삼성전자", "SK하이닉스"), ("삼성전자", "SK하이닉스")),
    ("엔비디아 블랙웰 vs 구글 TPU 비교", "vs_connector", ("엔비디아 블랙웰", "구글 TPU"), ("엔비디아 블랙웰", "구글 TPU")),
    ("삼성전자 대 SK하이닉스", "vs_connector", ("삼성전자", "SK하이닉스"), ("삼성전자", "SK하이닉스")),
    ("B200 대 H100 성능", "vs_connector", ("B200", "H100"), ("B200 성능", "H100 성능")),
]

NEGATIVE = [
    ("지난달 DRAM 전망 vs 이번 주 전망 비교", "time_expression"),
    ("3분기 vs 4분기 DRAM 가격", "time_expression"),
    ("11월 vs 12월 HBM 수급 전망", "time_expression"),
    ("상반기 vs 하반기 파운드리 수주", "time_expression"),
    ("작년 vs 올해 AI 투자", "time_expression"),
    ("어제 vs 오늘 반도체 주가", "time_expression"),
    ("11월과 12월 HBM 전망 비교", "time_expression"),
    ("삼성전자 3분기 vs SK하이닉스 4분기 실적", "time_expression"),
    ("2027 2028년 글로벌 전력 수급 격차를 비교해 줄 수 있나요", "not_detected"),
    ("HBM 가격과 수급 전망 비교", "not_detected"),
    ("증권사별 목표주가 차이", "not_detected"),
    ("vs", "not_detected"),
    ("비교", "not_detected"),
    ("DDR5 RDIMM 현물가와 계약가의 괴리 원인은 무엇인가요?", "no_cue"),
    ("DDR4와 DDR5 주요 제품별 가격 변동 폭을 표로 정리해 줘", "no_cue"),
    ("SK하이닉스 인텔 오하이오 공장 인수", "no_cue"),
    ("앤스로픽 IPO 공모가와 시장 반응", "no_cue"),
    ("유리기판 양산 일정과 주요 업체", "no_cue"),
    ("TSMC 2나노 양산 일정과 고객사", "no_cue"),
    ("엔비디아 HBM 공급망 및 패키징 동향", "no_cue"),
    ("삼성전자 전년 대비 영업이익", "no_cue"),
    ("회사별 CoWoS 할당량", "no_cue"),
    ("삼성전자 목표가 추이", "no_cue"),
    ("", "no_cue"),
    ("삼성전자vsSK하이닉스", "no_cue"),  # 붙여 쓴 vs는 단서가 아니다
    ("삼성전자 vs", "empty_side"),
    ("vs SK하이닉스", "empty_side"),
    ("삼성전자 vs 삼성전자", "same_side"),
    ("A vs B vs C vs D", "too_many_sides"),
]

UNIT_WORD = [  # 수량 단위 `대`는 연결어가 아니다(4.3절 보정)
    "한미반도체 TC본더 30 대 수주",
    "ASML EUV 장비 50 대 출하 전망",
    "TC본더 몇 대 발주했나",
    "엔비디아 GPU 100만 대 판매",
    "원/달러 환율 1400원 대 진입",
    "삼성전자 대",
    "미국 대 중국 반도체 규제",  # 알려진 한계: 사전에 없는 한글 대상
]


@pytest.mark.parametrize(("question", "rule", "sides", "side_texts"), POSITIVE)
def test_detect_positive_cases(question, rule, sides, side_texts) -> None:
    d = detect_comparison(question)
    assert (d.applied, d.reason, d.sides, d.side_texts) == (True, rule, sides, side_texts)


@pytest.mark.parametrize(("question", "reason"), NEGATIVE)
def test_detect_negative_cases(question, reason) -> None:
    assert detect_comparison(question) == Detection(False, reason)


@pytest.mark.parametrize("question", UNIT_WORD)
def test_unit_word_dae_is_not_a_connector(question) -> None:
    assert detect_comparison(question) == Detection(False, "no_cue")


@pytest.mark.parametrize(
    "question",
    [
        # 앞뒤 낱말이 모두 개체 꼴이라 수량 검사만이 걸러 낸다
        "한미반도체 TC본더 30 대 SK하이닉스 공급",
        "DRAM 현물가 $30 대 HBM 가격",
        "SK하이닉스 총50 대 TC본더 발주",
        "한화세미텍 약30 대 SK하이닉스 공급",
        "TC본더 +20 대 SK하이닉스 공급",
        "엔비디아 GPU 100만 대 AMD 공급",
        "환율 1400원 대 DRAM 가격",
        "DRAM 현물가 ₩3000 대 HBM 가격",
        "DRAM 현물가 ~€20 대 HBM 가격",
        "TC본더 최대30 대 SK하이닉스 공급",
        "TC본더 연50 대 SK하이닉스 공급",
        "TC본더 ¥30 대 SK하이닉스 공급",
        "TC본더 -30 대 SK하이닉스 공급",
        "TC본더 최소30 대 SK하이닉스 공급",
        "TC본더 각30 대 SK하이닉스 공급",
    ],
)
def test_quantity_before_dae_is_not_a_connector(question) -> None:
    assert detect_comparison(question) == Detection(False, "no_cue")


def test_dae_between_two_names_is_a_connector() -> None:
    for question, sides in (
        ("B200 대 H100 성능", ("B200", "H100")),  # 영문자로 시작하면 수량이 아니다
        ("제미나이3 대 GPT5", ("제미나이3", "GPT5")),  # 수량 접두어가 아닌 한글로 시작하면 이름이다
        ("클로드4 대 GPT5", ("클로드4", "GPT5")),
        ("$MU 대 $SNDK 실적", ("$MU", "$SNDK")),
        ("TSMC 대 삼성 파운드리 2나노", ("TSMC", "삼성")),
        ("HBM 대 CXL", ("HBM", "CXL")),
    ):
        d = detect_comparison(question)
        assert (d.reason, d.sides) == ("vs_connector", sides)


# `A와 B와 C`: 조사로 이은 셋째 대상까지 잡는다.
JOINED_THREE = [
    ("삼성전자와 SK하이닉스와 마이크론 HBM 비교", "join_particle", ("삼성전자", "SK하이닉스", "마이크론"), ("삼성전자 HBM", "SK하이닉스 HBM", "마이크론 HBM")),
    ("DRAM과 NAND와 HBM 가격 비교", "join_particle", ("DRAM", "NAND", "HBM"), ("DRAM 가격", "NAND 가격", "HBM 가격")),
    ("DDR4와 DDR5와 DDR6 가격 차이", "join_particle", ("DDR4", "DDR5", "DDR6"), ("DDR4 가격", "DDR5 가격", "DDR6 가격")),
    ("HBM3E랑 HBM4하고 HBM4E의 차이점 알려줘", "join_particle", ("HBM3E", "HBM4", "HBM4E"), ("HBM3E", "HBM4", "HBM4E")),
    ("챗GPT와 클로드와 딥시크 비교", "join_particle", ("챗GPT", "클로드", "딥시크"), ("챗GPT", "클로드", "딥시크")),  # 사전 분류가 섞인 셋
]

# 둘째 대상에 이음 조사가 없으면 뒤따르는 낱말은 비교 주제다. 기대값은 af720f7의 출력이다.
JOINED_PAIR_WITH_TOPIC_TERM = [
    # 알려진 한계: 쉼표로 덧붙인 셋째 이름은 대상이 아니라 공통 글로 간다(`A, B, C … 비교`나 `A vs B vs C`로 쓰면 3자).
    ("삼성전자와 SK하이닉스, 마이크론 HBM 비교", ("삼성전자", "SK하이닉스"), ("삼성전자 마이크론 HBM", "SK하이닉스 마이크론 HBM")),
    ("TSMC와 인텔, 2나노 수율 비교", ("TSMC", "인텔"), ("TSMC 2나노 수율", "인텔 2나노 수율")),
    ("삼성전자와 SK하이닉스, 3분기 실적 비교", ("삼성전자", "SK하이닉스"), ("삼성전자 3분기 실적", "SK하이닉스 3분기 실적")),
    ("엔비디아와 AMD, NVDA 실적 비교", ("엔비디아", "AMD"), ("엔비디아 NVDA 실적", "AMD NVDA 실적")),
    ("SK하이닉스와 마이크론의 엔비디아 HBM 공급 비중 차이", ("SK하이닉스", "마이크론"), ("SK하이닉스 엔비디아 HBM 공급 비중", "마이크론 엔비디아 HBM 공급 비중")),
    ("엔비디아와 AMD의 TSMC 물량 비교", ("엔비디아", "AMD"), ("엔비디아 TSMC 물량", "AMD TSMC 물량")),
    ("블랙웰과 루빈의 CoWoS 할당량 비교", ("블랙웰", "루빈"), ("블랙웰 CoWoS 할당량", "루빈 CoWoS 할당량")),
    ("블랙웰과 루빈 추론 성능 비교", ("블랙웰", "루빈"), ("블랙웰 추론 성능", "루빈 추론 성능")),
]


@pytest.mark.parametrize(("question", "rule", "sides", "side_texts"), JOINED_THREE)
def test_three_sides_joined_by_particles(question, rule, sides, side_texts) -> None:
    d = detect_comparison(question)
    assert (d.applied, d.reason, d.sides, d.side_texts) == (True, rule, sides, side_texts)


@pytest.mark.parametrize(
    "question",
    [
        "DDR3와 DDR4와 DDR5와 DDR6 가격 차이",
        "삼성전자와 SK하이닉스와 마이크론과 인텔 실적 비교",
    ],
)
def test_four_joined_sides_are_too_many(question) -> None:
    assert detect_comparison(question) == Detection(False, "too_many_sides")


@pytest.mark.parametrize(("question", "sides", "side_texts"), JOINED_PAIR_WITH_TOPIC_TERM)
def test_topic_term_after_a_joined_pair_is_not_a_side(question, sides, side_texts) -> None:
    d = detect_comparison(question)
    assert (d.reason, d.sides, d.side_texts) == ("join_particle", sides, side_texts)


def test_joined_pair_stays_a_pair() -> None:
    # 둘째 대상 뒤의 조사 다음이 요청어·불용어이거나 개체 꼴이 아니면 셋째 대상이 아니다.
    for question, texts in (
        ("삼성전자와 SK하이닉스와 비교", ("삼성전자", "SK하이닉스")),
        ("삼성전자와 SK하이닉스와 최근 실적 비교", ("삼성전자 최근 실적", "SK하이닉스 최근 실적")),
        ("삼성전자와 SK하이닉스와 the HBM 비교", ("삼성전자 the HBM", "SK하이닉스 the HBM")),  # 영문 불용어
        ("삼성전자와 SK하이닉스랑 점유율 비교", ("삼성전자 점유율", "SK하이닉스 점유율")),
    ):
        d = detect_comparison(question)
        assert (d.reason, d.side_texts) == ("join_particle", texts)


@pytest.mark.parametrize(
    ("question", "sides", "shared"),
    [
        ("HBM 시장 삼성전자와 SK하이닉스 점유율 비교", ("삼성전자", "SK하이닉스"), "HBM 시장 점유율"),  # 쌍이 문장 가운데
        ("TSMC와 협력하는 엔비디아와 AMD 물량 비교", ("엔비디아", "AMD"), "TSMC 협력하는 물량"),  # 첫 후보는 쌍이 아니다
    ],
)
def test_joined_pair_inside_the_sentence(question, sides, shared) -> None:
    d = detect_comparison(question)
    assert (d.reason, d.sides, d.shared) == ("join_particle", sides, shared)


def test_joined_pair_needs_an_entity_first() -> None:
    assert detect_comparison("수급과 HBM4 가격 비교") == Detection(False, "not_detected")


# 이음 조사 규칙은 사전 분류를 따지지 않는다. 기대값은 af720f7의 출력이다.
JOINED_ACROSS_CATEGORIES = [
    ("챗GPT와 딥시크 성능 비교", ("챗GPT", "딥시크"), ("챗GPT 성능", "딥시크 성능")),
    ("클로드와 딥시크 코딩 성능 비교", ("클로드", "딥시크"), ("클로드 코딩 성능", "딥시크 코딩 성능")),
    ("퍼플렉시티와 챗GPT 검색 차이", ("퍼플렉시티", "챗GPT"), ("퍼플렉시티 검색", "챗GPT 검색")),
    ("오픈AI와 제미나이 점유율 비교", ("오픈AI", "제미나이"), ("오픈AI 점유율", "제미나이 점유율")),
    ("클로드와 오픈AI 기업 고객 비교", ("클로드", "오픈AI"), ("클로드 기업 고객", "오픈AI 기업 고객")),
    ("네오클라우드와 코어위브 조달 금리 차이", ("네오클라우드", "코어위브"), ("네오클라우드 조달 금리", "코어위브 조달 금리")),
    ("하이퍼스케일러와 코어위브 설비투자 비교", ("하이퍼스케일러", "코어위브"), ("하이퍼스케일러 설비투자", "코어위브 설비투자")),
    ("엔비디아와 트레이니엄 가성비 비교", ("엔비디아", "트레이니엄"), ("엔비디아 가성비", "트레이니엄 가성비")),
    # 알려진 한계: 회사와 기술이라 견줄 수 없는 짝인데도 적용된다.
    ("삼성전자와 HBM 경쟁력 비교", ("삼성전자", "HBM"), ("삼성전자 경쟁력", "HBM 경쟁력")),
]


@pytest.mark.parametrize(("question", "sides", "side_texts"), JOINED_ACROSS_CATEGORIES)
def test_joined_terms_of_different_categories_are_compared(question, sides, side_texts) -> None:
    first, second = (DEFAULT_DICTIONARY.entity_for(side) for side in sides)
    assert first is not None and second is not None and first[1] != second[1]
    d = detect_comparison(question)
    assert (d.applied, d.reason, d.sides, d.side_texts) == (True, "join_particle", sides, side_texts)


def test_joined_terms_missing_from_the_dictionary_are_compared() -> None:
    assert detect_comparison("삼성전자와 CXMT 경쟁력 비교").reason == "join_particle"
    assert detect_comparison("삼성전자와 HBM4 경쟁력 비교").reason == "join_particle"


@pytest.mark.parametrize(
    ("question", "side_texts"),
    [
        ("삼성전자와 하이닉스 비교해 주세요", ("삼성전자", "하이닉스")),
        ("HBM4와 HBM3E 차이가 뭐야", ("HBM4", "HBM3E")),
        ("CoWoS와 EMIB 차이가 뭔가요?", ("CoWoS", "EMIB")),
        ("삼성전자 vs SK하이닉스 HBM4 비교해서 정리해줘", ("삼성전자 HBM4", "SK하이닉스 HBM4")),
        ("엔비디아 AMD 매출 비교하고 정리해 줄래", ("엔비디아 매출", "AMD 매출")),
        ("엔비디아 AMD 매출 비교한 표 부탁해", ("엔비디아 매출 표", "AMD 매출 표")),
    ],
)
def test_request_phrasing_is_not_searched(question, side_texts) -> None:
    assert detect_comparison(question).side_texts == side_texts


def test_words_ending_like_a_particle_are_kept() -> None:
    assert detect_comparison("삼성전자와 SK하이닉스 분석가 의견 차이").shared == "분석가 의견"


def test_counter_dae_stays_in_the_shared_text() -> None:
    d = detect_comparison("삼성전자 vs SK하이닉스 장비 몇 대 도입")  # 연결어가 아닌 `대`
    assert (d.sides, d.shared) == (("삼성전자", "SK하이닉스"), "장비 몇 대 도입")
    assert detect_comparison("삼성전자 대 SK하이닉스 장비 몇 대 도입").shared == "장비 몇 대 도입"


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("A" * 41 + " vs B", "side_too_long"),
        ("TSMC vs a1 b2 c3 d4 vs 인텔", "side_too_long"),  # 가운데 부분이 4토큰
        ("삼성전자 SK하이닉스 DRAM NAND 비교", "ambiguous_categories"),
        ("삼성전자 SK하이닉스 마이크론 인텔 비교", "too_many_sides"),
        ("엔비디아 vs NVDA", "same_side"),  # 글자는 다르고 사전 그룹이 같다
        ("%_ vs ^", "no_keywords"),
    ],
)
def test_reasons_of_the_shared_checks(question, reason) -> None:
    assert detect_comparison(question) == Detection(False, reason)


def test_side_length_limits_are_inclusive() -> None:
    assert detect_comparison("A" * 40 + " vs B").applied
    assert detect_comparison("TSMC vs a1 b2 c3 vs 인텔").sides == ("TSMC", "a1 b2 c3", "인텔")


def test_known_limit_two_word_dictionary_term() -> None:
    d = detect_comparison("삼성전자 vs Samsung Electronics HBM")  # 같은 회사인데 적용된다
    assert d.applied and d.sides == ("삼성전자", "Samsung")


def test_dictionary_rule_uses_the_given_dictionary() -> None:
    custom = build_synonym_dictionary(
        {
            "version": 4,
            "groups": [
                {"category": "company", "terms": ["알파칩", "alphachip"]},
                {"category": "company", "terms": ["베타칩", "betachip"]},
            ],
        }
    )
    question = "알파칩 베타칩 매출 비교"
    assert detect_comparison(question) == Detection(False, "not_detected")
    d = detect_comparison(question, dictionary=custom)
    assert (d.reason, d.sides, d.side_texts) == ("dictionary", ("알파칩", "베타칩"), ("알파칩 매출", "베타칩 매출"))
    assert detect_comparison("알파칩 alphachip 매출 비교", dictionary=custom) == Detection(False, "not_detected")


Q3 = "엔비디아 블랙웰 vs 구글 TPU 성능 비교"
LISTS3 = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [1, 7, 11, 12, 13]]


def test_merge_round_robin() -> None:
    merged = merge_groups(LISTS3, 12)
    assert merged.numbered == (
        (1, 0, 1), (2, 0, 2), (3, 0, 3), (4, 0, 4),
        (5, 1, 6), (6, 1, 8), (7, 1, 9), (8, 1, 10),
        (9, 2, 7), (10, 2, 11), (11, 2, 12), (12, 2, 13),
    )
    assert [merged.ref_indices(g) for g in range(3)] == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]


def test_merge_short_and_empty_lists() -> None:
    merged = merge_groups([[1, 2, 3], [], [1, *range(4, 16)]], 12)  # 모자란 몫은 다른 묶음이 채운다
    assert [len(merged.ref_indices(g)) for g in range(3)] == [3, 0, 9]
    assert [number for number, _, _ in merged.numbered] == list(range(1, 13))
    assert [doc_id for _, _, doc_id in merged.numbered] == list(range(1, 13))
    assert merge_groups([[1, 2, 3], [], [1, 4, 5]], 12).numbered == ((1, 0, 1), (2, 0, 2), (3, 0, 3), (4, 2, 4), (5, 2, 5))
    assert merge_groups([[1, 2], [1, 2]], 12).numbered == ((1, 0, 1), (2, 1, 2))  # 두 목록이 같아도 문서는 한 번
    assert merge_groups([[], [], []], 12).numbered == ()


def _shipped_merge_groups(group_ids, top_k):
    """90b60e7의 `merge_groups` 사본(공통 묶음 추가분이 없던 때). 끈 상태의 기준이므로 고치지 않는다."""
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


def _disjoint(groups: int, size: int) -> list[list[int]]:
    """겹치지 않는 묶음: 묶음 0은 101, 102, …, 묶음 1은 201, 202, …"""
    return [[100 * group + n for n in range(1, size + 1)] for group in range(1, groups + 1)]


def _picked(merged: MergedGroups, groups: int) -> list[list[int]]:
    return [[doc_id for _, owner, doc_id in merged.numbered if owner == group] for group in range(groups)]


def _random_groups():
    """(묶음별 문서 id, top_k) 500개. id를 40개에서 뽑아 묶음끼리 겹친다."""
    rng = random.Random(20261226)
    for _ in range(500):
        yield [rng.sample(range(1, 41), rng.randint(0, 20)) for _ in range(rng.randint(2, 4))], rng.randint(4, 25)


def test_merge_joint_extra_default_shape() -> None:
    groups = _disjoint(3, 16)
    merged = merge_groups(groups, 12, joint_extra=4)
    assert [merged.ref_indices(g) for g in range(3)] == [[1, 2, 3, 4], [5, 6, 7, 8], list(range(9, 17))]
    assert _picked(merged, 3) == [groups[0][:4], groups[1][:4], groups[2][:8]]


@pytest.mark.parametrize(
    ("groups", "top_k", "sizes"),
    [(4, 12, [3, 3, 3, 7]), (3, 6, [2, 2, 6]), (3, 25, [9, 8, 12]), (4, 8, [2, 2, 2, 6])],
)
def test_merge_joint_extra_sizes(groups, top_k, sizes) -> None:
    merged = merge_groups(_disjoint(groups, top_k + 4), top_k, joint_extra=4)
    assert [len(ids) for ids in _picked(merged, groups)] == sizes


def test_merge_joint_extra_skips_documents_of_a_side() -> None:
    side_a, side_b, joint = _disjoint(3, 16)
    joint[4:6] = side_a[:2]  # 공통의 5 ~ 6번째 글은 A가 이미 뽑았다
    merged = merge_groups([side_a, side_b, joint], 12, joint_extra=4)
    assert _picked(merged, 3) == [side_a[:4], side_b[:4], joint[:4] + joint[6:10]]


def test_merge_joint_extra_short_joint_leaves_the_rest_to_the_sides() -> None:
    side_a, side_b, joint = _disjoint(3, 16)
    merged = merge_groups([side_a, side_b, joint[:5]], 12, joint_extra=4)
    assert _picked(merged, 3) == [side_a[:6], side_b[:5], joint[:5]]  # 남은 3자리는 A, B, A
    assert [number for number, _, _ in merged.numbered] == list(range(1, 17))


def test_merge_joint_extra_short_side_and_short_total() -> None:
    side_a, side_b, joint = _disjoint(3, 16)
    base = _picked(merge_groups([side_a[:2], side_b, joint], 12), 3)
    assert [len(ids) for ids in base] == [2, 5, 5]
    merged = merge_groups([side_a[:2], side_b, joint], 12, joint_extra=4)
    assert _picked(merged, 3) == [base[0], base[1], joint[:9]]
    # 고유한 글이 모두 10건이면 10건만 나간다
    merged = merge_groups([side_a[:4], side_b[:3], [side_a[0], side_b[0], *joint[:3]]], 12, joint_extra=4)
    assert _picked(merged, 3) == [side_a[:4], side_b[:3], joint[:3]]
    assert [number for number, _, _ in merged.numbered] == list(range(1, 11))
    assert merge_groups([[], [], []], 12, joint_extra=4).numbered == ()


def test_merge_without_joint_extra_equals_the_shipped_merge() -> None:
    for groups, top_k in _random_groups():
        shipped = _shipped_merge_groups(groups, top_k)
        assert merge_groups(groups, top_k) == shipped, (groups, top_k)
        assert merge_groups(groups, top_k, joint_extra=0) == shipped, (groups, top_k)


def test_merge_joint_extra_only_adds_to_the_shipped_merge() -> None:
    for groups, top_k in _random_groups():
        base = _picked(_shipped_merge_groups(groups, top_k), len(groups))
        base_ids = {doc_id for ids in base for doc_id in ids}
        for extra in range(1, 9):
            merged = merge_groups(groups, top_k, joint_extra=extra)
            picked = _picked(merged, len(groups))
            # 묶음마다 처음 뽑은 글이 그대로 앞에 있고, 더한 글은 그 뒤에 붙는다
            assert [ids[: len(first)] for ids, first in zip(picked, base, strict=True)] == base, (groups, top_k, extra)
            unused_joint = [doc_id for doc_id in groups[-1] if doc_id not in base_ids]
            assert picked[-1][len(base[-1]) :] == unused_joint[:extra], (groups, top_k, extra)
            total = min(top_k + extra, len({doc_id for ids in groups for doc_id in ids}))
            assert [number for number, _, _ in merged.numbered] == list(range(1, total + 1))
            assert len({doc_id for _, _, doc_id in merged.numbered}) == total


def test_plan_comparison() -> None:
    plan = plan_comparison(Q3, top_k=12, first_turn=True)
    assert (plan.applied, plan.kind, plan.reason) == (True, "subject", "vs_connector")
    assert [(g.key, g.name, g.query) for g in plan.groups] == [
        ("A", "엔비디아 블랙웰", "엔비디아 블랙웰 성능"),
        ("B", "구글 TPU", "구글 TPU 성능"),
        ("joint", "공통", Q3),
    ]
    assert plan_comparison(Q3, top_k=12, first_turn=False) == ComparePlan(False, None, "followup_turn")
    assert plan_comparison("HBM 수급 전망", top_k=12, first_turn=True) == ComparePlan(False, None, "no_cue")
    assert plan_comparison(Q3, top_k=5, first_turn=True) == ComparePlan(False, None, "top_k_too_small")  # 묶음 3개
    assert plan_comparison(Q3, top_k=6, first_turn=True).applied
    three = "TSMC vs 삼성 vs 인텔 2나노급 공정 비교"
    assert plan_comparison(three, top_k=7, first_turn=True).reason == "top_k_too_small"  # 묶음 4개
    assert [g.key for g in plan_comparison(three, top_k=8, first_turn=True).groups] == ["A", "B", "C", "joint"]


def test_compare_prompt_layout() -> None:
    plan = plan_comparison(Q3, top_k=12, first_turn=True)
    seen: list[tuple[int, str, list[str], int]] = []

    def render(number, doc, matcher, head_extra):
        text = "엔비디아 구글 TPU"
        seen.append((number, doc, [text[hit.start : hit.end] for hit in matcher.find(text)], head_extra))
        return f"[{number}] {doc}", number == 2  # 2번만 발췌

    prompt = build_compare_user_prompt(
        Q3, plan, [[(1, "d1"), (2, "d2")], [(3, "d3")], []], [["엔비디아"], ["구글"], ["TPU"]], 550, render
    )
    assert prompt == (
        f"질문: {Q3}\n\n=== 비교 대상 ===\n"
        "A: 엔비디아 블랙웰 관련 문서 [1]~[2]\n"
        "B: 구글 TPU 관련 문서 [3]\n"
        "공통: 질문 전체로 찾은 문서 없음\n\n"
        "=== 참고 문서 목록 ===\n\n"
        f"{EXCERPT_NOTE}\n\n"
        "--- A: 엔비디아 블랙웰 관련 문서 ---\n\n[1] d1\n\n[2] d2\n\n"
        "--- B: 구글 TPU 관련 문서 ---\n\n[3] d3\n\n"
        "\n위 참고 문서만을 근거로 [번호]를 인용하여 비교 대상을 비교 분석해 주세요."
    )
    # 발췌 용어는 문서가 속한 묶음의 키워드다
    assert seen == [(1, "d1", ["엔비디아"], 550), (2, "d2", ["엔비디아"], 550), (3, "d3", ["구글"], 550)]
    full = build_compare_user_prompt(
        Q3, plan, [[], [(1, "d1")], [(2, "d2"), (3, "d3")]], [[], [], []], 0, lambda n, doc, m, h: (f"[{n}] {doc}", False)
    )
    assert EXCERPT_NOTE not in full
    assert "A: 엔비디아 블랙웰 관련 문서 없음\n" in full and "--- A:" not in full
    assert "공통: 질문 전체로 찾은 문서 [2]~[3] (여러 대상을 함께 다룬 문서일 수 있음)\n" in full
    assert "--- 공통: 질문 전체로 찾은 문서 ---\n\n[2] d2" in full


def test_comparison_echo_and_rules() -> None:
    plan = plan_comparison(Q3, top_k=12, first_turn=True)
    assert comparison_echo(plan, merge_groups(LISTS3, 12), [12, 3, 0]) == {
        "applied": True,
        "kind": "subject",
        "reason": "vs_connector",
        "groups": [
            {"key": "A", "name": "엔비디아 블랙웰", "query": "엔비디아 블랙웰 성능", "ref_indices": [1, 2, 3, 4], "found": 12},
            {"key": "B", "name": "구글 TPU", "query": "구글 TPU 성능", "ref_indices": [5, 6, 7, 8], "found": 3},
            {"key": "joint", "name": "공통", "query": Q3, "ref_indices": [9, 10, 11, 12], "found": 0},
        ],
    }
    assert comparison_echo(ComparePlan(False, None, "no_cue"), None, ()) == {
        "applied": False, "kind": None, "reason": "no_cue", "groups": [],
    }
    assert COMPARE_RULES.startswith("\n\n비교 분석 규칙:\n6. ") and len(COMPARE_RULES) == 314
    assert "\n7. " in COMPARE_RULES and "\n8. " in COMPARE_RULES and "근거 없음" in COMPARE_RULES


DRAM_Q = "DRAM 가격 추이 및 분석"


def test_retrieve_with_injected_query_vec(tmp_path: Path) -> None:
    cfg = _seed_rag_db(tmp_path)
    calls: list[tuple[list[str], str]] = []

    def embed_fn(texts, task_type):
        calls.append((list(texts), task_type))
        return _topic_embed_fn(texts, task_type)

    embedder = GeminiEmbedder(settings=cfg, embed_fn=embed_fn)
    embedder.embed_pending()
    retriever = HybridRetriever(settings=cfg, embedder=embedder)
    calls.clear()
    base_docs, base_keywords = retriever.retrieve(DRAM_Q, top_k=3)
    assert calls == [([DRAM_Q], "RETRIEVAL_QUERY")]  # 기본값은 지금처럼 직접 임베딩한다
    calls.clear()
    (vec,) = retriever.embed_questions([DRAM_Q])
    docs, keywords = retriever.retrieve(DRAM_Q, top_k=3, query_vec=vec)
    assert [d.id for d in docs] == [d.id for d in base_docs] and keywords == base_keywords
    assert len(calls) == 1  # embed_questions의 한 번뿐이다
    assert [d.vector_score for d in docs] == [d.vector_score for d in base_docs]
    assert any(d.vector_score is not None for d in docs)  # 주입한 벡터로 검색했다
    calls.clear()
    fts_docs, _ = retriever.retrieve(DRAM_Q, top_k=3, query_vec=None)
    assert calls == [] and fts_docs and all(d.vector_score is None for d in fts_docs)
    vectors = retriever.embed_questions(["DRAM 가격", "GPQA benchmark", "전고체 배터리"])
    assert calls == [(["DRAM 가격", "GPQA benchmark", "전고체 배터리"], "RETRIEVAL_QUERY")]
    assert len(vectors) == 3 and all(v is not None for v in vectors)
    assert [int(np.argmax(v)) for v in vectors] == [0, 2, 4]  # 입력 순서(_topic_embed_fn의 주제별 자리)


def test_embed_questions_failure_and_unconfigured(tmp_path: Path, caplog) -> None:
    cfg = _seed_rag_db(tmp_path)

    def boom(texts, task_type):
        raise RuntimeError("quota")

    failing = HybridRetriever(settings=cfg, embedder=GeminiEmbedder(settings=cfg, embed_fn=boom, max_attempts=1))
    with caplog.at_level("WARNING", logger="app.rag.retriever"):
        assert failing.embed_questions(["a", "b"]) == [None, None]
    assert "Query embedding failed" in caplog.text
    assert failing.embed_questions([]) == []
    no_key = HybridRetriever(settings=cfg, embedder=GeminiEmbedder(settings=cfg))
    assert no_key.embed_questions(["a"]) == [None]
    zeros = GeminiEmbedder(settings=cfg, embed_fn=lambda texts, task_type: [[0.0] * 8 for _ in texts])
    assert HybridRetriever(settings=cfg, embedder=zeros).embed_questions(["a"]) == [None]


Q = "알파칩 vs 베타칩 생산량 비교"
QA, QB = "알파칩 생산량", "베타칩 생산량"
# 고유한 글이 13건이라 기본 설정(16건)에서는 모두 나간다: A 5건, B 4건(7번은 공통이 먼저 뽑는다), 공통 4건
LISTS = {QA: [1, 2, 3, 4, 5], QB: [6, 7, 8, 9, 10], Q: [1, 7, 11, 12, 13]}
PLAIN_Q = "HBM 수급 전망"  # 비교 단서가 없다
NOT_APPLIED = {"applied": False, "kind": None, "reason": "no_cue", "groups": []}


def _doc(doc_id: int) -> RetrievedDoc:
    return RetrievedDoc(
        id=doc_id, source_type="news", source="thelec", source_label="디일렉", published_date="2026-12-01",
        published_at="2026-12-01T00:00:00+00:00", title=f"제목 {doc_id}", url=f"https://example.com/{doc_id}",
        summary=None, clean_content=f"본문 {doc_id}", original_text="", relevant_text=f"본문 {doc_id}",
    )


class Scripted:
    """대본 리트리버: 검색 글 → 문서 id 목록."""

    def __init__(self, lists: dict[str, list[int]]) -> None:
        self.lists, self.embedded, self.calls = lists, [], []

    def embed_questions(self, texts):
        self.embedded.append(list(texts))
        return [np.ones(8, dtype=np.float32) for _ in texts]

    def retrieve(self, question, *, filters=None, top_k=12, query_vec=EMBED_QUESTION):
        self.calls.append((question, top_k, query_vec is not EMBED_QUESTION))
        return [_doc(i) for i in self.lists.get(question, [])][:top_k], [f"kw-{question}"]

    def invalidate_cache(self) -> None: ...


class OldSignature(Scripted):
    """`query_vec`를 모르는 리트리버: 비교가 적용되지 않는 요청은 지금과 같은 인자로만 불러야 한다."""

    def embed_questions(self, texts):
        raise AssertionError("embed_questions must not be called")

    def retrieve(self, question, *, filters=None, top_k=12):
        self.calls.append((question, top_k, False))
        return [_doc(i) for i in self.lists.get(question, [])][:top_k], [f"kw-{question}"]


def _rag(tmp_path: Path, retriever, **overrides):
    cfg = replace(_seed_rag_db(tmp_path), **overrides)  # 설정만 쓴다. 검색은 대본 리트리버가 한다
    seen: list[tuple[str, str]] = []
    rag = RagService(
        settings=cfg,
        retriever=retriever,
        generate_fn=lambda s, u: seen.append((s, u)) or "답 [1][5][9]",
        stream_fn=lambda s, u: seen.append((s, u)) or iter(["답 [1][5][9]"]),
        suggest_fn=lambda s, p: "[]",
    )
    return rag, seen


def _request_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("RAG request:")]


def test_requests_without_applied_compare_call_the_retriever_as_before(tmp_path: Path) -> None:
    rag, seen = _rag(tmp_path, OldSignature({PLAIN_Q: [1, 2]}))
    plain = rag.ask(PLAIN_Q)
    assert "comparison" not in plain.to_dict()
    echoed = rag.ask(PLAIN_Q, compare=CompareInput())
    assert echoed.comparison == NOT_APPLIED and seen[0] == seen[1]  # 프롬프트는 같고 메아리만 붙는다
    assert "comparison" not in list(rag.ask_stream(PLAIN_Q))[0][1]
    events = list(rag.ask_stream(PLAIN_Q, conversation=ConversationInput(), compare=CompareInput()))
    assert events[0][1]["comparison"] == NOT_APPLIED and list(events[0][1])[-2:] == ["conversation", "comparison"]
    assert len(set(seen)) == 1


def test_subject_compare_numbers_groups_and_prompt(tmp_path: Path) -> None:
    retriever = Scripted(LISTS)
    rag, seen = _rag(tmp_path, retriever)
    answer = rag.ask(Q, top_k=12, compare=CompareInput())
    assert retriever.embedded == [[QA, QB, Q]]  # 임베딩 호출 1회에 글 3개
    assert retriever.calls == [(QA, 16, True), (QB, 16, True), (Q, 16, True)]
    assert [ref.id for ref in answer.references] == [1, 2, 3, 4, 5, 6, 8, 9, 10, 7, 11, 12, 13]
    assert [ref.ref_index for ref in answer.references] == list(range(1, 14))
    assert [(g["key"], g["name"], g["query"], g["ref_indices"], g["found"]) for g in answer.comparison["groups"]] == [
        ("A", "알파칩", QA, [1, 2, 3, 4, 5], 5),
        ("B", "베타칩", QB, [6, 7, 8, 9], 5),
        ("joint", "공통", Q, [10, 11, 12, 13], 5),
    ]
    assert (answer.comparison["applied"], answer.comparison["kind"], answer.comparison["reason"]) == (True, "subject", "vs_connector")
    assert answer.expanded_keywords == [f"kw-{Q}", f"kw-{QA}", f"kw-{QB}"]
    assert [ref.ref_index for ref in answer.references if ref.cited] == [1, 5, 9] and answer.cited_count == 3
    system, user = seen[-1]
    assert system == _SYSTEM_INSTRUCTION + COMPARE_RULES
    assert user.startswith(
        f"질문: {Q}\n\n=== 비교 대상 ===\nA: 알파칩 관련 문서 [1]~[5]\nB: 베타칩 관련 문서 [6]~[9]\n"
        "공통: 질문 전체로 찾은 문서 [10]~[13] (여러 대상을 함께 다룬 문서일 수 있음)\n\n=== 참고 문서 목록 ===\n\n"
    )
    marks = ["--- A: 알파칩 관련 문서 ---", "[1] 출처:", "--- B: 베타칩 관련 문서 ---", "[6] 출처:", "--- 공통: 질문 전체로 찾은 문서 ---", "[10] 출처:"]
    assert [user.index(m) for m in marks] == sorted(user.index(m) for m in marks)
    events = list(rag.ask_stream(Q, top_k=12, compare=CompareInput()))
    name, data = events[0]
    assert name == "references" and list(data)[-1] == "comparison" and data["comparison"] == answer.comparison
    assert [ref["id"] for ref in data["references"]] == [ref.id for ref in answer.references]
    assert seen[-1] == (system, user)  # JSON과 스트림의 프롬프트가 같다


def test_conversation_first_turn_with_compare(tmp_path: Path) -> None:
    rag, seen = _rag(tmp_path, Scripted(LISTS))
    data = list(rag.ask_stream(Q, top_k=12, conversation=ConversationInput(), compare=CompareInput()))[0][1]
    assert list(data)[-2:] == ["conversation", "comparison"]
    assert data["conversation"]["ref_indices"] == list(range(1, 14)) and data["conversation"]["mode_reason"] == "first_turn"
    assert data["comparison"]["applied"] is True and seen[-1][0] == _SYSTEM_INSTRUCTION + COMPARE_RULES
    answer = rag.ask(Q, top_k=12, conversation=ConversationInput(), compare=CompareInput())
    assert answer.comparison == data["comparison"] and answer.to_dict()["conversation"]["turn"] == 1


class Recording(Scripted):
    """묶음마다 다른 벡터를 주고 받은 필터·벡터를 적는다. 문서에는 그것을 찾은 검색 글이 남는다."""

    def embed_questions(self, texts):
        self.embedded.append(list(texts))
        return [np.full(8, i, dtype=np.float32) for i, _ in enumerate(texts, start=1)]

    def retrieve(self, question, *, filters=None, top_k=12, query_vec=EMBED_QUESTION):
        self.calls.append((question, filters, float(query_vec[0])))
        body = "앞 " * 900 + f"{question} 표지 " + "뒤 " * 900  # 키워드를 찾아야만 발췌에 들어가는 자리
        docs = [replace(_doc(i), relevant_text=f"{question}#{i}", clean_content=body) for i in self.lists.get(question, [])]
        return docs[:top_k], [question.split()[0]]


def test_groups_get_the_filters_their_vector_and_their_own_documents(tmp_path: Path) -> None:
    retriever = Recording(LISTS)
    rag, seen = _rag(tmp_path, retriever)
    filters = SearchFilters(source_type="news")
    answer = rag.ask(Q, filters=filters, compare=CompareInput())
    assert retriever.calls == [(QA, filters, 1.0), (QB, filters, 2.0), (Q, filters, 3.0)]
    owner = {number: group["query"] for group in answer.comparison["groups"] for number in group["ref_indices"]}
    assert [ref.relevant_text for ref in answer.references] == [f"{owner[r.ref_index]}#{r.id}" for r in answer.references]
    # 두 묶음이 함께 찾은 1번 문서는 A의 것, 7번 문서는 먼저 뽑은 공통의 것이다
    assert {r.id: owner[r.ref_index] for r in answer.references if r.id in (1, 7)} == {1: QA, 7: Q}
    # 발췌는 그 묶음의 키워드(`알파칩` / `베타칩`)로 만든다
    assert seen[-1][1].count(f"{QA} 표지") == 5 and seen[-1][1].count(f"{QB} 표지") == 4


def test_expanded_keywords_are_unique_ignoring_case(tmp_path: Path) -> None:
    class SharedKeywords(Scripted):
        def retrieve(self, question, **kwargs):
            docs, keywords = super().retrieve(question, **kwargs)
            return docs, ["HBM" if question == Q else "hbm", *keywords]

    rag, _ = _rag(tmp_path, SharedKeywords(LISTS))
    assert rag.ask(Q, compare=CompareInput()).expanded_keywords == ["HBM", f"kw-{Q}", f"kw-{QA}", f"kw-{QB}"]


def test_failing_group_search_is_logged_with_the_compare_fields(tmp_path: Path, caplog) -> None:
    class Failing(Scripted):
        def retrieve(self, question, **kwargs):
            if question == QB:
                raise RuntimeError("db locked")
            return super().retrieve(question, **kwargs)

    rag, seen = _rag(tmp_path, Failing(LISTS))
    with caplog.at_level("INFO", logger="app.rag.service"):
        with pytest.raises(RuntimeError, match="db locked"):
            rag.ask(Q, compare=CompareInput())
        with pytest.raises(RuntimeError, match="db locked"):
            list(rag.ask_stream(Q, compare=CompareInput()))
    lines = _request_lines(caplog)
    assert len(lines) == 2 and seen == []
    for line in lines:
        assert line.startswith("RAG request: status=error ") and " error=RuntimeError: db locked" in line
        assert " compare=subject compare_reason=vs_connector compare_groups=- compare_embed=3 question=" in line


def test_conversation_without_documents_keeps_the_echo(tmp_path: Path) -> None:
    rag, seen = _rag(tmp_path, Scripted({}))
    answer = rag.ask(Q, conversation=ConversationInput(), compare=CompareInput())
    assert answer.references == [] and seen == []
    assert answer.comparison["applied"] is True and [g["found"] for g in answer.comparison["groups"]] == [0, 0, 0]
    assert answer.to_dict()["comparison"] == answer.comparison
    events = list(rag.ask_stream(Q, conversation=ConversationInput(), compare=CompareInput()))
    assert events[0][1]["references"] == [] and events[0][1]["comparison"] == answer.comparison


def test_switch_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_COMPARE_ENABLED", raising=False)
    assert get_settings().rag_compare_enabled is True
    monkeypatch.setenv("RAG_COMPARE_ENABLED", "false")
    assert get_settings().rag_compare_enabled is False


def test_joint_extra_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "RAG_COMPARE_JOINT_EXTRA_DOCS"
    monkeypatch.delenv(name, raising=False)
    assert get_settings().rag_compare_joint_extra_docs == 4
    assert Settings.__dataclass_fields__["rag_compare_joint_extra_docs"].default == DEFAULT_RAG_COMPARE_JOINT_EXTRA_DOCS == 4
    for value in ("0", "8"):
        monkeypatch.setenv(name, value)
        assert get_settings().rag_compare_joint_extra_docs == int(value)
    for value in ("-1", "9"):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            get_settings()
    monkeypatch.setenv(name, "abc")
    with pytest.raises(ValueError):
        get_settings()


WIDE_A, WIDE_B, WIDE_JOINT = _disjoint(3, 20)
WIDE = {QA: WIDE_A, QB: WIDE_B, Q: WIDE_JOINT}  # 묶음마다 겹치지 않는 글 20건


def test_joint_group_gets_extra_documents(tmp_path: Path, caplog) -> None:
    retriever = Scripted(WIDE)
    rag, seen = _rag(tmp_path, retriever)
    with caplog.at_level("INFO", logger="app.rag.service"):
        answer = rag.ask(Q, top_k=12, compare=CompareInput())
    assert retriever.embedded == [[QA, QB, Q]]  # 임베딩 호출은 그대로 1회
    assert retriever.calls == [(QA, 16, True), (QB, 16, True), (Q, 16, True)]
    assert [ref.id for ref in answer.references] == WIDE_A[:4] + WIDE_B[:4] + WIDE_JOINT[:8]
    assert [ref.ref_index for ref in answer.references] == list(range(1, 17)) and answer.retrieved_count == 16
    assert [(g["key"], g["ref_indices"], g["found"]) for g in answer.comparison["groups"]] == [
        ("A", [1, 2, 3, 4], 16), ("B", [5, 6, 7, 8], 16), ("joint", list(range(9, 17)), 16),
    ]
    user = seen[-1][1]
    assert "\n공통: 질문 전체로 찾은 문서 [9]~[16] (여러 대상을 함께 다룬 문서일 수 있음)\n" in user
    assert user.index("--- 공통: 질문 전체로 찾은 문서 ---") < user.index("[9] 출처:") < user.index("[16] 출처:")
    assert "[17] 출처:" not in user
    (line,) = _request_lines(caplog)
    assert (
        " compare=subject compare_reason=vs_connector compare_groups=A:4/16,B:4/16,joint:8/16 compare_embed=3 question="
        in line
    )
    assert parse_question_text(line)[1]["docs"] == "16"


def test_joint_extra_zero_is_the_former_allocation(tmp_path: Path, caplog, monkeypatch: pytest.MonkeyPatch) -> None:
    retriever = Scripted(WIDE)
    rag, seen = _rag(tmp_path, retriever, rag_compare_joint_extra_docs=0)
    with caplog.at_level("INFO", logger="app.rag.service"):
        answer = rag.ask(Q, top_k=12, compare=CompareInput())
    assert retriever.calls == [(QA, 12, True), (QB, 12, True), (Q, 12, True)]
    assert [ref.id for ref in answer.references] == WIDE_A[:4] + WIDE_B[:4] + WIDE_JOINT[:4]
    assert [(g["ref_indices"], g["found"]) for g in answer.comparison["groups"]] == [
        ([1, 2, 3, 4], 12), ([5, 6, 7, 8], 12), ([9, 10, 11, 12], 12),
    ]
    assert " compare_groups=A:4/12,B:4/12,joint:4/12 " in _request_lines(caplog)[0]
    monkeypatch.setattr("app.rag.service.merge_groups", lambda ids, top_k, **_: _shipped_merge_groups(ids, top_k))
    former = rag.ask(Q, top_k=12, compare=CompareInput())
    assert seen[0] == seen[1] and former.comparison == answer.comparison


def test_joint_extra_needs_an_applied_comparison(tmp_path: Path) -> None:
    lists = {PLAIN_Q: WIDE_A, Q: WIDE_JOINT}
    retriever = OldSignature(lists)
    rag, _ = _rag(tmp_path, retriever)
    assert len(rag.ask(PLAIN_Q, top_k=12, compare=CompareInput()).references) == 12  # 감지 실패
    assert len(rag.ask(Q, top_k=12).references) == 12  # `compare` 없음
    small = rag.ask(Q, top_k=5, compare=CompareInput())  # 묶음을 나누는 기준은 요청의 top_k다
    assert small.comparison == {"applied": False, "kind": None, "reason": "top_k_too_small", "groups": []}
    assert len(small.references) == 5
    assert retriever.calls == [(PLAIN_Q, 12, False), (Q, 12, False), (Q, 5, False)]


def test_followup_after_sixteen_documents(tmp_path: Path) -> None:
    class WithFetch(Scripted):
        def fetch_docs(self, ids, keywords):
            return {doc_id: _doc(doc_id) for doc_id in ids}

    followup = "전력 소모는?"
    fresh = list(range(901, 913))
    rag, _ = _rag(tmp_path, WithFetch({**WIDE, topic_text([Q, followup]): fresh}))
    first = rag.ask(Q, top_k=12, conversation=ConversationInput(), compare=CompareInput())
    shown = [ref.ref_index for ref in first.references]
    cited = [16, *range(1, 12)]
    request = RagConversation(
        turns=[{"question": Q, "answer": first.answer, "ref_indices": shown, "cited": cited}],
        references=[{"ref_index": ref.ref_index, "id": ref.id} for ref in first.references],
        mode="search",
    )
    conversation = validate_conversation(request, max_turns=5)
    answer = rag.ask(followup, top_k=12, conversation=conversation, compare=CompareInput())
    echo = answer.to_dict()["conversation"]
    assert shown == list(range(1, 17)) and echo["mode"] == "search"
    # 상한 20건: 인용한 12건이 먼저 자리를 잡고 새 글은 8건만 들어온다
    assert echo["new_ref_indices"] == list(range(17, 25))
    assert echo["ref_indices"] == sorted([*cited, *range(17, 25)]) and len(answer.references) == 20
    ids = {ref.ref_index: ref.id for ref in answer.references}
    assert ids[16] == WIDE_JOINT[7] and [ids[n] for n in range(17, 25)] == fresh[:8]


def test_one_side_empty(tmp_path: Path) -> None:
    rag, seen = _rag(tmp_path, Scripted({QA: [1, 2, 3], QB: [], Q: [1, 4, 5]}))
    answer = rag.ask(Q, top_k=12, compare=CompareInput())
    assert [(g["key"], g["ref_indices"], g["found"]) for g in answer.comparison["groups"]] == [
        ("A", [1, 2, 3], 3), ("B", [], 0), ("joint", [4, 5], 3),
    ]
    assert [ref.id for ref in answer.references] == [1, 2, 3, 4, 5]
    assert "B: 베타칩 관련 문서 없음\n" in seen[-1][1] and "--- B:" not in seen[-1][1]


def test_all_groups_empty(tmp_path: Path, caplog) -> None:
    rag, seen = _rag(tmp_path, Scripted({}))
    with caplog.at_level("INFO", logger="app.rag.service"):
        answer = rag.ask(Q, top_k=12, compare=CompareInput())
        events = list(rag.ask_stream(Q, top_k=12, compare=CompareInput()))
    assert answer.answer == _NO_DOCS_MESSAGE and answer.references == [] and seen == []  # 생성 호출 없음
    assert answer.comparison["applied"] is True
    assert [(g["ref_indices"], g["found"]) for g in answer.comparison["groups"]] == [([], 0)] * 3
    assert events[0][1]["comparison"] == answer.comparison and events[1] == ("delta", {"text": _NO_DOCS_MESSAGE})
    assert len(_request_lines(caplog)) == 2
    assert all("status=no_docs" in line and " compare_groups=A:0/0,B:0/0,joint:0/0 " in line for line in _request_lines(caplog))


def test_followup_turn_ignores_compare(tmp_path: Path) -> None:
    # _service · _conv · _events · _strip_elapsed · TURN1 · LEDGER는 tests.test_rag_followup의 것
    rag, calls, _ = _service(tmp_path)
    plain = _events(rag, "그중 표로 정리해줘", _conv([TURN1], LEDGER))
    with_compare = _events(rag, "그중 표로 정리해줘", _conv([TURN1], LEDGER), compare=CompareInput())
    assert calls.answers[-1] == calls.answers[-2]  # 같은 프롬프트
    assert with_compare[0][1].pop("comparison") == {"applied": False, "kind": None, "reason": "followup_turn", "groups": []}
    assert _strip_elapsed(with_compare) == _strip_elapsed(plain)


def test_switch_off_ignores_compare(tmp_path: Path, caplog) -> None:
    rag, seen = _rag(tmp_path, OldSignature({Q: [1, 2]}), rag_compare_enabled=False)
    with caplog.at_level("INFO", logger="app.rag.service"):
        answer = rag.ask(Q, compare=CompareInput())
    assert "comparison" not in answer.to_dict() and seen[-1][0] == _SYSTEM_INSTRUCTION
    assert "comparison" not in list(rag.ask_stream(Q, compare=CompareInput()))[0][1]
    assert DEVELOP_LOG_RE.match(_request_lines(caplog)[0])


def test_log_line_fields(tmp_path: Path, caplog) -> None:
    rag, _ = _rag(tmp_path, Scripted({**LISTS, PLAIN_Q: [1, 2]}))
    with caplog.at_level("INFO", logger="app.rag.service"):
        rag.ask(Q, top_k=12, compare=CompareInput())
        rag.ask(PLAIN_Q, compare=CompareInput())
        rag.ask(PLAIN_Q)
    applied, skipped, plain = _request_lines(caplog)
    assert " compare=subject compare_reason=vs_connector compare_groups=A:5/5,B:4/5,joint:4/5 compare_embed=3 question=" in applied
    assert " compare=none compare_reason=no_cue compare_groups=- compare_embed=0 question=" in skipped
    assert DEVELOP_LOG_RE.match(plain) and "compare" not in plain  # DEVELOP_LOG_RE는 tests.test_rag_followup의 것
    for line, question in ((applied, Q), (skipped, PLAIN_Q)):  # 정리 배치(I5-9) 파서가 그대로 읽는다
        parsed_question, fields = parse_question_text(line)
        assert parsed_question == question and fields["status"] == "ok" and fields["filters"] == "" and "turn" not in fields
    assert parse_question_text(applied)[1]["docs"] == "13"


@pytest.mark.parametrize("fail", [False, True])
def test_compare_on_a_real_db_with_one_embedding_call(tmp_path: Path, caplog, fail: bool) -> None:
    cfg = _seed_rag_db(tmp_path)
    query_calls: list[list[str]] = []

    def embed_fn(texts, task_type):
        if task_type == "RETRIEVAL_QUERY":
            query_calls.append(list(texts))
            if fail:
                raise RuntimeError("quota")
        return _topic_embed_fn(texts, task_type)

    embedder = GeminiEmbedder(settings=cfg, embed_fn=embed_fn, max_attempts=1)
    embedder.embed_pending()
    rag = RagService(settings=cfg, embedder=embedder, generate_fn=lambda s, u: "답 [1]")
    with caplog.at_level("INFO", logger="app.rag.service"):
        answer = rag.ask("DRAM vs GPQA", top_k=6, compare=CompareInput())  # 실패해도 예외가 없다
    assert query_calls == [["DRAM", "GPQA", "DRAM vs GPQA"]]
    assert answer.comparison["applied"] is True and answer.references
    numbers = [n for group in answer.comparison["groups"] for n in group["ref_indices"]]
    assert numbers == list(range(1, len(answer.references) + 1))
    assert len({ref.id for ref in answer.references}) == len(answer.references)
    assert f" compare_embed={0 if fail else 3} question=" in _request_lines(caplog)[-1]
