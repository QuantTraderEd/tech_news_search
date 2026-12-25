"""F1-2 RAG subject comparison ("A vs B"): detection, plan, merge, prompt, echo and query-vector injection.

No Gemini call: the retriever tests use a temporary DB and fake embedders.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_rag import _seed_rag_db, _topic_embed_fn
from app.rag.compare import (
    COMPARE_RULES,
    Detection,
    ComparePlan,
    merge_groups,
    comparison_echo,
    plan_comparison,
    detect_comparison,
    build_compare_user_prompt,
)
from app.rag.excerpt import EXCERPT_NOTE
from app.rag.embedder import GeminiEmbedder
from app.rag.retriever import HybridRetriever
from app.search.synonyms import build_synonym_dictionary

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
    seen: list[tuple[int, str]] = []

    def render(number, doc, matcher, head_extra):
        seen.append((number, doc))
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
    assert seen == [(1, "d1"), (2, "d2"), (3, "d3")]
    full = build_compare_user_prompt(
        Q3, plan, [[], [(1, "d1")], [(2, "d2"), (3, "d3")]], [[], [], []], 0, lambda n, doc, m, h: (f"[{n}] {doc}", False)
    )
    assert EXCERPT_NOTE not in full
    assert "A: 엔비디아 블랙웰 관련 문서 없음\n" in full and "--- A:" not in full
    assert "공통: 질문 전체로 찾은 문서 [2]~[3] (여러 대상을 함께 다룬 문서일 수 있음)\n" in full
    assert "--- 공통: 질문 전체로 찾은 문서 ---\n\n[2] d2" in full


def test_comparison_echo_and_rules() -> None:
    plan = plan_comparison(Q3, top_k=12, first_turn=True)
    assert comparison_echo(plan, merge_groups(LISTS3, 12), [5, 5, 5]) == {
        "applied": True,
        "kind": "subject",
        "reason": "vs_connector",
        "groups": [
            {"key": "A", "name": "엔비디아 블랙웰", "query": "엔비디아 블랙웰 성능", "ref_indices": [1, 2, 3, 4], "found": 5},
            {"key": "B", "name": "구글 TPU", "query": "구글 TPU 성능", "ref_indices": [5, 6, 7, 8], "found": 5},
            {"key": "joint", "name": "공통", "query": Q3, "ref_indices": [9, 10, 11, 12], "found": 5},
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
    calls.clear()
    fts_docs, _ = retriever.retrieve(DRAM_Q, top_k=3, query_vec=None)
    assert calls == [] and fts_docs and all(d.vector_score is None for d in fts_docs)
    vectors = retriever.embed_questions(["DRAM 가격", "GPQA benchmark", "전고체 배터리"])
    assert calls == [(["DRAM 가격", "GPQA benchmark", "전고체 배터리"], "RETRIEVAL_QUERY")]
    assert len(vectors) == 3 and all(v is not None for v in vectors)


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
