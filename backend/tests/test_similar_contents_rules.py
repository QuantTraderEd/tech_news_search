"""F2-1 rule checks the first test file only covered indirectly (independent tester).

Each test isolates one rule so that removing just that rule fails it:
- the reference itself is excluded by ``exclude_ids`` even when the repost rule cannot catch it (title too short to
  normalize) and ``cross_source=false`` keeps its source;
- the verbatim-repost rule drops a same-title copy of the reference that no other rule would drop;
- the same-title branch of the candidate near-duplicate rule (cosine in [0.90, 0.94)).
"""

from __future__ import annotations

import math
from pathlib import Path

from tests.test_similar_contents import _ids, _Corpus, _similar


def test_reference_itself_is_excluded_without_the_repost_rule(tmp_path: Path) -> None:
    corpus = _Corpus(tmp_path)
    ref = corpus.ref(title="짧은제목", source_type="twitter", source="solo")  # normalize_title -> None (< 8 chars)
    other = corpus.cand(0.95, axis=1, source_type="twitter", source="solo", title="짧은제목", days=5)
    client, _, embedder = corpus.client()
    with client:
        off = _ids(_similar(client, ref, cross_source="false"))
    assert ref not in off
    assert off == [other]
    assert embedder.calls == 0


def test_verbatim_repost_rule_alone_drops_the_copy(tmp_path: Path) -> None:
    title = "코어위브 $4.3B 담보대출에 $8.0B 몰려"
    corpus = _Corpus(tmp_path)
    ref = corpus.ref(source_type="telegram", source="d_ticker", title=title)
    repost = corpus.cand(0.927, axis=1, source_type="telegram", source="badonions", title=f"🔥 {title}", days=1)
    other = corpus.cand(0.86, axis=2, source_type="news", source="etnews", title="다른 각도의 후속 기사", days=20)
    client, _, _ = corpus.client()
    with client:
        ids = _ids(_similar(client, ref))
    assert ids == [other]
    assert repost not in ids


def test_same_title_near_duplicates_between_candidates_keep_only_the_first(tmp_path: Path) -> None:
    corpus = _Corpus(tmp_path)
    ref = corpus.ref(title="기준 글의 제목은 서로 다르다")
    shared = "마벨 루멘텀 인수 임박 보도"
    # a = (0.93, sa, 0, 0); b = (0.92, p, q, 0) with a.b = 0.92 (>= 0.90 title rule, < 0.94 plain rule), 1 day apart.
    sa = math.sqrt(1 - 0.93**2)
    p = (0.92 - 0.93 * 0.92) / sa
    q = math.sqrt(1 - 0.92**2 - p**2)
    a = corpus.add([0.93, sa, 0.0, 0.0], source_type="twitter", source="a", title=shared, days=0)
    b = corpus.add([0.92, p, q, 0.0], source_type="telegram", source="b", title=f"🚨 {shared}!", days=1)
    c = corpus.add([0.90, 0.0, 0.0, math.sqrt(1 - 0.90**2)], source_type="news", source="c", title=shared, days=10)
    client, _, _ = corpus.client()
    with client:
        ids = _ids(_similar(client, ref))
    assert b not in ids  # same normalized title as a, cosine 0.92, one day apart
    assert ids == [a, c]  # c has the same title but is 10 days away from a: not a duplicate
