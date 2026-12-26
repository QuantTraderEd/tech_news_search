import { describe, expect, it } from 'vitest';

import type { RagSession, RagStatus, RagTurn } from '../hooks/useRagStream';
import type { RagComparisonEcho, RagReference } from '../types/search';
import {
  buildConversationInput,
  canAskFollowup,
  comparisonGroupByRef,
  comparisonGroupLabel,
  firstTurnConversation,
  followupLimitReached,
  mergeCitedOrder,
  mergeLedger,
  pruneLedgerForTurn,
} from './rag';

function ref(n: number, id: number): RagReference {
  return {
    ref_index: n,
    id,
    cited: false,
    source_type: 'news',
    source: 'zdnet',
    source_label: 'ZDNet Korea',
    published_date: '2026-11-01',
    published_at: '2026-11-01',
    title: `t${id}`,
    relevant_text: '',
    url: `https://zdnet.co.kr/${id}`,
    categories: [],
    metadata: {},
    vector_score: null,
    rrf_score: 0,
  };
}

let seq = 0;
function turn(question: string, status: RagStatus, refs: RagReference[], patch: Partial<RagTurn> = {}): RagTurn {
  seq += 1;
  return {
    id: `t${seq}`,
    question,
    requestedMode: 'auto',
    status,
    answer: `${question} 답변`,
    references: refs,
    refIndices: refs.map((r) => r.ref_index).sort((a, b) => a - b),
    newRefIndices: [],
    missingRefIndices: [],
    mode: 'search',
    modeReason: null,
    expandedKeywords: [],
    retrievedCount: refs.length,
    citedIndices: [],
    model: 'm',
    elapsedMs: 1,
    finishReason: 'STOP',
    incomplete: null,
    error: null,
    authError: false,
    suggestions: [],
    suggestionsPending: false,
    startedAt: 0,
    ...patch,
  };
}

function session(turns: RagTurn[], patch: Partial<RagSession> = {}): RagSession {
  let references: Record<number, RagReference> = {};
  for (const t of turns) references = mergeLedger(references, t.references);
  return { key: 'k', baseRequest: { question: turns[0]?.question ?? 'q' }, turns, references, followupSupported: true, maxTurns: 5, ...patch };
}

const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i);
/** Plan §5.3: turn 1 search [101..112] → 1..12; turn 2 refound 105 keeps 5, new 200/201 → 13/14. */
const T1 = range(1, 12).map((n) => ref(n, 100 + n));
const T2 = [ref(1, 101), ref(3, 103), ref(5, 105), ref(7, 107), ref(13, 200), ref(14, 201)];

describe('buildConversationInput (F1)', () => {
  it('first turn sends an empty conversation', () => {
    expect(firstTurnConversation()).toEqual({ turns: [], references: [], mode: 'auto', suggest: true });
  });

  it('sends done turns only (cut-off answers included) and the whole reference table ascending', () => {
    const s = session([
      turn('q1', 'done', T1, { citedIndices: [3, 1, 7] }),
      turn('q2', 'done', T2, { citedIndices: [13, 3, 99], incomplete: 'max_tokens' }),
      turn('q3', 'error', [ref(15, 300)]),
      turn('q4', 'aborted', [ref(16, 301)]),
    ]);
    const conv = buildConversationInput(s, 'reanalyze');
    expect(conv.mode).toBe('reanalyze');
    expect(conv.suggest).toBe(true);
    expect(conv.turns.map((t) => t.question)).toEqual(['q1', 'q2']);
    expect(conv.turns[1]).toEqual({ question: 'q2', answer: 'q2 답변', ref_indices: [1, 3, 5, 7, 13, 14], cited: [13, 3] });
    expect(conv.references.map((r) => r.ref_index)).toEqual([...range(1, 14), 15, 16]);
    expect(conv.references.find((r) => r.ref_index === 5)).toEqual({ ref_index: 5, id: 105 });
    expect(conv.references.find((r) => r.ref_index === 13)).toEqual({ ref_index: 13, id: 200 });
    expect(conv.references.every((r) => Object.keys(r).length === 2)).toBe(true);
  });

  it('leaves running turns out and cuts answers to 2,000 chars', () => {
    const s = session([turn('q1', 'done', T1, { answer: 'x'.repeat(2600) }), turn('q2', 'streaming', T2)]);
    const conv = buildConversationInput(s, 'auto');
    expect(conv.turns).toHaveLength(1);
    expect(conv.turns[0]!.answer).toHaveLength(2000);
  });

  it('a later ledger entry with the same number keeps the backend value (same number = same document)', () => {
    const ledger = mergeLedger({ 5: ref(5, 105) }, [ref(5, 105), ref(13, 200)]);
    expect(ledger[5]?.id).toBe(105);
    expect(Object.keys(ledger).map(Number)).toEqual([5, 13]);
  });

  it('pruneLedgerForTurn removes only the numbers no other turn showed', () => {
    const t2 = turn('q2', 'aborted', T2);
    const s = session([turn('q1', 'done', T1), t2]);
    expect(Object.keys(pruneLedgerForTurn(s, t2.id)).map(Number)).toEqual(range(1, 12));
  });
});

describe('canAskFollowup (F1)', () => {
  const done = () => turn('q1', 'done', T1);
  it('is true for an idle supported conversation with a done turn', () => {
    expect(canAskFollowup(session([done()]), false)).toBe(true);
  });
  it('is false when unsupported, unknown, stale, running, without done turns or at the limit', () => {
    expect(canAskFollowup(null, false)).toBe(false);
    expect(canAskFollowup(session([done()], { followupSupported: false }), false)).toBe(false);
    expect(canAskFollowup(session([done()], { followupSupported: null }), false)).toBe(false);
    expect(canAskFollowup(session([done()]), true)).toBe(false);
    expect(canAskFollowup(session([done(), turn('q2', 'retrieving', [])]), false)).toBe(false);
    expect(canAskFollowup(session([turn('q1', 'error', [])]), false)).toBe(false);
    const full = session([done(), done()], { maxTurns: 2 });
    expect(followupLimitReached(full)).toBe(true);
    expect(canAskFollowup(full, false)).toBe(false);
    // An error turn does not count toward the limit.
    expect(canAskFollowup(session([done(), turn('q2', 'error', [])], { maxTurns: 2 }), false)).toBe(true);
  });
});

describe('mergeCitedOrder with an allowed set (F2, plan N7)', () => {
  it('keeps only the numbers of the turn', () => {
    const allowed = new Set([1, 3, 5, 13]);
    expect(mergeCitedOrder('A [3][4][13]', [3, 4, 13], 13, allowed)).toEqual([3, 13]);
    expect(mergeCitedOrder('', [5, 2], 13, allowed)).toEqual([5]);
    expect(mergeCitedOrder('a [3] b [1]', [1, 3, 2], 4)).toEqual([3, 1, 2]);
  });
});

describe('comparison groups (F1-2)', () => {
  const comparison: RagComparisonEcho = {
    applied: true,
    kind: 'subject',
    reason: 'vs_connector',
    groups: [
      { key: 'A', name: '엔비디아 블랙웰', query: '엔비디아 블랙웰 성능', ref_indices: [1, 2, 3, 4], found: 12 },
      { key: 'B', name: '구글 TPU', query: '구글 TPU 성능', ref_indices: [5, 6, 7, 8], found: 12 },
      { key: 'joint', name: '공통', query: '엔비디아 블랙웰 vs 구글 TPU 성능 비교', ref_indices: [9, 10, 11, 12], found: 12 },
    ],
  };

  it('maps every citation number to its group', () => {
    const byRef = comparisonGroupByRef(comparison);
    expect(byRef.size).toBe(12);
    expect(byRef.get(1)?.key).toBe('A');
    expect(byRef.get(5)?.key).toBe('B');
    expect(byRef.get(9)?.key).toBe('joint');
  });

  it('is empty without an applied comparison', () => {
    expect(comparisonGroupByRef(null).size).toBe(0);
    expect(comparisonGroupByRef(undefined).size).toBe(0);
    expect(comparisonGroupByRef({ ...comparison, applied: false }).size).toBe(0);
  });

  it('labels the joint group 공통 and the others by key', () => {
    expect(comparison.groups.map(comparisonGroupLabel)).toEqual(['A', 'B', '공통']);
  });
});
