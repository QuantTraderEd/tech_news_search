import { act, renderHook, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { RagStreamHandlers, RagStreamResult } from '../api/client';
import type {
  RagAskRequest,
  RagComparisonEcho,
  RagConversationEcho,
  RagReference,
  RagStreamDoneData,
  RagStreamReferencesData,
} from '../types/search';
import { lastTurn } from '../utils/rag';
import { UNSUPPORTED_FOLLOWUP_MESSAGE, useRagStream } from './useRagStream';

const streamMock = vi.hoisted(() => vi.fn());

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>();
  return { ...actual, streamRagAnswer: streamMock };
});

const baseDone: RagStreamDoneData = {
  cited_indices: [],
  cited_count: 0,
  model: 'gemini-3.8-flash',
  elapsed_ms: 1200,
  finish_reason: 'STOP',
  truncated: false,
};

/** Fake stream: emits one delta (+ optional done) through the handlers, then resolves. */
function mockStream(answer: string, done: RagStreamDoneData | null) {
  streamMock.mockImplementationOnce(async (_req: unknown, handlers: RagStreamHandlers): Promise<RagStreamResult> => {
    handlers.onDelta?.({ text: answer }, answer);
    if (done) handlers.onDone?.(done);
    return { answer, references: null, done, error: null };
  });
}

describe('useRagStream completeness', () => {
  beforeEach(() => streamMock.mockReset());

  it('marks a normally finished answer complete and caches it', async () => {
    mockStream('### 요약\n- 완결 [1].', baseDone);
    const { result } = renderHook(() => useRagStream());
    act(() => result.current.start({ question: 'q' }, 'k1'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('done'));
    expect(lastTurn(result.current.session)?.incomplete).toBeNull();
    expect(result.current.getCached('k1')).toBeDefined();
  });

  it('flags MAX_TOKENS answers as incomplete and does not cache them', async () => {
    mockStream('장기 평균(약 5', { ...baseDone, finish_reason: 'MAX_TOKENS', truncated: true });
    const { result } = renderHook(() => useRagStream());
    act(() => result.current.start({ question: 'q' }, 'k2'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('done'));
    expect(lastTurn(result.current.session)?.incomplete).toBe('max_tokens');
    expect(lastTurn(result.current.session)?.finishReason).toBe('MAX_TOKENS');
    expect(result.current.getCached('k2')).toBeUndefined();
  });

  it('treats a stream that closed without done as disconnected', async () => {
    mockStream('부분 답변', null);
    const { result } = renderHook(() => useRagStream());
    act(() => result.current.start({ question: 'q' }, 'k3'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('done'));
    expect(lastTurn(result.current.session)?.incomplete).toBe('disconnected');
    expect(result.current.getCached('k3')).toBeUndefined();
  });
});

// ---------------------------------------------------------------------------------------------
// F1-1 follow-up conversations (plan §7.2 F5)
// ---------------------------------------------------------------------------------------------

function ref(n: number, id: number): RagReference {
  return {
    ref_index: n,
    id,
    cited: false,
    source_type: 'news',
    source: 'thelec',
    source_label: '디일렉',
    published_date: '2026-12-01',
    published_at: '2026-12-01T09:00:00',
    title: `문서 ${id}`,
    relevant_text: `발췌 ${id}`,
    url: `https://news.example/${id}`,
    categories: [],
    metadata: {},
    vector_score: null,
    rrf_score: 0.1,
  };
}

function echo(turn: number, refIndices: number[], extra: Partial<RagConversationEcho> = {}): RagConversationEcho {
  return {
    turn,
    mode: 'search',
    mode_reason: turn === 1 ? 'first_turn' : 'new_keywords',
    requested_mode: 'auto',
    ref_indices: refIndices,
    new_ref_indices: [],
    missing_ref_indices: [],
    dropped_ref_indices: [],
    max_turns: 5,
    suggest: true,
    ...extra,
  };
}

interface TurnScript {
  refs: RagReference[];
  echo?: RagConversationEcho;
  comparison?: RagComparisonEcho;
  answer?: string;
  cited?: number[];
  done?: Partial<RagStreamDoneData> | null;
  suggestions?: string[];
  /** Stop after the references event and leave the request pending (for stop / abort tests). */
  hang?: boolean;
}

/** Fake stream for one turn; records nothing itself (requests are read from streamMock.mock.calls). */
function scriptTurn(script: TurnScript) {
  streamMock.mockImplementationOnce(
    (_req: RagAskRequest, handlers: RagStreamHandlers, signal: AbortSignal): Promise<RagStreamResult> => {
      const references: RagStreamReferencesData = {
        question: _req.question,
        expanded_keywords: [],
        retrieved_count: script.refs.length,
        references: script.refs,
        ...(script.echo ? { conversation: script.echo } : {}),
        ...(script.comparison ? { comparison: script.comparison } : {}),
      };
      handlers.onReferences?.(references);
      if (signal.aborted) return Promise.reject(new DOMException('aborted', 'AbortError'));
      if (script.hang) {
        return new Promise((_resolve, reject) =>
          signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))),
        );
      }
      const answer = script.answer ?? '답변';
      handlers.onDelta?.({ text: answer }, answer);
      const done =
        script.done === null
          ? null
          : { ...baseDone, cited_indices: script.cited ?? [], cited_count: (script.cited ?? []).length, ...script.done };
      if (done) handlers.onDone?.(done);
      if (script.suggestions) handlers.onSuggestions?.({ questions: script.suggestions });
      return Promise.resolve({ answer, references, done, error: null, suggestions: script.suggestions ?? null });
    },
  );
}

const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i);
/** Turn 1 of the plan §5.3 examples: search [101..112] → numbers 1..12 (N1). */
const TURN1_REFS = range(1, 12).map((n) => ref(n, 100 + n));

const requestAt = (i: number) => streamMock.mock.calls[i]![0] as RagAskRequest;

async function startConversation(script: Partial<TurnScript> = {}) {
  scriptTurn({ refs: TURN1_REFS, echo: echo(1, range(1, 12)), cited: [3, 1, 7], answer: 'A [3][1][7]', ...script });
  const hook = renderHook(() => useRagStream());
  act(() => hook.result.current.start({ question: 'HBM 수급', source_type: 'news', top_k: 12 }, 'conv'));
  await waitFor(() => expect(lastTurn(hook.result.current.session)?.status).toBe('done'));
  await waitFor(() => expect(hook.result.current.isRunning).toBe(false));
  return hook;
}

describe('useRagStream follow-up conversation', () => {
  beforeEach(() => streamMock.mockReset());

  it('sends an empty conversation on the first turn and detects support from the echo', async () => {
    const { result } = await startConversation({ suggestions: ['마이크론만 표로 정리하면?'] });
    expect(requestAt(0)).toEqual({
      question: 'HBM 수급',
      source_type: 'news',
      top_k: 12,
      conversation: { turns: [], references: [], mode: 'auto', suggest: true },
    });
    const session = result.current.session!;
    expect(session.followupSupported).toBe(true);
    expect(session.maxTurns).toBe(5);
    expect(lastTurn(session)?.suggestions).toEqual(['마이크론만 표로 정리하면?']);
    expect(lastTurn(session)?.suggestionsPending).toBe(false);
    expect(Object.keys(session.references)).toHaveLength(12);
  });

  it('marks a backend without the echo as not supporting follow-ups (screen stays single-turn)', async () => {
    const { result } = await startConversation({ echo: undefined });
    expect(result.current.session?.followupSupported).toBe(false);
    act(() => result.current.askFollowup('그중 마이크론만', 'auto'));
    expect(streamMock).toHaveBeenCalledTimes(1);
  });

  it('builds the follow-up request from the base request, done turns and the reference table', async () => {
    const { result } = await startConversation();
    // N4/N6: carried [3, 1, 7], refound 105 keeps 5, new 200/201 get 13/14 (202 never numbered).
    scriptTurn({
      refs: [ref(1, 101), ref(3, 103), ref(5, 105), ref(7, 107), ref(13, 200), ref(14, 201)],
      echo: echo(2, [1, 3, 5, 7, 13, 14], { new_ref_indices: [13, 14], dropped_ref_indices: [2, 4, 6, 8, 9, 10, 11, 12] }),
      cited: [3, 13],
      answer: 'B [3][4][13]',
    });
    act(() => result.current.askFollowup('  SK하이닉스는 어때?  ', 'search'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('done'));

    const req = requestAt(1);
    expect(req.question).toBe('SK하이닉스는 어때?');
    expect(req.source_type).toBe('news');
    expect(req.top_k).toBe(12);
    expect(req.conversation).toEqual({
      turns: [{ question: 'HBM 수급', answer: 'A [3][1][7]', ref_indices: range(1, 12), cited: [3, 1, 7] }],
      references: range(1, 12).map((n) => ({ ref_index: n, id: 100 + n })),
      mode: 'search',
      suggest: true,
    });

    const session = result.current.session!;
    const turn2 = lastTurn(session)!;
    expect(turn2.refIndices).toEqual([1, 3, 5, 7, 13, 14]);
    expect(turn2.newRefIndices).toEqual([13, 14]);
    // N2: number 5 still points at document 105, new numbers are added, nothing is renumbered.
    expect(session.references[5]?.id).toBe(105);
    expect(session.references[13]?.id).toBe(200);
    expect(session.references[14]?.id).toBe(201);
    expect(Object.keys(session.references).map(Number)).toEqual([...range(1, 14)]);
  });

  it('third turn carries the whole reference table (N5: gaps are not refilled by the client)', async () => {
    const { result } = await startConversation();
    scriptTurn({ refs: [ref(1, 101), ref(20, 300)], echo: echo(2, [1, 20], { new_ref_indices: [20] }), cited: [20] });
    act(() => result.current.askFollowup('삼성전자 입장에서 시사점은?', 'auto'));
    await waitFor(() => expect(result.current.session?.turns).toHaveLength(2));
    await waitFor(() => expect(result.current.isRunning).toBe(false));
    scriptTurn({ refs: [ref(20, 300), ref(21, 301)], echo: echo(3, [20, 21], { new_ref_indices: [21] }) });
    act(() => result.current.askFollowup('더 최근 자료로 다시 찾아줘', 'auto'));
    await waitFor(() => expect(result.current.isRunning).toBe(false));

    const conv = requestAt(2).conversation!;
    expect(conv.turns.map((t) => t.question)).toEqual(['HBM 수급', '삼성전자 입장에서 시사점은?']);
    expect(conv.turns[1]).toMatchObject({ ref_indices: [1, 20], cited: [20] });
    expect(conv.references.map((r) => r.ref_index)).toEqual([...range(1, 12), 20]);
    expect(conv.references.at(-1)).toEqual({ ref_index: 20, id: 300 });
    expect(result.current.session!.references[21]?.id).toBe(301);
  });

  it('cuts earlier answers to 2,000 chars and keeps only cited numbers that the turn showed', async () => {
    const long = 'ㄱ'.repeat(2500);
    const { result } = await startConversation({ answer: long, cited: [3, 99] });
    scriptTurn({ refs: [ref(3, 103)], echo: echo(2, [3]) });
    act(() => result.current.askFollowup('그중 마이크론만', 'reanalyze'));
    await waitFor(() => expect(streamMock).toHaveBeenCalledTimes(2));
    const turn = requestAt(1).conversation!.turns[0]!;
    expect(turn.answer).toHaveLength(2000);
    expect(turn.cited).toEqual([3]);
  });

  it('aborts a follow-up answered without the echo and keeps the reference table untouched', async () => {
    const { result } = await startConversation();
    const before = result.current.session!.references;
    // An old backend restarts at 1: [1] would now point at a different document.
    scriptTurn({ refs: [ref(1, 999), ref(2, 998)], answer: '잘못된 번호 [1]' });
    act(() => result.current.askFollowup('그중 마이크론만', 'auto'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('error'));

    const session = result.current.session!;
    const turn2 = lastTurn(session)!;
    expect(turn2.error).toBe(UNSUPPORTED_FOLLOWUP_MESSAGE);
    expect(turn2.references).toEqual([]);
    expect(turn2.answer).toBe('');
    expect(session.references).toEqual(before);
    expect(session.references[1]?.id).toBe(101);
    expect(session.followupSupported).toBe(false);
    const signal = streamMock.mock.calls[1]![2] as AbortSignal;
    expect(signal.aborted).toBe(true);
  });

  it('keeps earlier turns and the reference table when a follow-up fails, and does not cache the failure', async () => {
    const { result } = await startConversation();
    const cached = result.current.getCached('conv');
    expect(cached?.turns).toHaveLength(1);
    streamMock.mockImplementationOnce(async (_req: unknown, handlers: RagStreamHandlers) => {
      handlers.onError?.({ detail: 'Gemini 오류' });
      return { answer: '', references: null, done: null, error: { detail: 'Gemini 오류' } };
    });
    act(() => result.current.askFollowup('그중 마이크론만', 'auto'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('error'));

    const session = result.current.session!;
    expect(session.turns).toHaveLength(2);
    expect(session.turns[0]!.status).toBe('done');
    expect(session.turns[0]!.answer).toBe('A [3][1][7]');
    expect(Object.keys(session.references)).toHaveLength(12);
    expect(result.current.getCached('conv')?.turns).toHaveLength(1);
  });

  it('caches the whole conversation right after each complete turn', async () => {
    const { result } = await startConversation();
    scriptTurn({ refs: [ref(3, 103)], echo: echo(2, [3]), suggestions: ['칩'] });
    act(() => result.current.askFollowup('그중 마이크론만', 'auto'));
    await waitFor(() => expect(result.current.isRunning).toBe(false));
    await waitFor(() => expect(lastTurn(result.current.session)?.suggestions).toEqual(['칩']));
    const cached = result.current.getCached('conv')!;
    expect(cached.turns).toHaveLength(2);
    expect(cached.turns.every((t) => !t.suggestionsPending)).toBe(true);
  });

  it('leaves a stopped turn out of the next request but keeps its numbers in the table', async () => {
    const { result } = await startConversation();
    scriptTurn({ refs: [ref(3, 103), ref(13, 200)], echo: echo(2, [3, 13], { new_ref_indices: [13] }), hang: true });
    act(() => result.current.askFollowup('SK하이닉스는 어때?', 'auto'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('streaming'));
    act(() => result.current.stop());
    expect(lastTurn(result.current.session)?.status).toBe('aborted');
    expect(result.current.session!.references[13]?.id).toBe(200);

    scriptTurn({ refs: [ref(13, 200), ref(14, 201)], echo: echo(2, [13, 14], { new_ref_indices: [14] }) });
    act(() => result.current.askFollowup('마이크론은?', 'auto'));
    await waitFor(() => expect(streamMock).toHaveBeenCalledTimes(3));
    const conv = requestAt(2).conversation!;
    expect(conv.turns.map((t) => t.question)).toEqual(['HBM 수급']);
    expect(conv.references.map((r) => r.ref_index)).toEqual([...range(1, 12), 13]);
  });

  it('retryTurn replaces the last follow-up and drops the numbers only that turn showed', async () => {
    const { result } = await startConversation();
    scriptTurn({ refs: [ref(3, 103), ref(13, 200)], echo: echo(2, [3, 13], { new_ref_indices: [13] }), hang: true });
    act(() => result.current.askFollowup('SK하이닉스는 어때?', 'search'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('streaming'));
    act(() => result.current.stop());
    const stoppedId = lastTurn(result.current.session)!.id;

    scriptTurn({ refs: [ref(3, 103), ref(13, 200)], echo: echo(2, [3, 13], { new_ref_indices: [13] }) });
    act(() => result.current.retryTurn(stoppedId));
    await waitFor(() => expect(streamMock).toHaveBeenCalledTimes(3));
    const req = requestAt(2);
    expect(req.question).toBe('SK하이닉스는 어때?');
    expect(req.conversation!.mode).toBe('search');
    expect(req.conversation!.references.map((r) => r.ref_index)).toEqual(range(1, 12));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('done'));
    const session = result.current.session!;
    expect(session.turns).toHaveLength(2);
    expect(lastTurn(session)!.id).not.toBe(stoppedId);
    expect(session.references[13]?.id).toBe(200);
  });

  it('switches to done on the done event and waits for suggestions until they arrive', async () => {
    let finish: (() => void) | undefined;
    streamMock.mockImplementationOnce((_req: RagAskRequest, handlers: RagStreamHandlers) => {
      handlers.onReferences?.({
        question: 'q',
        expanded_keywords: [],
        retrieved_count: 1,
        references: [ref(1, 101)],
        conversation: echo(1, [1]),
      });
      handlers.onDelta?.({ text: '답 [1]' }, '답 [1]');
      handlers.onDone?.({ ...baseDone, cited_indices: [1], cited_count: 1 });
      return new Promise<RagStreamResult>((resolve) => {
        finish = () => {
          handlers.onSuggestions?.({ questions: ['칩 1', '칩 2'] });
          resolve({ answer: '답 [1]', references: null, done: baseDone, error: null, suggestions: ['칩 1', '칩 2'] });
        };
      });
    });
    const { result } = renderHook(() => useRagStream());
    act(() => result.current.start({ question: 'q' }, 'k'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('done'));
    expect(lastTurn(result.current.session)?.suggestionsPending).toBe(true);
    expect(result.current.isRunning).toBe(false);
    await act(async () => finish?.());
    expect(lastTurn(result.current.session)?.suggestions).toEqual(['칩 1', '칩 2']);
    expect(lastTurn(result.current.session)?.suggestionsPending).toBe(false);
  });

  it('ignores follow-ups past the turn limit', async () => {
    const { result } = await startConversation({ echo: echo(1, range(1, 12), { max_turns: 2 }) });
    scriptTurn({ refs: [ref(3, 103)], echo: echo(2, [3], { max_turns: 2 }) });
    act(() => result.current.askFollowup('그중 마이크론만', 'auto'));
    await waitFor(() => expect(result.current.isRunning).toBe(false));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('done'));
    act(() => result.current.askFollowup('하나 더', 'auto'));
    expect(streamMock).toHaveBeenCalledTimes(2);
  });
});

// ---------------------------------------------------------------------------------------------
// F1-2 subject comparison
// ---------------------------------------------------------------------------------------------

const COMPARISON: RagComparisonEcho = {
  applied: true,
  kind: 'subject',
  reason: 'vs_connector',
  groups: [
    { key: 'A', name: 'A', query: 'A', ref_indices: range(1, 4), found: 12 },
    { key: 'B', name: 'B', query: 'B', ref_indices: range(5, 8), found: 12 },
    { key: 'joint', name: '공통', query: 'A vs B', ref_indices: range(9, 12), found: 12 },
  ],
};

async function startComparison(script: Partial<TurnScript> = {}) {
  scriptTurn({ refs: TURN1_REFS, echo: echo(1, range(1, 12)), comparison: COMPARISON, cited: [1, 5], ...script });
  const hook = renderHook(() => useRagStream());
  act(() => hook.result.current.start({ question: 'A vs B', top_k: 12, compare: {} }, 'cmp'));
  await waitFor(() => expect(lastTurn(hook.result.current.session)?.status).toBe('done'));
  return hook;
}

describe('useRagStream comparison (F1-2)', () => {
  beforeEach(() => streamMock.mockReset());

  it('sends compare only on the first turn', async () => {
    const { result } = await startComparison();
    expect(requestAt(0)).toEqual({
      question: 'A vs B',
      top_k: 12,
      compare: {},
      conversation: { turns: [], references: [], mode: 'auto', suggest: true },
    });
    expect(result.current.session!.baseRequest).toEqual({ question: 'A vs B', top_k: 12 });

    streamMock.mockImplementationOnce(async (_req: unknown, handlers: RagStreamHandlers) => {
      handlers.onError?.({ detail: 'Gemini 오류' });
      return { answer: '', references: null, done: null, error: { detail: 'Gemini 오류' } };
    });
    act(() => result.current.askFollowup('A만 자세히', 'auto'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('error'));
    expect('compare' in requestAt(1)).toBe(false);

    scriptTurn({ refs: [ref(1, 101)], echo: echo(2, [1]) });
    act(() => result.current.retryTurn(lastTurn(result.current.session)!.id));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('done'));
    expect(requestAt(2).question).toBe('A만 자세히');
    expect('compare' in requestAt(2)).toBe(false);
  });

  it('keeps the comparison echo on the turn', async () => {
    const { result } = await startComparison();
    expect(lastTurn(result.current.session)?.comparison).toEqual(COMPARISON);

    scriptTurn({ refs: [ref(1, 101)], echo: echo(2, [1]) });
    act(() => result.current.askFollowup('A만 자세히', 'auto'));
    await waitFor(() => expect(lastTurn(result.current.session)?.status).toBe('done'));
    expect(result.current.session!.turns).toHaveLength(2);
    expect(lastTurn(result.current.session)?.comparison).toBeNull();
    expect(result.current.session!.turns[0]!.comparison).toEqual(COMPARISON);

    const plain = await startComparison({ comparison: undefined });
    expect(lastTurn(plain.result.current.session)?.comparison).toBeNull();
  });
});
