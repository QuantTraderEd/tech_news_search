import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { RagSession, RagTurn } from '../hooks/useRagStream';
import type { RagReference } from '../types/search';
import { mergeLedger } from '../utils/rag';
import { RagAnswerPanel } from './RagAnswerPanel';

const T0 = Date.UTC(2026, 11, 11, 6, 55, 15);

function ref(n: number, id: number): RagReference {
  return {
    ref_index: n,
    id,
    cited: false,
    source_type: 'news',
    source: 'thelec',
    source_label: '디일렉',
    published_date: '2026-12-01',
    published_at: '2026-12-01',
    title: `문서 ${id}`,
    relevant_text: `발췌 ${id}`,
    url: `https://news.example/${id}`,
    categories: [],
    metadata: {},
    vector_score: null,
    rrf_score: 0.1,
  };
}

function turn(id: string, question: string, refs: RagReference[], patch: Partial<RagTurn> = {}): RagTurn {
  return {
    id,
    question,
    requestedMode: 'auto',
    status: 'done',
    answer: `${question} 답변 [1]`,
    references: refs,
    refIndices: refs.map((r) => r.ref_index).sort((a, b) => a - b),
    newRefIndices: [],
    missingRefIndices: [],
    mode: 'search',
    modeReason: 'first_turn',
    expandedKeywords: [],
    retrievedCount: refs.length,
    citedIndices: [1],
    model: 'gemini-3.8-flash',
    elapsedMs: 1500,
    finishReason: 'STOP',
    incomplete: null,
    error: null,
    authError: false,
    suggestions: [],
    suggestionsPending: false,
    startedAt: T0,
    ...patch,
  };
}

function session(turns: RagTurn[], patch: Partial<RagSession> = {}): RagSession {
  let references: Record<number, RagReference> = {};
  for (const t of turns) references = mergeLedger(references, t.references);
  return { key: 'k', baseRequest: { question: turns[0]!.question }, turns, references, followupSupported: true, maxTurns: 5, ...patch };
}

function renderPanel(s: RagSession, stale = false) {
  return render(
    <RagAnswerPanel
      session={s}
      stale={stale}
      question="지금 검색창의 질문"
      onRun={vi.fn()}
      onStop={vi.fn()}
      onAsk={vi.fn()}
      onFollowup={vi.fn()}
      onRetryTurn={vi.fn()}
      onOpenDetail={vi.fn()}
      onAuthHelp={vi.fn()}
    />,
  );
}

const REFS = [ref(1, 101), ref(2, 102)];
const copyTurn = () => screen.queryAllByRole('button', { name: '이 답변 Markdown 복사 (참고 출처 포함)' });
const downloadTurn = () => screen.queryAllByRole('button', { name: '이 답변 .md 파일 내려받기 (참고 출처 포함)' });
const copyConversation = () => screen.queryByRole('button', { name: '대화 전체 Markdown 복사 (참고 출처 포함)' });
const downloadConversation = () => screen.queryByRole('button', { name: '대화 전체 .md 파일 내려받기 (참고 출처 포함)' });

describe('RagAnswerPanel — Markdown export (F1-4)', () => {
  const writeText = vi.fn<(text: string) => Promise<void>>();
  const originalClipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');

  beforeEach(() => {
    writeText.mockReset().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  });
  afterEach(() => {
    if (originalClipboard) Object.defineProperty(navigator, 'clipboard', originalClipboard);
    else delete (navigator as { clipboard?: unknown }).clipboard;
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it('copies the answer with a 참고 출처 section and shows 복사됨', async () => {
    renderPanel(session([turn('t1', 'HBM 수급', REFS)]));
    expect(copyTurn()).toHaveLength(1);
    expect(copyConversation()).toBeNull();
    fireEvent.click(copyTurn()[0]!);
    await waitFor(() => expect(writeText).toHaveBeenCalledTimes(1));
    const md = writeText.mock.calls[0]![0];
    expect(md.startsWith('# HBM 수급\n')).toBe(true);
    expect(md).toContain('\n## 참고 출처\n\n- [1] [디일렉] 문서 101 (2026-12-01) - <https://news.example/101>\n');
    expect(md).not.toContain('문서 102');
    expect(await screen.findByText('복사됨')).toBeTruthy();
    expect(screen.getByText('참고 출처를 포함한 Markdown을 복사했습니다.')).toBeTruthy();
  });

  it('keeps the existing [복사] button copying the answer text only', async () => {
    renderPanel(session([turn('t1', 'HBM 수급', REFS)]));
    fireEvent.click(screen.getByRole('button', { name: '복사' }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith('HBM 수급 답변 [1]'));
  });

  it('shows a visible failure when the clipboard rejects or does not exist', async () => {
    writeText.mockRejectedValue(new Error('denied'));
    renderPanel(session([turn('t1', 'HBM 수급', REFS)]));
    fireEvent.click(copyTurn()[0]!);
    expect(await screen.findByText('복사 실패')).toBeTruthy();
    expect(screen.getByRole('status').textContent).toBe('클립보드에 접근할 수 없어 복사하지 못했습니다. .md 내려받기를 이용해 주세요.');

    delete (navigator as { clipboard?: unknown }).clipboard;
    renderPanel(session([turn('t2', '두 번째', REFS)]));
    fireEvent.click(copyTurn()[1]!);
    await waitFor(() => expect(screen.getAllByText('복사 실패')).toHaveLength(2));
  });

  it('downloads a .md file with the KST date + question name and the same Markdown', async () => {
    const created: Blob[] = [];
    const createObjectURL = vi.fn((blob: Blob) => {
      created.push(blob);
      return 'blob:x';
    });
    const revokeObjectURL = vi.fn();
    Object.assign(URL, { createObjectURL, revokeObjectURL });
    const clicked: HTMLAnchorElement[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      clicked.push(this);
    });

    renderPanel(session([turn('t1', 'HBM 수급: 전망?', REFS)]));
    fireEvent.click(downloadTurn()[0]!);
    expect(clicked).toHaveLength(1);
    expect(clicked[0]!.download).toBe('AI분석_2026-12-11_HBM_수급_전망.md');
    expect(clicked[0]!.href).toBe('blob:x');
    expect(created[0]!.type).toBe('text/markdown;charset=utf-8');
    const text = await created[0]!.text();
    expect(text).toContain('# HBM 수급: 전망?\n');
    expect(text).toContain('## 참고 출처');
    expect(screen.getByRole('status').textContent).toBe('.md 파일 내려받기를 시작했습니다.');
    expect(document.querySelector('a[download]')).toBeNull();
  });

  it('offers no export for a turn that is still generating, and no conversation export while one runs', () => {
    const t1 = turn('t1', 'HBM 수급', REFS);
    const t2 = turn('t2', '후속', [ref(1, 101)], { status: 'streaming', answer: '생성 중 [1]', citedIndices: [] });
    renderPanel(session([t1, t2]));
    expect(copyTurn()).toHaveLength(1); // only the finished first turn
    expect(screen.getByRole('button', { name: '중지' })).toBeTruthy();
    expect(copyConversation()).toBeNull();
  });

  it('offers the whole conversation once 2+ turns are finished, with headings per question and one sources list', async () => {
    const t1 = turn('t1', 'HBM 수급', REFS);
    const t2 = turn('t2', '그중 마이크론만', [ref(1, 101), ref(13, 200)], { answer: '마이크론 [13]', citedIndices: [13] });
    renderPanel(session([t1, t2]));
    expect(copyTurn()).toHaveLength(2);
    expect(downloadConversation()).toBeTruthy();
    fireEvent.click(copyConversation()!);
    await waitFor(() => expect(writeText).toHaveBeenCalledTimes(1));
    const md = writeText.mock.calls[0]![0];
    expect(md).toContain('## 질문: HBM 수급');
    expect(md).toContain('## 후속 질문 2: 그중 마이크론만');
    expect(md.match(/^- \[\d+\]/gm)).toEqual(['- [1]', '- [13]']);
  });

  it('exports the filters of a stale conversation, not the current search', async () => {
    const s = session([turn('t1', 'HBM 수급', REFS)], {
      baseRequest: { question: 'HBM 수급', source_type: 'news', media: 'thelec', date_from: '2026-12-01', date_to: '2026-12-10' },
    });
    renderPanel(s, true);
    fireEvent.click(copyTurn()[0]!);
    await waitFor(() => expect(writeText).toHaveBeenCalledTimes(1));
    expect(writeText.mock.calls[0]![0]).toContain('- 조건: 출처 뉴스 · 매체 디일렉 · 기간 2026-12-01 ~ 2026-12-10\n');
  });

  it('clears the success feedback after a moment', async () => {
    vi.useFakeTimers();
    renderPanel(session([turn('t1', 'HBM 수급', REFS)]));
    await act(async () => {
      fireEvent.click(copyTurn()[0]!);
    });
    expect(screen.getByText('복사됨')).toBeTruthy();
    act(() => {
      vi.advanceTimersByTime(2500);
    });
    expect(screen.queryByText('복사됨')).toBeNull();
    expect(screen.getAllByText('Markdown 복사')).toHaveLength(1);
  });
});
