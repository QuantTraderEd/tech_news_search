import { fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { RagSession, RagTurn } from '../hooks/useRagStream';
import type { RagComparisonEcho, RagReference } from '../types/search';
import { buildConversationInput, mergeLedger } from '../utils/rag';
import { RagAnswerPanel, type RagAnswerPanelProps } from './RagAnswerPanel';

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

function turn(id: string, question: string, refs: RagReference[], patch: Partial<RagTurn> = {}): RagTurn {
  return {
    id,
    question,
    requestedMode: 'auto',
    status: 'done',
    answer: `${question} 답변`,
    references: refs,
    refIndices: refs.map((r) => r.ref_index).sort((a, b) => a - b),
    newRefIndices: [],
    missingRefIndices: [],
    mode: 'search',
    modeReason: 'first_turn',
    expandedKeywords: [],
    retrievedCount: refs.length,
    citedIndices: [],
    model: 'gemini-3.8-flash',
    elapsedMs: 1500,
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
  return { key: 'k', baseRequest: { question: turns[0]!.question }, turns, references, followupSupported: true, maxTurns: 5, ...patch };
}

const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i);
const T1 = range(1, 4).map((n) => ref(n, 100 + n));
/** Plan §5.3: re-found 103 keeps [3], new document 200 gets [13]. */
const T2 = [ref(1, 101), ref(3, 103), ref(13, 200)];

function renderPanel(s: RagSession | null, props: Partial<RagAnswerPanelProps> = {}) {
  const handlers = {
    onRun: vi.fn(),
    onStop: vi.fn(),
    onAsk: vi.fn(),
    onFollowup: vi.fn(),
    onRetryTurn: vi.fn(),
    onOpenDetail: vi.fn(),
    onAuthHelp: vi.fn(),
  };
  const view = render(<RagAnswerPanel session={s} stale={false} question="HBM 수급" {...handlers} {...props} />);
  return { ...view, ...handlers };
}

const followupInput = () => screen.queryByRole('textbox', { name: '후속 질문' });

describe('RagAnswerPanel — follow-up composer (F6)', () => {
  const scrollSpy = vi.fn();
  const scrollSpyRef = { current: scrollSpy };
  beforeEach(() => {
    scrollSpy.mockReset();
    Element.prototype.scrollIntoView = scrollSpy;
  });
  afterEach(() => {
    // jsdom has no scrollIntoView; remove the stub again.
    delete (Element.prototype as Partial<Element>).scrollIntoView;
  });

  it('shows the input only when follow-ups are possible', () => {
    const { rerender, onFollowup, ...h } = renderPanel(session([turn('a', 'HBM 수급', T1)]));
    expect(followupInput()).not.toBeNull();
    expect(screen.getByRole('radiogroup', { name: '검색 방식' })).toBeTruthy();

    const props = { stale: false, question: 'HBM 수급', onFollowup, ...h };
    rerender(<RagAnswerPanel session={session([turn('a', 'HBM 수급', T1, { status: 'error', error: 'x' })])} {...props} />);
    expect(followupInput()).toBeNull();
    rerender(<RagAnswerPanel session={session([turn('a', 'HBM 수급', T1)], { followupSupported: null })} {...props} />);
    expect(followupInput()).toBeNull();
  });

  it('keeps the single-question screen for a backend without follow-ups', () => {
    const { container } = renderPanel(
      session([turn('a', 'HBM 수급', T1, { mode: null, modeReason: null, suggestions: [] })], { followupSupported: false }),
    );
    expect(followupInput()).toBeNull();
    expect(screen.queryByRole('radiogroup')).toBeNull();
    expect(screen.queryByText('추천 질문')).toBeNull();
    expect(screen.queryByText(/후속 질문/)).toBeNull();
    expect(screen.getByRole('heading', { name: /AI 종합 분석 리포트/ })).toBeTruthy();
    expect(screen.getByRole('heading', { name: /근거 텍스트 및 원문 링크/ })).toBeTruthy();
    expect(screen.getByRole('button', { name: /다시 분석/ })).toBeTruthy();
    expect(screen.queryByRole('button', { name: /처음부터 다시 분석/ })).toBeNull();
    expect(container.querySelectorAll('details')).toHaveLength(0);
  });

  it('chip click asks the chip as an auto follow-up', () => {
    const { onFollowup } = renderPanel(session([turn('a', 'HBM 수급', T1, { suggestions: ['마이크론만 보면?', '삼성전자 시사점은?'] })]));
    fireEvent.click(screen.getByRole('button', { name: '삼성전자 시사점은?' }));
    expect(onFollowup).toHaveBeenCalledWith('삼성전자 시사점은?', 'auto');
  });

  it('shows skeleton chips while suggestions are pending', () => {
    renderPanel(session([turn('a', 'HBM 수급', T1, { suggestionsPending: true })]));
    expect(screen.getAllByTestId('suggestion-skeleton')).toHaveLength(3);
  });

  it('submits on Enter but not while an IME is composing', () => {
    const { onFollowup } = renderPanel(session([turn('a', 'HBM 수급', T1)]));
    const input = followupInput()!;
    fireEvent.change(input, { target: { value: '그중 마이크론만 표로' } });
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 });
    expect(onFollowup).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(onFollowup).toHaveBeenCalledWith('그중 마이크론만 표로', 'auto');
    expect((input as HTMLInputElement).value).toBe('');
  });

  it('passes the selected mode', () => {
    const { onFollowup } = renderPanel(session([turn('a', 'HBM 수급', T1)]));
    fireEvent.click(screen.getByRole('radio', { name: '추가 검색' }));
    fireEvent.change(followupInput()!, { target: { value: 'SK하이닉스는 어때?' } });
    fireEvent.click(screen.getByRole('button', { name: /질문하기/ }));
    expect(onFollowup).toHaveBeenCalledWith('SK하이닉스는 어때?', 'search');
    fireEvent.click(screen.getByRole('radio', { name: '근거 안에서' }));
    fireEvent.change(followupInput()!, { target: { value: '수치만' } });
    fireEvent.click(screen.getByRole('button', { name: /질문하기/ }));
    expect(onFollowup).toHaveBeenLastCalledWith('수치만', 'reanalyze');
  });

  it('hides the input and chips when the conversation is stale', () => {
    renderPanel(session([turn('a', 'HBM 수급', T1, { suggestions: ['마이크론만 보면?'] })]), { stale: true });
    expect(followupInput()).toBeNull();
    expect(screen.queryByRole('button', { name: '마이크론만 보면?' })).toBeNull();
  });

  it('disables the composer while a turn is running', () => {
    renderPanel(session([turn('a', 'HBM 수급', T1), turn('b', '그중', [], { status: 'retrieving', mode: null })]));
    expect((followupInput() as HTMLInputElement).disabled).toBe(true);
  });

  it('shows the turn limit notice instead of the input', () => {
    renderPanel(session([turn('a', 'HBM 수급', T1), turn('b', '그중', T2)], { maxTurns: 2 }));
    expect(followupInput()).toBeNull();
    expect(screen.getByText('후속 질문은 첫 질문을 포함해 최대 2턴까지입니다. 새 분석을 시작해 주세요.')).toBeTruthy();
  });

  it('gives every reference card a unique id per turn and marks new documents', () => {
    const { container } = renderPanel(
      session([
        turn('a', 'HBM 수급', T1, { citedIndices: [3, 1] }),
        turn('b', 'SK하이닉스는 어때?', T2, { newRefIndices: [13], citedIndices: [13], answer: '새 문서 [13]과 [3]' }),
      ]),
    );
    // Turn 1's list is folded: open it so both turns' cards are in the document.
    const details = container.querySelector('details')!;
    fireEvent.click(details.querySelector('summary')!);
    details.open = true;
    fireEvent(details, new Event('toggle'));

    const ids = Array.from(container.querySelectorAll('li[id^="rag-ref-"]')).map((el) => el.id);
    expect(ids).toContain('rag-ref-t1-3');
    expect(ids).toContain('rag-ref-t2-3');
    expect(ids).toContain('rag-ref-t2-13');
    expect(new Set(ids).size).toBe(ids.length);
    const newCard = container.querySelector('#rag-ref-t2-13')!;
    expect(within(newCard as HTMLElement).getByText('새 문서')).toBeTruthy();
    expect(within(container.querySelector('#rag-ref-t2-3') as HTMLElement).queryByText('새 문서')).toBeNull();
    expect(screen.getByText('추가 검색 · 새 문서 1건')).toBeTruthy();
  });

  it('scrolls a follow-up citation to that turn\'s card', () => {
    const { container } = renderPanel(
      session([
        turn('a', 'HBM 수급', T1),
        turn('b', 'SK하이닉스는 어때?', T2, { newRefIndices: [13], citedIndices: [13], answer: '새 문서 [13], 범위 밖 [2]' }),
      ]),
    );
    const turn2 = container.querySelector('#rag-turn-t2') as HTMLElement;
    // [2] is not a document of turn 2 → plain text, not a badge.
    expect(within(turn2).queryByRole('button', { name: '근거 문서 2번으로 이동' })).toBeNull();
    scrollSpy.mockClear();
    fireEvent.click(within(turn2).getByRole('button', { name: '근거 문서 13번으로 이동' }));
    expect(scrollSpy).toHaveBeenCalled();
    expect(scrollSpy.mock.contexts.at(-1)).toBe(container.querySelector('#rag-ref-t2-13'));
  });

  it('mounts the previous turn\'s list folded when a follow-up starts, even if the browser fires toggle', () => {
    // Browsers fire `toggle` (asynchronously) when a <details> is inserted with `open`; jsdom does not. Record every
    // `open` written to a <details> and fire `toggle` right after the follow-up render, like Chrome does.
    const opened: string[] = [];
    const setAttribute = Element.prototype.setAttribute;
    const spy = vi.spyOn(Element.prototype, 'setAttribute').mockImplementation(function (this: Element, name, value) {
      if (this.tagName === 'DETAILS' && name === 'open') opened.push('open');
      return setAttribute.call(this, name, value);
    });
    try {
      const first = turn('a', 'HBM 수급', T1, { citedIndices: [1], answer: 'HBM 공급 부족 [1]' });
      const { container, rerender, onFollowup, ...h } = renderPanel(session([first]));
      const props = { stale: false, question: 'HBM 수급', onFollowup, ...h };
      rerender(<RagAnswerPanel session={session([first, turn('b', '그중', [], { status: 'retrieving', mode: null })])} {...props} />);
      const details = container.querySelector('details')!;
      fireEvent(details, new Event('toggle'));
      expect(opened).toEqual([]);
      expect(details.open).toBe(false);
      expect(details.querySelectorAll('li[id^="rag-ref-"]')).toHaveLength(0);

      // The follow-up finishes: the list stays folded.
      rerender(<RagAnswerPanel session={session([first, turn('b', '그중', T2)])} {...props} />);
      fireEvent(details, new Event('toggle'));
      expect(container.querySelector('details')!.open).toBe(false);

      // Opening and closing by hand still works.
      details.open = true;
      fireEvent(details, new Event('toggle'));
      expect(details.querySelectorAll('li[id^="rag-ref-t1-"]')).toHaveLength(4);
      details.open = false;
      fireEvent(details, new Event('toggle'));
      expect(details.querySelectorAll('li[id^="rag-ref-"]')).toHaveLength(0);

      // A citation of turn 1 opens its folded list and scrolls to the card.
      scrollSpyRef.current.mockClear();
      const turn1 = container.querySelector('#rag-turn-t1') as HTMLElement;
      fireEvent.click(within(turn1).getByRole('button', { name: '근거 문서 1번으로 이동' }));
      expect(details.open).toBe(true);
      expect(scrollSpyRef.current.mock.contexts.at(-1)).toBe(container.querySelector('#rag-ref-t1-1'));
    } finally {
      spy.mockRestore();
    }
  });

  it('shows the last turn\'s list expanded again when it becomes the last turn', () => {
    const first = turn('a', 'HBM 수급', T1);
    const { container, rerender, onFollowup, ...h } = renderPanel(
      session([first, turn('b', '그중', T2)]),
    );
    const props = { stale: false, question: 'HBM 수급', onFollowup, ...h };
    expect(container.querySelectorAll('details')).toHaveLength(1);
    rerender(<RagAnswerPanel session={session([first])} {...props} />);
    expect(container.querySelectorAll('details')).toHaveLength(0);
    expect(container.querySelectorAll('li[id^="rag-ref-t1-"]')).toHaveLength(4);
  });

  it('numbers follow-up titles like the backend turn (error and stopped turns are not counted)', () => {
    const t1 = turn('a', 'HBM 수급', T1);
    const t2 = turn('b', '그중', T2, { newRefIndices: [13] });
    const t3 = turn('c', '오류 질문', [ref(3, 103)], { status: 'error', error: '실패' });
    const t4 = turn('d', '중지 질문', [ref(3, 103)], { status: 'aborted' });
    // The request of the next turn carries the done turns only: the backend echoes turn = done turns + 1.
    const echoTurn = buildConversationInput(session([t1, t2, t3, t4]), 'auto').turns.length + 1;
    const t5 = turn('e', '다시 한 질문', [ref(3, 103), ref(14, 201)]);
    const { container } = renderPanel(session([t1, t2, t3, t4, t5]));
    const titles = Array.from(container.querySelectorAll('section[id^="rag-turn-t"] h3')).map((h) => h.textContent);
    expect(echoTurn).toBe(3);
    expect(titles).toEqual(['후속 질문 2', '후속 질문 3', '후속 질문 3', `후속 질문 ${echoTurn}`]);
    expect(screen.getByRole('heading', { name: /AI 종합 분석 리포트/ })).toBeTruthy();
    // Card ids keep the on-screen order, so they stay unique.
    const sections = Array.from(container.querySelectorAll('section[id^="rag-turn-t"]')).map((el) => el.id);
    expect(sections).toEqual(['rag-turn-t1', 'rag-turn-t2', 'rag-turn-t3', 'rag-turn-t4', 'rag-turn-t5']);
    const ids = Array.from(container.querySelectorAll('li[id^="rag-ref-"]')).map((el) => el.id);
    expect(ids).toContain('rag-ref-t5-14');
    expect(new Set(ids).size).toBe(ids.length);
  });

  it('offers retry on a failed follow-up and a restart button on the first turn', () => {
    const { onRetryTurn, onRun } = renderPanel(
      session([turn('a', 'HBM 수급', T1), turn('b', '그중', [], { status: 'error', error: '실패', mode: null })]),
    );
    fireEvent.click(screen.getByRole('button', { name: /다시 시도/ }));
    expect(onRetryTurn).toHaveBeenCalledWith('b');
    fireEvent.click(screen.getByRole('button', { name: /처음부터 다시 분석/ }));
    expect(onRun).toHaveBeenCalled();
  });
});

describe('RagAnswerPanel — subject comparison (F1-2)', () => {
  const question = '엔비디아 블랙웰 vs 구글 TPU 성능 비교';
  const T12 = range(1, 12).map((n) => ref(n, 100 + n));
  const comparison: RagComparisonEcho = {
    applied: true,
    kind: 'subject',
    reason: 'vs_connector',
    groups: [
      { key: 'A', name: '엔비디아 블랙웰', query: '엔비디아 블랙웰 성능', ref_indices: [1, 2, 3, 4], found: 12 },
      { key: 'B', name: '구글 TPU', query: '구글 TPU 성능', ref_indices: [5, 6, 7, 8], found: 12 },
      { key: 'joint', name: '공통', query: question, ref_indices: [9, 10, 11, 12], found: 12 },
    ],
  };
  /** The badge is found by its screen-reader text, which is real text (an aria-label on a plain span may be ignored). */
  const badge = (container: HTMLElement, cardId: string) =>
    within(container.querySelector<HTMLElement>(`#${cardId}`)!).queryByText('비교 묶음', { selector: '.sr-only' })
      ?.parentElement ?? null;

  it('marks each first-turn card with its group', () => {
    // [9] is cited, so its card is in the cited list and the others are not: the badge follows the number.
    const first = turn('a', question, T12, { comparison, citedIndices: [9], answer: '공통 근거 [9]' });
    const { container, unmount } = renderPanel(session([first]));
    for (const [n, label] of [
      [1, 'A'],
      [5, 'B'],
      [9, '공통'],
    ] as const) {
      const el = badge(container, `rag-ref-t1-${n}`)!;
      expect(el.textContent).toBe(`비교 묶음 ${label}`);
      expect(el.querySelector('[aria-hidden]')).toBeNull();
      expect(el.hasAttribute('aria-label')).toBe(false);
      const visible = el.cloneNode(true) as HTMLElement;
      visible.querySelector('.sr-only')!.remove();
      expect(visible.textContent).toBe(label);
    }
    expect(screen.getByText('A 엔비디아 블랙웰 4건')).toBeTruthy();
    unmount();

    // No echo, or an echo that was not applied: the plain screen.
    const skipped: RagComparisonEcho = { applied: false, kind: null, reason: 'no_cue', groups: [] };
    for (const other of [undefined, null, skipped]) {
      const plain = renderPanel(session([turn('a', question, T12, { comparison: other })]));
      expect(plain.container.querySelectorAll('li[id^="rag-ref-t1-"]')).toHaveLength(12);
      expect(plain.container.textContent).not.toContain('비교 묶음');
      expect(screen.queryByText('비교 분석')).toBeNull();
      plain.unmount();
    }

    // A follow-up turn reuses the numbers of the first turn but is not a comparison, whatever echo it carries.
    const followup = turn('b', '그중 전력만', [ref(1, 101), ref(5, 105)], { comparison });
    const talk = renderPanel(session([first, followup]));
    expect(talk.container.querySelector('#rag-ref-t2-1')).not.toBeNull();
    expect(badge(talk.container, 'rag-ref-t2-1')).toBeNull();
    expect(badge(talk.container, 'rag-ref-t2-5')).toBeNull();
    expect(screen.getAllByText('비교 분석')).toHaveLength(1);
  });

  it('shows all sixteen documents of a 4 · 4 · 8 comparison', () => {
    const refs = range(1, 16).map((n) => ref(n, 100 + n));
    const wide: RagComparisonEcho = {
      ...comparison,
      groups: comparison.groups.map((group) => ({
        ...group,
        ref_indices: group.key === 'joint' ? range(9, 16) : group.ref_indices,
        found: 16,
      })),
    };
    const { container } = renderPanel(
      session([turn('a', question, refs, { comparison: wide, citedIndices: [16], answer: '공통 근거 [16]' })]),
    );
    expect(container.querySelectorAll('li[id^="rag-ref-t1-"]')).toHaveLength(16);
    expect(screen.getByText('A 엔비디아 블랙웰 4건')).toBeTruthy();
    expect(screen.getByText('B 구글 TPU 4건')).toBeTruthy();
    expect(screen.getByText('공통 8건')).toBeTruthy();
    expect(badge(container, 'rag-ref-t1-16')!.textContent).toBe('비교 묶음 공통');

    const scrollSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollSpy;
    try {
      fireEvent.click(screen.getByRole('button', { name: '근거 문서 16번으로 이동' }));
      expect(scrollSpy.mock.contexts).toEqual([container.querySelector('#rag-ref-t1-16')]);
    } finally {
      // jsdom has no scrollIntoView; remove the stub again.
      delete (Element.prototype as Partial<Element>).scrollIntoView;
    }
  });

  it('hides the plain-analysis button when stale', () => {
    const s = session([turn('a', question, T12, { comparison })]);
    const onDisableCompare = vi.fn();
    const { unmount } = renderPanel(s, { onDisableCompare });
    fireEvent.click(screen.getByRole('button', { name: '일반 분석으로 다시' }));
    expect(onDisableCompare).toHaveBeenCalledTimes(1);
    unmount();

    renderPanel(s, { onDisableCompare, stale: true });
    expect(screen.getByText('비교 분석')).toBeTruthy();
    expect(screen.queryByRole('button', { name: '일반 분석으로 다시' })).toBeNull();
  });

  it('mentions comparison on the empty screen', () => {
    const { container, onAsk } = renderPanel(null, { question: '' });
    expect(container.textContent).toContain('이동합니다. A vs B처럼 물으면 양쪽 근거를 고르게 찾아 비교합니다.');
    fireEvent.click(screen.getByRole('button', { name: /엔비디아 블랙웰 vs 구글 TPU 비교$/ }));
    expect(onAsk).toHaveBeenCalledWith('엔비디아 블랙웰 vs 구글 TPU 비교');
  });
});
