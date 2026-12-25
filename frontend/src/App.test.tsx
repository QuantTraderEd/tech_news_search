import { act, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import type { RagStreamHandlers, RagStreamResult } from './api/client';
import type { RagAskRequest, RagComparisonEcho, RagStreamDoneData } from './types/search';

const api = vi.hoisted(() => ({
  fetchHealth: vi.fn(),
  fetchStats: vi.fn(),
  searchContents: vi.fn(),
  streamRagAnswer: vi.fn(),
}));

vi.mock('./api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./api/client')>();
  return { ...actual, ...api };
});

const pending = () => new Promise<never>(() => {});

const searchInput = () => screen.getByRole<HTMLInputElement>('searchbox');
const modeTab = (name: RegExp) => screen.getByRole('tab', { name });
const lastSearchedQuery = () => api.searchContents.mock.calls.at(-1)?.[0].q;

function submitQuery(value: string) {
  fireEvent.change(searchInput(), { target: { value } });
  fireEvent.submit(screen.getByRole('search'));
}

/** Fake RAG stream: answers at once, echoing `comparison` (if any) in its references event. */
function answerRagWith(answer: string, comparison?: RagComparisonEcho) {
  api.streamRagAnswer.mockImplementationOnce(async (request: RagAskRequest, handlers: RagStreamHandlers): Promise<RagStreamResult> => {
    const done: RagStreamDoneData = {
      cited_indices: [],
      cited_count: 0,
      model: 'gemini-3.8-flash',
      elapsed_ms: 1200,
      finish_reason: 'STOP',
      truncated: false,
    };
    handlers.onReferences?.({
      question: request.question,
      expanded_keywords: [],
      retrieved_count: 0,
      references: [],
      ...(comparison ? { comparison } : {}),
    });
    handlers.onDelta?.({ text: answer }, answer);
    handlers.onDone?.(done);
    return { answer, references: null, done, error: null };
  });
}

describe('App mode tabs', () => {
  beforeEach(() => {
    // The backend is never reached: every request stays pending.
    for (const mock of Object.values(api)) mock.mockReset().mockImplementation(pending);
    window.history.replaceState(null, '', '/');
  });
  afterEach(() => {
    window.history.replaceState(null, '', '/');
  });

  it('clears the search box when moving from keyword search to AI analysis', () => {
    render(<App />);
    submitQuery('HBM');
    expect(window.location.search).toBe('?q=HBM');
    expect(lastSearchedQuery()).toBe('HBM');

    fireEvent.click(modeTab(/AI 분석 질의/));

    expect(modeTab(/AI 분석 질의/).getAttribute('aria-selected')).toBe('true');
    expect(searchInput().value).toBe('');
    expect(window.location.search).toBe('?mode=rag');
    // The carried-over keyword must not be offered (or run) as an AI question.
    expect(screen.queryByText(/이 질문으로 AI 분석을 실행할까요/)).toBeNull();
    expect(api.streamRagAnswer).not.toHaveBeenCalled();
  });

  it('starts an AI analysis with an empty follow-up conversation (F1-1)', () => {
    window.history.replaceState(null, '', '/?mode=rag');
    render(<App />);
    submitQuery('HBM 수급 전망');

    expect(api.streamRagAnswer).toHaveBeenCalledTimes(1);
    expect(api.streamRagAnswer.mock.calls[0]![0]).toMatchObject({
      question: 'HBM 수급 전망',
      conversation: { turns: [], references: [], mode: 'auto', suggest: true },
    });
  });

  it('clears the search box when moving from AI analysis to keyword search', () => {
    window.history.replaceState(null, '', '/?mode=rag&q=DRAM+%EA%B0%80%EA%B2%A9+%EC%A0%84%EB%A7%9D');
    render(<App />);
    expect(searchInput().value).toBe('DRAM 가격 전망');

    fireEvent.click(modeTab(/키워드 검색/));

    expect(modeTab(/키워드 검색/).getAttribute('aria-selected')).toBe('true');
    expect(searchInput().value).toBe('');
    expect(window.location.search).toBe('');
    // The question must not be sent to the keyword search endpoint.
    expect(api.searchContents).toHaveBeenCalledTimes(1);
    expect(lastSearchedQuery()).toBe('');
  });

  it('clears text that was typed but not submitted', () => {
    render(<App />);
    fireEvent.change(searchInput(), { target: { value: '엔비디아' } });

    fireEvent.click(modeTab(/AI 분석 질의/));
    expect(searchInput().value).toBe('');

    fireEvent.change(searchInput(), { target: { value: '최근 HBM 수급은?' } });
    fireEvent.click(modeTab(/키워드 검색/));
    expect(searchInput().value).toBe('');
  });

  it('keeps the query and filters when the active tab is clicked again', () => {
    window.history.replaceState(null, '', '/?q=HBM&source_type=news');
    render(<App />);
    const before = window.history.length;

    fireEvent.click(modeTab(/키워드 검색/));

    expect(searchInput().value).toBe('HBM');
    expect(window.location.search).toBe('?q=HBM&source_type=news');
    expect(window.history.length).toBe(before);
  });

  it('keeps the source / date filters across the switch', () => {
    window.history.replaceState(null, '', '/?q=HBM&source_type=news&date_from=2026-11-01');
    render(<App />);

    fireEvent.click(modeTab(/AI 분석 질의/));

    expect(window.location.search).toBe('?mode=rag&source_type=news&date_from=2026-11-01');
  });

  it('restores the previous tab and its query on Back', () => {
    render(<App />);
    submitQuery('HBM');
    fireEvent.click(modeTab(/AI 분석 질의/));
    expect(searchInput().value).toBe('');

    // Simulate the browser Back button landing on the keyword-search entry.
    act(() => {
      window.history.replaceState(null, '', '/?q=HBM');
      window.dispatchEvent(new PopStateEvent('popstate'));
    });

    expect(modeTab(/키워드 검색/).getAttribute('aria-selected')).toBe('true');
    expect(searchInput().value).toBe('HBM');
  });

  it('passes the source tab to the summary toggle hint (I3-2)', () => {
    window.history.replaceState(null, '', '/?source_type=telegram');
    const { unmount } = render(<App />);
    const toggle = () => screen.getByRole('switch', { name: /AI 요약 있는 항목만/ });
    expect(toggle().getAttribute('title')).toBe('텔레그램은 700자 이상 긴 글에만 AI 요약이 있습니다.');
    unmount();

    window.history.replaceState(null, '', '/?source_type=news');
    render(<App />);
    expect(toggle().hasAttribute('title')).toBe(false);
  });

  it('selects Telegram views sort, clears it when switching to news, and restores on Back (F2-4)', () => {
    window.history.replaceState(null, '', '/?source_type=telegram');
    render(<App />);

    const sortSelect = () => screen.getByRole<HTMLSelectElement>('combobox', { name: '정렬' });
    fireEvent.change(sortSelect(), { target: { value: 'views' } });

    expect(window.location.search).toBe('?source_type=telegram&sort=views');
    expect(api.searchContents.mock.calls.at(-1)?.[0]).toMatchObject({
      source_type: 'telegram',
      sort: 'views',
    });

    fireEvent.click(screen.getByRole('tab', { name: /뉴스 기사/ }));

    expect(window.location.search).toBe('?source_type=news');
    expect(api.searchContents.mock.calls.at(-1)?.[0]).toMatchObject({
      source_type: 'news',
      sort: null,
    });
    expect(screen.queryByRole('option', { name: '조회수순' })).toBeNull();

    // Browser Back returns to the Telegram views-sorted view.
    act(() => {
      window.history.replaceState(null, '', '/?source_type=telegram&sort=views');
      window.dispatchEvent(new PopStateEvent('popstate'));
    });

    expect(sortSelect().value).toBe('views');
    expect(api.searchContents.mock.calls.at(-1)?.[0]).toMatchObject({
      source_type: 'telegram',
      sort: 'views',
    });
  });

  it('preserves Telegram views sort across RAG mode round-trip and 필터 초기화 (F2-4)', () => {
    window.history.replaceState(null, '', '/?source_type=telegram&sort=views&has_summary=true');
    render(<App />);

    // Round-trip to AI 분석 질의(rag) and back to 키워드 검색(search)
    fireEvent.click(modeTab(/AI 분석 질의/));
    expect(window.location.search).toBe('?mode=rag&source_type=telegram&has_summary=true&sort=views');
    fireEvent.click(modeTab(/키워드 검색/));
    expect(window.location.search).toBe('?source_type=telegram&has_summary=true&sort=views');

    // 필터 초기화 clears narrowing filters but keeps Telegram views sort
    fireEvent.click(screen.getByRole('button', { name: /필터 초기화/ }));
    expect(window.location.search).toBe('?source_type=telegram&sort=views');
    expect(api.searchContents.mock.calls.at(-1)?.[0]).toMatchObject({
      source_type: 'telegram',
      has_summary: false,
      sort: 'views',
    });
  });

  it('normalizes an initial non-Telegram URL carrying a Telegram-only sort on mount (F2-4)', () => {
    window.history.replaceState(null, '', '/?source_type=news&sort=views');
    render(<App />);

    expect(window.location.search).toBe('?source_type=news');
    expect(api.searchContents.mock.calls.at(-1)?.[0]).toMatchObject({
      source_type: 'news',
      sort: null,
    });
  });
});

describe('App subject comparison (F1-2)', () => {
  beforeEach(() => {
    for (const mock of Object.values(api)) mock.mockReset().mockImplementation(pending);
    window.history.replaceState(null, '', '/?mode=rag');
  });
  afterEach(() => {
    window.history.replaceState(null, '', '/');
  });

  it('restarts as a plain analysis', async () => {
    const question = '엔비디아 블랙웰 vs 구글 TPU 성능 비교';
    answerRagWith('비교 답변', {
      applied: true,
      kind: 'subject',
      reason: 'vs_connector',
      groups: [
        { key: 'A', name: '엔비디아 블랙웰', query: '엔비디아 블랙웰 성능', ref_indices: [], found: 0 },
        { key: 'B', name: '구글 TPU', query: '구글 TPU 성능', ref_indices: [], found: 0 },
        { key: 'joint', name: '공통', query: question, ref_indices: [], found: 0 },
      ],
    });
    answerRagWith('일반 답변');
    render(<App />);
    await act(async () => submitQuery(question));
    expect(api.streamRagAnswer.mock.calls[0]![0]).toMatchObject({ question, compare: {} });
    expect(screen.getByText('비교 답변')).toBeTruthy();
    const comparedUrl = window.location.search;
    const entries = window.history.length;

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: '일반 분석으로 다시' }));
    });

    expect(new URLSearchParams(window.location.search).get('compare')).toBe('off');
    expect(window.history.length).toBe(entries + 1);
    expect(api.streamRagAnswer).toHaveBeenCalledTimes(2);
    const second = api.streamRagAnswer.mock.calls[1]![0];
    expect(second.question).toBe(question);
    expect(second).not.toHaveProperty('compare');
    expect(screen.getByText('일반 답변')).toBeTruthy();
    expect(screen.queryByText('비교 분석')).toBeNull();
    expect(screen.getByText('비교 분석 끔')).toBeTruthy();

    // Back lands on the comparison again, from the cache.
    act(() => {
      window.history.replaceState(null, '', `/${comparedUrl}`);
      window.dispatchEvent(new PopStateEvent('popstate'));
    });
    expect(screen.getByText('비교 답변')).toBeTruthy();
    expect(screen.getByText('비교 분석')).toBeTruthy();
    expect(api.streamRagAnswer).toHaveBeenCalledTimes(2);
  });
});
