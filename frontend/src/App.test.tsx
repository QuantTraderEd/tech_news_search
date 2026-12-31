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

describe('App X image filter (F2-4)', () => {
  beforeEach(() => {
    for (const mock of Object.values(api)) mock.mockReset().mockImplementation(pending);
    window.history.replaceState(null, '', '/');
  });

  const imageToggle = () => screen.queryByRole('switch', { name: '이미지 있는 글만' });
  const lastSearch = () => api.searchContents.mock.calls.at(-1)?.[0];

  it('turns on from the X tab, is cleared on another tab, and comes back on Back', () => {
    render(<App />);
    expect(imageToggle()).toBeNull();

    fireEvent.click(screen.getByRole('tab', { name: /트위터/ }));
    fireEvent.click(imageToggle()!);

    expect(window.location.search).toBe('?source_type=twitter&has_images=true');
    expect(lastSearch()).toMatchObject({ source_type: 'twitter', has_images: true, page: 1 });
    expect(imageToggle()!.getAttribute('aria-checked')).toBe('true');
    expect(screen.getByText('𝕏 이미지 있는 글')).toBeTruthy();
    expect(screen.getByRole('button', { name: /필터 초기화 \(1\)/ })).toBeTruthy();

    fireEvent.click(screen.getByRole('tab', { name: /뉴스 기사/ }));

    expect(window.location.search).toBe('?source_type=news');
    expect('has_images' in lastSearch()).toBe(false);
    expect(imageToggle()).toBeNull();
    expect(screen.queryByText('𝕏 이미지 있는 글')).toBeNull();

    act(() => {
      window.history.replaceState(null, '', '/?source_type=twitter&has_images=true');
      window.dispatchEvent(new PopStateEvent('popstate'));
    });

    expect(imageToggle()!.getAttribute('aria-checked')).toBe('true');
    expect(lastSearch()).toMatchObject({ source_type: 'twitter', has_images: true });
  });

  it('is dropped in AI mode (not restored by the mode tab) and by 필터 초기화', () => {
    window.history.replaceState(null, '', '/?source_type=twitter&has_summary=true&has_images=true');
    render(<App />);

    fireEvent.click(modeTab(/AI 분석 질의/));
    expect(window.location.search).toBe('?mode=rag&source_type=twitter&has_summary=true');
    expect(imageToggle()).toBeNull();
    expect(screen.queryByText('𝕏 이미지 있는 글')).toBeNull();
    expect(screen.getByRole('button', { name: /필터 초기화 \(1\)/ })).toBeTruthy();

    fireEvent.click(modeTab(/키워드 검색/));
    expect(window.location.search).toBe('?source_type=twitter&has_summary=true');
    expect(imageToggle()!.getAttribute('aria-checked')).toBe('false');

    fireEvent.click(imageToggle()!);
    expect(window.location.search).toBe('?source_type=twitter&has_summary=true&has_images=true');
    fireEvent.click(screen.getByRole('button', { name: /필터 초기화 \(2\)/ }));
    expect(window.location.search).toBe('?source_type=twitter');
    expect('has_images' in lastSearch()).toBe(false);
    expect(imageToggle()!.getAttribute('aria-checked')).toBe('false');
  });

  it('removes has_images from an initial URL where it does not apply, and never asks AI with it', () => {
    window.history.replaceState(null, '', '/?source_type=news&has_images=true');
    const { unmount } = render(<App />);
    expect(window.location.search).toBe('?source_type=news');
    expect('has_images' in lastSearch()).toBe(false);
    unmount();

    window.history.replaceState(null, '', '/?mode=rag&source_type=twitter&has_images=true');
    render(<App />);
    expect(window.location.search).toBe('?mode=rag&source_type=twitter');
    submitQuery('X 이미지 글 요약');
    expect(api.streamRagAnswer).toHaveBeenCalledTimes(1);
    expect('has_images' in api.streamRagAnswer.mock.calls[0]![0]).toBe(false);
  });

  it('goes back to page 1 when a round trip through AI mode drops the filter', () => {
    window.history.replaceState(null, '', '/?source_type=twitter&has_images=true&page=3');
    render(<App />);
    expect(lastSearch()).toMatchObject({ has_images: true, page: 3 });

    fireEvent.click(modeTab(/AI 분석 질의/));
    fireEvent.click(modeTab(/키워드 검색/));

    expect(window.location.search).toBe('?source_type=twitter');
    expect(lastSearch()).toMatchObject({ source_type: 'twitter', page: 1 });
    expect('has_images' in lastSearch()).toBe(false);
  });

  it('resets paging when toggled and keeps the keyword', () => {
    window.history.replaceState(null, '', '/?q=HBM&source_type=twitter&page=3');
    render(<App />);
    fireEvent.click(imageToggle()!);
    expect(window.location.search).toBe('?q=HBM&source_type=twitter&has_images=true');
    expect(lastSearch()).toMatchObject({ q: 'HBM', has_images: true, page: 1 });
  });
});

describe('App 전체 선택 in the 전체 통합 dropdowns (F2-6)', () => {
  const FACETS = { all: 139513, news: 34435, twitter: 68437, telegram: 36641 };

  beforeEach(() => {
    for (const mock of Object.values(api)) mock.mockReset().mockImplementation(pending);
    window.localStorage.clear();
    window.history.replaceState(null, '', '/');
  });

  const lastSearch = () => api.searchContents.mock.calls.at(-1)?.[0];
  const sourceTab = (name: RegExp) => screen.getByRole('tab', { name });
  /** Opens a 출처 조합 dropdown and presses its 전체 선택 button. */
  function selectAll(dropdown: RegExp) {
    fireEvent.click(screen.getByRole('button', { name: dropdown }));
    fireEvent.click(screen.getByRole('button', { name: '전체 선택' }));
    fireEvent.click(screen.getByRole('button', { name: '닫기' }));
  }
  const answerSearchWith = (total: number) =>
    api.searchContents.mockResolvedValue({
      items: [], total, page: 1, size: 20, total_pages: Math.ceil(total / 20), elapsed_ms: 1, facets: FACETS,
      query: { q: '', expanded_terms: [], source_type: 'all', sort: 'latest' },
    });

  it('mixes two whole types picked from the 출처 조합 dropdowns, staying on the 전체 통합 tab', () => {
    render(<App />);
    expect(lastSearch()).toMatchObject({ source_type: 'all', twitter_user: 'all', telegram_channel: 'all' });

    selectAll(/𝕏 사용자/);
    expect(window.location.search).toBe('?twitter_user=all');
    expect(lastSearch()).toMatchObject({ source_type: 'twitter', twitter_user: 'all', page: 1 });

    selectAll(/텔레그램 채널/);
    expect(window.location.search).toBe('?twitter_user=all&telegram_channel=all');
    expect(lastSearch()).toMatchObject({ source_type: 'twitter,telegram', media: 'all', twitter_user: 'all', telegram_channel: 'all' });
    expect(sourceTab(/전체 통합/).getAttribute('aria-selected')).toBe('true');
    expect(screen.getByText('𝕏 X 전체')).toBeTruthy();
    expect(screen.getByText('✈️ 텔레그램 전체')).toBeTruthy();
    expect(screen.getByRole('button', { name: /필터 초기화 \(2\)/ })).toBeTruthy();
    expect(screen.getByText(/지정한 출처 유형\(뉴스·X·텔레그램\)의 결과만 조합해 표시합니다/)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: '𝕏 X 전체 필터 제거' }));
    expect(window.location.search).toBe('?telegram_channel=all');
    expect(lastSearch()).toMatchObject({ source_type: 'telegram' });

    fireEvent.click(screen.getByRole('button', { name: /필터 초기화 \(1\)/ }));
    expect(window.location.search).toBe('');
    expect(lastSearch()).toMatchObject({ source_type: 'all' });
  });

  it('counts on the 전체 통합 badge what that tab lists', async () => {
    answerSearchWith(105078);
    window.history.replaceState(null, '', '/?twitter_user=all&telegram_channel=all');
    render(<App />);
    await screen.findByText('105,078', { selector: '[role="tab"] span' });
    expect(sourceTab(/전체 통합/).textContent).toContain('105,078');
    expect(sourceTab(/뉴스 기사/).textContent).toContain('34,435');
    expect(sourceTab(/트위터/).textContent).toContain('68,437');
  });

  it('keeps the whole 전체 통합 count when nothing is specified, and counts only the picked type otherwise', async () => {
    answerSearchWith(139513);
    const first = render(<App />);
    await screen.findByText('139,513', { selector: '[role="tab"] span' });
    first.unmount();

    window.history.replaceState(null, '', '/?telegram_channel=growth_semi');
    render(<App />);
    await screen.findByText('34,435');
    expect(sourceTab(/전체 통합/).textContent).toContain('36,641');
  });

  it('reads the API spelling, follows Back, and leaves the single-type tabs as they were', () => {
    window.history.replaceState(null, '', '/?source_type=telegram,news&telegram_channel=growth_semi');
    render(<App />);
    expect(window.location.search).toBe('?media=all&telegram_channel=growth_semi');
    expect(lastSearch()).toMatchObject({ source_type: 'news,telegram', media: 'all', telegram_channel: 'growth_semi' });
    expect(sourceTab(/전체 통합/).getAttribute('aria-selected')).toBe('true');

    fireEvent.click(sourceTab(/트위터/));
    expect(window.location.search).toBe('?source_type=twitter&media=all&telegram_channel=growth_semi');
    expect(lastSearch()).toMatchObject({ source_type: 'twitter', media: 'all', twitter_user: 'all' });

    act(() => {
      window.history.replaceState(null, '', '/?twitter_user=all&telegram_channel=all');
      window.dispatchEvent(new PopStateEvent('popstate'));
    });
    expect(lastSearch()).toMatchObject({ source_type: 'twitter,telegram' });
    expect(screen.getByText('𝕏 X 전체')).toBeTruthy();
  });

  it('keeps the sum on the 전체 통합 badge on a single-type tab, and shows the mixed list again on the way back', async () => {
    answerSearchWith(68437);
    window.history.replaceState(null, '', '/?twitter_user=all&telegram_channel=all');
    render(<App />);

    fireEvent.click(sourceTab(/트위터/));
    await act(async () => {});
    expect(lastSearch()).toMatchObject({ source_type: 'twitter' });
    expect(sourceTab(/트위터/).getAttribute('aria-selected')).toBe('true');
    expect(sourceTab(/전체 통합/).textContent).toContain('105,078');

    fireEvent.click(sourceTab(/전체 통합/));
    await act(async () => {});
    expect(window.location.search).toBe('?twitter_user=all&telegram_channel=all');
    expect(lastSearch()).toMatchObject({ source_type: 'twitter,telegram', twitter_user: 'all', telegram_channel: 'all' });
    expect(screen.getByText('𝕏 X 전체')).toBeTruthy();
    expect(screen.getByText('✈️ 텔레그램 전체')).toBeTruthy();
  });

  it('reads news as a whole on the 뉴스 tab as no media filter', () => {
    window.history.replaceState(null, '', '/?media=all&telegram_channel=all');
    render(<App />);
    fireEvent.click(sourceTab(/뉴스 기사/));
    expect(window.location.search).toBe('?source_type=news&media=all&telegram_channel=all');
    expect(lastSearch()).toMatchObject({ source_type: 'news', media: 'all', category: 'all' });

    const mediaChips = [...screen.getByText('매체').parentElement!.querySelectorAll('button')];
    expect(mediaChips.map((chip) => [chip.textContent, chip.getAttribute('aria-pressed')])).toEqual([
      ['전체', 'true'],
      ['ZDNet Korea', 'false'],
      ['디일렉', 'false'],
      ['전자신문', 'false'],
    ]);
  });

  it('asks AI with the same scope', () => {
    window.history.replaceState(null, '', '/?mode=rag&media=all&telegram_channel=all');
    answerRagWith('답변');
    render(<App />);
    submitQuery('HBM');
    expect(api.streamRagAnswer).toHaveBeenCalledTimes(1);
    expect(api.streamRagAnswer.mock.calls[0]![0]).toMatchObject({ question: 'HBM', source_type: 'news,telegram', media: 'all', telegram_channel: 'all' });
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
