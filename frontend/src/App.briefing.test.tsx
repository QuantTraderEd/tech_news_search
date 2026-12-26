import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import { fakeBriefingTimers, makeBriefing, stubFetch, type FetchStub } from './test/briefing';
import type { ContentDetail } from './types/search';

let api: FetchStub;
const scrollTo = vi.fn();

beforeEach(() => {
  api = stubFetch();
  scrollTo.mockReset();
  vi.stubGlobal('scrollTo', scrollTo);
  window.history.replaceState(null, '', '/');
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  window.localStorage.clear();
  window.history.replaceState(null, '', '/');
});

const briefingButton = () => screen.getByRole('button', { name: '트렌드 브리핑' });
const briefingHeading = () => screen.queryByRole('heading', { name: '트렌드 브리핑' });
/** jsdom moves through the history in a timer: this needs the real ones. */
const goBack = () => act(() => window.history.back());

const DETAIL: ContentDetail = {
  id: 1002,
  canonical_url: 'https://example.com/1002',
  url: 'https://example.com/1002',
  external_id: null,
  source_type: 'news',
  source: 'zdnet',
  source_label: 'ZDNet Korea',
  source_group: '',
  categories: [],
  author: '',
  published_date: '2026-12-22',
  published_at: '2026-12-22',
  title: 'HBM 대표 글',
  has_summary: false,
  summary: null,
  clean_content: 'HBM 공급 계약 본문',
  original_text: '',
  image_urls: [],
  metadata: {},
  collected_ymd: '20261222',
  created_at: '',
  updated_at: '',
};

describe('App trend briefing (F1-3)', () => {
  it('F10: the header button swaps the search screen for the briefing and back', () => {
    render(<App />);
    expect(briefingButton().getAttribute('aria-pressed')).toBe('false');
    expect(api.on('/search')).toHaveLength(1);
    expect(api.briefings()).toHaveLength(0);

    fireEvent.click(briefingButton());
    expect(window.location.search).toBe('?mode=briefing');
    expect(briefingButton().getAttribute('aria-pressed')).toBe('true');
    expect(briefingHeading()).toBeTruthy();
    expect(screen.queryByRole('search')).toBeNull();
    expect(screen.queryByRole('tablist', { name: '출처 유형' })).toBeNull();
    expect(screen.queryByRole('combobox', { name: '정렬' })).toBeNull();
    expect(api.on('/search')).toHaveLength(1);
    expect(api.briefings()).toHaveLength(1);

    fireEvent.click(briefingButton());
    expect(window.location.search).toBe('');
    expect(briefingHeading()).toBeNull();
    expect(screen.getByRole('search')).toBeTruthy();
    expect(api.on('/search')).toHaveLength(2);
    expect(api.briefings()[0]!.signal.aborted).toBe(true);
  });

  it('F10: opening ?mode=briefing directly sends neither a search nor an AI request', () => {
    window.history.replaceState(null, '', '/?mode=briefing&q=HBM');
    render(<App />);
    expect(briefingHeading()).toBeTruthy();
    expect(api.on('/search')).toHaveLength(0);
    expect(api.on('/rag/ask')).toHaveLength(0);
  });

  it('F10: Back returns to the search the briefing was opened from', async () => {
    window.history.replaceState(null, '', '/?q=HBM&source_type=news&date_from=2026-11-01&page=2');
    render(<App />);
    fireEvent.click(briefingButton());
    expect(window.location.search).toBe('?mode=briefing');

    goBack();
    await waitFor(() => expect(screen.getByRole<HTMLInputElement>('searchbox').value).toBe('HBM'));
    expect(window.location.search).toBe('?q=HBM&source_type=news&date_from=2026-11-01&page=2');
    expect(Object.fromEntries(api.on('/search').at(-1)!.params)).toMatchObject({ q: 'HBM', source_type: 'news', page: '2' });
  });

  it('F13: a document opens in the detail drawer without highlight terms; closing it keeps the briefing', async () => {
    // A leftover query in the URL is the only way a search term could reach the drawer from here.
    window.history.replaceState(null, '', '/?mode=briefing&q=HBM');
    render(<App />);
    await api.briefings().at(-1)!.respond(makeBriefing(1));
    fireEvent.click(screen.getByText('이슈 1 대표 글 2'));
    const drawer = screen.getByRole('dialog');
    expect(api.on('/contents/1002')).toHaveLength(1);
    await api.on('/contents/1002')[0]!.respond(DETAIL);
    expect(within(drawer).getByText(/HBM 공급 계약 본문/)).toBeTruthy();
    expect(drawer.querySelector('mark')).toBeNull();

    fireEvent.click(within(drawer).getByRole('button', { name: /^닫기/ }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(screen.getAllByRole('article')).toHaveLength(1);
    expect(api.briefings()).toHaveLength(1);
  });

  it('F14: asking on starts one AI analysis limited to the window; Back returns to the briefing', async () => {
    window.history.replaceState(null, '', '/?q=HBM&source_type=telegram&sort=views');
    render(<App />);
    fireEvent.click(briefingButton());
    fakeBriefingTimers();
    await api.loadBriefing(makeBriefing(1));
    const summary = api.summaries()[0]!;
    vi.useRealTimers();
    fireEvent.click(screen.getByRole('button', { name: 'AI 분석으로 이어 묻기' }));

    const question = '임시 제목 1 관련 핵심 내용과 시사점을 정리해줘';
    expect(Object.fromEntries(new URLSearchParams(window.location.search))).toEqual({
      mode: 'rag',
      q: question,
      date_from: '2026-12-22',
      date_to: '2026-12-23',
    });
    expect(api.on('/rag/ask')).toHaveLength(1);
    expect(api.on('/rag/ask')[0]!.body).toMatchObject({ question, source_type: 'all', date_from: '2026-12-22', date_to: '2026-12-23' });
    expect(briefingButton().getAttribute('aria-pressed')).toBe('false');
    expect(summary.signal.aborted).toBe(true);

    goBack();
    await waitFor(() => expect(briefingHeading()).toBeTruthy());
    expect(window.location.search).toBe('?mode=briefing');
    expect(api.briefings()).toHaveLength(2);
    expect(api.on('/rag/ask')).toHaveLength(1);
  });

  it('header buttons keep their full names whatever label the width shows, and use no emoji', () => {
    render(<App />);
    const sync = screen.getByRole('button', { name: '데이터 동기화' });
    expect(within(sync).getByText('데이터 동기화')).toBeTruthy();
    expect(within(sync).getByText('동기화')).toBeTruthy();
    expect(briefingButton().textContent).toBe('트렌드 브리핑');
    expect(briefingButton().querySelector('svg')).toBeTruthy();
  });

  it('F15: keeps the last period when the briefing is left and opened again, but not in the URL', async () => {
    window.history.replaceState(null, '', '/?mode=briefing');
    render(<App />);
    const selected = () => within(screen.getByRole('tablist', { name: '기간' })).getByRole('tab', { selected: true }).textContent;
    expect(selected()).toBe('일간');
    fireEvent.click(screen.getByRole('tab', { name: '주간' }));
    expect(window.location.search).toBe('?mode=briefing');
    await api.briefings().at(-1)!.respond(makeBriefing(1, { period: 'weekly' }));
    fireEvent.click(screen.getByRole('button', { name: 'AI 분석으로 이어 묻기' }));

    goBack();
    await waitFor(() => expect(briefingHeading()).toBeTruthy());
    expect(selected()).toBe('주간');
    expect(api.briefings().at(-1)!.params.get('period')).toBe('weekly');

    fireEvent.click(briefingButton());
    fireEvent.click(briefingButton());
    expect(selected()).toBe('주간');
    expect(api.briefings().map((c) => c.params.get('period'))).toEqual(['daily', 'weekly', 'weekly', 'weekly']);
  });

  it('F16: 401 → token settings → saving a token loads the briefing again', async () => {
    window.history.replaceState(null, '', '/?mode=briefing');
    render(<App />);
    await api.briefings()[0]!.respond({ detail: 'Unauthorized' }, 401);
    fireEvent.click(screen.getByRole('button', { name: '접근 토큰 설정' }));
    await act(async () => void fireEvent.click(screen.getByRole('button', { name: '토큰 저장' })));
    expect(api.briefings()).toHaveLength(2);
  });

  describe('scroll position', () => {
    const TOP = [[{ top: 0, behavior: 'instant' }]];

    it('starts at the top when the header button opens and closes the briefing', () => {
      render(<App />);
      expect(scrollTo).not.toHaveBeenCalled();
      fireEvent.click(briefingButton());
      expect(scrollTo.mock.calls).toEqual(TOP);

      scrollTo.mockClear();
      fireEvent.click(briefingButton());
      expect(scrollTo.mock.calls).toEqual(TOP);
    });

    it('starts the AI screen at its top, and leaves the position to the browser on Back', async () => {
      window.history.replaceState(null, '', '/?mode=briefing');
      render(<App />);
      await api.briefings().at(-1)!.respond(makeBriefing(7));
      // The browser stores the position of the page being left on pushState, so the jump must come after it.
      let urlAtScroll = '';
      scrollTo.mockImplementation(() => (urlAtScroll = window.location.search));
      fireEvent.click(screen.getAllByRole('button', { name: 'AI 분석으로 이어 묻기' }).at(-1)!);
      expect(scrollTo.mock.calls).toEqual(TOP);
      expect(urlAtScroll).toContain('mode=rag');

      scrollTo.mockClear();
      goBack();
      await waitFor(() => expect(briefingHeading()).toBeTruthy());
      expect(scrollTo).not.toHaveBeenCalled();
    });

    it('starts at the top when the logo leaves the briefing, and stays put on the other screens', () => {
      render(<App />);
      const logo = screen.getByRole('link', { name: 'Tech Radar 홈' });
      fireEvent.click(logo);
      expect(scrollTo).not.toHaveBeenCalled();

      fireEvent.click(briefingButton());
      scrollTo.mockClear();
      fireEvent.click(logo);
      expect(scrollTo.mock.calls).toEqual(TOP);
    });
  });
});
