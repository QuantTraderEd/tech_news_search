import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import { makeBriefing, stubFetch, type FetchStub } from './test/briefing';

let api: FetchStub;

beforeEach(() => {
  api = stubFetch();
  window.history.replaceState(null, '', '/');
});
afterEach(() => {
  vi.unstubAllGlobals();
  window.history.replaceState(null, '', '/');
});

const briefingButton = () => screen.getByRole('button', { name: '트렌드 브리핑' });
const briefingHeading = () => screen.queryByRole('heading', { name: '트렌드 브리핑' });
const goBack = () => act(() => window.history.back());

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
    render(<App />);
    fireEvent.click(briefingButton());
    await api.briefings()[0]!.respond(makeBriefing(1));
    fireEvent.click(screen.getByText('이슈 1 대표 글 2'));
    const drawer = screen.getByRole('dialog');
    expect(api.on('/contents/1002')).toHaveLength(1);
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
    await api.briefings()[0]!.respond(makeBriefing(1));
    const summary = api.summaries()[0]!;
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
});
