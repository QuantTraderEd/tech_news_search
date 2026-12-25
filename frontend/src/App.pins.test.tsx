import { fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import type { StatsResponse, TelegramChannelStat } from './types/search';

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

const CHANNELS: TelegramChannelStat[] = [
  'aether', 'valjuman', 'badonions', 'cahier', 'meritz', 'bornlupin', 'one_going', 'samsung_ai', 'growth_semi', 'd_ticker', 'kkkontemp', 'bumgore',
].map((source, i) => ({ source, label: `@${source}`, count: 120 - i * 10 }));

function stats(overrides: Partial<StatsResponse> = {}): StatsResponse {
  return {
    totals: { all: 10, news: 4, twitter: 3, telegram: 3, embedded: 10 },
    news_sources: [],
    twitter_users: [],
    telegram_channels: CHANNELS,
    categories: [],
    date_range: { min_date: '2025-12-02', max_date: '2026-12-10' },
    last_synced_at: null,
    ...overrides,
  };
}

describe('App source pins (I4-3)', () => {
  beforeEach(() => {
    for (const mock of Object.values(api)) mock.mockReset().mockImplementation(pending);
    window.localStorage.clear();
    window.history.replaceState(null, '', '/?source_type=telegram');
  });

  it('pinning changes neither the URL nor the search, survives a tab switch, and reaches the 전체 통합 dropdown', async () => {
    api.fetchStats.mockResolvedValue(stats());
    render(<App />);
    await screen.findByRole('button', { name: /@aether/ });
    const searches = api.searchContents.mock.calls.length;

    fireEvent.click(screen.getByRole('button', { name: /채널 검색/ }));
    fireEvent.click(screen.getByLabelText('@bumgore 고정'));
    fireEvent.keyDown(screen.getByPlaceholderText('채널명 또는 @채널 검색'), { key: 'Escape' });

    expect(window.location.search).toBe('?source_type=telegram');
    expect(api.searchContents.mock.calls.length).toBe(searches);
    expect(window.localStorage.getItem('tech_news_search.pinned.telegram')).toBe('["bumgore"]');
    expect(screen.getByRole('button', { name: /고정됨\s*@bumgore/ })).toBeTruthy();

    fireEvent.click(screen.getByRole('tab', { name: /전체 통합/ }));
    fireEvent.click(screen.getByRole('button', { name: /텔레그램 채널/ }));
    expect(within(screen.getByRole('listbox')).getAllByRole('option')[0]!.textContent).toContain('@bumgore');
    expect(screen.getByLabelText('@bumgore 고정').getAttribute('aria-pressed')).toBe('true');
  });
});
