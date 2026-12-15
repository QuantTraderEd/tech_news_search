import { render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import type { StatsResponse } from './types/search';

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

function stats(overrides: Partial<StatsResponse> = {}): StatsResponse {
  return {
    totals: { all: 10, news: 4, twitter: 3, telegram: 3, embedded: 10 },
    news_sources: [],
    twitter_users: [],
    telegram_channels: [],
    categories: [],
    date_range: { min_date: '2025-12-02', max_date: '2026-12-10' },
    last_synced_at: null,
    ...overrides,
  };
}

describe('App footer — retention floor (I5-6)', () => {
  beforeEach(() => {
    for (const mock of Object.values(api)) mock.mockReset().mockImplementation(pending);
    window.history.replaceState(null, '', '/');
  });

  it('keeps the collection period text when the backend sends no retention (older backend)', async () => {
    api.fetchStats.mockResolvedValue(stats());
    render(<App />);
    const footer = await screen.findByText(/수집 기간 2025-12-02 ~ 2026-12-10/);
    expect(footer.textContent).toBe('수집 기간 2025-12-02 ~ 2026-12-10');
    expect(screen.queryByText(/보관 파일/)).toBeNull();
  });

  it('keeps the collection period text when retention is null (no floor yet)', async () => {
    api.fetchStats.mockResolvedValue(stats({ retention: null }));
    render(<App />);
    expect((await screen.findByText(/수집 기간/)).textContent).toBe('수집 기간 2025-12-02 ~ 2026-12-10');
  });

  it('shows the search period and the floor when a retention floor exists', async () => {
    api.fetchStats.mockResolvedValue(
      stats({ retention: { floor_date: '2025-12-01', retention_months: 12, last_roll_at: '2026-12-11T00:00:00+00:00' } }),
    );
    render(<App />);
    const footer = await screen.findByText(/검색 기간/);
    expect(footer.textContent?.replace(/\s+/g, ' ')).toBe(
      '검색 기간 2025-12-02 ~ 2026-12-10 · 최근 12개월 보관 (2025-12-01 이전 글은 월별 보관 파일에 있습니다)',
    );
    expect(screen.queryByText(/수집 기간/)).toBeNull();
  });
});
