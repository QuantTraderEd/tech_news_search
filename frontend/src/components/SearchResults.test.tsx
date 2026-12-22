import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { RetentionInfo, SearchItem, SearchResponse, SortOrder } from '../types/search';
import { isBeforeRetention, SearchResults } from './SearchResults';

const RETENTION: RetentionInfo = { floor_date: '2025-12-01', retention_months: 12 };

const TELEGRAM_ITEM: SearchItem = {
  id: 101,
  source_type: 'telegram',
  source: 'bumgore',
  source_label: '시장이야기 by 제이슨 (@bumgore)',
  source_group: 'telegram',
  categories: [],
  author: '@bumgore',
  published_date: '2026-12-15',
  published_at: '2026-12-15T10:00:00+00:00',
  title: 'DRAM 수급 업데이트',
  url: 'https://t.me/bumgore/101',
  snippet: '메모리 업황 요약',
  has_summary: false,
  summary: null,
  image_count: 0,
  metadata: { views: 12345, forwards: 321, has_media: false, media_type: null },
};

function renderEmpty(dateTo: string, retention: RetentionInfo | null) {
  const data = {
    items: [],
    total: 0,
    page: 1,
    size: 20,
    total_pages: 0,
    elapsed_ms: 1.5,
    query: { q: '', expanded_terms: [] },
    facets: {},
  } as unknown as SearchResponse;
  render(
    <SearchResults
      data={data}
      loading={false}
      error={null}
      terms={[]}
      query=""
      expandSynonyms
      activeFilterCount={1}
      onPageChange={vi.fn()}
      onOpenDetail={vi.fn()}
      onResetFilters={vi.fn()}
      onEnableSynonyms={vi.fn()}
      onAuthHelp={vi.fn()}
      dateTo={dateTo}
      retention={retention}
    />,
  );
}

function renderWithSort(sort: SortOrder, items: SearchItem[] = [TELEGRAM_ITEM]) {
  const data = {
    items,
    total: items.length,
    page: 1,
    size: 20,
    total_pages: items.length > 0 ? 1 : 0,
    elapsed_ms: 2.3,
    query: { q: '', expanded_terms: [], sort },
    facets: { all: items.length, news: 0, twitter: 0, telegram: items.length },
  } as unknown as SearchResponse;
  return render(
    <SearchResults
      data={data}
      loading={false}
      error={null}
      terms={[]}
      query=""
      expandSynonyms
      activeFilterCount={0}
      onPageChange={vi.fn()}
      onOpenDetail={vi.fn()}
      onResetFilters={vi.fn()}
      onEnableSynonyms={vi.fn()}
      onAuthHelp={vi.fn()}
    />,
  );
}

describe('SearchResults — empty result before the retention floor (I5-6)', () => {
  it('says the period is outside the retention period when it ends before the floor', () => {
    renderEmpty('2025-11-30', RETENTION);
    expect(screen.getByText('선택한 기간은 보관 기간(최근 12개월) 밖입니다.')).toBeTruthy();
  });

  it('says nothing more when the period reaches the floor', () => {
    renderEmpty('2025-12-01', RETENTION);
    expect(screen.queryByText(/보관 기간/)).toBeNull();
  });

  it('says nothing more without a floor', () => {
    renderEmpty('2025-11-30', null);
    expect(screen.queryByText(/보관 기간/)).toBeNull();
  });

  it('isBeforeRetention', () => {
    expect(isBeforeRetention('2025-11-30', RETENTION)).toBe(true);
    expect(isBeforeRetention('2025-12-01', RETENTION)).toBe(false);
    expect(isBeforeRetention('', RETENTION)).toBe(false);
    expect(isBeforeRetention(undefined, RETENTION)).toBe(false);
    expect(isBeforeRetention('2025-11-30', undefined)).toBe(false);
  });
});

describe('SearchResults — Telegram engagement sort heading & card highlight (F2-4)', () => {
  it('shows 조회수순 콘텐츠 and highlights views on cards when sort is views', () => {
    renderWithSort('views');
    expect(screen.getByText(/조회수순 콘텐츠/)).toBeTruthy();
    expect(screen.queryByText(/최신 콘텐츠/)).toBeNull();

    const viewsBadge = screen.getByTitle('조회수');
    const forwardsBadge = screen.getByTitle('공유수');
    expect(viewsBadge.className).toContain('bg-sky-100/70');
    expect(viewsBadge.className).toContain('ring-sky-200');
    expect(viewsBadge.className).toContain('font-semibold');
    expect(forwardsBadge.className).not.toContain('bg-sky-100/70');
  });

  it('shows 공유수순 콘텐츠 and highlights forwards on cards when sort is forwards', () => {
    renderWithSort('forwards');
    expect(screen.getByText(/공유수순 콘텐츠/)).toBeTruthy();

    const viewsBadge = screen.getByTitle('조회수');
    const forwardsBadge = screen.getByTitle('공유수');
    expect(forwardsBadge.className).toContain('bg-sky-100/70');
    expect(forwardsBadge.className).toContain('ring-sky-200');
    expect(forwardsBadge.className).toContain('font-semibold');
    expect(viewsBadge.className).not.toContain('bg-sky-100/70');
  });

  it('keeps 최신 콘텐츠 for latest sort without highlighting engagement metrics', () => {
    renderWithSort('latest');
    expect(screen.getByText(/최신 콘텐츠/)).toBeTruthy();
    expect(screen.getByTitle('조회수').className).not.toContain('bg-sky-100/70');
    expect(screen.getByTitle('공유수').className).not.toContain('bg-sky-100/70');
  });
});
