import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { RetentionInfo, SearchResponse } from '../types/search';
import { isBeforeRetention, SearchResults } from './SearchResults';

const RETENTION: RetentionInfo = { floor_date: '2025-12-01', retention_months: 12 };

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
