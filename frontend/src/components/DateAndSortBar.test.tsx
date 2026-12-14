import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { SourceTypeFilter } from '../types/search';
import { DateAndSortBar } from './DateAndSortBar';

function renderBar(sourceType?: SourceTypeFilter) {
  return render(
    <DateAndSortBar
      mode="search"
      dateFrom=""
      dateTo=""
      sort={null}
      hasQuery={false}
      hasSummary={false}
      onChange={vi.fn()}
      activeFilterCount={0}
      onResetFilters={vi.fn()}
      sourceType={sourceType}
    />,
  );
}

const summaryToggle = () => screen.getByRole('switch', { name: /AI 요약 있는 항목만/ });

describe('DateAndSortBar summary toggle hint (I3-2)', () => {
  it('explains on the Telegram tab that only long posts have AI summaries', () => {
    renderBar('telegram');
    expect(summaryToggle().getAttribute('title')).toBe('텔레그램은 1,000자 이상 긴 글에만 AI 요약이 있습니다.');
  });

  it('has no title attribute on other tabs or without the prop', () => {
    for (const sourceType of ['all', 'news', 'twitter', undefined] as const) {
      const { unmount } = renderBar(sourceType);
      expect(summaryToggle().hasAttribute('title')).toBe(false);
      unmount();
    }
  });
});
