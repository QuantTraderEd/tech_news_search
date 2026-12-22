import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { SortOrder, SourceTypeFilter } from '../types/search';
import { DateAndSortBar, resolveEffectiveSort, type DateAndSortBarProps } from './DateAndSortBar';

function renderBar(
  sourceType?: SourceTypeFilter,
  overrides: Partial<{ sort: SortOrder | null; hasQuery: boolean; onChange: DateAndSortBarProps['onChange'] }> = {},
) {
  const onChange = overrides.onChange ?? vi.fn<DateAndSortBarProps['onChange']>();
  const result = render(
    <DateAndSortBar
      mode="search"
      dateFrom=""
      dateTo=""
      sort={overrides.sort ?? null}
      hasQuery={overrides.hasQuery ?? false}
      hasSummary={false}
      onChange={onChange}
      activeFilterCount={0}
      onResetFilters={vi.fn()}
      sourceType={sourceType}
    />,
  );
  return { ...result, onChange };
}

const summaryToggle = () => screen.getByRole('switch', { name: /AI 요약 있는 항목만/ });
const sortSelect = () => screen.getByRole<HTMLSelectElement>('combobox', { name: '정렬' });

describe('DateAndSortBar summary toggle hint (I3-2)', () => {
  it('explains on the Telegram tab that only long posts have AI summaries', () => {
    renderBar('telegram');
    expect(summaryToggle().getAttribute('title')).toBe('텔레그램은 700자 이상 긴 글에만 AI 요약이 있습니다.');
  });

  it('has no title attribute on other tabs or without the prop', () => {
    for (const sourceType of ['all', 'news', 'twitter', undefined] as const) {
      const { unmount } = renderBar(sourceType);
      expect(summaryToggle().hasAttribute('title')).toBe(false);
      unmount();
    }
  });
});

describe('DateAndSortBar Telegram engagement sort options (F2-4)', () => {
  it('renders views and forwards options on the Telegram tab and emits sort patches on selection', () => {
    const { onChange } = renderBar('telegram');
    const select = sortSelect();
    const values = Array.from(select.options).map((o) => o.value);
    const labels = Array.from(select.options).map((o) => o.textContent);

    expect(values).toEqual(['relevance', 'latest', 'oldest', 'views', 'forwards']);
    expect(labels).toContain('조회수순');
    expect(labels).toContain('공유수순');

    fireEvent.change(select, { target: { value: 'views' } });
    expect(onChange).toHaveBeenCalledWith({ sort: 'views' });

    fireEvent.change(select, { target: { value: 'forwards' } });
    expect(onChange).toHaveBeenCalledWith({ sort: 'forwards' });
  });

  it('omits views and forwards options on non-Telegram tabs and when sourceType is omitted', () => {
    for (const sourceType of ['all', 'news', 'twitter', undefined] as const) {
      const { unmount } = renderBar(sourceType);
      const values = Array.from(sortSelect().options).map((o) => o.value);
      expect(values).toEqual(['relevance', 'latest', 'oldest']);
      expect(screen.queryByRole('option', { name: '조회수순' })).toBeNull();
      expect(screen.queryByRole('option', { name: '공유수순' })).toBeNull();
      unmount();
    }
  });

  it('emits latest (not null) when switching from views to latest with a query, and null for relevance', () => {
    const { onChange, unmount } = renderBar('telegram', { sort: 'views', hasQuery: true });
    fireEvent.change(sortSelect(), { target: { value: 'latest' } });
    expect(onChange).toHaveBeenLastCalledWith({ sort: 'latest' });

    fireEvent.change(sortSelect(), { target: { value: 'relevance' } });
    expect(onChange).toHaveBeenLastCalledWith({ sort: null });
    unmount();

    const { onChange: onChangeEmpty } = renderBar('telegram', { sort: 'views', hasQuery: false });
    fireEvent.change(sortSelect(), { target: { value: 'latest' } });
    expect(onChangeEmpty).toHaveBeenLastCalledWith({ sort: null });
  });

  it('defensively falls back to the auto sort when a Telegram-only sort is passed outside Telegram', () => {
    expect(resolveEffectiveSort('views', false, 'news')).toBe('latest');
    expect(resolveEffectiveSort('forwards', true, 'news')).toBe('relevance');
    expect(resolveEffectiveSort('views', false, 'all')).toBe('latest');
    expect(resolveEffectiveSort('forwards', true, undefined)).toBe('relevance');
    expect(resolveEffectiveSort('views', false, 'telegram')).toBe('views');
    expect(resolveEffectiveSort('forwards', true, 'telegram')).toBe('forwards');
    expect(resolveEffectiveSort('relevance', false, 'telegram')).toBe('latest');
    expect(resolveEffectiveSort('oldest', true, 'news')).toBe('oldest');
    expect(resolveEffectiveSort(null, true, 'news')).toBe('relevance');
    expect(resolveEffectiveSort(null, false, 'telegram')).toBe('latest');

    const { unmount } = renderBar('news', { sort: 'views', hasQuery: false });
    expect(sortSelect().value).toBe('latest');
    unmount();

    renderBar('news', { sort: 'forwards', hasQuery: true });
    expect(sortSelect().value).toBe('relevance');
  });
});
