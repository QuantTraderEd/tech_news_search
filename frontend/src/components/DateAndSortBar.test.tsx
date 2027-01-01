import { fireEvent, render, screen } from '@testing-library/react';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';

import type { AppMode } from '../hooks/useSearchState';
import type { SortOrder, SourceTypeFilter } from '../types/search';
import { DATE_FILTER_UTC_NOTICE } from '../utils/date';
import { DateAndSortBar, resolveEffectiveSort, type DateAndSortBarProps } from './DateAndSortBar';

function renderBar(
  sourceType?: SourceTypeFilter,
  overrides: Partial<{
    sort: SortOrder | null;
    hasQuery: boolean;
    onChange: DateAndSortBarProps['onChange'];
    mode: AppMode;
    hasImages: boolean;
    dateFrom: string;
    dateTo: string;
  }> = {},
) {
  const onChange = overrides.onChange ?? vi.fn<DateAndSortBarProps['onChange']>();
  const result = render(
    <DateAndSortBar
      mode={overrides.mode ?? 'search'}
      dateFrom={overrides.dateFrom ?? ''}
      dateTo={overrides.dateTo ?? ''}
      sort={overrides.sort ?? null}
      hasQuery={overrides.hasQuery ?? false}
      hasSummary={false}
      hasImages={overrides.hasImages}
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

describe('DateAndSortBar X image toggle (F2-4)', () => {
  const imageToggle = () => screen.queryByRole('switch', { name: '이미지 있는 글만' });

  it('is shown on the X tab of the keyword search only', () => {
    const { unmount } = renderBar('twitter');
    expect(imageToggle()).not.toBeNull();
    unmount();

    for (const sourceType of ['all', 'news', 'telegram', undefined] as const) {
      const view = renderBar(sourceType, { hasImages: true });
      expect(imageToggle()).toBeNull();
      view.unmount();
    }
    for (const mode of ['rag', 'briefing'] as const) {
      const view = renderBar('twitter', { mode, hasImages: true });
      expect(imageToggle()).toBeNull();
      view.unmount();
    }
  });

  it('emits has_images patches and reflects the current state', () => {
    const off = renderBar('twitter');
    expect(imageToggle()!.getAttribute('aria-checked')).toBe('false');
    fireEvent.click(imageToggle()!);
    expect(off.onChange).toHaveBeenCalledTimes(1);
    expect(off.onChange).toHaveBeenCalledWith({ has_images: true });
    off.unmount();

    const on = renderBar('twitter', { hasImages: true });
    expect(imageToggle()!.getAttribute('aria-checked')).toBe('true');
    fireEvent.click(imageToggle()!);
    expect(on.onChange).toHaveBeenCalledWith({ has_images: false });
  });

  it('sits right after the summary toggle, which keeps working on the X tab', () => {
    const { onChange } = renderBar('twitter');
    expect(summaryToggle().nextElementSibling).toBe(imageToggle());
    expect(summaryToggle().hasAttribute('title')).toBe(false);
    expect(imageToggle()!.hasAttribute('title')).toBe(false);
    fireEvent.click(summaryToggle());
    expect(onChange).toHaveBeenCalledWith({ has_summary: true });
  });
});

describe('DateAndSortBar period presets follow the UTC date (F2-7)', () => {
  const preset = (name: string) => screen.getByRole('button', { name });
  const clockAt = (iso: string) => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date(iso));
  };

  // A browser in Korea: before the change 오늘 was the Seoul date, which stored (UTC) dates reach only at 09:00.
  beforeAll(() => {
    vi.stubEnv('TZ', 'Asia/Seoul');
  });
  afterAll(() => {
    vi.unstubAllEnvs();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('sends the UTC date at 08:30 in Seoul and the next date from 09:00', () => {
    clockAt('2027-01-01T23:30:00Z'); // 2027-01-02 08:30 KST
    expect(new Date().getDate()).toBe(2); // the browser calendar already shows the 2nd
    const { onChange } = renderBar();

    fireEvent.click(preset('오늘'));
    expect(onChange).toHaveBeenLastCalledWith({ date_from: '2027-01-01', date_to: '2027-01-01' });
    fireEvent.click(preset('최근 3일'));
    expect(onChange).toHaveBeenLastCalledWith({ date_from: '2026-12-30', date_to: '2027-01-01' });
    fireEvent.click(preset('최근 7일'));
    expect(onChange).toHaveBeenLastCalledWith({ date_from: '2026-12-26', date_to: '2027-01-01' });
    fireEvent.click(preset('최근 30일'));
    expect(onChange).toHaveBeenLastCalledWith({ date_from: '2026-12-03', date_to: '2027-01-01' });

    vi.setSystemTime(new Date('2027-01-02T01:00:00Z')); // 2027-01-02 10:00 KST
    fireEvent.click(preset('오늘'));
    expect(onChange).toHaveBeenLastCalledWith({ date_from: '2027-01-02', date_to: '2027-01-02' });
    fireEvent.click(preset('전체'));
    expect(onChange).toHaveBeenLastCalledWith({ date_from: '', date_to: '' });
  });

  it('marks 오늘 for the UTC date, and shows the Seoul date or a passed day as 직접 입력', () => {
    clockAt('2027-01-01T23:30:00Z'); // 2027-01-02 08:30 KST
    const first = renderBar(undefined, { dateFrom: '2027-01-01', dateTo: '2027-01-01' });
    expect(preset('오늘').getAttribute('aria-pressed')).toBe('true');
    expect(preset('직접 입력').getAttribute('aria-pressed')).toBe('false');
    expect(screen.queryByLabelText('시작일')).toBeNull();
    first.unmount();

    const second = renderBar(undefined, { dateFrom: '2027-01-02', dateTo: '2027-01-02' });
    expect(preset('오늘').getAttribute('aria-pressed')).toBe('false');
    expect(preset('직접 입력').getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByLabelText<HTMLInputElement>('종료일').value).toBe('2027-01-02');
    second.unmount();

    vi.setSystemTime(new Date('2027-01-02T01:00:00Z')); // 10:00 KST: the 오늘 link of 08:30 is now a fixed day
    renderBar(undefined, { dateFrom: '2027-01-01', dateTo: '2027-01-01' });
    expect(preset('오늘').getAttribute('aria-pressed')).toBe('false');
    expect(screen.getByLabelText<HTMLInputElement>('시작일').value).toBe('2027-01-01');
  });

  it('always shows the UTC notice line, in search and AI mode and with any period', () => {
    clockAt('2027-01-01T23:30:00Z'); // 2027-01-02 08:30 KST
    const periods = [
      ['', ''], // 전체
      ['2027-01-01', '2027-01-01'], // 오늘
      ['2026-11-03', '2026-11-20'], // 직접 입력
    ] as const;
    for (const mode of ['search', 'rag'] as const) {
      for (const [dateFrom, dateTo] of periods) {
        const { unmount } = renderBar(undefined, { mode, dateFrom, dateTo });
        expect(screen.getByText(DATE_FILTER_UTC_NOTICE).tagName).toBe('P');
        unmount();
      }
    }
    for (const fact of ['UTC', '오전 9시', '한국 시간']) expect(DATE_FILTER_UTC_NOTICE).toContain(fact);
  });
});
