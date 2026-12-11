import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { DateAndSortBar, type DateAndSortBarProps } from './DateAndSortBar';

function renderBar(overrides: Partial<DateAndSortBarProps> = {}) {
  const props: DateAndSortBarProps = {
    mode: 'search',
    dateFrom: '2026-01-05',
    dateTo: '2026-01-20', // a custom range: the date inputs are shown
    sort: null,
    hasQuery: false,
    hasSummary: false,
    onChange: vi.fn(),
    activeFilterCount: 0,
    onResetFilters: vi.fn(),
    minDate: '2025-12-02',
    maxDate: '2026-12-10',
    ...overrides,
  };
  render(<DateAndSortBar {...props} />);
}

describe('DateAndSortBar — retention floor (I5-6)', () => {
  it('explains the floor on the start date input', () => {
    renderBar({ retention: { floor_date: '2025-12-01', retention_months: 12 } });
    const start = screen.getByLabelText('시작일');
    expect(start.getAttribute('title')).toBe('2025-12-01 이전 글은 검색할 수 없습니다 (최근 12개월 보관)');
    expect(start.getAttribute('min')).toBe('2025-12-02'); // the minimum stays the data's min_date
  });

  it('has no title without a floor', () => {
    renderBar({ retention: null });
    expect(screen.getByLabelText('시작일').hasAttribute('title')).toBe(false);
  });
});
