import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { DEFAULT_SEARCH_STATE, type SearchState } from '../hooks/useSearchState';
import { ActiveFilterChips } from './ActiveFilterChips';

function renderChips(patch: Partial<SearchState>) {
  const onChange = vi.fn();
  const view = render(<ActiveFilterChips state={{ ...DEFAULT_SEARCH_STATE, ...patch }} stats={null} onChange={onChange} />);
  return { ...view, onChange };
}

describe('ActiveFilterChips', () => {
  it('shows the compare-off chip only in AI mode', () => {
    const { onChange, unmount } = renderChips({ mode: 'rag', compare: 'off' });
    expect(screen.getByText('비교 분석 끔')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: /비교 분석 끔/ }));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith({ compare: 'auto' });
    unmount();

    for (const patch of [
      { mode: 'search', compare: 'off' },
      { mode: 'rag', compare: 'auto' },
    ] as const) {
      const { container, unmount: remove } = renderChips(patch);
      expect(container.childElementCount).toBe(0);
      remove();
    }
  });
});
