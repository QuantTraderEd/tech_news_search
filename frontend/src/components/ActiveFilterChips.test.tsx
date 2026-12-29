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

describe('ActiveFilterChips X image filter (F2-4)', () => {
  it('shows a removable chip while the filter is on', () => {
    const { onChange, unmount } = renderChips({ source_type: 'twitter', has_images: true });
    expect(screen.getByText('𝕏 이미지 있는 글')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: '𝕏 이미지 있는 글 필터 제거' }));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith({ has_images: false });
    unmount();

    const { container } = renderChips({ source_type: 'twitter', has_images: false });
    expect(container.childElementCount).toBe(0);
  });

  it('lists it after the summary chip', () => {
    renderChips({ source_type: 'twitter', has_summary: true, has_images: true, twitter_user: ['wallstengine'] });
    const labels = screen.getAllByRole('button').map((button) => button.getAttribute('aria-label'));
    expect(labels).toEqual(['𝕏 @wallstengine 필터 제거', '✨ AI 요약 보유 필터 제거', '𝕏 이미지 있는 글 필터 제거']);
  });
});
