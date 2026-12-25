import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { RagComparisonEcho } from '../types/search';
import { RagCompareBanner } from './RagCompareBanner';

const JOINT_QUERY = '엔비디아 블랙웰 vs 구글 TPU 성능 비교';

/** Echo of the API contract example; the arguments replace the documents listed under one group. */
function echo(refsB: number[] = [5, 6, 7, 8], refsJoint: number[] = [9, 10, 11, 12]): RagComparisonEcho {
  return {
    applied: true,
    kind: 'subject',
    reason: 'vs_connector',
    groups: [
      { key: 'A', name: '엔비디아 블랙웰', query: '엔비디아 블랙웰 성능', ref_indices: [1, 2, 3, 4], found: 12 },
      { key: 'B', name: '구글 TPU', query: '구글 TPU 성능', ref_indices: refsB, found: 12 },
      { key: 'joint', name: '공통', query: JOINT_QUERY, ref_indices: refsJoint, found: 12 },
    ],
  };
}

describe('RagCompareBanner (F1-2)', () => {
  it('shows the compared groups', () => {
    const { container } = render(<RagCompareBanner comparison={echo()} />);
    expect(container.textContent).toBe('비교 분석 · A 엔비디아 블랙웰 4건 · B 구글 TPU 4건 · 공통 4건');
    expect(screen.getByText('비교 분석')).toBeTruthy();
    expect(screen.getByText('A 엔비디아 블랙웰 4건').getAttribute('title')).toBe('검색어: 엔비디아 블랙웰 성능');
    expect(screen.getByText('B 구글 TPU 4건').getAttribute('title')).toBe('검색어: 구글 TPU 성능');
    expect(screen.getByText('공통 4건').getAttribute('title')).toBe(`검색어: ${JOINT_QUERY}`);
  });

  it('warns about a thin side', () => {
    /** Same echo with the number of documents B's search (or the whole-question search) found. */
    const found = (key: 'B' | 'joint', count: number, base = echo()): RagComparisonEcho => ({
      ...base,
      groups: base.groups.map((group) => (group.key === key ? { ...group, found: count } : group)),
    });
    const { container, rerender } = render(<RagCompareBanner comparison={found('B', 1, echo([5]))} />);
    expect(screen.getByText('B(구글 TPU) 근거가 1건뿐입니다.')).toBeTruthy();
    expect(screen.queryByText(/^A\(/)).toBeNull();

    rerender(<RagCompareBanner comparison={found('B', 0, echo([]))} />);
    expect(screen.getByText('B(구글 TPU) 근거 문서를 찾지 못했습니다.')).toBeTruthy();
    expect(screen.getByText('B 구글 TPU 0건')).toBeTruthy();

    // The one found document may be listed under another group: the count is 0건, but it was found.
    rerender(<RagCompareBanner comparison={found('B', 1, echo([]))} />);
    expect(screen.getByText('B 구글 TPU 0건')).toBeTruthy();
    expect(screen.getByText('B(구글 TPU) 근거가 1건뿐입니다.')).toBeTruthy();

    // Two found documents are enough, and so are three of which two were listed under other groups.
    for (const [count, refs] of [
      [2, [5, 6]],
      [3, [5]],
    ] as const) {
      rerender(<RagCompareBanner comparison={found('B', count, echo([...refs]))} />);
      expect(screen.getByText(`B 구글 TPU ${refs.length}건`)).toBeTruthy();
      expect(container.textContent).not.toContain('근거');
    }

    // The joint group is not a compared side: running dry (or a single document) is no warning.
    for (const joint of [[], [9]]) {
      rerender(<RagCompareBanner comparison={found('joint', joint.length, echo([5, 6, 7, 8], joint))} />);
      expect(screen.getByText(`공통 ${joint.length}건`)).toBeTruthy();
      expect(container.textContent).not.toContain('근거');
    }
  });

  it('renders nothing unless applied', () => {
    const skipped: RagComparisonEcho = { applied: false, kind: null, reason: 'no_cue', groups: [] };
    for (const comparison of [null, undefined, skipped]) {
      const { container, unmount } = render(<RagCompareBanner comparison={comparison} onDisable={vi.fn()} />);
      expect(container.childElementCount).toBe(0);
      unmount();
    }
  });

  it('offers the plain analysis', () => {
    const onDisable = vi.fn();
    const { rerender } = render(<RagCompareBanner comparison={echo()} onDisable={onDisable} />);
    fireEvent.click(screen.getByRole('button', { name: '일반 분석으로 다시' }));
    expect(onDisable).toHaveBeenCalledTimes(1);

    rerender(<RagCompareBanner comparison={echo()} />);
    expect(screen.queryByRole('button')).toBeNull();
  });
});
