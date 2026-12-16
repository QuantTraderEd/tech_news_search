import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { SimilarPhase } from '../hooks/useSimilarContents';
import { SimilarContentsSection } from './SimilarContentsSection';

/** F2-1: phases without anything to show leave no trace (no heading flash before the skeleton delay). */
describe('SimilarContentsSection phases (F2-1)', () => {
  const noop = vi.fn();

  it.each<SimilarPhase>(['idle', 'pending', 'hidden'])('renders nothing while %s', (phase) => {
    const { container } = render(<SimilarContentsSection phase={phase} items={[]} onRetry={noop} onSelect={noop} />);
    expect(container.innerHTML).toBe('');
  });

  it('shows the heading with a busy skeleton only in the loading phase', () => {
    render(<SimilarContentsSection phase="loading" items={[]} onRetry={noop} onSelect={noop} />);
    const section = screen.getByRole('region', { name: /관련 뉴스 · X · 텔레그램 글/ });
    expect(section.getAttribute('aria-busy')).toBe('true');
  });
});
