import { Link2 } from 'lucide-react';
import { useId } from 'react';

import type { SimilarPhase } from '../hooks/useSimilarContents';
import type { SimilarContentItem } from '../types/search';
import { SourceBadge } from './SourceBadge';

export interface SimilarContentsSectionProps {
  phase: SimilarPhase;
  items: SimilarContentItem[];
  onRetry: () => void;
  onSelect: (item: SimilarContentItem) => void;
}

/**
 * "Related posts from other sources" at the bottom of the detail drawer (F2-1). Renders nothing until there is
 * something to show: idle, pending (skeleton not due yet) and hidden statuses leave no trace in the DOM.
 * Each row is one button that opens the post in the same drawer; there is no outbound link here.
 */
export function SimilarContentsSection({ phase, items, onRetry, onSelect }: SimilarContentsSectionProps) {
  const headingId = useId();
  if (phase === 'idle' || phase === 'pending' || phase === 'hidden') return null;

  return (
    <section aria-labelledby={headingId} aria-busy={phase === 'loading' ? 'true' : undefined} className="border-t border-slate-100 pt-5">
      <h3 id={headingId} className="mb-2 flex items-center gap-1.5 text-sm font-bold text-slate-800">
        <Link2 className="size-4 text-slate-500" aria-hidden />
        관련 뉴스 · X · 텔레그램 글
      </h3>

      {phase === 'loading' && (
        <div className="space-y-2">
          <div className="skeleton h-11 w-full" />
          <div className="skeleton h-11 w-11/12" />
          <div className="skeleton h-11 w-10/12" />
        </div>
      )}

      {phase === 'ready' && items.length === 0 && <p className="text-sm text-slate-400">관련된 다른 출처 글을 찾지 못했습니다.</p>}

      {phase === 'ready' && items.length > 0 && (
        <ul className="space-y-1.5">
          {items.map((item) => (
            <li key={item.id}>
              <button
                type="button"
                onClick={() => onSelect(item)}
                className="flex min-h-11 w-full flex-col items-start gap-1 rounded-lg px-3 py-2 text-left ring-1 ring-slate-100 transition hover:bg-slate-50 hover:ring-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                <span className="flex max-w-full flex-wrap items-center gap-2 text-xs text-slate-500">
                  <SourceBadge sourceType={item.source_type} source={item.source} label={item.source_label} />
                  <time className="tabular-nums">{item.published_date}</time>
                </span>
                <span className="line-clamp-2 text-sm font-medium leading-6 text-slate-800">{item.title}</span>
              </button>
            </li>
          ))}
        </ul>
      )}

      {phase === 'error' && (
        <div className="flex flex-wrap items-center gap-3">
          <p className="text-sm text-slate-400">관련 글을 불러오지 못했습니다.</p>
          <button
            type="button"
            onClick={onRetry}
            className="min-h-10 rounded-lg bg-white px-3 py-1.5 text-[13px] font-semibold text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
          >
            다시 시도
          </button>
        </div>
      )}
    </section>
  );
}

export default SimilarContentsSection;
