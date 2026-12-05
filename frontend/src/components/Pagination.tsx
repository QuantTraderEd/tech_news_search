import { ChevronLeft, ChevronRight } from 'lucide-react';

import { buildPageItems } from '../utils/pagination';

export interface PaginationProps {
  page: number;
  totalPages: number;
  onChange: (page: number) => void;
  disabled?: boolean;
}

/** Page navigation: ‹ 이전 · 1 … 4 5 6 … 20 · 다음 › (compact on mobile). */
export function Pagination({ page, totalPages, onChange, disabled = false }: PaginationProps) {
  if (totalPages <= 1) return null;
  const items = buildPageItems(page, totalPages, 1);
  const go = (target: number) => {
    if (disabled || target < 1 || target > totalPages || target === page) return;
    onChange(target);
  };

  const baseBtn =
    'inline-flex h-9 min-w-9 items-center justify-center rounded-lg px-2.5 text-sm font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 disabled:cursor-not-allowed disabled:opacity-40';

  return (
    <nav aria-label="페이지 이동" className="flex flex-wrap items-center justify-center gap-1.5 py-2">
      <button
        type="button"
        className={`${baseBtn} gap-1 text-slate-600 hover:bg-white hover:shadow-sm`}
        onClick={() => go(page - 1)}
        disabled={disabled || page <= 1}
        aria-label="이전 페이지"
      >
        <ChevronLeft className="size-4" aria-hidden />
        <span className="hidden sm:inline">이전</span>
      </button>

      {items.map((item) =>
        typeof item === 'number' ? (
          <button
            key={item}
            type="button"
            onClick={() => go(item)}
            disabled={disabled}
            aria-current={item === page ? 'page' : undefined}
            className={`${baseBtn} ${
              item === page
                ? 'bg-indigo-600 text-white shadow-sm shadow-indigo-600/30'
                : 'text-slate-700 hover:bg-white hover:shadow-sm'
            } ${Math.abs(item - page) > 1 && item !== 1 && item !== totalPages ? 'hidden sm:inline-flex' : ''}`}
          >
            {item}
          </button>
        ) : (
          <span key={item} className="px-1 text-slate-400" aria-hidden>
            …
          </span>
        ),
      )}

      <button
        type="button"
        className={`${baseBtn} gap-1 text-slate-600 hover:bg-white hover:shadow-sm`}
        onClick={() => go(page + 1)}
        disabled={disabled || page >= totalPages}
        aria-label="다음 페이지"
      >
        <span className="hidden sm:inline">다음</span>
        <ChevronRight className="size-4" aria-hidden />
      </button>
    </nav>
  );
}

export default Pagination;
