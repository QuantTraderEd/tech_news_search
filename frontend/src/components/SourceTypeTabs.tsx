import { Layers, Newspaper } from 'lucide-react';
import type { ReactNode } from 'react';

import type { SearchFacets, SourceTypeFilter } from '../types/search';
import { formatNumber } from '../utils/format';

export interface SourceTypeTabsProps {
  value: SourceTypeFilter;
  onChange: (value: SourceTypeFilter) => void;
  /** Live search facets (or index totals in RAG mode). */
  counts: SearchFacets | null;
  /** Counts are index totals rather than live query facets. */
  countsAreTotals?: boolean;
  loading?: boolean;
}

const TABS: Array<{ value: SourceTypeFilter; label: string; icon: ReactNode; activeClass: string }> = [
  {
    value: 'all',
    label: '전체 통합',
    icon: <Layers className="size-4" aria-hidden />,
    activeClass: 'text-indigo-700 border-indigo-600',
  },
  {
    value: 'news',
    label: '뉴스 기사',
    icon: <Newspaper className="size-4" aria-hidden />,
    activeClass: 'text-rose-700 border-rose-500',
  },
  {
    value: 'twitter',
    label: '트위터',
    icon: (
      <span className="text-[15px] font-black leading-none" aria-hidden>
        𝕏
      </span>
    ),
    activeClass: 'text-slate-900 border-slate-900',
  },
  {
    value: 'telegram',
    label: '텔레그램',
    icon: (
      <span className="text-[14px] leading-none" aria-hidden>
        ✈️
      </span>
    ),
    activeClass: 'text-sky-700 border-sky-500',
  },
];

/** `[전체 통합] [뉴스 기사] [𝕏 트위터] [✈️ 텔레그램]` tabs with live facet count badges. */
export function SourceTypeTabs({ value, onChange, counts, countsAreTotals = false, loading = false }: SourceTypeTabsProps) {
  return (
    <div className="-mx-1 overflow-x-auto px-1" role="tablist" aria-label="출처 유형">
      <div className="flex min-w-max gap-1 border-b border-slate-200">
        {TABS.map((tab) => {
          const active = tab.value === value;
          const count = counts ? counts[tab.value] : null;
          return (
            <button
              key={tab.value}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onChange(tab.value)}
              className={`-mb-px inline-flex items-center gap-2 border-b-2 px-3.5 py-2.5 text-sm font-semibold transition sm:px-4 ${
                active ? tab.activeClass : 'border-transparent text-slate-500 hover:border-slate-300 hover:text-slate-800'
              }`}
            >
              {tab.icon}
              <span>{tab.label}</span>
              <span
                title={countsAreTotals ? '전체 색인 건수' : '현재 검색 조건 건수'}
                className={`min-w-7 rounded-full px-1.5 text-center text-[11px] font-semibold leading-5 tabular-nums transition-opacity ${
                  active ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-500'
                } ${loading ? 'opacity-50' : ''} ${countsAreTotals && !active ? 'bg-slate-50 text-slate-400' : ''}`}
              >
                {count === null ? '–' : formatNumber(count)}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

export default SourceTypeTabs;
