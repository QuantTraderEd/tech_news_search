import { Inbox, KeyRound, LoaderCircle, RotateCcw, TriangleAlert } from 'lucide-react';

import type { ApiError } from '../api/client';
import type { RetentionInfo, SearchResponse } from '../types/search';
import { formatNumber } from '../utils/format';
import { ContentCard } from './ContentCard';
import { Pagination } from './Pagination';

export interface SearchResultsProps {
  data: SearchResponse | null;
  loading: boolean;
  error: ApiError | null;
  terms: string[];
  query: string;
  expandSynonyms: boolean;
  activeFilterCount: number;
  onPageChange: (page: number) => void;
  onOpenDetail: (id: number) => void;
  onResetFilters: () => void;
  onEnableSynonyms: () => void;
  onAuthHelp: () => void;
  /** Search end date (YYYY-MM-DD or ''): with a retention floor, explains an empty result before the floor. */
  dateTo?: string;
  retention?: RetentionInfo | null;
}

/** True when the whole selected period ends before the retention floor (I5-6). */
export function isBeforeRetention(dateTo: string | undefined, retention: RetentionInfo | null | undefined): boolean {
  return Boolean(retention && dateTo && dateTo < retention.floor_date);
}

function SkeletonCard() {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5">
      <div className="flex gap-2">
        <div className="skeleton h-5 w-24" />
        <div className="skeleton h-5 w-14" />
        <div className="skeleton ml-auto h-5 w-28" />
      </div>
      <div className="skeleton mt-3 h-5 w-3/4" />
      <div className="skeleton mt-2 h-4 w-full" />
      <div className="skeleton mt-1.5 h-4 w-5/6" />
    </div>
  );
}

/** Keyword search result list with summary line, loading / error / empty states, and pagination. */
export function SearchResults({
  data,
  loading,
  error,
  terms,
  query,
  expandSynonyms,
  activeFilterCount,
  onPageChange,
  onOpenDetail,
  onResetFilters,
  onEnableSynonyms,
  onAuthHelp,
  dateTo,
  retention,
}: SearchResultsProps) {
  if (error) {
    return (
      <div className="rounded-2xl border border-red-200 bg-red-50 p-5 text-sm text-red-700">
        <p className="flex items-start gap-2 font-medium">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          {error.detail}
        </p>
        {error.isAuthError && (
          <button
            type="button"
            onClick={onAuthHelp}
            className="mt-3 inline-flex h-8 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-semibold text-red-700 ring-1 ring-red-200 hover:bg-red-100"
          >
            <KeyRound className="size-3.5" aria-hidden />
            접근 토큰 설정
          </button>
        )}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="space-y-3" aria-busy="true">
        {Array.from({ length: 4 }, (_, i) => (
          <SkeletonCard key={i} />
        ))}
      </div>
    );
  }

  const queryTokens = new Set(query.toLowerCase().split(/\s+/).filter(Boolean));
  const synonyms = data.query.expanded_terms.filter((t) => !queryTokens.has(t.toLowerCase()));
  const emptyQueryHeading =
    data.query.sort === 'views'
      ? '조회수순 콘텐츠 '
      : data.query.sort === 'forwards'
        ? '공유수순 콘텐츠 '
        : '최신 콘텐츠 ';

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 px-1 text-sm text-slate-500">
        <span>
          {data.query.q ? (
            <>
              <b className="text-slate-900">“{data.query.q}”</b> 검색 결과{' '}
            </>
          ) : (
            emptyQueryHeading
          )}
          <b className="tabular-nums text-slate-900">{formatNumber(data.total)}</b>건
        </span>
        <span className="text-xs text-slate-400">
          {data.total_pages > 0 && `${data.page} / ${formatNumber(data.total_pages)} 페이지 · `}
          {data.elapsed_ms.toFixed(1)}ms
        </span>
        {synonyms.length > 0 && (
          <span className="flex flex-wrap items-center gap-1 text-xs">
            <span className="text-slate-400">동의어 확장</span>
            {synonyms.slice(0, 8).map((t) => (
              <span key={t} className="rounded-md bg-amber-50 px-1.5 py-0.5 font-medium text-amber-700 ring-1 ring-amber-100">
                {t}
              </span>
            ))}
          </span>
        )}
        {loading && (
          <span className="ml-auto inline-flex items-center gap-1.5 text-xs text-indigo-600">
            <LoaderCircle className="size-3.5 animate-spin" aria-hidden />
            불러오는 중…
          </span>
        )}
      </div>

      {data.items.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white px-6 py-12 text-center">
          <Inbox className="mx-auto size-10 text-slate-300" aria-hidden />
          <p className="mt-3 font-semibold text-slate-700">
            {data.total > 0 ? '이 페이지에는 결과가 없습니다.' : '조건에 맞는 콘텐츠가 없습니다.'}
          </p>
          <p className="mt-1 text-sm text-slate-500">다른 키워드를 시도하거나 출처·기간 필터를 넓혀 보세요.</p>
          {retention && isBeforeRetention(dateTo, retention) && (
            <p className="mt-1 text-sm text-amber-700">
              선택한 기간은 보관 기간(최근 {retention.retention_months}개월) 밖입니다.
            </p>
          )}
          <div className="mt-4 flex flex-wrap justify-center gap-2">
            {data.total > 0 && (
              <button
                type="button"
                onClick={() => onPageChange(1)}
                className="h-8 rounded-lg bg-indigo-600 px-3 text-[13px] font-semibold text-white hover:bg-indigo-700"
              >
                첫 페이지로
              </button>
            )}
            {activeFilterCount > 0 && (
              <button
                type="button"
                onClick={onResetFilters}
                className="inline-flex h-8 items-center gap-1 rounded-lg bg-white px-3 text-[13px] font-semibold text-slate-700 ring-1 ring-slate-200 hover:bg-slate-50"
              >
                <RotateCcw className="size-3.5" aria-hidden />
                필터 초기화
              </button>
            )}
            {!expandSynonyms && query && (
              <button
                type="button"
                onClick={onEnableSynonyms}
                className="h-8 rounded-lg bg-white px-3 text-[13px] font-semibold text-slate-700 ring-1 ring-slate-200 hover:bg-slate-50"
              >
                한/영 동의어 함께 검색
              </button>
            )}
          </div>
        </div>
      ) : (
        <ul className={`space-y-3 transition-opacity ${loading ? 'opacity-60' : ''}`}>
          {data.items.map((item) => (
            <li key={item.id}>
              <ContentCard item={item} terms={terms} activeSort={data.query.sort} onOpenDetail={onOpenDetail} />
            </li>
          ))}
        </ul>
      )}

      <Pagination page={data.page} totalPages={data.total_pages} onChange={onPageChange} disabled={loading} />
    </div>
  );
}

export default SearchResults;
