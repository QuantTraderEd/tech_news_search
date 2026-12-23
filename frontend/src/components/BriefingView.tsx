import { ChartColumn, KeyRound, RotateCcw, TriangleAlert } from 'lucide-react';
import { useCallback, useEffect, useState, type ReactNode } from 'react';

import { useBriefing } from '../hooks/useBriefing';
import { MAX_QUERY_LENGTH } from '../hooks/useSearchState';
import type { BriefingPeriod } from '../types/search';
import { formatNumber } from '../utils/format';
import { BriefingIssueCard } from './BriefingIssueCard';

export interface BriefingViewProps {
  /** Owned by the app, so leaving the briefing and coming back keeps it. */
  period: BriefingPeriod;
  onPeriodChange: (period: BriefingPeriod) => void;
  /** Changes when a sync finished or tokens were saved: the briefing is loaded again. */
  refreshToken: number;
  onOpenDetail: (id: number) => void;
  onAsk: (question: string, dateFrom: string, dateTo: string) => void;
  onAuthHelp: () => void;
}

/** A computed briefing answers in milliseconds; placeholder cards appear only when it takes longer than this. */
export const BRIEFING_SKELETON_DELAY_MS = 300;

const PERIODS: Array<{ value: BriefingPeriod; label: string }> = [
  { value: 'daily', label: '일간' },
  { value: 'weekly', label: '주간' },
];

const ASK_SUFFIX = ' 관련 핵심 내용과 시사점을 정리해줘';

/** Question about an issue; only the title is cut to fit, so the request itself always survives. */
function issueQuestion(title: string): string {
  return `${title.trim().slice(0, MAX_QUERY_LENGTH - ASK_SUFFIX.length)}${ASK_SUFFIX}`;
}

function SkeletonCard() {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 sm:p-5">
      <div className="skeleton h-6 w-3/4" />
      <div className="skeleton mt-3 h-4 w-1/2" />
      <div className="skeleton mt-4 h-24 w-full" />
      <div className="skeleton mt-4 h-9 w-full" />
      <div className="skeleton mt-1.5 h-9 w-full" />
    </div>
  );
}

function Notice({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div className="rounded-2xl border border-dashed border-slate-300 bg-white px-6 py-12 text-center">
      <ChartColumn className="mx-auto size-10 text-slate-300" aria-hidden />
      <p className="mt-3 font-semibold text-slate-700">{children}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

function ErrorBox({ children, action }: { children: ReactNode; action: ReactNode }) {
  return (
    <div className="rounded-2xl border border-red-200 bg-red-50 p-5 text-sm text-red-700">
      <p className="flex items-start gap-2 font-medium">
        <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
        {children}
      </p>
      <div className="mt-3">{action}</div>
    </div>
  );
}

const actionClass =
  'inline-flex h-8 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-semibold ring-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500';

function RetryButton({ onClick, className }: { onClick: () => void; className: string }) {
  return (
    <button type="button" onClick={onClick} className={`${actionClass} ${className}`}>
      <RotateCcw className="size-3.5" aria-hidden />
      다시 시도
    </button>
  );
}

/** Trend briefing (F1-3): issues several sources covered in the last 2 / 7 calendar days, each with an AI summary. */
export function BriefingView({ period, onPeriodChange, refreshToken, onOpenDetail, onAsk, onAuthHelp }: BriefingViewProps) {
  const { phase, data, summaries, retry, retrySummary } = useBriefing(period, true, refreshToken);
  const loading = phase === 'loading';

  const [skeletonDue, setSkeletonDue] = useState(false);
  useEffect(() => {
    setSkeletonDue(false);
    if (!loading) return;
    const timer = window.setTimeout(() => setSkeletonDue(true), BRIEFING_SKELETON_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [loading, period]);

  const dateFrom = data?.date_from ?? '';
  const dateTo = data?.date_to ?? '';
  const askAbout = useCallback((title: string) => onAsk(issueQuestion(title), dateFrom, dateTo), [onAsk, dateFrom, dateTo]);

  return (
    <div className="space-y-4">
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="flex items-center gap-2 text-lg font-bold text-slate-900">
            <ChartColumn className="size-5 text-indigo-600" aria-hidden />
            트렌드 브리핑
          </h2>
          <div className="inline-flex rounded-xl bg-slate-100 p-1" role="tablist" aria-label="기간">
            {PERIODS.map(({ value, label }) => (
              <button
                key={value}
                type="button"
                role="tab"
                aria-selected={period === value}
                onClick={() => onPeriodChange(value)}
                className={`rounded-lg px-4 py-1.5 text-[13px] font-semibold transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 sm:text-sm ${
                  period === value ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        {/* The line keeps its height while a period loads, so the cards below do not jump. */}
        {(loading || (dateFrom && dateTo)) && (
          <p className="mt-2 min-h-10 text-sm leading-5 text-slate-500 sm:min-h-5">
            {!loading && `${dateFrom} ~ ${dateTo} · 글 ${formatNumber(data?.doc_count)}건에서 여러 출처가 함께 다룬 이슈`}
          </p>
        )}
        {data?.truncated && <p className="mt-1 text-sm text-amber-700">글이 많아 최근 5,000건만 반영했습니다.</p>}
      </section>

      {loading && (
        <div className="space-y-3" aria-busy="true">
          {skeletonDue && [0, 1, 2].map((i) => <SkeletonCard key={i} />)}
        </div>
      )}

      {phase === 'ready' && data && (
        <ol className="space-y-3">
          {data.issues.map((issue) => (
            <li key={issue.key}>
              <BriefingIssueCard
                issue={issue}
                summary={summaries[issue.key]}
                onOpenDetail={onOpenDetail}
                onAsk={askAbout}
                onRetrySummary={retrySummary}
              />
            </li>
          ))}
        </ol>
      )}

      {phase === 'empty' && <Notice>이 기간에 여러 출처가 함께 다룬 이슈가 없습니다.</Notice>}
      {phase === 'unavailable' && (
        <Notice action={<RetryButton onClick={retry} className="text-slate-700 ring-slate-200 hover:bg-slate-50" />}>
          지금은 브리핑을 계산할 수 없습니다(데이터 동기화 중일 수 있습니다).
        </Notice>
      )}
      {phase === 'disabled' && <Notice>트렌드 브리핑이 꺼져 있습니다.</Notice>}
      {phase === 'unsupported' && <Notice>서버가 아직 트렌드 브리핑을 지원하지 않습니다.</Notice>}
      {phase === 'unauthorized' && (
        <ErrorBox
          action={
            <button type="button" onClick={onAuthHelp} className={`${actionClass} text-red-700 ring-red-200 hover:bg-red-100`}>
              <KeyRound className="size-3.5" aria-hidden />
              접근 토큰 설정
            </button>
          }
        >
          접근 토큰이 필요하거나 올바르지 않습니다.
        </ErrorBox>
      )}
      {phase === 'error' && (
        <ErrorBox action={<RetryButton onClick={retry} className="text-red-700 ring-red-200 hover:bg-red-100" />}>브리핑을 불러오지 못했습니다.</ErrorBox>
      )}
    </div>
  );
}

export default BriefingView;
