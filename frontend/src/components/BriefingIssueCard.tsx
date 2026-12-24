import { MessageCircleQuestion, Newspaper, RotateCcw, Sparkles } from 'lucide-react';
import { memo, useCallback, type ReactNode } from 'react';

import type { IssueSummaryState } from '../hooks/useBriefing';
import { SOURCE_TYPES, type BriefingIssue, type SourceType } from '../types/search';
import { formatNumber } from '../utils/format';
import { SOURCE_TYPE_META } from '../utils/sources';
import { MarkdownLite } from './MarkdownLite';
import { SourceBadge } from './SourceBadge';

export interface BriefingIssueCardProps {
  issue: BriefingIssue;
  summary: IssueSummaryState | undefined;
  onOpenDetail: (id: number) => void;
  /** Start an AI analysis about this issue (receives the title on screen). */
  onAsk: (title: string) => void;
  onRetrySummary: (key: string) => void;
}

/** Same icons and colors as the index counts in the header. */
const COUNT_STYLE: Record<SourceType, { icon: ReactNode; className: string }> = {
  news: { icon: <Newspaper className="size-3.5" />, className: 'bg-rose-50 text-rose-700 ring-rose-100' },
  twitter: { icon: <span className="text-[13px] font-black leading-none">𝕏</span>, className: 'bg-slate-100 text-slate-800 ring-slate-200' },
  telegram: { icon: <span className="text-[12px] leading-none">✈️</span>, className: 'bg-sky-50 text-sky-700 ring-sky-100' },
};

/** Shown under every summary: checks against the sources still found wrong sentences (F1-3 real-call review). */
const SUMMARY_NOTE = 'AI가 대표 글을 요약한 내용이라 틀릴 수 있습니다. 번호를 눌러 원문을 확인하세요.';

const VIEW_LABEL: Record<SourceType, string> = {
  news: '뉴스 보도',
  twitter: 'X 시각',
  telegram: '텔레그램 시각',
};

function TypeCount({ type, count }: { type: SourceType; count: number }) {
  const { icon, className } = COUNT_STYLE[type];
  return (
    <span className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-xs font-medium tabular-nums ring-1 ring-inset ${className}`}>
      <span className="inline-flex" aria-hidden>
        {icon}
      </span>
      <span>{`${SOURCE_TYPE_META[type].shortLabel} ${formatNumber(count)}건`}</span>
    </span>
  );
}

interface SummaryAreaProps {
  issue: BriefingIssue;
  summary: IssueSummaryState;
  onOpenDetail: (id: number) => void;
  onRetry: () => void;
}

function SummaryArea({ issue, summary, onOpenDetail, onRetry }: SummaryAreaProps) {
  const { docs, type_counts: typeCounts } = issue;
  const openCited = useCallback(
    (n: number) => {
      const doc = docs.find((d) => d.number === n);
      if (doc) onOpenDetail(doc.id);
    },
    [docs, onOpenDetail],
  );
  const citeTitle = useCallback(
    (n: number) => {
      const doc = docs.find((d) => d.number === n);
      return doc && `[${n}] ${doc.source_label} · ${doc.title}`;
    },
    [docs],
  );

  if (summary.phase === 'failed') {
    return (
      <div className="mt-3 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-slate-50/60 px-3 py-2.5">
        <p className="text-sm text-slate-500">요약을 만들지 못했습니다.</p>
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-semibold text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <RotateCcw className="size-3.5" aria-hidden />
          다시 시도
        </button>
      </div>
    );
  }

  const { data } = summary;
  const cite = { refCount: docs.length, onCite: openCited, citeTitle };
  return (
    <div className="mt-3 rounded-xl border border-violet-100 bg-violet-50/60 px-3 py-2.5 sm:px-4" aria-busy={data ? undefined : 'true'}>
      <p className="flex items-center gap-1 text-xs font-semibold text-violet-700">
        <Sparkles className="size-3.5" aria-hidden />
        AI 요약
      </p>
      {data ? (
        <>
          <MarkdownLite text={data.overview ?? ''} {...cite} />
          {SOURCE_TYPES.map((type) => {
            const view = data.views[type];
            return (
              view && (
                <div key={type} className="border-t border-violet-100 sm:flex sm:gap-3">
                  <p className="shrink-0 pt-2 text-xs font-bold text-slate-600 sm:w-20 sm:pt-3.5">{VIEW_LABEL[type]}</p>
                  <div className="min-w-0 flex-1">
                    <MarkdownLite text={view} {...cite} />
                  </div>
                </div>
              )
            );
          })}
          <p className="border-t border-violet-100 pt-2 text-xs leading-5 text-slate-500">{SUMMARY_NOTE}</p>
        </>
      ) : (
        // Two blocks about as tall as the overview and the per-source lines (the margin stands in for the note), so the
        // list below barely moves.
        <div className="space-y-3 py-2">
          <div className="skeleton h-56 sm:h-20" />
          <div className={`skeleton mb-12 sm:mb-7 ${VIEWS_SKELETON_CLASS[SOURCE_TYPES.filter((type) => typeCounts[type]).length] ?? ''}`} />
        </div>
      )}
    </div>
  );
}

/** Height reserved for the per-source lines, by the number of source types the issue has (fitted to real summaries). */
const VIEWS_SKELETON_CLASS: Record<number, string> = {
  1: 'h-40 sm:h-14',
  2: 'h-88 sm:h-34',
  3: 'h-120 sm:h-48',
};

/** One issue of the trend briefing: rank, title, source counts, AI summary with [n] badges, and its documents. */
function BriefingIssueCardImpl({ issue, summary, onOpenDetail, onAsk, onRetrySummary }: BriefingIssueCardProps) {
  const title = summary?.data?.title ?? issue.title;
  return (
    <article className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm sm:p-5">
      <div className="flex items-start gap-2.5">
        <span className="inline-flex h-7 shrink-0 items-center rounded-lg bg-indigo-600 px-2 text-[13px] font-bold tabular-nums text-white">
          {issue.rank}위
        </span>
        <h3 className="min-w-0 pt-0.5 text-base font-bold leading-snug text-slate-900 sm:text-[17px]">{title}</h3>
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs text-slate-500">
        <span className="mr-1 font-medium tabular-nums">{`출처 ${formatNumber(issue.source_count)}곳 · 글 ${formatNumber(issue.doc_count)}건`}</span>
        {SOURCE_TYPES.map((type) => {
          const count = issue.type_counts[type] ?? 0;
          return count > 0 && <TypeCount key={type} type={type} count={count} />;
        })}
      </div>

      {summary && summary.phase !== 'off' && (
        <SummaryArea issue={issue} summary={summary} onOpenDetail={onOpenDetail} onRetry={() => onRetrySummary(issue.key)} />
      )}

      <h4 className="mt-4 mb-1.5 text-xs font-bold text-slate-500">대표 글</h4>
      <ol className="space-y-1.5">
        {issue.docs.map((doc) => (
          <li key={doc.id}>
            <button
              type="button"
              onClick={() => onOpenDetail(doc.id)}
              className="flex min-h-10 w-full flex-col items-start gap-1 rounded-lg px-2.5 py-2 text-left ring-1 ring-slate-100 transition hover:bg-slate-50 hover:ring-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 sm:flex-row sm:items-center sm:gap-2.5"
            >
              <span className="flex max-w-full shrink-0 items-center gap-2 text-xs text-slate-500">
                <span className="inline-flex h-5 min-w-5 shrink-0 items-center justify-center rounded-md bg-slate-200 px-1 text-[11px] font-bold tabular-nums text-slate-600">
                  {doc.number}
                </span>
                <SourceBadge sourceType={doc.source_type} source={doc.source} label={doc.source_label} className="min-w-0" />
                <time className="shrink-0 tabular-nums">{doc.published_date}</time>
              </span>
              <span className="line-clamp-2 min-w-0 text-sm font-medium leading-6 text-slate-800">{doc.title}</span>
            </button>
          </li>
        ))}
      </ol>

      <div className="mt-3 flex justify-end">
        <button
          type="button"
          onClick={() => onAsk(title)}
          className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-semibold text-indigo-700 ring-1 ring-indigo-200 transition hover:bg-indigo-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <MessageCircleQuestion className="size-4" aria-hidden />
          AI 분석으로 이어 묻기
        </button>
      </div>
    </article>
  );
}

export const BriefingIssueCard = memo(BriefingIssueCardImpl);
export default BriefingIssueCard;
