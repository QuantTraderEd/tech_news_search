import { ChevronDown, ExternalLink, Eye, FileText, ImageIcon, Repeat2, Sparkles, UserRound } from 'lucide-react';
import { memo, useState } from 'react';

import { readTelegramMetadata, type SearchItem, type SortOrder } from '../types/search';
import { formatDateTime, formatNumber, splitSummaryLines } from '../utils/format';
import { TELEGRAM_SUMMARY_NOTE, sourceAccentClass, telegramMediaLabel, twitterGroupLabel } from '../utils/sources';
import { safeExternalUrl } from '../utils/url';
import { HighlightText } from './HighlightText';
import { SourceBadge } from './SourceBadge';

export interface ContentCardProps {
  item: SearchItem;
  terms: string[];
  activeSort?: SortOrder;
  onOpenDetail: (id: number) => void;
}

/** Source-differentiated result card (news / X / Telegram) with highlight, AI summary, and links. */
function ContentCardImpl({ item, terms, activeSort, onOpenDetail }: ContentCardProps) {
  const [summaryOpen, setSummaryOpen] = useState(false);
  const url = safeExternalUrl(item.url);
  const summaryLines = splitSummaryLines(item.summary);
  const telegram = item.source_type === 'telegram' ? readTelegramMetadata(item.metadata) : null;
  const groupLabel = item.source_type === 'twitter' ? twitterGroupLabel(item.source_group) : null;
  const mediaLabel = telegram ? telegramMediaLabel(telegram.media_type) : null;
  const when = formatDateTime(item.published_at || item.published_date);
  const viewsHighlighted = activeSort === 'views';
  const forwardsHighlighted = activeSort === 'forwards';

  return (
    <article
      className={`group relative overflow-hidden rounded-2xl border border-slate-200/80 bg-white p-4 pl-5 shadow-sm transition hover:border-slate-300 hover:shadow-md before:absolute before:inset-y-0 before:left-0 before:w-1 sm:p-5 sm:pl-6 ${sourceAccentClass(item.source_type, item.source)}`}
    >
      <header className="flex flex-wrap items-center gap-x-2 gap-y-1.5 text-xs text-slate-500">
        <SourceBadge sourceType={item.source_type} source={item.source} label={item.source_label} />

        {item.source_type === 'news' &&
          item.categories.map((c) => (
            <span key={c} className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">
              #{c}
            </span>
          ))}
        {item.source_type === 'news' && item.author && (
          <span className="inline-flex items-center gap-1">
            <UserRound className="size-3" aria-hidden />
            {item.author} 기자
          </span>
        )}

        {groupLabel && <span className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">{groupLabel}</span>}
        {item.source_type === 'twitter' && item.image_count > 0 && (
          <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600" title="첨부 이미지">
            <ImageIcon className="size-3" aria-hidden />
            {item.image_count}
          </span>
        )}

        {telegram && telegram.views !== null && (
          <span
            className={
              viewsHighlighted
                ? 'inline-flex items-center gap-1 rounded-md bg-sky-100/70 px-1.5 py-0.5 font-semibold tabular-nums text-sky-800 ring-1 ring-inset ring-sky-200'
                : 'inline-flex items-center gap-1 tabular-nums'
            }
            title="조회수"
            aria-label={viewsHighlighted ? `조회수 ${formatNumber(telegram.views)} (현재 정렬 기준)` : `조회수 ${formatNumber(telegram.views)}`}
          >
            <Eye className="size-3.5" aria-hidden />
            {formatNumber(telegram.views)}
          </span>
        )}
        {telegram && telegram.forwards !== null && (
          <span
            className={
              forwardsHighlighted
                ? 'inline-flex items-center gap-1 rounded-md bg-sky-100/70 px-1.5 py-0.5 font-semibold tabular-nums text-sky-800 ring-1 ring-inset ring-sky-200'
                : 'inline-flex items-center gap-1 tabular-nums'
            }
            title="공유수"
            aria-label={
              forwardsHighlighted ? `공유수 ${formatNumber(telegram.forwards)} (현재 정렬 기준)` : `공유수 ${formatNumber(telegram.forwards)}`
            }
          >
            <Repeat2 className="size-3.5" aria-hidden />
            {formatNumber(telegram.forwards)}
          </span>
        )}
        {mediaLabel && <span className="rounded-md bg-sky-50 px-1.5 py-0.5 font-medium text-sky-700">{mediaLabel}</span>}

        {item.has_summary && (
          <span className="inline-flex items-center gap-1 rounded-md bg-violet-50 px-1.5 py-0.5 font-medium text-violet-700">
            <Sparkles className="size-3" aria-hidden />
            AI 요약
          </span>
        )}

        <time className="ml-auto whitespace-nowrap tabular-nums text-slate-400" dateTime={item.published_at || item.published_date}>
          {when}
        </time>
      </header>

      <h3 className="mt-2.5">
        <button
          type="button"
          onClick={() => onOpenDetail(item.id)}
          className="text-left text-[15px] font-semibold leading-snug text-slate-900 decoration-indigo-300 underline-offset-4 hover:text-indigo-700 hover:underline sm:text-base"
        >
          <HighlightText text={item.title} terms={terms} />
        </button>
      </h3>

      {item.snippet && (
        <p className="mt-1.5 line-clamp-3 text-sm leading-6 text-slate-600">
          <HighlightText text={item.snippet} terms={terms} />
        </p>
      )}

      {summaryOpen && summaryLines.length > 0 && (
        <div className="animate-fade-in mt-3 rounded-xl border border-violet-100 bg-violet-50/60 p-3">
          <p className="mb-1.5 flex items-center gap-1 text-xs font-semibold text-violet-700">
            <Sparkles className="size-3.5" aria-hidden />
            AI 3줄 요약
          </p>
          <ul className="space-y-1">
            {summaryLines.map((line, i) => (
              <li key={i} className="flex gap-2 text-sm leading-6 text-slate-700">
                <span className="mt-2.5 size-1 shrink-0 rounded-full bg-violet-400" aria-hidden />
                <span>
                  <HighlightText text={line} terms={terms} />
                </span>
              </li>
            ))}
          </ul>
          {item.source_type === 'telegram' && <p className="mt-1.5 text-xs text-slate-500">{TELEGRAM_SUMMARY_NOTE}</p>}
        </div>
      )}

      <footer className="mt-3 flex flex-wrap items-center gap-2">
        {summaryLines.length > 0 && (
          <button
            type="button"
            onClick={() => setSummaryOpen((v) => !v)}
            aria-expanded={summaryOpen}
            className="inline-flex h-8 items-center gap-1 rounded-lg px-2.5 text-[13px] font-medium text-violet-700 hover:bg-violet-50"
          >
            <Sparkles className="size-3.5" aria-hidden />
            {summaryOpen ? 'AI 요약 접기' : 'AI 3줄 요약'}
            <ChevronDown className={`size-3.5 transition-transform ${summaryOpen ? 'rotate-180' : ''}`} aria-hidden />
          </button>
        )}
        <button
          type="button"
          onClick={() => onOpenDetail(item.id)}
          className="inline-flex h-8 items-center gap-1 rounded-lg px-2.5 text-[13px] font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900"
        >
          <FileText className="size-3.5" aria-hidden />
          전문 보기
        </button>
        {url && (
          <a
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex h-8 items-center gap-1 rounded-lg px-2.5 text-[13px] font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900"
          >
            원문 이동
            <ExternalLink className="size-3.5" aria-hidden />
          </a>
        )}
      </footer>
    </article>
  );
}

export const ContentCard = memo(ContentCardImpl);
export default ContentCard;
