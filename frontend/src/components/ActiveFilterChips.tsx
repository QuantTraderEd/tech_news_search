import { Info, X } from 'lucide-react';

import type { SearchState } from '../hooks/useSearchState';
import type { StatsResponse } from '../types/search';
import { shortChannelLabel } from '../utils/format';
import { NEWS_MEDIA_OPTIONS } from '../utils/sources';
import { SOURCE_ALL } from '../utils/sourceScope';

type FilterPatch = Partial<
  Pick<SearchState, 'media' | 'category' | 'twitter_user' | 'telegram_channel' | 'date_from' | 'date_to' | 'has_summary' | 'has_images' | 'compare'>
>;

export interface ActiveFilterChipsProps {
  state: SearchState;
  stats: StatsResponse | null;
  onChange: (patch: FilterPatch) => void;
}

interface ChipItem {
  key: string;
  label: string;
  className: string;
  remove: FilterPatch;
}

/**
 * Removable summary of every active narrowing filter — including ones set on other tabs, which the
 * backend keeps applying per source type (e.g. a 섹션 filter also narrows `전체 통합` to news).
 */
export function ActiveFilterChips({ state, stats, onChange }: ActiveFilterChipsProps) {
  const mediaLabels = new Map<string, string>([
    ...NEWS_MEDIA_OPTIONS.map((m) => [m.source, m.label] as const),
    ...(stats?.news_sources ?? []).map((s) => [s.source, s.label] as const),
  ]);
  const twitterLabels = new Map((stats?.twitter_users ?? []).map((u) => [u.source, u.label]));
  const telegramLabels = new Map((stats?.telegram_channels ?? []).map((c) => [c.source, shortChannelLabel(c.label)]));

  const items: ChipItem[] = [
    ...state.media.map((m) => ({
      key: `media:${m}`,
      label: m === SOURCE_ALL ? '📰 뉴스 전체' : `📰 ${mediaLabels.get(m) ?? m}`,
      className: 'bg-rose-50 text-rose-700 ring-rose-100',
      remove: { media: state.media.filter((v) => v !== m) },
    })),
    ...state.category.map((c) => ({
      key: `category:${c}`,
      label: `#${c}`,
      className: 'bg-rose-50 text-rose-700 ring-rose-100',
      remove: { category: state.category.filter((v) => v !== c) },
    })),
    ...state.twitter_user.map((u) => ({
      key: `twitter:${u}`,
      label: u === SOURCE_ALL ? '𝕏 X 전체' : `𝕏 ${twitterLabels.get(u) ?? `@${u}`}`,
      className: 'bg-slate-100 text-slate-800 ring-slate-200',
      remove: { twitter_user: state.twitter_user.filter((v) => v !== u) },
    })),
    ...state.telegram_channel.map((c) => ({
      key: `telegram:${c}`,
      label: c === SOURCE_ALL ? '✈️ 텔레그램 전체' : `✈️ ${telegramLabels.get(c) ?? `@${c}`}`,
      className: 'bg-sky-50 text-sky-700 ring-sky-100',
      remove: { telegram_channel: state.telegram_channel.filter((v) => v !== c) },
    })),
  ];
  if (state.date_from || state.date_to) {
    items.push({
      key: 'date',
      label: `🗓 ${state.date_from || '처음'} ~ ${state.date_to || '현재'}`,
      className: 'bg-amber-50 text-amber-800 ring-amber-100',
      remove: { date_from: '', date_to: '' },
    });
  }
  if (state.has_summary) {
    items.push({
      key: 'summary',
      label: '✨ AI 요약 보유',
      className: 'bg-violet-50 text-violet-700 ring-violet-100',
      remove: { has_summary: false },
    });
  }
  if (state.has_images) {
    items.push({
      key: 'images',
      label: '𝕏 이미지 있는 글',
      className: 'bg-slate-100 text-slate-800 ring-slate-200',
      remove: { has_images: false },
    });
  }
  if (state.mode === 'rag' && state.compare === 'off') {
    items.push({
      key: 'compare',
      label: '비교 분석 끔',
      className: 'bg-indigo-50 text-indigo-700 ring-indigo-100',
      remove: { compare: 'auto' },
    });
  }

  if (items.length === 0) return null;

  const hasSourceFilters = state.media.length + state.category.length + state.twitter_user.length + state.telegram_channel.length > 0;

  return (
    <div className="space-y-1.5 border-t border-slate-100 pt-3">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-xs font-semibold text-slate-500">적용된 필터</span>
        {items.map((item) => (
          <span
            key={item.key}
            className={`inline-flex h-7 items-center gap-1 rounded-full pl-2.5 pr-1 text-xs font-medium ring-1 ring-inset ${item.className}`}
          >
            {item.label}
            <button
              type="button"
              onClick={() => onChange(item.remove)}
              className="rounded-full p-0.5 opacity-60 transition hover:bg-black/5 hover:opacity-100"
              aria-label={`${item.label} 필터 제거`}
            >
              <X className="size-3.5" aria-hidden />
            </button>
          </span>
        ))}
      </div>
      {state.source_type === 'all' && hasSourceFilters && (
        <p className="flex items-center gap-1 text-[11px] text-slate-400">
          <Info className="size-3" aria-hidden />
          전체 통합 탭에서 세부 출처를 지정하면, 지정한 출처 유형(뉴스·X·텔레그램)의 결과만 조합해 표시합니다.
        </p>
      )}
    </div>
  );
}

export default ActiveFilterChips;
