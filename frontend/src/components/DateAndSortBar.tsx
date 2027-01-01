import { ArrowUpDown, CalendarDays, ImageIcon, Info, RotateCcw, Sparkles } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';

import { isImageFilterScope, type AppMode, type SearchState } from '../hooks/useSearchState';
import { isTelegramOnlySort, type RetentionInfo, type SortOrder, type SourceTypeFilter } from '../types/search';
import {
  DATE_FILTER_UTC_NOTICE,
  DATE_PRESETS,
  detectDatePreset,
  getPresetRange,
  isValidIsoDate,
  type DatePresetKey,
} from '../utils/date';
import { TELEGRAM_SUMMARY_FILTER_HINT } from '../utils/sources';
import { Chip } from './Chip';

type DateSortPatch = Partial<Pick<SearchState, 'date_from' | 'date_to' | 'sort' | 'has_summary' | 'has_images'>>;

export interface DateAndSortBarProps {
  mode: AppMode;
  dateFrom: string;
  dateTo: string;
  sort: SortOrder | null;
  hasQuery: boolean;
  hasSummary: boolean;
  /** X image filter (F2-4); its toggle shows on the X tab of the keyword search only. */
  hasImages?: boolean;
  onChange: (patch: DateSortPatch) => void;
  /** Combined source dropdowns shown on the `전체 통합` tab (뉴스 매체 ▾ · 𝕏 사용자 ▾ · ✈️ 채널 ▾). */
  sourceFilters?: ReactNode;
  activeFilterCount: number;
  onResetFilters: () => void;
  /** Data date bounds for the custom date pickers. */
  minDate?: string | null;
  maxDate?: string | null;
  /** Current source tab; the Telegram tab explains on the summary toggle that only long posts have AI summaries. */
  sourceType?: SourceTypeFilter;
  /** Retention floor (I5-6): explains on the start date why earlier dates have no documents. */
  retention?: RetentionInfo | null;
}

const SORT_OPTIONS: Array<{ value: SortOrder; label: string }> = [
  { value: 'relevance', label: '관련도순' },
  { value: 'latest', label: '최신순' },
  { value: 'oldest', label: '오래된순' },
];

const TELEGRAM_SORT_OPTIONS: Array<{ value: SortOrder; label: string }> = [
  { value: 'views', label: '조회수순' },
  { value: 'forwards', label: '공유수순' },
];

/** Mirrors backend fallback: relevance without a query and Telegram-only sorts outside Telegram fall back to autoSort. */
export function resolveEffectiveSort(
  sort: SortOrder | null,
  hasQuery: boolean,
  sourceType?: SourceTypeFilter,
): SortOrder {
  const autoSort: SortOrder = hasQuery ? 'relevance' : 'latest';
  if ((sort === 'relevance' && !hasQuery) || (isTelegramOnlySort(sort) && sourceType !== 'telegram')) {
    return autoSort;
  }
  return sort ?? autoSort;
}

interface FilterSwitchProps {
  checked: boolean;
  onToggle: () => void;
  icon: ReactNode;
  label: string;
  title?: string;
  /** Button and track colors while on. */
  onClass: string;
  trackOnClass: string;
}

function FilterSwitch({ checked, onToggle, icon, label, title, onClass, trackOnClass }: FilterSwitchProps) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      title={title}
      onClick={onToggle}
      className={`inline-flex h-8 items-center gap-2 rounded-lg border px-2.5 text-[13px] font-medium transition ${
        checked ? onClass : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
      }`}
    >
      <span className={`relative h-4 w-7 rounded-full transition ${checked ? trackOnClass : 'bg-slate-300'}`} aria-hidden>
        <span
          className={`absolute top-0.5 size-3 rounded-full bg-white shadow transition-all ${checked ? 'left-3.5' : 'left-0.5'}`}
        />
      </span>
      {icon}
      {label}
    </button>
  );
}

/** Period presets (전체/오늘/3일/7일/30일/직접 입력), sort, "AI 요약 있는 항목만" toggle, and the X tab's "이미지 있는 글만". */
export function DateAndSortBar({
  mode,
  dateFrom,
  dateTo,
  sort,
  hasQuery,
  hasSummary,
  hasImages = false,
  onChange,
  sourceFilters,
  activeFilterCount,
  onResetFilters,
  minDate,
  maxDate,
  sourceType,
  retention,
}: DateAndSortBarProps) {
  const detected = detectDatePreset(dateFrom, dateTo);
  const [customOpen, setCustomOpen] = useState(detected === 'custom');

  useEffect(() => {
    if (detected === 'custom') setCustomOpen(true);
  }, [detected]);

  const activePreset: DatePresetKey = customOpen ? 'custom' : detected;
  const isTelegramTab = sourceType === 'telegram';
  const sortOptions = isTelegramTab ? [...SORT_OPTIONS, ...TELEGRAM_SORT_OPTIONS] : SORT_OPTIONS;
  const autoSort: SortOrder = hasQuery ? 'relevance' : 'latest';
  const effectiveSort = resolveEffectiveSort(sort, hasQuery, sourceType);

  const selectPreset = (key: DatePresetKey) => {
    if (key === 'custom') {
      setCustomOpen(true);
      return;
    }
    setCustomOpen(false);
    onChange(getPresetRange(key));
  };

  const setCustomDate = (field: 'date_from' | 'date_to', value: string) => {
    const next = { date_from: dateFrom, date_to: dateTo, [field]: isValidIsoDate(value) ? value : '' };
    if (next.date_from && next.date_to && next.date_from > next.date_to) {
      // Keep the range valid: move the opposite bound.
      if (field === 'date_from') next.date_to = next.date_from;
      else next.date_from = next.date_to;
    }
    onChange(next);
  };

  return (
    <div className="space-y-3">
      {sourceFilters && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-500">출처 조합</span>
          {sourceFilters}
        </div>
      )}

      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 text-xs font-semibold text-slate-500">
            <CalendarDays className="size-3.5" aria-hidden />
            기간
          </span>
          {DATE_PRESETS.map((preset) => (
            <Chip key={preset.key} active={activePreset === preset.key} onClick={() => selectPreset(preset.key)}>
              {preset.label}
            </Chip>
          ))}
          {activePreset === 'custom' && (
            <div className="flex items-center gap-1.5">
              <input
                type="date"
                aria-label="시작일"
                title={
                  retention
                    ? `${retention.floor_date} 이전 글은 검색할 수 없습니다 (최근 ${retention.retention_months}개월 보관)`
                    : undefined
                }
                value={dateFrom}
                min={minDate ?? undefined}
                max={dateTo || maxDate || undefined}
                onChange={(e) => setCustomDate('date_from', e.target.value)}
                className="h-8 rounded-lg border border-slate-200 bg-white px-2 text-[13px] text-slate-700 outline-none focus:border-indigo-300 focus:ring-2 focus:ring-indigo-100"
              />
              <span className="text-slate-400">~</span>
              <input
                type="date"
                aria-label="종료일"
                value={dateTo}
                min={dateFrom || minDate || undefined}
                max={maxDate ?? undefined}
                onChange={(e) => setCustomDate('date_to', e.target.value)}
                className="h-8 rounded-lg border border-slate-200 bg-white px-2 text-[13px] text-slate-700 outline-none focus:border-indigo-300 focus:ring-2 focus:ring-indigo-100"
              />
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {mode === 'search' && (
            <label className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 bg-white pl-2.5 text-[13px] text-slate-600">
              <ArrowUpDown className="size-3.5 text-slate-400" aria-hidden />
              <span className="sr-only">정렬</span>
              <select
                value={effectiveSort}
                onChange={(e) => {
                  const value = e.target.value as SortOrder;
                  onChange({ sort: value === autoSort ? null : value });
                }}
                className="h-full cursor-pointer rounded-lg bg-transparent pr-2 font-medium text-slate-700 outline-none"
              >
                {sortOptions.map((opt) => (
                  <option key={opt.value} value={opt.value} disabled={opt.value === 'relevance' && !hasQuery}>
                    {opt.label}
                    {opt.value === 'relevance' && !hasQuery ? ' (검색어 필요)' : ''}
                  </option>
                ))}
              </select>
            </label>
          )}

          <FilterSwitch
            checked={hasSummary}
            title={sourceType === 'telegram' ? TELEGRAM_SUMMARY_FILTER_HINT : undefined}
            onToggle={() => onChange({ has_summary: !hasSummary })}
            icon={<Sparkles className="size-3.5" aria-hidden />}
            label="AI 요약 있는 항목만"
            onClass="border-violet-200 bg-violet-50 text-violet-700"
            trackOnClass="bg-violet-600"
          />

          {isImageFilterScope(mode, sourceType) && (
            <FilterSwitch
              checked={hasImages}
              onToggle={() => onChange({ has_images: !hasImages })}
              icon={<ImageIcon className="size-3.5" aria-hidden />}
              label="이미지 있는 글만"
              onClass="border-slate-300 bg-slate-100 text-slate-900"
              trackOnClass="bg-slate-800"
            />
          )}

          {activeFilterCount > 0 && (
            <button
              type="button"
              onClick={() => {
                setCustomOpen(false);
                onResetFilters();
              }}
              className="inline-flex h-8 items-center gap-1 rounded-lg px-2 text-[13px] font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-800"
            >
              <RotateCcw className="size-3.5" aria-hidden />
              필터 초기화 ({activeFilterCount})
            </button>
          )}
        </div>
      </div>

      <p className="flex items-center gap-1 text-[11px] text-slate-500">
        <Info className="size-3 shrink-0" aria-hidden />
        {DATE_FILTER_UTC_NOTICE}
      </p>
    </div>
  );
}

export default DateAndSortBar;
