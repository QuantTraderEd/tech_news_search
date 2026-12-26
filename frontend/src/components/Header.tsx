import { Brain, ChartColumn, Clock, Newspaper, RefreshCw, Search, WifiOff } from 'lucide-react';
import type { MouseEvent, ReactNode } from 'react';

import type { ApiError } from '../api/client';
import type { HealthResponse, StatsResponse, SyncResponse } from '../types/search';
import { formatDateTime, formatNumber, formatRelativeTime } from '../utils/format';
import { SyncModal, type SyncModalSection } from './SyncModal';

export interface HeaderProps {
  health: HealthResponse | null;
  stats: StatsResponse | null;
  healthError: ApiError | null;
  loading: boolean;
  syncOpen: boolean;
  syncSection: SyncModalSection;
  onOpenSync: (section?: SyncModalSection) => void;
  onCloseSync: () => void;
  onSynced: (result: SyncResponse) => void;
  onTokensSaved: () => void;
  onHome: () => void;
  /** The trend briefing screen is open (F1-3). */
  briefingActive: boolean;
  onToggleBriefing: () => void;
}

function CountBadge({ icon, label, value, className }: { icon: ReactNode; label: string; value: number | null; className: string }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs font-medium ring-1 ring-inset ${className}`} title={`${label} 색인 건수`}>
      {icon}
      <span className="hidden sm:inline">{label}</span>
      <b className="tabular-nums">{value === null ? '–' : formatNumber(value)}</b>
    </span>
  );
}

/** Where the logo links to. Relative, so `링크 주소 복사` gives the home of whichever host served this page. */
const HOME_HREF = '/';

/** A click the browser should handle itself: new tab / new window / download (modifier keys) or a non-primary button. */
function isModifiedClick(event: MouseEvent): boolean {
  return event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey;
}

/** Service title (a link to the site home), 3-source index + embedding counts, last sync time, the `[트렌드 브리핑]` toggle, and the `[데이터 동기화]` modal trigger. */
export function Header({
  health,
  stats,
  healthError,
  loading,
  syncOpen,
  syncSection,
  onOpenSync,
  onCloseSync,
  onSynced,
  onTokensSaved,
  onHome,
  briefingActive,
  onToggleBriefing,
}: HeaderProps) {
  const totals = stats?.totals ?? health?.totals ?? null;
  const lastSynced = stats?.last_synced_at ?? health?.last_synced_at ?? null;
  const online = health !== null && !healthError;

  // The logo is a real link, so the browser menu offers `링크 주소 복사`. A plain click still resets the app in place.
  const handleHomeClick = (event: MouseEvent<HTMLAnchorElement>) => {
    if (isModifiedClick(event)) return;
    event.preventDefault();
    onHome();
  };

  return (
    <>
    <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-2 gap-y-2 px-4 py-3 sm:px-6 lg:gap-x-4">
        <a href={HOME_HREF} onClick={handleHomeClick} className="flex items-center gap-2.5 text-left" aria-label="Tech Radar 홈">
          <span className="flex size-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-600 to-sky-500 text-white shadow-md shadow-indigo-500/25">
            <Search className="size-[18px]" strokeWidth={2.5} aria-hidden />
          </span>
          <span>
            <span className="block text-[15px] font-extrabold tracking-tight text-slate-900 sm:text-base">Tech Radar</span>
            <span className="block text-[11px] font-medium text-slate-500">뉴스 · X · 텔레그램 통합 검색 & AI 분석</span>
          </span>
        </a>

        <div className="order-3 flex w-full flex-wrap items-center gap-1.5 sm:order-2 sm:w-auto sm:flex-1 sm:justify-center">
          <CountBadge
            icon={<Newspaper className="size-3.5" aria-hidden />}
            label="뉴스"
            value={totals?.news ?? null}
            className="bg-rose-50 text-rose-700 ring-rose-100"
          />
          <CountBadge
            icon={<span className="text-[13px] font-black leading-none">𝕏</span>}
            label="X"
            value={totals?.twitter ?? null}
            className="bg-slate-100 text-slate-800 ring-slate-200"
          />
          <CountBadge
            icon={<span className="text-[12px] leading-none">✈️</span>}
            label="텔레그램"
            value={totals?.telegram ?? null}
            className="bg-sky-50 text-sky-700 ring-sky-100"
          />
          <CountBadge
            icon={<Brain className="size-3.5" aria-hidden />}
            label="임베딩"
            value={totals?.embedded ?? null}
            className="bg-violet-50 text-violet-700 ring-violet-100"
          />
          <span
            className={`ml-1 inline-flex items-center gap-1 text-[11px] md:hidden ${online ? 'text-slate-500' : 'text-red-600'}`}
            title={lastSynced ? formatDateTime(lastSynced) : undefined}
          >
            {online ? <Clock className="size-3" aria-hidden /> : <WifiOff className="size-3" aria-hidden />}
            {online ? `동기화 ${lastSynced ? formatRelativeTime(lastSynced) : '기록 없음'}` : loading ? 'API 확인 중…' : 'API 연결 실패'}
          </span>
        </div>

        <div className="order-2 ml-auto flex items-center gap-2 sm:order-3">
          <div className="hidden text-right md:block">
            {online ? (
              <p className="flex items-center justify-end gap-1.5 text-[11px] font-medium text-emerald-600">
                <span className="size-1.5 rounded-full bg-emerald-500" aria-hidden />
                API 연결됨 · {health?.storage_mode}
              </p>
            ) : (
              <p className="flex items-center justify-end gap-1.5 text-[11px] font-medium text-red-600" title={healthError?.detail}>
                <WifiOff className="size-3" aria-hidden />
                {loading ? 'API 확인 중…' : 'API 연결 실패'}
              </p>
            )}
            <p className="flex items-center justify-end gap-1 text-[11px] text-slate-500" title={lastSynced ? formatDateTime(lastSynced) : undefined}>
              <Clock className="size-3" aria-hidden />
              마지막 동기화 {lastSynced ? formatRelativeTime(lastSynced) : '기록 없음'}
            </p>
          </div>
          <button
            type="button"
            onClick={onToggleBriefing}
            aria-pressed={briefingActive}
            aria-label="트렌드 브리핑"
            title="트렌드 브리핑"
            className={`inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg px-2.5 text-[13px] font-semibold whitespace-nowrap shadow-sm ring-1 transition ring-inset focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 xl:px-3 ${
              briefingActive ? 'bg-indigo-50 text-indigo-700 ring-indigo-300' : 'bg-white text-slate-700 ring-slate-200 hover:bg-slate-50'
            }`}
          >
            <ChartColumn className="size-4" aria-hidden />
            {/* Labels grow with the width: any wider and the count badges wrap, which makes the sticky header taller. */}
            <span className="hidden xl:inline">트렌드 브리핑</span>
          </button>
          <button
            type="button"
            onClick={() => onOpenSync('sync')}
            aria-label="데이터 동기화"
            className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-slate-900 px-3 text-[13px] font-semibold text-white shadow-sm transition hover:bg-slate-800"
          >
            <RefreshCw className="size-4" aria-hidden />
            <span className="lg:hidden">동기화</span>
            <span className="hidden lg:inline">데이터 동기화</span>
          </button>
        </div>
      </div>
    </header>

    {/* Rendered outside <header>: its backdrop-filter would otherwise become the containing block for the fixed overlay. */}
    <SyncModal open={syncOpen} initialSection={syncSection} onClose={onCloseSync} onSynced={onSynced} onTokensSaved={onTokensSaved} />
    </>
  );
}

export default Header;
