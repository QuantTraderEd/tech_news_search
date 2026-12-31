import { Newspaper } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { API_BASE_URL } from './api/client';
import { ActiveFilterChips } from './components/ActiveFilterChips';
import { BriefingView } from './components/BriefingView';
import { ContentDetailDrawer, type DetailTarget } from './components/ContentDetailDrawer';
import { DateAndSortBar } from './components/DateAndSortBar';
import { Header } from './components/Header';
import { MultiSelectDropdown } from './components/MultiSelectDropdown';
import { NewsFilterBar } from './components/NewsFilterBar';
import { RagAnswerPanel } from './components/RagAnswerPanel';
import { SearchBar } from './components/SearchBar';
import { SearchResults } from './components/SearchResults';
import { SourceTypeTabs } from './components/SourceTypeTabs';
import type { SyncModalSection } from './components/SyncModal';
import { TelegramChannelSelector } from './components/TelegramChannelSelector';
import { TwitterUserSelector } from './components/TwitterUserSelector';
import { useBackendStatus } from './hooks/useBackendStatus';
import { useRagStream } from './hooks/useRagStream';
import { useSearchResults } from './hooks/useSearchResults';
import {
  DEFAULT_SEARCH_STATE,
  clearFilters,
  countActiveFilters,
  getRagRunKey,
  toRagRequest,
  toSearchApiParams,
  useSearchState,
  type AppMode,
  type SearchState,
} from './hooks/useSearchState';
import type { BriefingPeriod, SearchFacets, SourceTypeFilter } from './types/search';
import { normalizeHighlightTerms, termsFromQuery } from './utils/highlight';
import { NEWS_MEDIA_OPTIONS } from './utils/sources';
import { SOURCE_ALL, allTabScope, pickedSources } from './utils/sourceScope';

/**
 * Swapping whole screens keeps the scroll offset of the old one. `instant` because index.css makes scrolling smooth.
 * Call it after the history entry is pushed: the browser stores the offset of the page being left at that moment.
 */
function scrollToTop() {
  window.scrollTo({ top: 0, behavior: 'instant' });
}

export default function App() {
  const { state, update, replaceAll } = useSearchState();
  const backend = useBackendStatus();
  const {
    session,
    isRunning,
    start: startRag,
    askFollowup,
    retryTurn,
    stop: stopRag,
    restore: restoreRag,
  } = useRagStream();

  const [refreshToken, setRefreshToken] = useState(0);
  const [briefingPeriod, setBriefingPeriod] = useState<BriefingPeriod>('daily');
  const [detail, setDetail] = useState<DetailTarget | null>(null);
  const [syncOpen, setSyncOpen] = useState(false);
  const [syncSection, setSyncSection] = useState<SyncModalSection>('sync');
  const resultsRef = useRef<HTMLDivElement>(null);

  const isRag = state.mode === 'rag';
  const isBriefing = state.mode === 'briefing';
  const stats = backend.stats;

  // ---- Keyword search -------------------------------------------------------------------------
  const searchParams = useMemo(() => toSearchApiParams(state), [state]);
  const search = useSearchResults(searchParams, state.mode === 'search', refreshToken);

  const searchTerms = useMemo(() => {
    const echo = search.data?.query;
    const fromQuery = termsFromQuery(state.q);
    if (echo && echo.q.trim() === state.q.trim()) return normalizeHighlightTerms([...echo.expanded_terms, ...fromQuery]);
    return normalizeHighlightTerms(fromQuery);
  }, [search.data, state.q]);

  // ---- RAG ------------------------------------------------------------------------------------
  const ragKey = useMemo(() => getRagRunKey(state), [state]);

  // Back / Forward to a previously answered question + filter set → restore the cached answer.
  useEffect(() => {
    if (!isRag || !state.q || isRunning || session?.key === ragKey) return;
    restoreRag(ragKey);
  }, [isRag, state.q, ragKey, isRunning, session?.key, restoreRag]);

  const ragStale = session !== null && session.key !== ragKey;

  // ---- Handlers -------------------------------------------------------------------------------
  const handleSubmit = useCallback(
    (q: string) => {
      const next = update({ q });
      if (next.mode === 'rag' && next.q) startRag(toRagRequest(next), getRagRunKey(next));
    },
    [update, startRag],
  );

  const handleAsk = useCallback(
    (question: string) => {
      const next = update({ mode: 'rag', q: question });
      if (next.q) startRag(toRagRequest(next), getRagRunKey(next));
    },
    [update, startRag],
  );

  const handleRunRag = useCallback(() => {
    if (state.q) startRag(toRagRequest(state), ragKey);
  }, [state, ragKey, startRag]);

  // F1-2: same question without the comparison. Its own history entry, so Back shows the comparison from the cache.
  const handleDisableCompare = useCallback(() => {
    const next = update({ compare: 'off' });
    if (next.q) startRag(toRagRequest(next), getRagRunKey(next));
  }, [update, startRag]);

  const handleClear = useCallback(() => {
    if (state.mode === 'search' && state.q) update({ q: '' });
  }, [state.mode, state.q, update]);

  // Switching between keyword search and AI analysis starts from an empty search box: a keyword is
  // not a question (and vice versa). Re-selecting the active tab keeps the current query.
  const handleModeChange = useCallback(
    (mode: AppMode) => {
      if (mode !== state.mode) update({ mode, q: '' });
    },
    [state.mode, update],
  );
  const handleTabChange = useCallback((source_type: SourceTypeFilter) => update({ source_type }), [update]);
  const handleFilterPatch = useCallback((patch: Partial<SearchState>) => update(patch), [update]);
  const handleResetFilters = useCallback(() => replaceAll(clearFilters(state)), [replaceAll, state]);

  // Trend briefing (F1-3): its own screen without query or filters. Toggling it off lands on the first search screen;
  // Back returns to whatever was open before.
  const handleToggleBriefing = useCallback(() => {
    replaceAll({ ...DEFAULT_SEARCH_STATE, mode: isBriefing ? 'search' : 'briefing' });
    scrollToTop();
  }, [replaceAll, isBriefing]);
  const handleBriefingAsk = useCallback(
    (question: string, date_from: string, date_to: string) => {
      const next = replaceAll({ ...DEFAULT_SEARCH_STATE, mode: 'rag', q: question, date_from, date_to });
      scrollToTop();
      startRag(toRagRequest(next), getRagRunKey(next));
    },
    [replaceAll, startRag],
  );

  const handlePageChange = useCallback(
    (page: number) => {
      update({ page });
      resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    },
    [update],
  );

  const openSync = useCallback((section: SyncModalSection = 'sync') => {
    setSyncSection(section);
    setSyncOpen(true);
  }, []);
  const closeSync = useCallback(() => setSyncOpen(false), []);
  const openTokenSettings = useCallback(() => openSync('tokens'), [openSync]);

  const { refresh: refreshBackend } = backend;
  const refreshAll = useCallback(() => {
    refreshBackend();
    setRefreshToken((n) => n + 1);
  }, [refreshBackend]);

  const openSearchDetail = useCallback((id: number) => setDetail({ id, terms: searchTerms }), [searchTerms]);
  const openRagDetail = useCallback((id: number, terms: string[]) => setDetail({ id, terms }), []);
  const openBriefingDetail = useCallback((id: number) => setDetail({ id, terms: [] }), []);
  const closeDetail = useCallback(() => setDetail(null), []);

  // ---- Derived view data ----------------------------------------------------------------------
  const facets = search.data?.facets;
  const tabCounts: SearchFacets | null = isRag
    ? stats
      ? { all: stats.totals.all, news: stats.totals.news, twitter: stats.totals.twitter, telegram: stats.totals.telegram }
      : null
    : facets
      ? // The 전체 통합 badge counts what that tab lists: only the specified types, when any is.
        { ...facets, all: allTabScope(state).reduce((sum, type) => sum + facets[type], 0) }
      : null;

  const activeFilterCount = countActiveFilters(state);

  const mediaOptions = useMemo(() => {
    const fromStats = stats?.news_sources ?? [];
    const base = NEWS_MEDIA_OPTIONS.map((m) => {
      const s = fromStats.find((x) => x.source === m.source);
      return { value: m.source, label: s?.label ?? m.label, count: s?.count };
    });
    const extra = fromStats
      .filter((s) => !NEWS_MEDIA_OPTIONS.some((m) => m.source === s.source))
      .map((s) => ({ value: s.source, label: s.label, count: s.count as number | undefined }));
    return [...base, ...extra];
  }, [stats]);

  const combinedSourceFilters =
    state.source_type === 'all' ? (
      <>
        <MultiSelectDropdown
          label="📰 뉴스 매체"
          options={mediaOptions}
          selected={state.media}
          onChange={(media) => update({ media })}
          searchPlaceholder="매체 검색"
          allValue={SOURCE_ALL}
        />
        <TwitterUserSelector users={stats?.twitter_users ?? null} selected={state.twitter_user} onChange={(twitter_user) => update({ twitter_user })} variant="compact" />
        <TelegramChannelSelector
          channels={stats?.telegram_channels ?? null}
          selected={state.telegram_channel}
          onChange={(telegram_channel) => update({ telegram_channel })}
          variant="compact"
        />
      </>
    ) : undefined;

  return (
    <div className="min-h-screen">
      <Header
        health={backend.health}
        stats={stats}
        healthError={backend.healthError}
        loading={backend.loading}
        syncOpen={syncOpen}
        syncSection={syncSection}
        onOpenSync={openSync}
        onCloseSync={closeSync}
        onSynced={refreshAll}
        onTokensSaved={refreshAll}
        briefingActive={isBriefing}
        onToggleBriefing={handleToggleBriefing}
      />

      <main className="mx-auto max-w-6xl space-y-4 px-4 py-5 sm:px-6 sm:py-6">
        {isBriefing ? (
          <BriefingView
            period={briefingPeriod}
            onPeriodChange={setBriefingPeriod}
            refreshToken={refreshToken}
            onOpenDetail={openBriefingDetail}
            onAsk={handleBriefingAsk}
            onAuthHelp={openTokenSettings}
          />
        ) : (
          <>
            <SearchBar
              mode={state.mode}
              query={state.q}
              expandSynonyms={state.expand_synonyms}
              ragRunning={isRunning}
              onModeChange={handleModeChange}
              onSubmit={handleSubmit}
              onClear={handleClear}
              onToggleSynonyms={(expand_synonyms) => update({ expand_synonyms })}
              onStop={stopRag}
            />

            <section className="rounded-2xl border border-slate-200 bg-white shadow-sm">
              <div className="px-3 pt-1.5 sm:px-5">
                <SourceTypeTabs
                  value={state.source_type}
                  onChange={handleTabChange}
                  counts={tabCounts}
                  countsAreTotals={isRag}
                  loading={!isRag && search.loading}
                />
              </div>
              <div className="space-y-3.5 p-4 sm:p-5">
                {state.source_type === 'news' && (
                  <NewsFilterBar
                    newsSources={stats?.news_sources ?? null}
                    categories={stats?.categories ?? null}
                    media={pickedSources(state.media)}
                    category={state.category}
                    onChange={handleFilterPatch}
                  />
                )}
                {state.source_type === 'twitter' && (
                  <TwitterUserSelector users={stats?.twitter_users ?? null} selected={state.twitter_user} onChange={(twitter_user) => update({ twitter_user })} />
                )}
                {state.source_type === 'telegram' && (
                  <TelegramChannelSelector
                    channels={stats?.telegram_channels ?? null}
                    selected={state.telegram_channel}
                    onChange={(telegram_channel) => update({ telegram_channel })}
                  />
                )}
                <DateAndSortBar
                  mode={state.mode}
                  dateFrom={state.date_from}
                  dateTo={state.date_to}
                  sort={state.sort}
                  hasQuery={state.q.trim().length > 0}
                  hasSummary={state.has_summary}
                  hasImages={state.has_images}
                  onChange={handleFilterPatch}
                  sourceFilters={combinedSourceFilters}
                  activeFilterCount={activeFilterCount}
                  onResetFilters={handleResetFilters}
                  minDate={stats?.date_range.min_date}
                  maxDate={stats?.date_range.max_date}
                  sourceType={state.source_type}
                  retention={stats?.retention}
                />
                <ActiveFilterChips state={state} stats={stats} onChange={handleFilterPatch} />
              </div>
            </section>

            <div ref={resultsRef} className="scroll-mt-24">
              {isRag ? (
                <RagAnswerPanel
                  session={session}
                  stale={ragStale}
                  question={state.q}
                  onRun={handleRunRag}
                  onStop={stopRag}
                  onAsk={handleAsk}
                  onFollowup={askFollowup}
                  onRetryTurn={retryTurn}
                  onDisableCompare={handleDisableCompare}
                  onOpenDetail={openRagDetail}
                  onAuthHelp={openTokenSettings}
                />
              ) : (
                <SearchResults
                  data={search.data}
                  loading={search.loading}
                  error={search.error}
                  terms={searchTerms}
                  query={state.q}
                  expandSynonyms={state.expand_synonyms}
                  activeFilterCount={activeFilterCount}
                  onPageChange={handlePageChange}
                  onOpenDetail={openSearchDetail}
                  onResetFilters={handleResetFilters}
                  onEnableSynonyms={() => update({ expand_synonyms: true })}
                  onAuthHelp={openTokenSettings}
                  dateTo={state.date_to}
                  retention={stats?.retention}
                />
              )}
            </div>
          </>
        )}
      </main>

      <footer className="mx-auto max-w-6xl px-4 pb-8 pt-2 text-xs text-slate-400 sm:px-6">
        <p className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <Newspaper className="size-3.5" aria-hidden />
          <span>Tech Radar · ZDNet Korea · 디일렉 · 전자신문 · X · Telegram</span>
          <span className="text-slate-300">|</span>
          <span>API {API_BASE_URL || '/api/v1 (same-origin proxy)'}</span>
          {stats?.date_range.min_date && (
            <>
              <span className="text-slate-300">|</span>
              {stats.retention ? (
                <span>
                  검색 기간 {stats.date_range.min_date} ~ {stats.date_range.max_date} · 최근{' '}
                  {stats.retention.retention_months}개월 보관 ({stats.retention.floor_date} 이전 글은 월별 보관 파일에
                  있습니다)
                </span>
              ) : (
                <span>
                  수집 기간 {stats.date_range.min_date} ~ {stats.date_range.max_date}
                </span>
              )}
            </>
          )}
        </p>
      </footer>

      <ContentDetailDrawer target={detail} onClose={closeDetail} />
    </div>
  );
}
