/**
 * Search / RAG UI state ↔ browser URL query-string two-way synchronization.
 *
 * Every condition (mode, q, source_type, media, twitter_user, telegram_channel, category,
 * date_from, date_to, has_summary, has_images, compare, expand_synonyms, sort, page) lives in the URL so results
 * are bookmarkable / shareable, and Back / Forward (`popstate`) restores the exact previous view.
 *
 * Pure helpers (parse / serialize / patch / API mapping) are exported for unit tests.
 */

import { useCallback, useEffect, useRef, useState } from 'react';

import { isTelegramOnlySort, type RagAskRequest, type SearchParams, type SortOrder, type SourceTypeFilter } from '../types/search';
import { isValidIsoDate } from '../utils/date';
import { SOURCE_ALL, apiSourceType, listsFromApiSpelling, pickedSources } from '../utils/sourceScope';

export type AppMode = 'search' | 'rag' | 'briefing';

export interface SearchState {
  mode: AppMode;
  q: string;
  source_type: SourceTypeFilter;
  /** Lowercase news media codes; empty = all. `['all']` (SOURCE_ALL) = the whole type on the `전체 통합` tab (F2-6). */
  media: string[];
  /** Lowercase X handles without '@'; empty = all. `['all']` = the whole type, as in `media`. */
  twitter_user: string[];
  /** Lowercase Telegram channel IDs without '@'; empty = all. `['all']` = the whole type, as in `media`. */
  telegram_channel: string[];
  /** News section labels (case preserved); empty = all. */
  category: string[];
  /** YYYY-MM-DD or '' (unbounded). */
  date_from: string;
  date_to: string;
  has_summary: boolean;
  /** X posts with images only (F2-4); false outside the X tab of the keyword search. */
  has_images: boolean;
  /** AI mode only (F1-2): 'auto' lets the server detect "A vs B" questions, 'off' asks for a plain analysis. */
  compare: 'auto' | 'off';
  expand_synonyms: boolean;
  /** null = backend auto (relevance with a query, latest without). */
  sort: SortOrder | null;
  page: number;
}

export const PAGE_SIZE = 20;
export const MAX_PAGE = 10_000;
export const MAX_QUERY_LENGTH = 500;

export const DEFAULT_SEARCH_STATE: Readonly<SearchState> = Object.freeze({
  mode: 'search',
  q: '',
  source_type: 'all',
  media: [],
  twitter_user: [],
  telegram_channel: [],
  category: [],
  date_from: '',
  date_to: '',
  has_summary: false,
  has_images: false,
  compare: 'auto',
  expand_synonyms: true,
  sort: null,
  page: 1,
} satisfies SearchState);

const SOURCE_TYPE_VALUES: readonly SourceTypeFilter[] = ['all', 'news', 'twitter', 'telegram'];
const SORT_VALUES: readonly SortOrder[] = ['relevance', 'latest', 'oldest', 'views', 'forwards'];

/** Ordered query-string keys (stable, readable URLs). */
export const URL_KEYS = [
  'mode',
  'q',
  'source_type',
  'media',
  'twitter_user',
  'telegram_channel',
  'category',
  'date_from',
  'date_to',
  'has_summary',
  'has_images',
  'compare',
  'expand_synonyms',
  'sort',
  'page',
] as const;

type ListKey = 'media' | 'twitter_user' | 'telegram_channel' | 'category';

/** The image filter (F2-4) exists on the X tab of the keyword search only; AI analysis does not apply it. */
export function isImageFilterScope(mode: AppMode, sourceType: SourceTypeFilter | undefined): boolean {
  return mode === 'search' && sourceType === 'twitter';
}

// ---------------------------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------------------------

function parseBool(raw: string | null, fallback: boolean): boolean {
  if (raw === null) return fallback;
  const value = raw.trim().toLowerCase();
  if (['1', 'true', 'yes', 'on'].includes(value)) return true;
  if (['0', 'false', 'no', 'off'].includes(value)) return false;
  return fallback;
}

/** Normalize a list filter value (CSV string or array) into a clean, deduped array. */
export function normalizeList(raw: string | readonly string[] | null | undefined, key: ListKey): string[] {
  if (raw === null || raw === undefined) return [];
  const parts = typeof raw === 'string' ? raw.split(',') : raw;
  const lower = key !== 'category';
  const stripAt = key === 'twitter_user' || key === 'telegram_channel';
  const seen = new Set<string>();
  const result: string[] = [];
  for (const part of parts) {
    let value = part.trim();
    if (stripAt) value = value.replace(/^@+/, '');
    if (lower) value = value.toLowerCase();
    if (!value || value.toLowerCase() === 'all' || seen.has(value)) continue;
    seen.add(value);
    result.push(value);
  }
  // F2-6: `all` alone in a source list marks the whole type; next to picked sources it is dropped. Sections have none.
  if (result.length === 0 && key !== 'category' && parts.some((part) => part.trim().toLowerCase() === SOURCE_ALL)) {
    return [SOURCE_ALL];
  }
  return result;
}

/** Parse `location.search` (or URLSearchParams) into a fully-sanitized SearchState. */
export function parseSearchState(input: string | URLSearchParams): SearchState {
  const params = typeof input === 'string' ? new URLSearchParams(input.startsWith('?') ? input.slice(1) : input) : input;

  const modeRaw = params.get('mode')?.trim().toLowerCase();
  const sourceTypeRaw = (params.get('source_type') ?? '').trim().toLowerCase();
  const sortRaw = (params.get('sort') ?? '').trim().toLowerCase();
  const pageRaw = Number.parseInt(params.get('page') ?? '', 10);

  let dateFrom = (params.get('date_from') ?? '').trim();
  let dateTo = (params.get('date_to') ?? '').trim();
  if (!isValidIsoDate(dateFrom)) dateFrom = '';
  if (!isValidIsoDate(dateTo)) dateTo = '';
  if (dateFrom && dateTo && dateFrom > dateTo) {
    [dateFrom, dateTo] = [dateTo, dateFrom];
  }

  const sourceType: SourceTypeFilter = (SOURCE_TYPE_VALUES as readonly string[]).includes(sourceTypeRaw)
    ? (sourceTypeRaw as SourceTypeFilter)
    : 'all';
  const parsedSort = (SORT_VALUES as readonly string[]).includes(sortRaw) ? (sortRaw as SortOrder) : null;
  const sort = parsedSort && (sourceType === 'telegram' || !isTelegramOnlySort(parsedSort)) ? parsedSort : null;

  const mode: AppMode = modeRaw === 'rag' || modeRaw === 'briefing' ? modeRaw : 'search';
  const compareRaw = params.get('compare')?.trim().toLowerCase();

  const lists = {
    media: normalizeList(params.get('media'), 'media'),
    twitter_user: normalizeList(params.get('twitter_user'), 'twitter_user'),
    telegram_channel: normalizeList(params.get('telegram_channel'), 'telegram_channel'),
    category: normalizeList(params.get('category'), 'category'),
  };

  return {
    mode,
    q: (params.get('q') ?? '').trim().slice(0, MAX_QUERY_LENGTH),
    source_type: sourceType,
    // F2-6: the API spelling (`source_type=twitter,telegram`) opens the `전체 통합` tab with those types specified.
    ...(listsFromApiSpelling(sourceTypeRaw, lists) ?? lists),
    date_from: dateFrom,
    date_to: dateTo,
    has_summary: parseBool(params.get('has_summary'), DEFAULT_SEARCH_STATE.has_summary),
    has_images: isImageFilterScope(mode, sourceType) && parseBool(params.get('has_images'), DEFAULT_SEARCH_STATE.has_images),
    compare: mode === 'rag' && compareRaw === 'off' ? 'off' : 'auto',
    expand_synonyms: parseBool(params.get('expand_synonyms'), DEFAULT_SEARCH_STATE.expand_synonyms),
    sort,
    page: Number.isFinite(pageRaw) && pageRaw >= 1 ? Math.min(pageRaw, MAX_PAGE) : 1,
  };
}

// ---------------------------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------------------------

/** Serialize to a query string (without '?'); default values are omitted for clean URLs. */
export function serializeSearchState(state: SearchState): string {
  const params = new URLSearchParams();
  for (const key of URL_KEYS) {
    switch (key) {
      case 'mode':
        if (state.mode !== 'search') params.set(key, state.mode);
        break;
      case 'q':
        if (state.q.trim()) params.set(key, state.q.trim());
        break;
      case 'source_type':
        if (state.source_type !== 'all') params.set(key, state.source_type);
        break;
      case 'media':
      case 'twitter_user':
      case 'telegram_channel':
      case 'category': {
        const list = normalizeList(state[key], key);
        if (list.length > 0) params.set(key, list.join(','));
        break;
      }
      case 'date_from':
      case 'date_to':
        if (state[key]) params.set(key, state[key]);
        break;
      case 'has_summary':
        if (state.has_summary) params.set(key, 'true');
        break;
      case 'has_images':
        if (state.has_images && isImageFilterScope(state.mode, state.source_type)) params.set(key, 'true');
        break;
      case 'compare':
        if (state.mode === 'rag' && state.compare === 'off') params.set(key, 'off');
        break;
      case 'expand_synonyms':
        if (!state.expand_synonyms) params.set(key, 'false');
        break;
      case 'sort':
        if (state.sort && (state.source_type === 'telegram' || !isTelegramOnlySort(state.sort))) {
          params.set(key, state.sort);
        }
        break;
      case 'page':
        if (state.page > 1) params.set(key, String(state.page));
        break;
    }
  }
  return params.toString();
}

export function areSearchStatesEqual(a: SearchState, b: SearchState): boolean {
  return serializeSearchState(a) === serializeSearchState(b);
}

/**
 * Apply a partial update. Any change other than `page` (or `mode`) resets pagination to page 1,
 * unless the patch sets `page` explicitly. A `mode` change that drops the image filter resets it too.
 */
export function applySearchStatePatch(prev: SearchState, patch: Partial<SearchState>): SearchState {
  const merged: SearchState = { ...prev, ...patch };
  const next = parseSearchState(serializeSearchState(merged));

  if (patch.page === undefined) {
    const filterChanged = (Object.keys(patch) as Array<keyof SearchState>).some(
      (key) => key !== 'page' && key !== 'mode' && JSON.stringify(prev[key]) !== JSON.stringify(next[key]),
    );
    if (filterChanged || prev.has_images !== next.has_images) next.page = 1;
  }
  return next;
}

/** Clear every narrowing filter (sources, sections, period, summary-only, images-only); keep query, tab, and options. */
export function clearFilters(state: SearchState): SearchState {
  return {
    ...state,
    media: [],
    twitter_user: [],
    telegram_channel: [],
    category: [],
    date_from: '',
    date_to: '',
    has_summary: false,
    has_images: false,
    page: 1,
  };
}

export function countActiveFilters(state: SearchState): number {
  return (
    state.media.length +
    state.twitter_user.length +
    state.telegram_channel.length +
    state.category.length +
    (state.date_from || state.date_to ? 1 : 0) +
    (state.has_summary ? 1 : 0) +
    (state.has_images ? 1 : 0)
  );
}

// ---------------------------------------------------------------------------------------------
// API mapping
// ---------------------------------------------------------------------------------------------

/** A source list for the API: the picked sources, or `all` (no filter). The whole-type marker is not a source. */
function csvOrAll(list: readonly string[]): string {
  const picked = pickedSources(list);
  return picked.length > 0 ? picked.join(',') : 'all';
}

/** Map UI state → GET /api/v1/search query parameters. */
export function toSearchApiParams(state: SearchState, size: number = PAGE_SIZE): SearchParams {
  return {
    q: state.q.trim(),
    source_type: apiSourceType(state.source_type, state),
    media: csvOrAll(state.media),
    twitter_user: csvOrAll(state.twitter_user),
    telegram_channel: csvOrAll(state.telegram_channel),
    category: csvOrAll(state.category),
    date_from: state.date_from || null,
    date_to: state.date_to || null,
    has_summary: state.has_summary,
    // Left out when off, so a search without the filter sends the same request as before.
    ...(state.has_images && isImageFilterScope(state.mode, state.source_type) ? { has_images: true } : {}),
    expand_synonyms: state.expand_synonyms,
    sort: state.sort,
    page: state.page,
    size,
  };
}

/** Map UI state → POST /api/v1/rag/ask body (same source/date filters, no paging). */
export function toRagRequest(state: SearchState, topK = 12): RagAskRequest {
  return {
    question: state.q.trim(),
    source_type: apiSourceType(state.source_type, state),
    media: csvOrAll(state.media),
    twitter_user: csvOrAll(state.twitter_user),
    telegram_channel: csvOrAll(state.telegram_channel),
    category: csvOrAll(state.category),
    date_from: state.date_from || null,
    date_to: state.date_to || null,
    has_summary: state.has_summary,
    top_k: topK,
    ...(state.compare === 'auto' ? { compare: {} } : {}),
  };
}

/** Identity of a RAG run: question + every filter that changes retrieval. */
export function getRagRunKey(state: SearchState): string {
  return JSON.stringify(toRagRequest(state));
}

export function buildLocationUrl(state: SearchState, loc: Pick<Location, 'pathname' | 'hash'> = window.location): string {
  const qs = serializeSearchState(state);
  return `${loc.pathname}${qs ? `?${qs}` : ''}${loc.hash}`;
}

// ---------------------------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------------------------

export interface UpdateOptions {
  /** Use history.replaceState instead of pushState (no new Back entry). */
  replace?: boolean;
}

export interface UseSearchStateResult {
  state: SearchState;
  /** Apply a patch, push a history entry, and return the resulting state. */
  update: (patch: Partial<SearchState>, options?: UpdateOptions) => SearchState;
  /** Replace the whole state (e.g. reset filters). */
  replaceAll: (next: SearchState, options?: UpdateOptions) => SearchState;
}

export function useSearchState(): UseSearchStateResult {
  const [state, setState] = useState<SearchState>(() => parseSearchState(window.location.search));
  const stateRef = useRef(state);

  // Canonicalize the initial URL once (drops invalid / default params) without adding history.
  useEffect(() => {
    const canonical = buildLocationUrl(stateRef.current);
    const current = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    if (canonical !== current) window.history.replaceState(window.history.state, '', canonical);
  }, []);

  // Back / Forward → re-read the URL.
  useEffect(() => {
    const onPopState = () => {
      const next = parseSearchState(window.location.search);
      stateRef.current = next;
      setState(next);
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const commit = useCallback((next: SearchState, options?: UpdateOptions): SearchState => {
    const prev = stateRef.current;
    if (areSearchStatesEqual(prev, next)) return prev;
    stateRef.current = next;
    setState(next);
    const url = buildLocationUrl(next);
    if (options?.replace) window.history.replaceState(null, '', url);
    else window.history.pushState(null, '', url);
    return next;
  }, []);

  const update = useCallback(
    (patch: Partial<SearchState>, options?: UpdateOptions) => commit(applySearchStatePatch(stateRef.current, patch), options),
    [commit],
  );

  const replaceAll = useCallback(
    (next: SearchState, options?: UpdateOptions) => commit(parseSearchState(serializeSearchState(next)), options),
    [commit],
  );

  return { state, update, replaceAll };
}
