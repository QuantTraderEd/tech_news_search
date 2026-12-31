import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import {
  DEFAULT_SEARCH_STATE,
  applySearchStatePatch,
  areSearchStatesEqual,
  clearFilters,
  countActiveFilters,
  getRagRunKey,
  normalizeList,
  parseSearchState,
  serializeSearchState,
  toRagRequest,
  toSearchApiParams,
  useSearchState,
  type SearchState,
} from './useSearchState';

function makeState(patch: Partial<SearchState> = {}): SearchState {
  return { ...DEFAULT_SEARCH_STATE, media: [], twitter_user: [], telegram_channel: [], category: [], ...patch };
}

describe('parseSearchState', () => {
  it('returns defaults for an empty query string', () => {
    expect(parseSearchState('')).toEqual(makeState());
    expect(parseSearchState('?')).toEqual(makeState());
  });

  it('parses every supported key including telegram_channel', () => {
    const state = parseSearchState(
      '?mode=rag&q=DRAM+%EA%B0%80%EA%B2%A9&source_type=telegram&media=zdnet,thelec&twitter_user=SemiAnalysis_,@OmerCheema' +
        '&telegram_channel=@bumgore,Samsung_Global_AI_SW&category=%EB%B0%98%EB%8F%84%EC%B2%B4,SW&date_from=2026-11-01' +
        '&date_to=2026-11-30&has_summary=true&expand_synonyms=false&sort=oldest&page=3',
    );
    expect(state).toEqual<SearchState>({
      mode: 'rag',
      q: 'DRAM 가격',
      source_type: 'telegram',
      media: ['zdnet', 'thelec'],
      twitter_user: ['semianalysis_', 'omercheema'],
      telegram_channel: ['bumgore', 'samsung_global_ai_sw'],
      category: ['반도체', 'SW'],
      date_from: '2026-11-01',
      date_to: '2026-11-30',
      has_summary: true,
      has_images: false,
      compare: 'auto',
      expand_synonyms: false,
      sort: 'oldest',
      page: 3,
    });
  });

  it('sanitizes invalid values to safe defaults', () => {
    const state = parseSearchState(
      'mode=hack&source_type=reddit&sort=random&page=-4&date_from=2026-02-30&date_to=yesterday&has_summary=maybe&expand_synonyms=0',
    );
    expect(state.mode).toBe('search');
    expect(state.source_type).toBe('all');
    expect(state.sort).toBeNull();
    expect(state.page).toBe(1);
    expect(state.date_from).toBe('');
    expect(state.date_to).toBe('');
    expect(state.has_summary).toBe(false);
    expect(state.expand_synonyms).toBe(false);
  });

  it('swaps an inverted date range instead of producing a backend 422', () => {
    const state = parseSearchState('date_from=2026-12-01&date_to=2026-11-01');
    expect(state.date_from).toBe('2026-11-01');
    expect(state.date_to).toBe('2026-12-01');
  });

  it('dedupes list values, drops "all" and empty items, and caps page / query length', () => {
    const state = parseSearchState(`media=all,ZDNET,,zdnet&category=all&page=999999999&q=${'가'.repeat(600)}`);
    expect(state.media).toEqual(['zdnet']);
    expect(state.category).toEqual([]);
    expect(state.page).toBe(10_000);
    expect(state.q).toHaveLength(500);
  });

  it('accepts URLSearchParams input', () => {
    expect(parseSearchState(new URLSearchParams({ q: 'HBM', page: '2' }))).toMatchObject({ q: 'HBM', page: 2 });
  });
});

describe('serializeSearchState', () => {
  it('omits defaults for a clean URL', () => {
    expect(serializeSearchState(makeState())).toBe('');
  });

  it('uses a stable key order and CSV lists', () => {
    const qs = serializeSearchState(
      makeState({
        page: 2,
        q: '엔비디아 HBM',
        mode: 'rag',
        telegram_channel: ['bumgore', 'd_ticker'],
        source_type: 'telegram',
        expand_synonyms: false,
        has_summary: true,
        sort: 'latest',
      }),
    );
    const params = new URLSearchParams(qs);
    expect([...params.keys()]).toEqual(['mode', 'q', 'source_type', 'telegram_channel', 'has_summary', 'expand_synonyms', 'sort', 'page']);
    expect(params.get('telegram_channel')).toBe('bumgore,d_ticker');
    expect(params.get('q')).toBe('엔비디아 HBM');
  });

  it('round-trips through parse → serialize → parse', () => {
    const original = makeState({
      mode: 'rag',
      q: 'CoWoS & HBM3E (TSMC)',
      source_type: 'twitter',
      media: ['etnews'],
      twitter_user: ['semianalysis_', 'dnystedt'],
      telegram_channel: ['growth_semi'],
      category: ['반도체', 'IT'],
      date_from: '2026-10-01',
      date_to: '2026-10-31',
      has_summary: true,
      expand_synonyms: false,
      sort: 'relevance',
      page: 7,
    });
    const reparsed = parseSearchState(serializeSearchState(original));
    expect(reparsed).toEqual(original);
    expect(serializeSearchState(reparsed)).toBe(serializeSearchState(original));
  });

  it('normalizes handles in serialized lists (lowercase, no @)', () => {
    const qs = serializeSearchState(makeState({ twitter_user: ['@SemiAnalysis_', 'semianalysis_'] }));
    expect(new URLSearchParams(qs).get('twitter_user')).toBe('semianalysis_');
  });
});

describe('applySearchStatePatch', () => {
  it('resets page to 1 when a filter changes', () => {
    const prev = makeState({ page: 5, q: 'HBM' });
    expect(applySearchStatePatch(prev, { telegram_channel: ['bumgore'] }).page).toBe(1);
    expect(applySearchStatePatch(prev, { q: 'DRAM' }).page).toBe(1);
  });

  it('keeps page for explicit page changes, mode switches, and no-op patches', () => {
    const prev = makeState({ page: 5, q: 'HBM' });
    expect(applySearchStatePatch(prev, { page: 6 }).page).toBe(6);
    expect(applySearchStatePatch(prev, { mode: 'rag' }).page).toBe(5);
    expect(applySearchStatePatch(prev, { q: 'HBM' }).page).toBe(5);
  });

  it('sanitizes patched values', () => {
    const next = applySearchStatePatch(makeState(), { twitter_user: ['@OmerCheema', 'omercheema'], page: 0 });
    expect(next.twitter_user).toEqual(['omercheema']);
    expect(next.page).toBe(1);
  });
});

describe('API mapping', () => {
  it('maps empty lists to "all" and blank dates to null for GET /search', () => {
    expect(toSearchApiParams(makeState({ q: '  HBM ' }))).toEqual({
      q: 'HBM',
      source_type: 'all',
      media: 'all',
      twitter_user: 'all',
      telegram_channel: 'all',
      category: 'all',
      date_from: null,
      date_to: null,
      has_summary: false,
      expand_synonyms: true,
      sort: null,
      page: 1,
      size: 20,
    });
  });

  it('joins multi-select filters as CSV', () => {
    const params = toSearchApiParams(makeState({ media: ['zdnet', 'etnews'], telegram_channel: ['bumgore', 'd_ticker'], page: 2 }));
    expect(params.media).toBe('zdnet,etnews');
    expect(params.telegram_channel).toBe('bumgore,d_ticker');
    expect(params.page).toBe(2);
  });

  it('builds a RAG request with the same filters and a stable run key', () => {
    const state = makeState({ mode: 'rag', q: 'DRAM 가격 추이 및 분석', telegram_channel: ['bumgore'], date_from: '2026-11-01' });
    expect(toRagRequest(state)).toEqual({
      question: 'DRAM 가격 추이 및 분석',
      source_type: 'all',
      media: 'all',
      twitter_user: 'all',
      telegram_channel: 'bumgore',
      category: 'all',
      date_from: '2026-11-01',
      date_to: null,
      has_summary: false,
      top_k: 12,
      compare: {},
    });
    // Paging / sort / synonyms do not affect RAG retrieval → same key.
    expect(getRagRunKey({ ...state, page: 4, sort: 'oldest' })).toBe(getRagRunKey(state));
    expect(getRagRunKey({ ...state, telegram_channel: [] })).not.toBe(getRagRunKey(state));
  });
});

describe('filter helpers', () => {
  it('normalizeList handles category case and handle prefixes', () => {
    expect(normalizeList('@D_Ticker, bumgore ,@d_ticker', 'telegram_channel')).toEqual(['d_ticker', 'bumgore']);
    expect(normalizeList(['SW', 'sw', 'IT'], 'category')).toEqual(['SW', 'sw', 'IT']);
  });

  it('clearFilters keeps query, tab, mode, sort and synonym options', () => {
    const state = makeState({
      mode: 'rag',
      q: 'HBM',
      source_type: 'news',
      media: ['zdnet'],
      category: ['반도체'],
      date_from: '2026-11-01',
      has_summary: true,
      sort: 'oldest',
      expand_synonyms: false,
      page: 3,
    });
    expect(countActiveFilters(state)).toBe(4);
    const cleared = clearFilters(state);
    expect(countActiveFilters(cleared)).toBe(0);
    expect(cleared).toMatchObject({ mode: 'rag', q: 'HBM', source_type: 'news', sort: 'oldest', expand_synonyms: false, page: 1 });
  });

  it('areSearchStatesEqual compares canonical forms', () => {
    expect(areSearchStatesEqual(makeState({ media: ['ZDNET'] }), makeState({ media: ['zdnet'] }))).toBe(true);
    expect(areSearchStatesEqual(makeState({ q: 'a' }), makeState({ q: 'b' }))).toBe(false);
  });
});

describe('useSearchState (URL two-way sync)', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '/');
  });
  afterEach(() => {
    window.history.replaceState(null, '', '/');
  });

  it('initializes from the URL and canonicalizes it', () => {
    window.history.replaceState(null, '', '/?page=1&q=HBM&source_type=bogus&twitter_user=@SemiAnalysis_');
    const { result } = renderHook(() => useSearchState());
    expect(result.current.state).toMatchObject({ q: 'HBM', source_type: 'all', twitter_user: ['semianalysis_'], page: 1 });
    expect(window.location.search).toBe('?q=HBM&twitter_user=semianalysis_');
  });

  it('pushes history entries on update and restores state on popstate', () => {
    const { result } = renderHook(() => useSearchState());
    const initialLength = window.history.length;

    act(() => {
      result.current.update({ q: '엔비디아', source_type: 'telegram' });
    });
    expect(new URLSearchParams(window.location.search).get('q')).toBe('엔비디아');
    expect(window.location.search).toContain('source_type=telegram');
    expect(window.history.length).toBe(initialLength + 1);

    act(() => {
      result.current.update({ page: 2 }, { replace: true });
    });
    expect(window.history.length).toBe(initialLength + 1);
    expect(result.current.state.page).toBe(2);

    // Simulate the browser Back button landing on an earlier URL.
    act(() => {
      window.history.replaceState(null, '', '/?mode=rag&q=DRAM&telegram_channel=bumgore');
      window.dispatchEvent(new PopStateEvent('popstate'));
    });
    expect(result.current.state).toMatchObject({ mode: 'rag', q: 'DRAM', telegram_channel: ['bumgore'], page: 1 });
  });

  it('does not push a new entry for a no-op update', () => {
    const { result } = renderHook(() => useSearchState());
    const before = window.history.length;
    act(() => {
      result.current.update({ q: '' });
    });
    expect(window.history.length).toBe(before);
  });
});

describe('Telegram engagement sort URL & state sync (F2-4)', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '/');
  });
  afterEach(() => {
    window.history.replaceState(null, '', '/');
  });

  it('round-trips views and forwards when source_type is telegram', () => {
    for (const sort of ['views', 'forwards'] as const) {
      const parsed = parseSearchState(`?source_type=telegram&sort=${sort}`);
      expect(parsed.source_type).toBe('telegram');
      expect(parsed.sort).toBe(sort);
      expect(serializeSearchState(parsed)).toBe(`source_type=telegram&sort=${sort}`);
    }
  });

  it('normalizes views and forwards to null outside the telegram tab', () => {
    expect(parseSearchState('?source_type=news&sort=views').sort).toBeNull();
    expect(parseSearchState('?sort=forwards').sort).toBeNull();
    expect(parseSearchState('?source_type=twitter&sort=views').sort).toBeNull();

    // Defensive serialization also strips Telegram-only sorts outside telegram.
    expect(serializeSearchState(makeState({ source_type: 'news', sort: 'views' }))).toBe('source_type=news');
    expect(serializeSearchState(makeState({ source_type: 'all', sort: 'forwards' }))).toBe('');
  });

  it('resets sort and page when leaving telegram, and preserves sort across intra-tab filter edits', () => {
    const prev = makeState({ source_type: 'telegram', sort: 'views', page: 3, telegram_channel: ['bumgore'] });

    expect(applySearchStatePatch(prev, { source_type: 'news' })).toMatchObject({
      source_type: 'news',
      sort: null,
      page: 1,
    });

    expect(applySearchStatePatch(prev, { q: 'HBM' })).toMatchObject({ source_type: 'telegram', sort: 'views', page: 1 });
    expect(applySearchStatePatch(prev, { date_from: '2026-11-01' })).toMatchObject({
      source_type: 'telegram',
      sort: 'views',
      page: 1,
    });
    expect(applySearchStatePatch(prev, { telegram_channel: ['d_ticker'] })).toMatchObject({
      source_type: 'telegram',
      sort: 'views',
      page: 1,
    });

    const cleared = clearFilters({ ...prev, date_from: '2026-11-01', has_summary: true });
    expect(cleared).toMatchObject({ source_type: 'telegram', sort: 'views', page: 1, telegram_channel: [] });
  });

  it('keeps getRagRunKey invariant across views and forwards sorts', () => {
    const base = makeState({ mode: 'rag', q: 'DRAM 수급', source_type: 'telegram' });
    expect(getRagRunKey({ ...base, sort: 'views' })).toBe(getRagRunKey(base));
    expect(getRagRunKey({ ...base, sort: 'forwards' })).toBe(getRagRunKey(base));
  });

  it('clears Telegram sort when switching to news and restores it on popstate', () => {
    window.history.replaceState(null, '', '/?source_type=telegram&sort=views&page=3');
    const { result } = renderHook(() => useSearchState());
    expect(result.current.state).toMatchObject({ source_type: 'telegram', sort: 'views', page: 3 });

    act(() => {
      result.current.update({ source_type: 'news' });
    });
    expect(result.current.state).toMatchObject({ source_type: 'news', sort: null, page: 1 });
    expect(window.location.search).toBe('?source_type=news');

    // Simulate browser Back landing back on the previous Telegram views-sorted page.
    act(() => {
      window.history.replaceState(null, '', '/?source_type=telegram&sort=views&page=3');
      window.dispatchEvent(new PopStateEvent('popstate'));
    });
    expect(result.current.state).toMatchObject({ source_type: 'telegram', sort: 'views', page: 3 });

    // Simulate browser Forward returning to the news tab without sort.
    act(() => {
      window.history.replaceState(null, '', '/?source_type=news');
      window.dispatchEvent(new PopStateEvent('popstate'));
    });
    expect(result.current.state).toMatchObject({ source_type: 'news', sort: null, page: 1 });
  });
});

describe('trend briefing mode (F1-3)', () => {
  it('F1: reads mode=briefing and writes nothing but the mode back', () => {
    const state = parseSearchState('?mode=briefing');
    expect(state).toEqual(makeState({ mode: 'briefing' }));
    expect(serializeSearchState(state)).toBe('mode=briefing');
    expect(parseSearchState('?mode=hack').mode).toBe('search');
  });
});

describe('compare (F1-2)', () => {
  it('lives in the URL only as compare=off in AI mode', () => {
    expect(parseSearchState('?mode=rag&q=a').compare).toBe('auto');
    expect(parseSearchState('?mode=rag&q=a&compare=OFF').compare).toBe('off');
    expect(parseSearchState('?mode=rag&q=a&compare=on').compare).toBe('auto');
    expect(parseSearchState('?q=a&compare=off').compare).toBe('auto'); // 키워드 검색 화면
    const off = makeState({ mode: 'rag', q: 'a vs b', compare: 'off' });
    expect(serializeSearchState(off)).toBe('mode=rag&q=a+vs+b&compare=off');
    expect(serializeSearchState({ ...off, compare: 'auto' })).toBe('mode=rag&q=a+vs+b');
    expect(applySearchStatePatch(off, { mode: 'search' }).compare).toBe('auto');
    expect(clearFilters(off).compare).toBe('off');
    expect(countActiveFilters(off)).toBe(0);
  });

  it('never writes compare=off outside AI mode', () => {
    expect(serializeSearchState(makeState({ mode: 'search', q: 'a', compare: 'off' }))).toBe('q=a');
    expect(serializeSearchState(makeState({ mode: 'briefing', compare: 'off' }))).toBe('mode=briefing');
  });

  it('sends compare: {} unless turned off', () => {
    const auto = makeState({ mode: 'rag', q: 'a vs b' });
    expect(toRagRequest(auto).compare).toEqual({});
    expect('compare' in toRagRequest({ ...auto, compare: 'off' })).toBe(false);
    expect(getRagRunKey({ ...auto, compare: 'off' })).not.toBe(getRagRunKey(auto));
  });
});

describe('X image filter (F2-4)', () => {
  const ON = '?source_type=twitter&has_images=true';

  it('reads and writes has_images on the X tab of the keyword search, right after has_summary', () => {
    expect(parseSearchState(ON)).toEqual(makeState({ source_type: 'twitter', has_images: true }));
    expect(serializeSearchState(parseSearchState(ON))).toBe('source_type=twitter&has_images=true');
    expect(serializeSearchState(parseSearchState('?has_images=1&q=HBM&has_summary=true&source_type=twitter&page=2'))).toBe(
      'q=HBM&source_type=twitter&has_summary=true&has_images=true&page=2',
    );
    expect(parseSearchState('?source_type=twitter').has_images).toBe(false);
    expect(parseSearchState('?source_type=twitter&has_images=maybe').has_images).toBe(false);
  });

  it.each([
    '?has_images=true',
    '?source_type=news&has_images=true',
    '?source_type=telegram&has_images=true',
    '?mode=rag&source_type=twitter&has_images=true',
    '?mode=briefing&source_type=twitter&has_images=true',
  ])('drops has_images outside the X tab of the keyword search: %s', (url) => {
    const state = parseSearchState(url);
    expect(state.has_images).toBe(false);
    expect(serializeSearchState(state)).not.toContain('has_images');
    // A state object built by hand is cleaned the same way when it is written.
    expect(serializeSearchState({ ...state, has_images: true })).not.toContain('has_images');
  });

  it('is cleared by a patch that leaves the X tab or the keyword search, and kept by the others', () => {
    const prev = parseSearchState(`${ON}&page=3`);
    for (const patch of [{ source_type: 'news' }, { source_type: 'all' }, { source_type: 'telegram' }] as const) {
      expect(applySearchStatePatch(prev, patch)).toMatchObject({ ...patch, has_images: false, page: 1 });
    }
    // A mode change alone keeps the page, except when it drops this filter: the list is a different one.
    expect(applySearchStatePatch(prev, { mode: 'rag', q: '' })).toMatchObject({ mode: 'rag', has_images: false, page: 1 });
    expect(applySearchStatePatch(prev, { mode: 'briefing' })).toMatchObject({ mode: 'briefing', has_images: false, page: 1 });
    expect(applySearchStatePatch(parseSearchState('?source_type=twitter&page=3'), { mode: 'rag', q: '' })).toMatchObject({ page: 3 });
    expect(applySearchStatePatch(prev, { mode: 'rag', page: 3 })).toMatchObject({ has_images: false, page: 3 });

    expect(applySearchStatePatch(prev, { twitter_user: ['wallstengine'] })).toMatchObject({ has_images: true, page: 1 });
    expect(applySearchStatePatch(prev, { q: 'HBM' })).toMatchObject({ has_images: true, page: 1 });
    expect(applySearchStatePatch(prev, { has_summary: true })).toMatchObject({ has_images: true, page: 1 });
    expect(applySearchStatePatch(prev, { page: 2 })).toMatchObject({ has_images: true, page: 2 });
    expect(applySearchStatePatch(prev, { has_images: false })).toMatchObject({ has_images: false, page: 1 });
    // Turning it on resets paging; turning it on anywhere else does nothing.
    expect(applySearchStatePatch(parseSearchState('?source_type=twitter&page=4'), { has_images: true })).toMatchObject({
      has_images: true,
      page: 1,
    });
    expect(areSearchStatesEqual(applySearchStatePatch(makeState(), { has_images: true }), makeState())).toBe(true);
  });

  it('counts as one active filter and is cleared with the others', () => {
    const state = parseSearchState(`${ON}&twitter_user=wallstengine&date_from=2026-12-01`);
    expect(countActiveFilters(state)).toBe(3);
    expect(countActiveFilters(parseSearchState(ON))).toBe(1);
    const cleared = clearFilters(state);
    expect(cleared).toMatchObject({ source_type: 'twitter', has_images: false, twitter_user: [], date_from: '' });
    expect(countActiveFilters(cleared)).toBe(0);
  });

  it('goes to the search API only when on, and never to an AI request', () => {
    expect(toSearchApiParams(parseSearchState(ON))).toMatchObject({ source_type: 'twitter', has_images: true });
    expect('has_images' in toSearchApiParams(parseSearchState('?source_type=twitter'))).toBe(false);
    expect('has_images' in toSearchApiParams(makeState({ source_type: 'news', has_images: true }))).toBe(false);

    const rag = makeState({ mode: 'rag', q: 'DRAM 수급', source_type: 'twitter' });
    expect('has_images' in toRagRequest({ ...rag, has_images: true })).toBe(false);
    expect(getRagRunKey({ ...rag, has_images: true })).toBe(getRagRunKey(rag));
  });

  it('is cleared when the hook switches tab or mode and restored on popstate', () => {
    window.history.replaceState(null, '', `/${ON}&page=3`);
    const { result } = renderHook(() => useSearchState());
    expect(result.current.state).toMatchObject({ source_type: 'twitter', has_images: true, page: 3 });

    act(() => {
      result.current.update({ source_type: 'telegram' });
    });
    expect(result.current.state).toMatchObject({ source_type: 'telegram', has_images: false, page: 1 });
    expect(window.location.search).toBe('?source_type=telegram');

    act(() => {
      window.history.replaceState(null, '', `/${ON}&page=3`);
      window.dispatchEvent(new PopStateEvent('popstate'));
    });
    expect(result.current.state).toMatchObject({ source_type: 'twitter', has_images: true, page: 3 });

    act(() => {
      result.current.update({ mode: 'rag', q: '' });
    });
    expect(result.current.state).toMatchObject({ mode: 'rag', source_type: 'twitter', has_images: false });
    expect(window.location.search).toBe('?mode=rag&source_type=twitter');
  });

  it('canonicalizes an initial URL that carries has_images where it does not apply', () => {
    window.history.replaceState(null, '', '/?source_type=news&has_images=true');
    const { result } = renderHook(() => useSearchState());
    expect(result.current.state.has_images).toBe(false);
    expect(window.location.search).toBe('?source_type=news');
  });
});

describe('전체 선택 marker in the address and the requests (F2-6)', () => {
  it('reads `all` alone in a source list as the whole type, and drops it next to picked sources as before', () => {
    expect(normalizeList('all', 'twitter_user')).toEqual(['all']);
    expect(normalizeList(' ALL ,', 'telegram_channel')).toEqual(['all']);
    expect(normalizeList('@all', 'twitter_user')).toEqual([]); // a handle, dropped as before
    expect(normalizeList(['all'], 'media')).toEqual(['all']);
    expect(normalizeList('all,zdnet', 'media')).toEqual(['zdnet']);
    expect(normalizeList('all', 'category')).toEqual([]);
    expect(normalizeList('', 'twitter_user')).toEqual([]);
  });

  it('keeps the marker in the address', () => {
    const state = parseSearchState('?twitter_user=all&telegram_channel=all');
    expect(state).toEqual(makeState({ twitter_user: ['all'], telegram_channel: ['all'] }));
    expect(serializeSearchState(state)).toBe('twitter_user=all&telegram_channel=all');
    expect(applySearchStatePatch(makeState({ page: 3 }), { twitter_user: ['all'] })).toEqual(makeState({ twitter_user: ['all'] }));
    expect(applySearchStatePatch(state, { telegram_channel: ['growth_semi'] }).twitter_user).toEqual(['all']);
  });

  it('asks the API for the specified types and never sends the marker as a source', () => {
    const both = makeState({ q: 'HBM', twitter_user: ['all'], telegram_channel: ['all'] });
    expect(toSearchApiParams(both)).toMatchObject({ source_type: 'twitter,telegram', media: 'all', twitter_user: 'all', telegram_channel: 'all' });
    expect(toRagRequest(both)).toMatchObject({ source_type: 'twitter,telegram', twitter_user: 'all', telegram_channel: 'all' });

    expect(toSearchApiParams(makeState({ twitter_user: ['all'] })).source_type).toBe('twitter');
    expect(toSearchApiParams(makeState({ media: ['all'], telegram_channel: ['all'] })).source_type).toBe('news,telegram');
    expect(toSearchApiParams(makeState({ twitter_user: ['all'], telegram_channel: ['growth_semi'] }))).toMatchObject({
      source_type: 'twitter,telegram',
      twitter_user: 'all',
      telegram_channel: 'growth_semi',
    });
    expect(toSearchApiParams(makeState({ media: ['all'], twitter_user: ['all'], telegram_channel: ['all'] })).source_type).toBe('all');
    expect(toSearchApiParams(makeState({ media: ['all', 'zdnet'] })).media).toBe('zdnet');
  });

  it('sends the same request as before when nothing is marked', () => {
    const picked = makeState({ twitter_user: ['wallstengine'], telegram_channel: ['growth_semi'] });
    expect(toSearchApiParams(picked)).toMatchObject({ source_type: 'all', twitter_user: 'wallstengine', telegram_channel: 'growth_semi' });
    expect(toSearchApiParams(makeState())).toMatchObject({ source_type: 'all', media: 'all', twitter_user: 'all', telegram_channel: 'all' });
  });

  it('is not a pick on a single-type tab', () => {
    const state = makeState({ source_type: 'twitter', twitter_user: ['all'], telegram_channel: ['all'] });
    expect(toSearchApiParams(state)).toMatchObject({ source_type: 'twitter', twitter_user: 'all', telegram_channel: 'all' });
    expect(serializeSearchState(state)).toBe('source_type=twitter&twitter_user=all&telegram_channel=all');
  });

  it('reads the API spelling `source_type=twitter,telegram` as the 전체 통합 tab with both types whole', () => {
    for (const raw of ['twitter,telegram', 'telegram,twitter', 'twitter%2Ctelegram', 'Telegram,%20twitter,bogus']) {
      const state = parseSearchState(`?source_type=${raw}`);
      expect(state).toEqual(makeState({ twitter_user: ['all'], telegram_channel: ['all'] }));
      expect(serializeSearchState(state)).toBe('twitter_user=all&telegram_channel=all');
    }
    expect(parseSearchState('?source_type=news,telegram&telegram_channel=growth_semi')).toEqual(
      makeState({ media: ['all'], telegram_channel: ['growth_semi'] }),
    );
    expect(parseSearchState('?source_type=news,twitter,telegram')).toEqual(makeState());
    expect(parseSearchState('?source_type=twitter,bogus').source_type).toBe('all');
    expect(parseSearchState('?source_type=twitter,bogus').twitter_user).toEqual([]);
  });

  it('gives the same API request whichever way the address was written', () => {
    const a = toSearchApiParams(parseSearchState('?q=HBM&source_type=twitter,telegram&telegram_channel=growth_semi'));
    const b = toSearchApiParams(parseSearchState('?q=HBM&twitter_user=all&telegram_channel=growth_semi'));
    expect(a).toEqual(b);
    expect(a).toMatchObject({ source_type: 'twitter,telegram', twitter_user: 'all', telegram_channel: 'growth_semi' });
  });

  // [address, state, API `source_type`, API lists that are not `all`, rewritten address]
  it.each<[string, Partial<SearchState>, string, Record<string, string>, string]>([
    [
      '?source_type=twitter,telegram&media=all&twitter_user=all&telegram_channel=all&category=all',
      { twitter_user: ['all'], telegram_channel: ['all'] },
      'twitter,telegram',
      {},
      'twitter_user=all&telegram_channel=all',
    ],
    [
      '?source_type=news,telegram&media=all&twitter_user=all&telegram_channel=growth_semi',
      { media: ['all'], telegram_channel: ['growth_semi'] },
      'news,telegram',
      { telegram_channel: 'growth_semi' },
      'media=all&telegram_channel=growth_semi',
    ],
    [
      '?source_type=twitter,telegram&media=all&twitter_user=scaling01&telegram_channel=all',
      { twitter_user: ['scaling01'], telegram_channel: ['all'] },
      'twitter,telegram',
      { twitter_user: 'scaling01' },
      'twitter_user=scaling01&telegram_channel=all',
    ],
    [
      '?source_type=twitter,telegram&media=zdnet',
      { twitter_user: ['all'], telegram_channel: ['all'] },
      'twitter,telegram',
      {},
      'twitter_user=all&telegram_channel=all',
    ],
    [
      '?source_type=twitter,telegram&category=반도체',
      { twitter_user: ['all'], telegram_channel: ['all'] },
      'twitter,telegram',
      {},
      'twitter_user=all&telegram_channel=all',
    ],
    ['?source_type=news,twitter,telegram&media=all&twitter_user=all&telegram_channel=all', {}, 'all', {}, ''],
    [
      '?source_type=news,twitter,telegram&media=zdnet',
      { media: ['zdnet'], twitter_user: ['all'], telegram_channel: ['all'] },
      'news,twitter,telegram',
      { media: 'zdnet' },
      'media=zdnet&twitter_user=all&telegram_channel=all',
    ],
    ['?source_type=all&media=all&twitter_user=all&telegram_channel=all&category=all', {}, 'all', {}, ''],
    [
      '?source_type=all&media=all&twitter_user=scaling01&telegram_channel=all',
      { twitter_user: ['scaling01'] },
      'all',
      { twitter_user: 'scaling01' },
      'twitter_user=scaling01',
    ],
    ['?source_type=all&twitter_user=all', {}, 'all', {}, ''],
    // Not the API spelling: `all` in a list stays the marker.
    [
      '?twitter_user=all&telegram_channel=all',
      { twitter_user: ['all'], telegram_channel: ['all'] },
      'twitter,telegram',
      {},
      'twitter_user=all&telegram_channel=all',
    ],
    ['?source_type=twitter&twitter_user=all', { source_type: 'twitter', twitter_user: ['all'] }, 'twitter', {}, 'source_type=twitter&twitter_user=all'],
    ['?media=all', { media: ['all'] }, 'news', {}, 'media=all'],
  ])('asks the API for what the address means to it: %s', (address, patch, sourceType, picked, rewritten) => {
    const state = parseSearchState(address);
    const { source_type, media, twitter_user, telegram_channel, category } = toSearchApiParams(state);
    expect({ state, api: { source_type, media, twitter_user, telegram_channel, category }, rewritten: serializeSearchState(state) }).toEqual({
      state: makeState(patch),
      api: { source_type: sourceType, media: 'all', twitter_user: 'all', telegram_channel: 'all', category: 'all', ...picked },
      rewritten,
    });
  });

  it('counts a marker as one filter, clears it on reset, and separates AI conversations', () => {
    const state = makeState({ twitter_user: ['all'], telegram_channel: ['all'], has_summary: true });
    expect(countActiveFilters(state)).toBe(3);
    expect(clearFilters(state)).toEqual(makeState());
    expect(getRagRunKey(makeState({ q: 'HBM', twitter_user: ['all'] }))).not.toBe(getRagRunKey(makeState({ q: 'HBM' })));
    expect(areSearchStatesEqual(makeState({ twitter_user: ['all'] }), makeState())).toBe(false);
  });

  it('rewrites the API spelling in the address bar and follows Back', () => {
    window.history.replaceState(null, '', '/?source_type=telegram,twitter');
    const { result, unmount } = renderHook(() => useSearchState());
    expect(result.current.state.source_type).toBe('all');
    expect(window.location.search).toBe('?twitter_user=all&telegram_channel=all');

    act(() => void result.current.update({ twitter_user: [] }));
    expect(window.location.search).toBe('?telegram_channel=all');

    act(() => {
      window.history.replaceState(null, '', '/?twitter_user=all&telegram_channel=all');
      window.dispatchEvent(new PopStateEvent('popstate'));
    });
    expect(result.current.state.twitter_user).toEqual(['all']);
    unmount();
    window.history.replaceState(null, '', '/');
  });
});
