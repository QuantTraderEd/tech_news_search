import { act, renderHook } from '@testing-library/react';
import { StrictMode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  advance,
  fakeBriefingTimers,
  issueKey,
  makeBriefing,
  makeEmptyBriefing,
  makeNoSummary,
  makeSummary,
  stubFetch,
  type FetchStub,
} from '../test/briefing';
import type { BriefingPeriod } from '../types/search';
import { BRIEFING_SUMMARY_CONCURRENCY, BRIEFING_SUMMARY_DELAY_MS, useBriefing } from './useBriefing';

interface Props {
  period: BriefingPeriod;
  enabled: boolean;
  refreshToken: number;
}

const DEFAULTS: Props = { period: 'daily', enabled: true, refreshToken: 0 };

let api: FetchStub;

beforeEach(() => {
  fakeBriefingTimers();
  api = stubFetch();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function renderBriefing(props: Partial<Props> = {}, strict = false) {
  return renderHook((p: Props) => useBriefing(p.period, p.enabled, p.refreshToken), {
    initialProps: { ...DEFAULTS, ...props },
    wrapper: strict ? StrictMode : undefined,
  });
}

const requestedKeys = () => api.summaries().map((c) => c.body?.key);

describe('useBriefing', () => {
  it('F3: requests nothing while disabled', () => {
    const { result } = renderBriefing({ enabled: false });
    expect(result.current.phase).toBe('idle');
    expect(api.calls).toHaveLength(0);
  });

  it('F3: loads the briefing once, then one summary per issue with the date it answered', async () => {
    const { result } = renderBriefing();
    expect(result.current.phase).toBe('loading');
    expect(api.briefings()).toHaveLength(1);
    expect(api.briefings()[0]!.params.toString()).toBe('period=daily');
    expect(api.summaries()).toHaveLength(0);

    await api.loadBriefing(makeBriefing(3));
    expect(result.current.phase).toBe('ready');
    expect(result.current.data?.issues).toHaveLength(3);

    for (const rank of [1, 2, 3]) await api.summaryFor(issueKey(rank)).respond(makeSummary(issueKey(rank)));
    expect(requestedKeys()).toEqual([1, 2, 3].map(issueKey));
    expect(api.summaries()[0]!.body).toEqual({ period: 'daily', date: '2026-12-23', key: issueKey(1) });
    expect(result.current.summaries[issueKey(2)]).toMatchObject({ phase: 'ready', data: { title: '요약 제목 2' } });
    expect(api.briefings()).toHaveLength(1);
  });

  it('F4: keeps at most two summary requests in flight and starts them in rank order', async () => {
    const { result } = renderBriefing();
    await api.loadBriefing(makeBriefing(5));
    expect(BRIEFING_SUMMARY_CONCURRENCY).toBe(2);
    expect(requestedKeys()).toEqual([1, 2].map(issueKey));
    expect([1, 2, 3].map((r) => result.current.summaries[issueKey(r)]?.phase)).toEqual(['loading', 'loading', 'queued']);

    // Whichever slot frees up takes the next rank; a failure frees its slot too.
    await api.summaryFor(issueKey(2)).respond(makeSummary(issueKey(2)));
    expect(requestedKeys()).toEqual([1, 2, 3].map(issueKey));
    await api.summaryFor(issueKey(3)).fail();
    expect(requestedKeys()).toEqual([1, 2, 3, 4].map(issueKey));
    await api.summaryFor(issueKey(1)).respond(makeSummary(issueKey(1)));
    expect(requestedKeys()).toEqual([1, 2, 3, 4, 5].map(issueKey));
  });

  it('F4: shows the issues at once but starts the summaries only after a pause', async () => {
    const { result } = renderBriefing();
    await api.briefings()[0]!.respond(makeBriefing(3));
    expect(result.current.phase).toBe('ready');
    expect(result.current.summaries[issueKey(1)]?.phase).toBe('queued');
    expect(BRIEFING_SUMMARY_DELAY_MS).toBe(400);
    advance(BRIEFING_SUMMARY_DELAY_MS - 1);
    expect(api.summaries()).toHaveLength(0);
    advance(1);
    expect(requestedKeys()).toEqual([1, 2].map(issueKey));
  });

  it('F7: flipping the period quickly, or leaving, never starts a summary', async () => {
    const { rerender, unmount } = renderBriefing();
    for (const period of ['weekly', 'daily', 'weekly', 'daily'] as const) {
      await api.briefings().at(-1)!.respond(makeBriefing(3));
      advance(BRIEFING_SUMMARY_DELAY_MS - 1);
      rerender({ ...DEFAULTS, period });
    }
    await api.briefings().at(-1)!.respond(makeBriefing(3));
    unmount();
    advance(BRIEFING_SUMMARY_DELAY_MS * 5);
    expect(api.briefings()).toHaveLength(5);
    expect(api.summaries()).toHaveLength(0);
  });

  it('F5: sends no summary request when summaries are switched off', async () => {
    const { result } = renderBriefing();
    await api.loadBriefing(makeBriefing(2, { summary_enabled: false }));
    expect(result.current.phase).toBe('ready');
    expect(api.summaries()).toHaveLength(0);
    expect([1, 2].map((r) => result.current.summaries[issueKey(r)]?.phase)).toEqual(['off', 'off']);
  });

  it.each([
    [404, 'unsupported'],
    [401, 'unauthorized'],
    [500, 'error'],
  ] as const)('F6: maps HTTP %i to %s', async (status, phase) => {
    const { result } = renderBriefing();
    await api.briefings()[0]!.respond({ detail: 'x' }, status);
    expect(result.current.phase).toBe(phase);
    expect(result.current.data).toBeNull();
  });

  it.each(['empty', 'unavailable', 'disabled'] as const)('F6: maps the status %s to its phase', async (status) => {
    const { result } = renderBriefing();
    await api.briefings()[0]!.respond(makeEmptyBriefing(status));
    expect(result.current.phase).toBe(status);
    expect(api.summaries()).toHaveLength(0);
  });

  it('F6: treats a network failure and an unknown status as an error that retry() requests again', async () => {
    const { result } = renderBriefing();
    await api.briefings()[0]!.fail();
    expect(result.current.phase).toBe('error');

    act(() => result.current.retry());
    expect(result.current.phase).toBe('loading');
    await api.briefings()[1]!.respond({ ...makeBriefing(1), status: 'something-new' });
    expect(result.current.phase).toBe('error');

    act(() => result.current.retry());
    await api.loadBriefing(makeBriefing(1));
    expect(result.current.phase).toBe('ready');
    expect(api.briefings()).toHaveLength(3);
  });

  it('F7: a period change aborts the briefing request and ignores its late answer', async () => {
    const { result, rerender } = renderBriefing();
    rerender({ ...DEFAULTS, period: 'weekly' });
    const [daily, weekly] = api.briefings();
    expect(daily!.signal.aborted).toBe(true);
    expect(weekly!.params.get('period')).toBe('weekly');

    await api.loadBriefing(makeBriefing(1, { period: 'weekly' }));
    await daily!.respond(makeBriefing(4));
    expect(result.current.data?.period).toBe('weekly');
    expect(requestedKeys()).toEqual([issueKey(1)]);
  });

  it('F7: a period change aborts running summaries, ignores late ones and starts no queued ones', async () => {
    const { result, rerender } = renderBriefing();
    await api.loadBriefing(makeBriefing(4));
    const old = api.summaries();
    expect(old).toHaveLength(2);

    rerender({ ...DEFAULTS, period: 'weekly' });
    expect(result.current).toMatchObject({ phase: 'loading', data: null, summaries: {} });
    expect(old.map((c) => c.signal.aborted)).toEqual([true, true]);

    await old[0]!.respond(makeSummary(issueKey(1)));
    await old[1]!.fail();
    expect(result.current.summaries).toEqual({});
    expect(api.summaries()).toHaveLength(2);
  });

  it('F7: never renders the old cards under a new period, not even once', async () => {
    const seen: string[] = [];
    const { rerender } = renderHook(
      ({ period }: { period: BriefingPeriod }) => {
        const state = useBriefing(period, true, 0);
        seen.push(`${period}:${state.phase}:${state.data?.issues.length ?? 0}`);
        return state;
      },
      { initialProps: { period: 'daily' as BriefingPeriod } },
    );
    await api.briefings()[0]!.respond(makeBriefing(1));
    expect(seen).toContain('daily:ready:1');
    rerender({ period: 'weekly' });
    expect(new Set(seen.filter((s) => s.startsWith('weekly')))).toEqual(new Set(['weekly:loading:0']));
  });

  it('F7: refreshToken loads the briefing again; unmounting aborts everything', async () => {
    const { rerender, unmount } = renderBriefing();
    await api.loadBriefing(makeBriefing(3));
    rerender({ ...DEFAULTS, refreshToken: 1 });
    expect(api.briefings()).toHaveLength(2);
    expect(api.summaries().every((c) => c.signal.aborted)).toBe(true);

    await api.loadBriefing(makeBriefing(3));
    unmount();
    expect(api.calls.every((c) => c.signal.aborted)).toBe(true);
  });

  it('F7: StrictMode leaves one live briefing request and one set of summaries', async () => {
    renderBriefing({}, true);
    const live = () => api.briefings().filter((c) => !c.signal.aborted);
    expect(live()).toHaveLength(1);
    for (const call of api.briefings()) await call.respond(makeBriefing(2));
    advance(BRIEFING_SUMMARY_DELAY_MS);
    expect(requestedKeys()).toEqual([1, 2].map(issueKey));
  });

  it('F8: a failed summary touches only its issue, and retrySummary requests only that one', async () => {
    const { result } = renderBriefing();
    await api.loadBriefing(makeBriefing(4));
    await api.summaryFor(issueKey(1)).respond(makeNoSummary(issueKey(1), 'failed'));
    await api.summaryFor(issueKey(2)).respond({ detail: 'x' }, 500);
    await api.summaryFor(issueKey(3)).respond(makeNoSummary(issueKey(3), 'unavailable'));
    await api.summaryFor(issueKey(4)).respond(makeSummary(issueKey(4)));
    const phases = () => [1, 2, 3, 4].map((r) => result.current.summaries[issueKey(r)]?.phase);
    expect(phases()).toEqual(['failed', 'failed', 'failed', 'ready']);

    act(() => {
      result.current.retrySummary(issueKey(2));
      result.current.retrySummary(issueKey(2));
    });
    expect(api.summaries()).toHaveLength(5);
    expect(phases()).toEqual(['failed', 'loading', 'failed', 'ready']);
    await api.summaryFor(issueKey(2)).respond(makeSummary(issueKey(2)));
    expect(phases()).toEqual(['failed', 'ready', 'failed', 'ready']);
    expect(api.briefings()).toHaveLength(1);
  });

  it('F8: a disabled answer or a 404 turns the summary off', async () => {
    const { result } = renderBriefing();
    await api.loadBriefing(makeBriefing(2));
    await api.summaryFor(issueKey(1)).respond(makeNoSummary(issueKey(1), 'disabled'));
    await api.summaryFor(issueKey(2)).respond({ detail: 'Not Found' }, 404);
    expect([1, 2].map((r) => result.current.summaries[issueKey(r)]?.phase)).toEqual(['off', 'off']);
  });

  it('F8: drops an answer for another key and an ok answer without text', async () => {
    const { result } = renderBriefing();
    await api.loadBriefing(makeBriefing(2));
    await api.summaryFor(issueKey(1)).respond(makeSummary(issueKey(2)));
    await api.summaryFor(issueKey(2)).respond(makeSummary(issueKey(2), { overview: null }));
    expect(result.current.summaries[issueKey(1)]).toEqual({ phase: 'failed', data: null });
    expect(result.current.summaries[issueKey(2)]).toEqual({ phase: 'failed', data: null });
  });

  it('F9: a stale summary reloads the briefing once; a second stale fails that issue only', async () => {
    const { result } = renderBriefing();
    await api.loadBriefing(makeBriefing(3));
    const other = api.summaryFor(issueKey(2));
    await api.summaryFor(issueKey(1)).respond(makeNoSummary(issueKey(1), 'stale'));
    expect(api.briefings()).toHaveLength(2);
    expect(other.signal.aborted).toBe(true);

    await api.loadBriefing(makeBriefing(3));
    await api.summaryFor(issueKey(1)).respond(makeNoSummary(issueKey(1), 'stale'));
    await api.summaryFor(issueKey(2)).respond(makeSummary(issueKey(2)));
    await api.summaryFor(issueKey(3)).respond(makeNoSummary(issueKey(3), 'stale'));
    expect(api.briefings()).toHaveLength(2);
    expect([1, 2, 3].map((r) => result.current.summaries[issueKey(r)]?.phase)).toEqual(['failed', 'ready', 'failed']);
  });

  it('F9: two stale answers of the same briefing cause one reload', async () => {
    renderBriefing();
    await api.loadBriefing(makeBriefing(2));
    const [first, second] = api.summaries();
    await first!.respond(makeNoSummary(issueKey(1), 'stale'));
    await second!.respond(makeNoSummary(issueKey(2), 'stale'));
    expect(api.briefings()).toHaveLength(2);
  });

  it('F9: a manual retry may reload once more, so a page left open never gets stuck', async () => {
    const { result } = renderBriefing();
    await api.loadBriefing(makeBriefing(1));
    await api.summaryFor(issueKey(1)).respond(makeNoSummary(issueKey(1), 'stale'));
    await api.loadBriefing(makeBriefing(1));
    await api.summaryFor(issueKey(1)).respond(makeNoSummary(issueKey(1), 'stale'));
    expect(result.current.summaries[issueKey(1)]?.phase).toBe('failed');

    act(() => result.current.retrySummary(issueKey(1)));
    await api.summaryFor(issueKey(1)).respond(makeNoSummary(issueKey(1), 'stale'));
    expect(api.briefings()).toHaveLength(3);
  });
});
