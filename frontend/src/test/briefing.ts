/** Shared fixtures for the trend briefing tests (F1-3): response builders and a hand-driven `fetch` double. */

import { act } from '@testing-library/react';
import { vi } from 'vitest';

import { BRIEFING_SUMMARY_DELAY_MS } from '../hooks/useBriefing';
import type { BriefingDoc, BriefingIssue, BriefingResponse, BriefingSummaryResponse } from '../types/search';

export function makeDoc(number: number, patch: Partial<BriefingDoc> = {}): BriefingDoc {
  return {
    number,
    id: 147000 + number,
    source_type: 'twitter',
    source: 'wallstengine',
    source_label: '@wallstengine',
    published_date: '2026-12-22',
    published_at: '2026-12-22T10:48:43.000Z',
    title: `대표 글 ${number}`,
    url: `https://x.com/wallstengine/status/${number}`,
    score: 0.8547,
    ...patch,
  };
}

/** 12-digit hex key like the API's; `issueKey(1)` = "000000000001". */
export const issueKey = (rank: number) => rank.toString(16).padStart(12, '0');

export function makeIssue(rank: number, patch: Partial<BriefingIssue> = {}): BriefingIssue {
  return {
    key: issueKey(rank),
    rank,
    title: `임시 제목 ${rank}`,
    source_count: 7,
    doc_count: 8,
    type_counts: { twitter: 6, telegram: 2 },
    first_date: '2026-12-22',
    last_date: '2026-12-23',
    docs: [1, 2, 3].map((n) => makeDoc(n, { id: rank * 1000 + n, title: `이슈 ${rank} 대표 글 ${n}` })),
    ...patch,
  };
}

export function makeBriefing(issueCount = 7, patch: Partial<BriefingResponse> = {}): BriefingResponse {
  return {
    status: 'ok',
    period: 'daily',
    date: '2026-12-23',
    date_from: '2026-12-22',
    date_to: '2026-12-23',
    doc_count: 438,
    eligible_count: 400,
    truncated: false,
    summary_enabled: true,
    issues: Array.from({ length: issueCount }, (_, i) => makeIssue(i + 1)),
    ...patch,
  };
}

/** Body of every answer other than `ok`: unknown dates are null, there are no issues. */
export function makeEmptyBriefing(status: BriefingResponse['status'], patch: Partial<BriefingResponse> = {}): BriefingResponse {
  return makeBriefing(0, { status, date: null, date_from: null, date_to: null, doc_count: 0, eligible_count: 0, ...patch });
}

export function makeSummary(key: string, patch: Partial<BriefingSummaryResponse> = {}): BriefingSummaryResponse {
  return {
    key,
    status: 'ok',
    title: `요약 제목 ${Number.parseInt(key, 16)}`,
    overview: `개요 ${Number.parseInt(key, 16)}. [1]`,
    views: { news: null, twitter: 'X 쪽 이야기. [1]', telegram: null },
    cited: [1],
    model: 'gemini-test',
    cached: false,
    elapsed_ms: 1200,
    ...patch,
  };
}

/** Body of a summary answer other than `ok`. */
export function makeNoSummary(key: string, status: BriefingSummaryResponse['status']): BriefingSummaryResponse {
  return makeSummary(key, { status, title: null, overview: null, views: { news: null, twitter: null, telegram: null }, cited: [], model: null });
}

export interface FetchCall {
  path: string;
  params: URLSearchParams;
  method: string;
  body: Record<string, unknown> | null;
  signal: AbortSignal;
  /** Answer the call. An aborted call can still be answered: that is how a late response is simulated. */
  respond: (body: unknown, status?: number) => Promise<void>;
  fail: () => Promise<void>;
}

/**
 * Fake only the timers the briefing uses, so promises, `waitFor` and React keep running. Undo with vi.useRealTimers().
 */
export const fakeBriefingTimers = () => vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

export const advance = (ms: number) => act(() => void vi.advanceTimersByTime(ms));

/** Replace `fetch` with a double whose calls stay pending until the test answers them. */
export function stubFetch() {
  const calls: FetchCall[] = [];
  const flush = () => act(async () => void (await new Promise((resolve) => setImmediate(resolve))));
  vi.stubGlobal(
    'fetch',
    vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      return new Promise<Response>((resolve, reject) => {
        calls.push({
          path: url.pathname,
          params: url.searchParams,
          method: init?.method ?? 'GET',
          body: typeof init?.body === 'string' ? (JSON.parse(init.body) as Record<string, unknown>) : null,
          signal: init!.signal!,
          respond: (body, status = 200) => {
            resolve(new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } }));
            return flush();
          },
          fail: () => {
            reject(new TypeError('Failed to fetch'));
            return flush();
          },
        });
      });
    }),
  );
  const on = (path: string) => calls.filter((c) => c.path === `/api/v1${path}`);
  return {
    calls,
    on,
    briefings: () => on('/briefing'),
    summaries: () => on('/briefing/summary'),
    /** Answer the latest briefing request and let the pause before the summary requests pass (needs fake timers). */
    loadBriefing: async (body: BriefingResponse) => {
      await on('/briefing').at(-1)!.respond(body);
      advance(BRIEFING_SUMMARY_DELAY_MS);
    },
    /** Latest summary request for a key. */
    summaryFor: (key: string) => on('/briefing/summary').filter((c) => c.body?.key === key).at(-1)!,
  };
}

export type FetchStub = ReturnType<typeof stubFetch>;
