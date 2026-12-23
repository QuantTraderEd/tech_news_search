import { useCallback, useEffect, useRef, useState } from 'react';

import { ApiError, fetchBriefing, requestBriefingSummary } from '../api/client';
import type { BriefingPeriod, BriefingResponse, BriefingSummaryResponse } from '../types/search';

/**
 * - `idle`: not enabled
 * - `loading`: briefing request in flight
 * - `ready`: `ok` answer with at least one issue
 * - `empty` / `unavailable` / `disabled`: the API status of the same name
 * - `unsupported`: 404 of an older API
 * - `unauthorized`: 401
 * - `error`: anything else (retryable)
 */
export type BriefingPhase = 'idle' | 'loading' | 'ready' | 'empty' | 'unavailable' | 'disabled' | 'unsupported' | 'unauthorized' | 'error';

/** `off`: summaries are switched off or unknown to the API, so the card has no summary area. */
export type IssueSummaryPhase = 'queued' | 'loading' | 'ready' | 'failed' | 'off';

export interface IssueSummaryState {
  phase: IssueSummaryPhase;
  data: BriefingSummaryResponse | null;
}

export interface BriefingState {
  phase: BriefingPhase;
  data: BriefingResponse | null;
  /** Keyed by issue key. */
  summaries: Record<string, IssueSummaryState>;
  /** Load the briefing again. */
  retry: () => void;
  /** Request the summary of one failed issue again. */
  retrySummary: (key: string) => void;
}

/** Every uncached summary is one Gemini generation: two at a time fill the top cards first without a burst of seven. */
export const BRIEFING_SUMMARY_CONCURRENCY = 2;

/**
 * Pause between the briefing and its first summary request. Aborting a request does not stop the generation on the
 * server, so flipping through the periods would otherwise leave a pile of busy server threads behind.
 */
export const BRIEFING_SUMMARY_DELAY_MS = 400;

type InnerState = Pick<BriefingState, 'phase' | 'data' | 'summaries'>;

const IDLE: InnerState = { phase: 'idle', data: null, summaries: {} };
const LOADING: InnerState = { phase: 'loading', data: null, summaries: {} };
const FAILED: IssueSummaryState = { phase: 'failed', data: null };
const OFF: IssueSummaryState = { phase: 'off', data: null };

function phaseFromError(error: unknown): BriefingPhase {
  if (error instanceof ApiError && error.status === 404) return 'unsupported';
  if (error instanceof ApiError && error.isAuthError) return 'unauthorized';
  return 'error';
}

function phaseFromBody(body: BriefingResponse): BriefingPhase {
  switch (body.status) {
    case 'ok':
      return body.issues.length > 0 ? 'ready' : 'empty';
    case 'empty':
    case 'unavailable':
    case 'disabled':
      return body.status;
    default:
      return 'error';
  }
}

function summaryFromBody(key: string, body: BriefingSummaryResponse): IssueSummaryState {
  if (body.key !== key) return FAILED;
  if (body.status === 'disabled') return OFF;
  return body.status === 'ok' && body.title && body.overview ? { phase: 'ready', data: body } : FAILED;
}

/**
 * Trend briefing of `period` and the AI summaries of its issues (F1-3), requested only while `enabled`.
 *
 * One "round" is a briefing request plus the summary requests that follow from it; they share an AbortController.
 * A period or `refreshToken` change, retry(), disabling or unmounting ends the round: its requests are aborted and
 * late answers are ignored. A `stale` summary (a sync changed the issues) starts one new round by itself.
 */
export function useBriefing(period: BriefingPeriod, enabled: boolean, refreshToken: number): BriefingState {
  const [attempt, setAttempt] = useState(0);
  const run = `${period}:${refreshToken}:${attempt}`;
  const [stored, setStored] = useState<InnerState & { run: string }>({ ...LOADING, run });
  const retrySummaryRef = useRef<((key: string) => void) | null>(null);

  useEffect(() => {
    if (!enabled) return;
    let round = new AbortController();
    let mayReload = true;

    const startSummaries = (briefing: BriefingResponse, signal: AbortSignal) => {
      const queue = briefing.issues.map((issue) => issue.key);
      const unsettled = new Set(queue);
      let running = 0;

      const setSummary = (key: string, next: IssueSummaryState) =>
        setStored((current) => ({ ...current, summaries: { ...current.summaries, [key]: next } }));

      const request = async (key: string) => {
        let next = FAILED;
        try {
          const body = await requestBriefingSummary({ period, date: briefing.date, key }, signal);
          if (signal.aborted) return;
          if (body.key === key && body.status === 'stale' && mayReload) {
            mayReload = false;
            startRound();
            return;
          }
          next = summaryFromBody(key, body);
        } catch (error) {
          if (signal.aborted) return;
          if (error instanceof ApiError && error.status === 404) next = OFF;
        }
        unsettled.delete(key);
        running -= 1;
        setSummary(key, next);
        pump();
      };

      const pump = () => {
        while (running < BRIEFING_SUMMARY_CONCURRENCY) {
          const key = queue.shift();
          if (key === undefined) return;
          running += 1;
          setSummary(key, { phase: 'loading', data: null });
          void request(key);
        }
      };

      retrySummaryRef.current = (key) => {
        if (unsettled.has(key)) return;
        // The user asked: allow another reload, or a page left open across two syncs could never recover.
        mayReload = true;
        unsettled.add(key);
        queue.unshift(key);
        setSummary(key, { phase: 'queued', data: null });
        pump();
      };
      const timer = window.setTimeout(pump, BRIEFING_SUMMARY_DELAY_MS);
      signal.addEventListener('abort', () => window.clearTimeout(timer), { once: true });
    };

    const startRound = () => {
      round.abort();
      round = new AbortController();
      const { signal } = round;
      retrySummaryRef.current = null;
      setStored({ ...LOADING, run });
      fetchBriefing(period, signal)
        .then((body) => {
          if (signal.aborted) return;
          const phase = phaseFromBody(body);
          const withSummaries = phase === 'ready' && body.summary_enabled;
          const initial: IssueSummaryState = withSummaries ? { phase: 'queued', data: null } : OFF;
          setStored({ run, phase, data: body, summaries: Object.fromEntries(body.issues.map((issue) => [issue.key, initial])) });
          if (withSummaries) startSummaries(body, signal);
        })
        .catch((error: unknown) => {
          if (signal.aborted) return;
          setStored({ run, phase: phaseFromError(error), data: null, summaries: {} });
        });
    };

    startRound();
    return () => {
      round.abort();
      retrySummaryRef.current = null;
    };
  }, [run, period, enabled]);

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  const retrySummary = useCallback((key: string) => retrySummaryRef.current?.(key), []);

  // Until the effect above has run for a new period, `stored` still describes the previous one: never show that.
  const { phase, data, summaries } = !enabled ? IDLE : stored.run === run ? stored : LOADING;
  return { phase, data, summaries, retry, retrySummary };
}
