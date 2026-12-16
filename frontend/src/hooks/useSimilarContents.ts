import { useCallback, useEffect, useState } from 'react';

import { ApiError, fetchSimilarContents, isAbortError } from '../api/client';
import type { SimilarContentItem } from '../types/search';

/**
 * - `idle`: no request (no id, or the detail of this id has not arrived yet)
 * - `pending`: request in flight, skeleton not due yet (fast answers never flash a skeleton)
 * - `loading`: request still in flight after `SIMILAR_SKELETON_DELAY_MS`
 * - `ready`: `ok` answer (`items` may be empty)
 * - `hidden`: nothing to show (404 of an older API, 401, `too_short`, `no_embedding`, `unavailable`, `disabled`,
 *   an unknown status, or an answer for another id)
 * - `error`: 5xx, 422, network or parse error (retryable)
 */
export type SimilarPhase = 'idle' | 'pending' | 'loading' | 'ready' | 'hidden' | 'error';

export interface SimilarContentsState {
  phase: SimilarPhase;
  items: SimilarContentItem[];
  retry: () => void;
}

/** A warm answer takes ~20-30 ms on the server; only slower ones (cold cache load, slow network) show the skeleton. */
export const SIMILAR_SKELETON_DELAY_MS = 300;

const HIDDEN_HTTP_STATUSES = new Set([401, 404]);

interface InnerState {
  phase: SimilarPhase;
  items: SimilarContentItem[];
}

const IDLE: InnerState = { phase: 'idle', items: [] };

/**
 * Related posts of `contentId` (F2-1), fetched only while `enabled` (the drawer passes "detail of this id loaded").
 * Every id change, disable or unmount aborts the in-flight request; nothing is cached on the client.
 */
export function useSimilarContents(contentId: number | null, enabled: boolean): SimilarContentsState {
  const [state, setState] = useState<InnerState>(IDLE);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (contentId === null || !enabled) {
      setState(IDLE);
      return;
    }
    const controller = new AbortController();
    setState({ phase: 'pending', items: [] });
    const skeletonTimer = window.setTimeout(() => {
      setState((current) => (current.phase === 'pending' ? { phase: 'loading', items: [] } : current));
    }, SIMILAR_SKELETON_DELAY_MS);
    const settle = (next: InnerState) => {
      if (controller.signal.aborted) return;
      window.clearTimeout(skeletonTimer);
      setState(next);
    };
    fetchSimilarContents(contentId, controller.signal)
      .then((body) => {
        if (body?.content_id !== contentId || body.status !== 'ok') {
          settle({ phase: 'hidden', items: [] });
          return;
        }
        settle({ phase: 'ready', items: Array.isArray(body.items) ? body.items : [] });
      })
      .catch((err: unknown) => {
        if (isAbortError(err)) return;
        if (err instanceof ApiError && HIDDEN_HTTP_STATUSES.has(err.status)) settle({ phase: 'hidden', items: [] });
        else settle({ phase: 'error', items: [] });
      });
    return () => {
      controller.abort();
      window.clearTimeout(skeletonTimer);
    };
  }, [contentId, enabled, attempt]);

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return { phase: state.phase, items: state.items, retry };
}
