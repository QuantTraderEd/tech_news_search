/**
 * Manages one streaming RAG analysis session (POST /api/v1/rag/ask, stream: true) plus a small
 * in-memory cache of finished answers keyed by question + filters, so Back / Forward between RAG
 * questions restores answers without re-spending Gemini tokens.
 */

import { useCallback, useEffect, useRef, useState } from 'react';

import { ApiError, isAbortError, streamRagAnswer } from '../api/client';
import type { RagAskRequest, RagReference } from '../types/search';
import { incompleteReasonFromDone, type RagIncompleteReason } from '../utils/rag';

export type RagStatus = 'retrieving' | 'streaming' | 'done' | 'error' | 'aborted';

export interface RagSession {
  key: string;
  question: string;
  status: RagStatus;
  answer: string;
  references: RagReference[];
  expandedKeywords: string[];
  retrievedCount: number;
  /** Final citation order from the `done` event (empty until then). */
  citedIndices: number[];
  model: string | null;
  elapsedMs: number | null;
  /** Gemini finish reason from the `done` event ("STOP", "MAX_TOKENS", ...). */
  finishReason: string | null;
  /** Set when a `done` session's answer may be cut off (null = finished normally). */
  incomplete: RagIncompleteReason | null;
  error: string | null;
  authError: boolean;
  startedAt: number;
}

const CACHE_LIMIT = 12;

function createSession(key: string, question: string): RagSession {
  return {
    key,
    question,
    status: 'retrieving',
    answer: '',
    references: [],
    expandedKeywords: [],
    retrievedCount: 0,
    citedIndices: [],
    model: null,
    elapsedMs: null,
    finishReason: null,
    incomplete: null,
    error: null,
    authError: false,
    startedAt: Date.now(),
  };
}

export interface UseRagStreamResult {
  session: RagSession | null;
  isRunning: boolean;
  start: (request: RagAskRequest, key: string) => void;
  stop: () => void;
  /** Show a cached finished session for `key`; returns false if none. */
  restore: (key: string) => boolean;
  getCached: (key: string) => RagSession | undefined;
}

export function useRagStream(): UseRagStreamResult {
  const [session, setSession] = useState<RagSession | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const cacheRef = useRef(new Map<string, RagSession>());

  const remember = useCallback((finished: RagSession) => {
    const cache = cacheRef.current;
    cache.delete(finished.key);
    cache.set(finished.key, finished);
    while (cache.size > CACHE_LIMIT) {
      const oldest = cache.keys().next().value;
      if (oldest === undefined) break;
      cache.delete(oldest);
    }
  }, []);

  const start = useCallback(
    (request: RagAskRequest, key: string) => {
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;

      let current = createSession(key, request.question);
      const apply = (patch: Partial<RagSession>) => {
        if (controller.signal.aborted && patch.status !== 'aborted') return;
        current = { ...current, ...patch };
        setSession(current);
      };
      setSession(current);

      streamRagAnswer(
        request,
        {
          onReferences: (data) =>
            apply({
              status: 'streaming',
              references: data.references,
              expandedKeywords: data.expanded_keywords,
              retrievedCount: data.retrieved_count,
            }),
          onDelta: (_data, fullText) => apply({ status: 'streaming', answer: fullText }),
          onDone: (data) =>
            apply({
              citedIndices: data.cited_indices,
              model: data.model || null,
              elapsedMs: data.elapsed_ms,
              finishReason: data.finish_reason,
              incomplete: incompleteReasonFromDone(data),
            }),
          onError: (data) => apply({ status: 'error', error: data.detail }),
        },
        controller.signal,
      )
        .then((result) => {
          if (controller.signal.aborted) return;
          if (result.error) {
            apply({ status: 'error', error: result.error.detail });
            return;
          }
          if (!result.done && !result.answer) {
            apply({ status: 'error', error: 'RAG 스트림이 응답 없이 종료되었습니다. 백엔드 로그를 확인해 주세요.' });
            return;
          }
          // A stream that closed without `done` (proxy timeout, dropped connection) is not a full answer.
          apply({ status: 'done', incomplete: result.done ? current.incomplete : 'disconnected' });
          // Only cache complete answers so Back / Forward never restores a cut-off report.
          if (!current.incomplete) remember(current);
        })
        .catch((error: unknown) => {
          if (isAbortError(error)) return;
          const apiError = error instanceof ApiError ? error : null;
          apply({
            status: 'error',
            error: apiError?.detail ?? (error instanceof Error ? error.message : String(error)),
            authError: apiError?.isAuthError ?? false,
          });
        })
        .finally(() => {
          if (controllerRef.current === controller) controllerRef.current = null;
        });
    },
    [remember],
  );

  const stop = useCallback(() => {
    const controller = controllerRef.current;
    if (!controller) return;
    controller.abort();
    controllerRef.current = null;
    setSession((prev) =>
      prev && (prev.status === 'retrieving' || prev.status === 'streaming') ? { ...prev, status: 'aborted' } : prev,
    );
  }, []);

  const restore = useCallback((key: string) => {
    const cached = cacheRef.current.get(key);
    if (!cached) return false;
    controllerRef.current?.abort();
    controllerRef.current = null;
    setSession(cached);
    return true;
  }, []);

  const getCached = useCallback((key: string) => cacheRef.current.get(key), []);

  // Abort any in-flight stream on unmount.
  useEffect(() => () => controllerRef.current?.abort(), []);

  const isRunning = session?.status === 'retrieving' || session?.status === 'streaming';
  return { session, isRunning, start, stop, restore, getCached };
}
