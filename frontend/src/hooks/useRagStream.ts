/**
 * Manages one streaming RAG conversation (POST /api/v1/rag/ask, stream: true) plus a small in-memory cache of
 * finished conversations keyed by the first question + filters, so Back / Forward between RAG questions restores
 * answers without re-spending Gemini tokens.
 *
 * F1-1: a conversation is a list of turns. The first turn sends `conversation: {turns: []}`; a backend with
 * follow-up support echoes `conversation` in its `references` event, which enables follow-up questions. Follow-ups
 * send the finished turns and the conversation's reference table (citation number → document id); the backend keeps
 * every number pointing at the same document for the whole conversation.
 */

import { useCallback, useEffect, useRef, useState } from 'react';

import { ApiError, isAbortError, streamRagAnswer, type RagStreamHandlers } from '../api/client';
import type { RagAskRequest, RagComparisonEcho, RagFollowupMode, RagReference } from '../types/search';
import {
  DEFAULT_MAX_TURNS,
  buildConversationInput,
  canAskFollowup,
  firstTurnConversation,
  incompleteReasonFromDone,
  isTurnRunning,
  lastTurn,
  mergeLedger,
  pruneLedgerForTurn,
  type RagIncompleteReason,
} from '../utils/rag';

export { canAskFollowup, lastTurn } from '../utils/rag';

export type RagStatus = 'retrieving' | 'streaming' | 'done' | 'error' | 'aborted';

export interface RagTurn {
  /** Stable React key / DOM anchor of the turn. */
  id: string;
  question: string;
  /** Mode the user picked for this turn (the first turn is always 'auto'). */
  requestedMode: RagFollowupMode;
  status: RagStatus;
  answer: string;
  /** This turn's documents as sent by the backend (conversation numbers; relevant_text of this turn). */
  references: RagReference[];
  /** Numbers of this turn's documents (ascending). */
  refIndices: number[];
  newRefIndices: number[];
  missingRefIndices: number[];
  /** Mode the backend actually used (null: backend without follow-up support). */
  mode: 'reanalyze' | 'search' | null;
  modeReason: string | null;
  /** F1-2 comparison echo (null: none sent; only the first turn asks for a comparison). */
  comparison?: RagComparisonEcho | null;
  expandedKeywords: string[];
  retrievedCount: number;
  /** Final citation order from the `done` event (empty until then). */
  citedIndices: number[];
  model: string | null;
  elapsedMs: number | null;
  /** Gemini finish reason from the `done` event ("STOP", "MAX_TOKENS", ...). */
  finishReason: string | null;
  /** Set when a `done` turn's answer may be cut off (null = finished normally). */
  incomplete: RagIncompleteReason | null;
  error: string | null;
  authError: boolean;
  suggestions: string[];
  /** True between `done` and the end of the stream while suggestions may still arrive. */
  suggestionsPending: boolean;
  startedAt: number;
}

/** One conversation. */
export interface RagSession {
  /** getRagRunKey of the first question + filters. */
  key: string;
  /** First request without `conversation` and `compare` (filters stay fixed for the whole conversation). */
  baseRequest: RagAskRequest;
  turns: RagTurn[];
  /** Reference table: every document shown in the conversation, by its pinned number. */
  references: Record<number, RagReference>;
  /** null: unknown yet (before the first `references`), true: echo seen, false: backend without follow-ups. */
  followupSupported: boolean | null;
  maxTurns: number;
}

export const UNSUPPORTED_FOLLOWUP_MESSAGE = '서버가 후속 질문을 지원하지 않는 버전입니다. 새 분석으로 다시 질문해 주세요.';

const CACHE_LIMIT = 12;
let turnSeq = 0;

function createTurn(question: string, requestedMode: RagFollowupMode): RagTurn {
  turnSeq += 1;
  return {
    id: `turn-${turnSeq}`,
    question,
    requestedMode,
    status: 'retrieving',
    answer: '',
    references: [],
    refIndices: [],
    newRefIndices: [],
    missingRefIndices: [],
    mode: null,
    modeReason: null,
    comparison: null,
    expandedKeywords: [],
    retrievedCount: 0,
    citedIndices: [],
    model: null,
    elapsedMs: null,
    finishReason: null,
    incomplete: null,
    error: null,
    authError: false,
    suggestions: [],
    suggestionsPending: false,
    startedAt: Date.now(),
  };
}

function withoutPending(session: RagSession): RagSession {
  if (!session.turns.some((t) => t.suggestionsPending)) return session;
  return { ...session, turns: session.turns.map((t) => (t.suggestionsPending ? { ...t, suggestionsPending: false } : t)) };
}

export interface UseRagStreamResult {
  session: RagSession | null;
  /** The last turn is retrieving or streaming. */
  isRunning: boolean;
  /** Start a new conversation (aborts anything in flight). */
  start: (request: RagAskRequest, key: string) => void;
  /** Ask a follow-up after the last turn (no-op unless canAskFollowup). */
  askFollowup: (question: string, mode: RagFollowupMode) => void;
  /** Re-run a failed / aborted / cut-off last follow-up turn with the same question and mode (replaces it). */
  retryTurn: (turnId: string) => void;
  stop: () => void;
  /** Show a cached conversation for `key`; returns false if none. */
  restore: (key: string) => boolean;
  getCached: (key: string) => RagSession | undefined;
}

export function useRagStream(): UseRagStreamResult {
  const [session, setSession] = useState<RagSession | null>(null);
  const sessionRef = useRef<RagSession | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const cacheRef = useRef(new Map<string, RagSession>());

  const commit = useCallback((next: RagSession | null) => {
    sessionRef.current = next;
    setSession(next);
  }, []);

  const remember = useCallback((snapshot: RagSession) => {
    const cache = cacheRef.current;
    cache.delete(snapshot.key);
    cache.set(snapshot.key, withoutPending(snapshot));
    while (cache.size > CACHE_LIMIT) {
      const oldest = cache.keys().next().value;
      if (oldest === undefined) break;
      cache.delete(oldest);
    }
  }, []);

  /** Stream one turn (already appended as the last turn of `base`) and fold its events into the session. */
  const runTurn = useCallback(
    (base: RagSession, turnId: string, request: RagAskRequest) => {
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      const isFirst = base.turns.length === 1;

      let current = base;
      let closed = false;
      let suggestExpected = false;
      const update = (patch: Partial<RagTurn>, sessionPatch: Partial<RagSession> = {}) => {
        if (closed || controller.signal.aborted) return;
        current = {
          ...current,
          ...sessionPatch,
          turns: current.turns.map((t) => (t.id === turnId ? { ...t, ...patch } : t)),
        };
        commit(current);
      };
      const turnNow = () => current.turns.find((t) => t.id === turnId)!;
      commit(current);

      const handlers: RagStreamHandlers = {
        onReferences: (data) => {
          const echo = data.conversation;
          if (!isFirst && !echo) {
            // The backend went back to a version without follow-ups: its numbers restart at 1 and would point at
            // the wrong documents. Report the turn as failed, leave the reference table untouched and stop.
            update({ status: 'error', error: UNSUPPORTED_FOLLOWUP_MESSAGE }, { followupSupported: false });
            closed = true;
            controller.abort();
            return;
          }
          suggestExpected = echo !== undefined && echo.suggest && echo.turn < echo.max_turns;
          update(
            {
              status: 'streaming',
              references: data.references,
              refIndices: data.references.map((r) => r.ref_index).sort((a, b) => a - b),
              newRefIndices: echo?.new_ref_indices ?? [],
              missingRefIndices: echo?.missing_ref_indices ?? [],
              mode: echo?.mode ?? null,
              modeReason: echo?.mode_reason ?? null,
              comparison: data.comparison ?? null,
              expandedKeywords: data.expanded_keywords,
              retrievedCount: data.retrieved_count,
            },
            {
              references: mergeLedger(current.references, data.references),
              ...(isFirst ? { followupSupported: Boolean(echo), maxTurns: echo?.max_turns ?? DEFAULT_MAX_TURNS } : {}),
            },
          );
        },
        onDelta: (_data, fullText) => update({ status: 'streaming', answer: fullText }),
        onDone: (data) => {
          const incomplete = incompleteReasonFromDone(data);
          update({
            status: 'done',
            citedIndices: data.cited_indices,
            model: data.model || null,
            elapsedMs: data.elapsed_ms,
            finishReason: data.finish_reason,
            incomplete,
            suggestionsPending: turnNow().mode !== null && suggestExpected && !incomplete,
          });
          if (!incomplete) remember(current);
        },
        onSuggestions: (data) => update({ suggestions: data.questions, suggestionsPending: false }),
        onError: (data) => update({ status: 'error', error: data.detail, suggestionsPending: false }),
      };

      streamRagAnswer(request, handlers, controller.signal)
        .then((result) => {
          if (closed || controller.signal.aborted) return;
          if (result.error) {
            update({ status: 'error', error: result.error.detail, suggestionsPending: false });
            return;
          }
          if (!result.done && !result.answer) {
            update({
              status: 'error',
              error: 'RAG 스트림이 응답 없이 종료되었습니다. 백엔드 로그를 확인해 주세요.',
              suggestionsPending: false,
            });
            return;
          }
          // A stream that closed without `done` (proxy timeout, dropped connection) is not a full answer.
          update({
            status: 'done',
            incomplete: result.done ? turnNow().incomplete : 'disconnected',
            suggestionsPending: false,
          });
          // Only complete turns update the cache, so Back / Forward never restores a cut-off report and a later
          // failed follow-up keeps the previous snapshot of the conversation.
          if (!turnNow().incomplete) remember(current);
        })
        .catch((error: unknown) => {
          if (isAbortError(error)) return;
          const apiError = error instanceof ApiError ? error : null;
          update({
            status: 'error',
            error: apiError?.detail ?? (error instanceof Error ? error.message : String(error)),
            authError: apiError?.isAuthError ?? false,
            suggestionsPending: false,
          });
        })
        .finally(() => {
          if (controllerRef.current === controller) controllerRef.current = null;
        });
    },
    [commit, remember],
  );

  const start = useCallback(
    (request: RagAskRequest, key: string) => {
      const baseRequest: RagAskRequest = { ...request };
      delete baseRequest.conversation;
      // Comparison applies to the first turn only: follow-ups and retries are built from baseRequest.
      delete baseRequest.compare;
      const turn = createTurn(request.question, 'auto');
      const next: RagSession = {
        key,
        baseRequest,
        turns: [turn],
        references: {},
        followupSupported: null,
        maxTurns: DEFAULT_MAX_TURNS,
      };
      runTurn(next, turn.id, {
        ...baseRequest,
        ...(request.compare ? { compare: request.compare } : {}),
        conversation: firstTurnConversation(),
      });
    },
    [runTurn],
  );

  const askFollowup = useCallback(
    (question: string, mode: RagFollowupMode) => {
      const q = question.trim();
      const current = sessionRef.current;
      if (!q || !current || !canAskFollowup(current, false)) return;
      // A previous stream that only still waits for suggestions is closed by runTurn: stop waiting for them.
      const base = withoutPending(current);
      const conversation = buildConversationInput(base, mode);
      const turn = createTurn(q, mode);
      runTurn({ ...base, turns: [...base.turns, turn] }, turn.id, { ...base.baseRequest, question: q, conversation });
    },
    [runTurn],
  );

  const retryTurn = useCallback(
    (turnId: string) => {
      const current = sessionRef.current;
      const last = lastTurn(current);
      if (!current || !last || last.id !== turnId || current.turns.length < 2) return;
      if (!(last.status === 'error' || last.status === 'aborted' || (last.status === 'done' && last.incomplete))) return;
      const without: RagSession = {
        ...withoutPending(current),
        turns: current.turns.slice(0, -1),
        references: pruneLedgerForTurn(current, turnId),
      };
      if (!canAskFollowup(without, false)) return;
      const conversation = buildConversationInput(without, last.requestedMode);
      const turn = createTurn(last.question, last.requestedMode);
      runTurn({ ...without, turns: [...without.turns, turn] }, turn.id, {
        ...without.baseRequest,
        question: last.question,
        conversation,
      });
    },
    [runTurn],
  );

  const stop = useCallback(() => {
    const controller = controllerRef.current;
    if (!controller) return;
    controller.abort();
    controllerRef.current = null;
    const current = sessionRef.current;
    if (!current) return;
    commit({
      ...current,
      turns: current.turns.map((t) =>
        isTurnRunning(t)
          ? { ...t, status: 'aborted' as const, suggestionsPending: false }
          : t.suggestionsPending
            ? { ...t, suggestionsPending: false }
            : t,
      ),
    });
  }, [commit]);

  const restore = useCallback(
    (key: string) => {
      const cached = cacheRef.current.get(key);
      if (!cached) return false;
      controllerRef.current?.abort();
      controllerRef.current = null;
      commit(cached);
      return true;
    },
    [commit],
  );

  const getCached = useCallback((key: string) => cacheRef.current.get(key), []);

  // Abort any in-flight stream on unmount.
  useEffect(() => () => controllerRef.current?.abort(), []);

  const isRunning = isTurnRunning(lastTurn(session));
  return { session, isRunning, start, askFollowup, retryTurn, stop, restore, getCached };
}
