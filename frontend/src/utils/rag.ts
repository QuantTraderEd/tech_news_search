/**
 * Pure helpers for RAG citation ordering, answer-completeness reporting, F1-1 follow-up conversations and F1-2
 * comparison groups.
 */

import type { RagSession, RagTurn } from '../hooks/useRagStream';
import type {
  RagComparisonEcho,
  RagComparisonGroup,
  RagConversationInput,
  RagFollowupMode,
  RagReference,
  RagStreamDoneData,
} from '../types/search';
import { extractCitedIndices } from './markdown';

/**
 * Why a finished answer may be incomplete:
 * - `max_tokens`   : the model hit the output token limit (answer cut off mid-sentence)
 * - `model_stopped`: the model stopped for another reason (SAFETY, RECITATION, ...)
 * - `disconnected` : the stream closed before the backend sent its `done` event
 */
export type RagIncompleteReason = 'max_tokens' | 'model_stopped' | 'disconnected';

/** Map the `done` event to an incomplete reason (null = answer finished normally). */
export function incompleteReasonFromDone(done: Pick<RagStreamDoneData, 'finish_reason' | 'truncated'>): RagIncompleteReason | null {
  if (!done.truncated) return null;
  return done.finish_reason === 'MAX_TOKENS' ? 'max_tokens' : 'model_stopped';
}

/** User-facing explanation for an incomplete answer. */
export function describeIncompleteAnswer(reason: RagIncompleteReason, finishReason: string | null): string {
  switch (reason) {
    case 'max_tokens':
      return '답변이 출력 길이 제한에 도달해 중간에 끊겼습니다. 다시 분석하거나 질문 범위·기간을 좁혀 보세요.';
    case 'model_stopped':
      return `모델이 답변 생성을 중단했습니다${finishReason ? ` (사유: ${finishReason})` : ''}. 내용이 완결되지 않았을 수 있습니다.`;
    case 'disconnected':
      return '서버 연결이 도중에 끊겨 답변이 완결되지 않았을 수 있습니다. 다시 분석해 보세요.';
  }
}

/**
 * Citation order for display: indices parsed live from the (possibly partial) answer in
 * first-seen order, followed by any extra indices reported by the final `done` event.
 * `allowed` (F1-1 follow-up turns) keeps only the numbers of that turn's documents.
 */
export function mergeCitedOrder(
  answer: string,
  doneIndices: readonly number[],
  refCount: number,
  allowed?: ReadonlySet<number>,
): number[] {
  const order = extractCitedIndices(answer, refCount, allowed);
  const seen = new Set(order);
  for (const n of doneIndices) {
    if (Number.isInteger(n) && n >= 1 && n <= refCount && !seen.has(n) && (!allowed || allowed.has(n))) {
      seen.add(n);
      order.push(n);
    }
  }
  return order;
}

/**
 * Which numbers a turn may cite: the first turn's documents are numbered 1..K, a follow-up turn (F1-1) only shows
 * the numbers in `refIndices` (others belong to earlier turns and are not citations of this answer).
 */
export function turnCitationScope(
  turn: Pick<RagTurn, 'references' | 'refIndices'>,
  isFirst: boolean,
): { refCount: number; citable: ReadonlySet<number> | undefined } {
  return isFirst
    ? { refCount: turn.references.length, citable: undefined }
    : { refCount: Math.max(0, ...turn.refIndices), citable: new Set(turn.refIndices) };
}

/** Valid citations of a turn in display order (the same rule the screen and the Markdown export use). */
export function turnCitedOrder(turn: RagTurn, isFirst: boolean): number[] {
  const { refCount, citable } = turnCitationScope(turn, isFirst);
  return mergeCitedOrder(turn.answer, turn.citedIndices, refCount, citable);
}

/** Split references into cited (citation order) and others (retrieval rank order). */
export function orderReferences(
  references: readonly RagReference[],
  citedOrder: readonly number[],
): { cited: RagReference[]; others: RagReference[] } {
  const byIndex = new Map(references.map((r) => [r.ref_index, r]));
  const cited = citedOrder.map((n) => byIndex.get(n)).filter((r): r is RagReference => Boolean(r));
  const citedSet = new Set(cited.map((r) => r.ref_index));
  const others = references.filter((r) => !citedSet.has(r.ref_index)).sort((a, b) => a.ref_index - b.ref_index);
  return { cited, others };
}

// ---------------------------------------------------------------------------------------------
// F1-1 follow-up conversations
// ---------------------------------------------------------------------------------------------

/** Head of an earlier answer sent back as context (the server uses at most 1,500 chars of it). */
export const FOLLOWUP_ANSWER_CHARS = 2000;
/** Turn limit assumed until the backend's echo says otherwise. */
export const DEFAULT_MAX_TURNS = 5;

/** `conversation` of a conversation's first request: tells the backend this client understands follow-ups. */
export function firstTurnConversation(): RagConversationInput {
  return { turns: [], references: [], mode: 'auto', suggest: true };
}

export function lastTurn(session: RagSession | null | undefined): RagTurn | null {
  return session && session.turns.length > 0 ? session.turns[session.turns.length - 1]! : null;
}

export function isTurnRunning(turn: RagTurn | null | undefined): boolean {
  return turn?.status === 'retrieving' || turn?.status === 'streaming';
}

/** Turns that count toward the turn limit and are sent as history (`done`, including cut-off answers). */
export function doneTurns(session: RagSession): RagTurn[] {
  return session.turns.filter((t) => t.status === 'done');
}

/** True once the next follow-up would exceed the backend's turn limit. */
export function followupLimitReached(session: RagSession): boolean {
  return doneTurns(session).length + 1 > session.maxTurns;
}

/** Whether a follow-up question can be asked now (feature detected, not stale, idle, below the turn limit). */
export function canAskFollowup(session: RagSession | null | undefined, stale: boolean): boolean {
  if (!session || stale || session.followupSupported !== true) return false;
  if (isTurnRunning(lastTurn(session))) return false;
  return doneTurns(session).length > 0 && !followupLimitReached(session);
}

/**
 * Request `conversation` for the next follow-up: only `done` turns (errors, aborted and running turns are left out,
 * cut-off answers are kept), answer heads, cited ⊆ shown numbers, and the whole reference table in number order.
 */
export function buildConversationInput(session: RagSession, mode: RagFollowupMode): RagConversationInput {
  const turns = doneTurns(session).map((turn) => {
    const shown = new Set(turn.refIndices);
    return {
      question: turn.question,
      answer: turn.answer.slice(0, FOLLOWUP_ANSWER_CHARS),
      ref_indices: [...turn.refIndices],
      cited: turn.citedIndices.filter((n) => shown.has(n)),
    };
  });
  const references = Object.values(session.references)
    .map((ref) => ({ ref_index: ref.ref_index, id: ref.id }))
    .sort((a, b) => a.ref_index - b.ref_index);
  return { turns, references, mode, suggest: true };
}

/** Add a turn's references to the conversation's reference table (same number = same document). */
export function mergeLedger(
  ledger: Readonly<Record<number, RagReference>>,
  references: readonly RagReference[],
): Record<number, RagReference> {
  const next: Record<number, RagReference> = { ...ledger };
  for (const ref of references) next[ref.ref_index] = ref;
  return next;
}

/** Reference table without the numbers that only the given (removed) turn showed. */
export function pruneLedgerForTurn(session: RagSession, turnId: string): Record<number, RagReference> {
  const keep = new Set<number>();
  for (const turn of session.turns) {
    if (turn.id !== turnId) turn.refIndices.forEach((n) => keep.add(n));
  }
  const removed = session.turns.find((t) => t.id === turnId);
  const next: Record<number, RagReference> = {};
  for (const [key, ref] of Object.entries(session.references)) {
    const n = Number(key);
    if (keep.has(n) || !removed?.refIndices.includes(n)) next[n] = ref;
  }
  return next;
}

// ---------------------------------------------------------------------------------------------
// F1-2 subject comparison
// ---------------------------------------------------------------------------------------------

/** Citation number → comparison group (empty when no comparison was applied). */
export function comparisonGroupByRef(echo: RagComparisonEcho | null | undefined): Map<number, RagComparisonGroup> {
  const byRef = new Map<number, RagComparisonGroup>();
  if (!echo?.applied) return byRef;
  for (const group of echo.groups) {
    for (const n of group.ref_indices) byRef.set(n, group);
  }
  return byRef;
}

/** Short on-screen name of a group: its letter, or 공통 for the documents found with the whole question. */
export function comparisonGroupLabel(group: RagComparisonGroup): string {
  return group.key === 'joint' ? '공통' : group.key;
}
