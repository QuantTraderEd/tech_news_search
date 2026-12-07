/** Pure helpers for RAG citation ordering and answer-completeness reporting. */

import type { RagReference, RagStreamDoneData } from '../types/search';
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
 */
export function mergeCitedOrder(answer: string, doneIndices: readonly number[], refCount: number): number[] {
  const order = extractCitedIndices(answer, refCount);
  const seen = new Set(order);
  for (const n of doneIndices) {
    if (Number.isInteger(n) && n >= 1 && n <= refCount && !seen.has(n)) {
      seen.add(n);
      order.push(n);
    }
  }
  return order;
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
