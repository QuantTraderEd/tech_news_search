/** Pure helpers for RAG citation ordering. */

import type { RagReference } from '../types/search';
import { extractCitedIndices } from './markdown';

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
