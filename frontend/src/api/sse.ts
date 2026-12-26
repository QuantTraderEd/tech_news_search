/**
 * Minimal, spec-compliant Server-Sent Events parser for `fetch` + `ReadableStream` responses.
 *
 * `EventSource` cannot send POST bodies or custom headers (X-Access-Token), so the RAG stream
 * (`POST /api/v1/rag/ask` with `stream: true`) is read manually and parsed here.
 *
 * Follows the WHATWG event-stream rules that matter for this backend:
 * - lines end with CRLF, LF, or CR (a CR split across two chunks is handled);
 * - `:` comment lines are ignored, one leading space after `field:` is stripped;
 * - multiple `data:` lines are joined with `\n`;
 * - a blank line dispatches the event (events without data are dropped);
 * - `flush()` dispatches a trailing event even if the stream ended without a blank line.
 */

import type {
  RagComparisonEcho,
  RagComparisonGroup,
  RagConversationEcho,
  RagReference,
  RagStreamDeltaData,
  RagStreamDoneData,
  RagStreamErrorData,
  RagStreamEvent,
  RagStreamReferencesData,
} from '../types/search';

export interface SseMessage {
  event: string;
  data: string;
  id: string | null;
}

export class SseParser {
  private buffer = '';
  private eventType = '';
  private dataLines: string[] = [];
  private lastEventId: string | null = null;
  private readonly onMessage: (message: SseMessage) => void;

  constructor(onMessage: (message: SseMessage) => void) {
    this.onMessage = onMessage;
  }

  /** Feed a decoded text chunk (any size, may split lines or CRLF pairs). */
  push(chunk: string): void {
    if (!chunk) return;
    this.buffer += chunk;
    this.drain(false);
  }

  /** Signal end-of-stream: process any partial line and dispatch a pending event. */
  flush(): void {
    this.drain(true);
    if (this.buffer.length > 0) {
      this.processLine(this.buffer);
      this.buffer = '';
    }
    this.dispatch();
  }

  private drain(final: boolean): void {
    const buf = this.buffer;
    let lineStart = 0;
    let i = 0;
    while (i < buf.length) {
      const ch = buf.charCodeAt(i);
      if (ch === 10 /* \n */) {
        this.processLine(buf.slice(lineStart, i));
        i += 1;
        lineStart = i;
      } else if (ch === 13 /* \r */) {
        if (i + 1 >= buf.length && !final) {
          // CR is the last char of this chunk: wait to see whether an LF follows.
          break;
        }
        this.processLine(buf.slice(lineStart, i));
        i += buf.charCodeAt(i + 1) === 10 ? 2 : 1;
        lineStart = i;
      } else {
        i += 1;
      }
    }
    this.buffer = buf.slice(lineStart);
  }

  private processLine(line: string): void {
    if (line === '') {
      this.dispatch();
      return;
    }
    if (line.startsWith(':')) return; // comment / keep-alive

    const colon = line.indexOf(':');
    let field: string;
    let value: string;
    if (colon === -1) {
      field = line;
      value = '';
    } else {
      field = line.slice(0, colon);
      value = line.slice(colon + 1);
      if (value.startsWith(' ')) value = value.slice(1);
    }

    switch (field) {
      case 'event':
        this.eventType = value;
        break;
      case 'data':
        this.dataLines.push(value);
        break;
      case 'id':
        if (!value.includes('\u0000')) this.lastEventId = value;
        break;
      default:
        // `retry` and unknown fields are ignored.
        break;
    }
  }

  private dispatch(): void {
    if (this.dataLines.length === 0) {
      this.eventType = '';
      return;
    }
    const message: SseMessage = {
      event: this.eventType || 'message',
      data: this.dataLines.join('\n'),
      id: this.lastEventId,
    };
    this.eventType = '';
    this.dataLines = [];
    this.onMessage(message);
  }
}

/**
 * Read a byte stream to completion, decoding UTF-8 incrementally (multi-byte Korean characters
 * split across network chunks are reassembled) and emitting parsed SSE messages.
 */
export async function readSseStream(
  stream: ReadableStream<Uint8Array>,
  onMessage: (message: SseMessage) => void,
): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder('utf-8');
  const parser = new SseParser(onMessage);
  let completed = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        parser.push(decoder.decode(value, { stream: true }));
      }
    }
    parser.push(decoder.decode());
    parser.flush();
    completed = true;
  } finally {
    if (!completed) {
      // Abort / consumer error: stop the underlying network stream.
      await reader.cancel().catch(() => undefined);
    }
    reader.releaseLock();
  }
}

// ---------------------------------------------------------------------------------------------
// RAG event decoding
// ---------------------------------------------------------------------------------------------

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function toStringArray(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === 'string') : [];
}

function toNumber(value: unknown, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function isRagReference(value: unknown): value is RagReference {
  return (
    isRecord(value) &&
    typeof value.ref_index === 'number' &&
    typeof value.id === 'number' &&
    typeof value.url === 'string' &&
    typeof value.title === 'string' &&
    (value.source_type === 'news' || value.source_type === 'twitter' || value.source_type === 'telegram')
  );
}

function isIntArray(value: unknown): value is number[] {
  return Array.isArray(value) && value.every((n) => typeof n === 'number' && Number.isInteger(n));
}

/** Maximum number of suggested follow-up questions shown under an answer. */
export const MAX_SUGGESTIONS = 3;

/**
 * Validate the F1-1 `conversation` echo. Anything malformed yields `undefined`, which the UI treats like a backend
 * without follow-up support (never a guess at the numbering).
 */
export function parseConversationEcho(value: unknown): RagConversationEcho | undefined {
  if (!isRecord(value)) return undefined;
  const { turn, max_turns: maxTurns, mode, requested_mode: requestedMode } = value;
  if (typeof turn !== 'number' || !Number.isInteger(turn) || turn < 1) return undefined;
  if (typeof maxTurns !== 'number' || !Number.isInteger(maxTurns) || maxTurns < 1) return undefined;
  if (mode !== 'reanalyze' && mode !== 'search') return undefined;
  const arrays = ['ref_indices', 'new_ref_indices', 'missing_ref_indices', 'dropped_ref_indices'] as const;
  if (!arrays.every((key) => isIntArray(value[key]))) return undefined;
  return {
    turn,
    mode,
    mode_reason: typeof value.mode_reason === 'string' ? value.mode_reason : '',
    requested_mode: requestedMode === 'reanalyze' || requestedMode === 'search' ? requestedMode : 'auto',
    ref_indices: [...(value.ref_indices as number[])],
    new_ref_indices: [...(value.new_ref_indices as number[])],
    missing_ref_indices: [...(value.missing_ref_indices as number[])],
    dropped_ref_indices: [...(value.dropped_ref_indices as number[])],
    max_turns: maxTurns,
    suggest: value.suggest === true,
  };
}

/**
 * Validate the F1-2 `comparison` echo. Anything malformed yields `undefined`: the UI then shows a plain analysis
 * instead of wrong group badges or document counts.
 */
export function parseComparisonEcho(value: unknown): RagComparisonEcho | undefined {
  if (!isRecord(value) || typeof value.applied !== 'boolean' || !Array.isArray(value.groups)) return undefined;
  const groups: RagComparisonGroup[] = [];
  for (const group of value.groups as unknown[]) {
    if (!isRecord(group)) return undefined;
    const { key, name, query, ref_indices: refIndices, found } = group;
    if (key !== 'A' && key !== 'B' && key !== 'C' && key !== 'joint') return undefined;
    if (typeof name !== 'string' || typeof query !== 'string' || !isIntArray(refIndices)) return undefined;
    // No fallback to 0: the banner would then claim that no document was found.
    if (typeof found !== 'number' || !Number.isInteger(found)) return undefined;
    groups.push({ key, name, query, ref_indices: [...refIndices], found });
  }
  return {
    applied: value.applied,
    kind: value.kind === 'subject' ? 'subject' : null,
    reason: typeof value.reason === 'string' ? value.reason : '',
    groups,
  };
}

/** Up to MAX_SUGGESTIONS non-empty strings, or null when `value` is not a string array. */
export function parseSuggestionList(value: unknown): string[] | null {
  if (!Array.isArray(value) || !value.every((q) => typeof q === 'string')) return null;
  return (value as string[])
    .map((q) => q.trim())
    .filter(Boolean)
    .slice(0, MAX_SUGGESTIONS);
}

/**
 * Convert a raw SSE message into a typed RAG stream event.
 * Returns `null` for unknown event names or malformed JSON so a single bad frame never
 * breaks the whole stream.
 */
export function parseRagStreamEvent(message: SseMessage): RagStreamEvent | null {
  let payload: unknown;
  try {
    payload = JSON.parse(message.data);
  } catch {
    return null;
  }
  if (!isRecord(payload)) return null;

  switch (message.event) {
    case 'references': {
      const refs = Array.isArray(payload.references) ? payload.references.filter(isRagReference) : [];
      const data: RagStreamReferencesData = {
        question: typeof payload.question === 'string' ? payload.question : '',
        expanded_keywords: toStringArray(payload.expanded_keywords),
        retrieved_count: toNumber(payload.retrieved_count, refs.length),
        references: refs.map((ref) => ({
          ...ref,
          categories: toStringArray(ref.categories),
          metadata: isRecord(ref.metadata) ? ref.metadata : {},
          cited: ref.cited === true,
          vector_score: typeof ref.vector_score === 'number' ? ref.vector_score : null,
          rrf_score: toNumber(ref.rrf_score),
        })),
      };
      const conversation = parseConversationEcho(payload.conversation);
      if (conversation) data.conversation = conversation;
      const comparison = parseComparisonEcho(payload.comparison);
      if (comparison) data.comparison = comparison;
      return { event: 'references', data };
    }
    case 'delta': {
      if (typeof payload.text !== 'string') return null;
      const data: RagStreamDeltaData = { text: payload.text };
      return { event: 'delta', data };
    }
    case 'done': {
      const indices = Array.isArray(payload.cited_indices)
        ? payload.cited_indices.filter((n): n is number => typeof n === 'number' && Number.isInteger(n))
        : [];
      const data: RagStreamDoneData = {
        cited_indices: indices,
        cited_count: toNumber(payload.cited_count, indices.length),
        model: typeof payload.model === 'string' ? payload.model : '',
        elapsed_ms: toNumber(payload.elapsed_ms),
        finish_reason: typeof payload.finish_reason === 'string' && payload.finish_reason ? payload.finish_reason : null,
        // Missing field (older backend) → treated as a normal finish.
        truncated: payload.truncated === true,
      };
      return { event: 'done', data };
    }
    case 'suggestions': {
      const questions = parseSuggestionList(payload.questions);
      return questions ? { event: 'suggestions', data: { questions } } : null;
    }
    case 'error': {
      const data: RagStreamErrorData = {
        detail: typeof payload.detail === 'string' && payload.detail ? payload.detail : 'RAG 스트리밍 오류가 발생했습니다.',
      };
      return { event: 'error', data };
    }
    default:
      return null;
  }
}
