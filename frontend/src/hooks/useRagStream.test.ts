import { act, renderHook, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { RagStreamHandlers, RagStreamResult } from '../api/client';
import type { RagStreamDoneData } from '../types/search';
import { useRagStream } from './useRagStream';

const streamMock = vi.hoisted(() => vi.fn());

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>();
  return { ...actual, streamRagAnswer: streamMock };
});

const baseDone: RagStreamDoneData = {
  cited_indices: [],
  cited_count: 0,
  model: 'gemini-3.8-flash',
  elapsed_ms: 1200,
  finish_reason: 'STOP',
  truncated: false,
};

/** Fake stream: emits one delta (+ optional done) through the handlers, then resolves. */
function mockStream(answer: string, done: RagStreamDoneData | null) {
  streamMock.mockImplementationOnce(async (_req: unknown, handlers: RagStreamHandlers): Promise<RagStreamResult> => {
    handlers.onDelta?.({ text: answer }, answer);
    if (done) handlers.onDone?.(done);
    return { answer, references: null, done, error: null };
  });
}

describe('useRagStream completeness', () => {
  beforeEach(() => streamMock.mockReset());

  it('marks a normally finished answer complete and caches it', async () => {
    mockStream('### 요약\n- 완결 [1].', baseDone);
    const { result } = renderHook(() => useRagStream());
    act(() => result.current.start({ question: 'q' }, 'k1'));
    await waitFor(() => expect(result.current.session?.status).toBe('done'));
    expect(result.current.session?.incomplete).toBeNull();
    expect(result.current.getCached('k1')).toBeDefined();
  });

  it('flags MAX_TOKENS answers as incomplete and does not cache them', async () => {
    mockStream('장기 평균(약 5', { ...baseDone, finish_reason: 'MAX_TOKENS', truncated: true });
    const { result } = renderHook(() => useRagStream());
    act(() => result.current.start({ question: 'q' }, 'k2'));
    await waitFor(() => expect(result.current.session?.status).toBe('done'));
    expect(result.current.session?.incomplete).toBe('max_tokens');
    expect(result.current.session?.finishReason).toBe('MAX_TOKENS');
    expect(result.current.getCached('k2')).toBeUndefined();
  });

  it('treats a stream that closed without done as disconnected', async () => {
    mockStream('부분 답변', null);
    const { result } = renderHook(() => useRagStream());
    act(() => result.current.start({ question: 'q' }, 'k3'));
    await waitFor(() => expect(result.current.session?.status).toBe('done'));
    expect(result.current.session?.incomplete).toBe('disconnected');
    expect(result.current.getCached('k3')).toBeUndefined();
  });
});
