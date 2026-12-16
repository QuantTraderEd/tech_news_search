import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError } from '../api/client';
import type { SimilarContentItem, SimilarContentsResponse } from '../types/search';
import { SIMILAR_SKELETON_DELAY_MS, useSimilarContents, type SimilarPhase } from './useSimilarContents';

const api = vi.hoisted(() => ({ fetchSimilarContents: vi.fn() }));

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>();
  return { ...actual, ...api };
});

const abortError = () => new DOMException('The operation was aborted.', 'AbortError');

function item(id: number, patch: Partial<SimilarContentItem> = {}): SimilarContentItem {
  return {
    id,
    source_type: 'telegram',
    source: 'd_ticker',
    source_label: '딘스티커 (@d_ticker)',
    published_date: '2026-12-05',
    published_at: '2026-12-05T00:06:53+00:00',
    title: `관련 글 ${id}`,
    url: `https://t.me/d_ticker/${id}`,
    score: 0.88,
    ...patch,
  };
}

const response = (contentId: number, status: string, items: SimilarContentItem[] = []): SimilarContentsResponse => ({
  content_id: contentId,
  status: status as SimilarContentsResponse['status'],
  items,
});

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (error: unknown) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

/** Flush resolved promises inside act (fake timers do not advance). */
async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

function renderSimilar(initial: { id: number | null; enabled: boolean }) {
  const phases: SimilarPhase[] = [];
  const hook = renderHook(({ id, enabled }) => {
    const value = useSimilarContents(id, enabled);
    phases.push(value.phase);
    return value;
  }, { initialProps: initial });
  return { ...hook, phases };
}

describe('useSimilarContents', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    api.fetchSimilarContents.mockReset();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('stays idle without an id or before the detail is ready, and never requests', () => {
    const { result, rerender } = renderSimilar({ id: null, enabled: true });
    expect(result.current.phase).toBe('idle');
    rerender({ id: 7, enabled: false });
    expect(result.current.phase).toBe('idle');
    expect(api.fetchSimilarContents).not.toHaveBeenCalled();
  });

  it('shows the skeleton phase only after the delay while the request is pending', async () => {
    api.fetchSimilarContents.mockImplementation(() => new Promise(() => {}));
    const { result } = renderSimilar({ id: 7, enabled: true });
    expect(api.fetchSimilarContents).toHaveBeenCalledTimes(1);
    expect(api.fetchSimilarContents.mock.calls[0]![0]).toBe(7);
    expect(api.fetchSimilarContents.mock.calls[0]![1]).toBeInstanceOf(AbortSignal);
    expect(result.current.phase).toBe('pending');
    act(() => vi.advanceTimersByTime(SIMILAR_SKELETON_DELAY_MS - 1));
    expect(result.current.phase).toBe('pending');
    act(() => vi.advanceTimersByTime(1));
    expect(result.current.phase).toBe('loading');
  });

  it('never flashes the skeleton when a hidden status arrives before the delay', async () => {
    api.fetchSimilarContents.mockResolvedValue(response(7, 'too_short'));
    const { result, phases } = renderSimilar({ id: 7, enabled: true });
    await flush();
    expect(result.current.phase).toBe('hidden');
    act(() => vi.advanceTimersByTime(SIMILAR_SKELETON_DELAY_MS * 3));
    expect(result.current.phase).toBe('hidden');
    expect(phases).not.toContain('loading');
  });

  it('turns ok responses into ready lists (empty lists included)', async () => {
    api.fetchSimilarContents.mockResolvedValueOnce(response(7, 'ok', [item(1), item(2)]));
    const { result, rerender } = renderSimilar({ id: 7, enabled: true });
    await flush();
    expect(result.current.phase).toBe('ready');
    expect(result.current.items.map((i) => i.id)).toEqual([1, 2]);

    api.fetchSimilarContents.mockResolvedValueOnce(response(8, 'ok', []));
    rerender({ id: 8, enabled: true });
    await flush();
    expect(result.current.phase).toBe('ready');
    expect(result.current.items).toEqual([]);
  });

  it.each([
    ['disabled', () => Promise.resolve(response(7, 'disabled'))],
    ['unavailable', () => Promise.resolve(response(7, 'unavailable'))],
    ['too_short', () => Promise.resolve(response(7, 'too_short'))],
    ['no_embedding', () => Promise.resolve(response(7, 'no_embedding'))],
    ['an unknown status', () => Promise.resolve(response(7, 'brand_new_status'))],
    ['404 (older API)', () => Promise.reject(new ApiError(404, 'Not Found'))],
    ['401', () => Promise.reject(new ApiError(401, 'Invalid or missing access token.'))],
    ['a response for another id', () => Promise.resolve(response(99, 'ok', [item(1)]))],
  ])('hides the section for %s', async (_label, impl) => {
    api.fetchSimilarContents.mockImplementation(impl);
    const { result } = renderSimilar({ id: 7, enabled: true });
    await flush();
    expect(result.current.phase).toBe('hidden');
    expect(result.current.items).toEqual([]);
  });

  it.each([
    ['500', new ApiError(500, 'boom')],
    ['422', new ApiError(422, 'limit: bad')],
    ['a network error', new ApiError(0, 'offline')],
    ['a non-API error', new TypeError('bad json')],
  ])('reports %s as a retryable error', async (_label, error) => {
    api.fetchSimilarContents.mockRejectedValueOnce(error).mockResolvedValueOnce(response(7, 'ok', [item(3)]));
    const { result } = renderSimilar({ id: 7, enabled: true });
    await flush();
    expect(result.current.phase).toBe('error');
    act(() => result.current.retry());
    expect(api.fetchSimilarContents).toHaveBeenCalledTimes(2);
    await flush();
    expect(result.current.phase).toBe('ready');
    expect(result.current.items.map((i) => i.id)).toEqual([3]);
  });

  it('aborts the previous request on id change and ignores its late answer', async () => {
    const first = deferred<SimilarContentsResponse>();
    const second = deferred<SimilarContentsResponse>();
    api.fetchSimilarContents.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    const { result, rerender } = renderSimilar({ id: 7, enabled: true });
    const firstSignal = api.fetchSimilarContents.mock.calls[0]![1] as AbortSignal;

    rerender({ id: 8, enabled: true });
    expect(firstSignal.aborted).toBe(true);
    first.resolve(response(7, 'ok', [item(70)])); // arrives anyway (a fetch that ignored the abort)
    await flush();
    expect(result.current.items).toEqual([]);
    second.resolve(response(8, 'ok', [item(80)]));
    await flush();
    expect(result.current.items.map((i) => i.id)).toEqual([80]);
  });

  it('aborts on disable (drawer closed) and on unmount, ignoring AbortError', async () => {
    api.fetchSimilarContents.mockImplementation(
      (_id: number, signal: AbortSignal) =>
        new Promise((_resolve, reject) => signal.addEventListener('abort', () => reject(abortError()))),
    );
    const { result, rerender, unmount } = renderSimilar({ id: 7, enabled: true });
    const first = api.fetchSimilarContents.mock.calls[0]![1] as AbortSignal;
    rerender({ id: null, enabled: false });
    expect(first.aborted).toBe(true);
    await flush();
    expect(result.current.phase).toBe('idle');

    rerender({ id: 7, enabled: true });
    const second = api.fetchSimilarContents.mock.calls[1]![1] as AbortSignal;
    unmount();
    expect(second.aborted).toBe(true);
  });
});
