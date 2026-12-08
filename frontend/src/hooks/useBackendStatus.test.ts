import { act, renderHook, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError } from '../api/client';
import type { HealthResponse, StatsResponse, TotalsModel } from '../types/search';
import { useBackendStatus } from './useBackendStatus';

const api = vi.hoisted(() => ({ fetchHealth: vi.fn(), fetchStats: vi.fn() }));

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>();
  return { ...actual, ...api };
});

const totals = (all: number, embedded = 0): TotalsModel => ({ all, news: all, twitter: 0, telegram: 0, embedded });

const health = (all: number, last: string | null = null): HealthResponse => ({
  status: 'ok',
  storage_mode: 'cloud_run_snapshot',
  totals: totals(all),
  last_synced_at: last,
});

const stats = (all: number, last: string | null = null, embedded = 0): StatsResponse => ({
  totals: totals(all, embedded),
  news_sources: [],
  twitter_users: [],
  telegram_channels: [],
  categories: [],
  date_range: { min_date: null, max_date: null },
  last_synced_at: last,
});

const unauthorized = () => new ApiError(401, '접근 토큰이 필요하거나 올바르지 않습니다.');
const abortError = () => new DOMException('The operation was aborted.', 'AbortError');

/** A request that stays pending until its signal aborts (then rejects like fetch does). */
function pendingUntilAbort(signal: AbortSignal): Promise<never> {
  return new Promise((_resolve, reject) => {
    signal.addEventListener('abort', () => reject(abortError()));
  });
}

async function renderLoaded() {
  const hook = renderHook(() => useBackendStatus());
  await waitFor(() => expect(hook.result.current.loading).toBe(false));
  return hook;
}

describe('useBackendStatus', () => {
  beforeEach(() => {
    api.fetchHealth.mockReset();
    api.fetchStats.mockReset();
  });

  it('loads /health and /stats in parallel on mount', async () => {
    api.fetchHealth.mockResolvedValue(health(10, '2026-12-08T00:00:00Z'));
    api.fetchStats.mockResolvedValue(stats(10, '2026-12-08T00:00:00Z'));

    const { result } = renderHook(() => useBackendStatus());
    expect(result.current.loading).toBe(true);
    expect(api.fetchHealth).toHaveBeenCalledTimes(1);
    expect(api.fetchStats).toHaveBeenCalledTimes(1);

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.health).toEqual(health(10, '2026-12-08T00:00:00Z'));
    expect(result.current.stats).toEqual(stats(10, '2026-12-08T00:00:00Z'));
    expect(result.current.healthError).toBeNull();
    expect(result.current.statsError).toBeNull();
  });

  it('keeps /health working when /stats is rejected with 401', async () => {
    api.fetchHealth.mockResolvedValue(health(5));
    api.fetchStats.mockRejectedValue(unauthorized());

    const { result } = await renderLoaded();

    expect(result.current.health).toEqual(health(5));
    expect(result.current.healthError).toBeNull();
    expect(result.current.stats).toBeNull();
    expect(result.current.statsError?.status).toBe(401);
  });

  it('refresh() only requests /stats while the backend is up and syncs health totals', async () => {
    api.fetchHealth.mockResolvedValue(health(10, '2026-12-07T00:00:00Z'));
    api.fetchStats.mockResolvedValueOnce(stats(10, '2026-12-07T00:00:00Z'));
    const { result } = await renderLoaded();

    api.fetchStats.mockResolvedValueOnce(stats(25, '2026-12-08T09:00:00Z', 7));
    act(() => result.current.refresh());
    expect(result.current.loading).toBe(true);
    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(api.fetchHealth).toHaveBeenCalledTimes(1);
    expect(api.fetchStats).toHaveBeenCalledTimes(2);
    expect(result.current.stats?.totals.all).toBe(25);
    expect(result.current.health).toEqual({
      status: 'ok',
      storage_mode: 'cloud_run_snapshot',
      totals: totals(25, 7),
      last_synced_at: '2026-12-08T09:00:00Z',
    });
  });

  it('refresh() falls back to /health when /stats fails', async () => {
    api.fetchHealth.mockResolvedValueOnce(health(10));
    api.fetchStats.mockResolvedValueOnce(stats(10));
    const { result } = await renderLoaded();

    api.fetchStats.mockRejectedValueOnce(unauthorized());
    api.fetchHealth.mockResolvedValueOnce(health(12, '2026-12-08T09:00:00Z'));
    act(() => result.current.refresh());
    await waitFor(() => expect(api.fetchHealth).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.statsError?.status).toBe(401);
    expect(result.current.health).toEqual(health(12, '2026-12-08T09:00:00Z'));
    expect(result.current.healthError).toBeNull();
  });

  it('refresh() requests both again after /health failed, and recovers', async () => {
    api.fetchHealth.mockRejectedValueOnce(new ApiError(0, 'offline'));
    api.fetchStats.mockRejectedValueOnce(new ApiError(0, 'offline'));
    const { result } = await renderLoaded();
    expect(result.current.health).toBeNull();
    expect(result.current.healthError?.status).toBe(0);

    api.fetchHealth.mockResolvedValueOnce(health(3));
    api.fetchStats.mockResolvedValueOnce(stats(3));
    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(api.fetchHealth).toHaveBeenCalledTimes(2);
    expect(api.fetchStats).toHaveBeenCalledTimes(2);
    expect(result.current.health).toEqual(health(3));
    expect(result.current.healthError).toBeNull();
    expect(result.current.statsError).toBeNull();
  });

  it('aborts in-flight requests on unmount without reporting errors', async () => {
    api.fetchHealth.mockImplementation(pendingUntilAbort);
    api.fetchStats.mockImplementation(pendingUntilAbort);

    const { result, unmount } = renderHook(() => useBackendStatus());
    const healthSignal = api.fetchHealth.mock.calls[0]?.[0] as AbortSignal;
    const statsSignal = api.fetchStats.mock.calls[0]?.[0] as AbortSignal;
    expect(healthSignal.aborted).toBe(false);

    unmount();

    expect(healthSignal.aborted).toBe(true);
    expect(statsSignal.aborted).toBe(true);
    expect(result.current.healthError).toBeNull();
    expect(result.current.statsError).toBeNull();
  });

  it('aborts the previous request on refresh() and ignores its late result', async () => {
    api.fetchHealth.mockResolvedValue(health(10));
    api.fetchStats.mockResolvedValueOnce(stats(10));
    const { result } = await renderLoaded();

    // First refresh: /stats hangs and resolves late (ignoring the abort signal).
    let resolveStale: (value: StatsResponse) => void = () => {};
    api.fetchStats.mockImplementationOnce(() => new Promise<StatsResponse>((resolve) => (resolveStale = resolve)));
    act(() => result.current.refresh());
    const staleSignal = api.fetchStats.mock.calls[1]?.[0] as AbortSignal;

    // Second refresh supersedes it.
    api.fetchStats.mockResolvedValueOnce(stats(30));
    act(() => result.current.refresh());
    expect(staleSignal.aborted).toBe(true);
    await waitFor(() => expect(result.current.stats?.totals.all).toBe(30));

    await act(async () => resolveStale(stats(99)));
    expect(result.current.stats?.totals.all).toBe(30);
    expect(result.current.health?.totals.all).toBe(30);
    expect(result.current.loading).toBe(false);
    expect(api.fetchHealth).toHaveBeenCalledTimes(1);
  });
});
