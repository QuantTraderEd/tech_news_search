/**
 * Loads /health (no token) and /stats (token-protected) and exposes a manual refresh.
 *
 * - First load: both in parallel. /health is needed for status + storage_mode and still answers
 *   when /stats is rejected with 401 (APP_ACCESS_TOKEN set, browser has no token yet).
 * - refresh() while the backend is known to be up (e.g. right after a sync or a token change):
 *   only /stats, whose totals / last_synced_at are copied into `health`. /health is requested
 *   only as a fallback when /stats fails, or when the previous /health check failed.
 */

import { useCallback, useEffect, useRef, useState } from 'react';

import { ApiError, fetchHealth, fetchStats, isAbortError } from '../api/client';
import type { HealthResponse, StatsResponse } from '../types/search';

export interface BackendStatus {
  health: HealthResponse | null;
  stats: StatsResponse | null;
  healthError: ApiError | null;
  statsError: ApiError | null;
  loading: boolean;
  refresh: () => void;
}

function toApiError(error: unknown): ApiError {
  return error instanceof ApiError ? error : new ApiError(0, error instanceof Error ? error.message : String(error));
}

export function useBackendStatus(): BackendStatus {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [healthError, setHealthError] = useState<ApiError | null>(null);
  const [statsError, setStatsError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);
  const [nonce, setNonce] = useState(0);
  const controllerRef = useRef<AbortController | null>(null);
  // True while the last completed /health check succeeded (backend reachable).
  const healthOkRef = useRef(false);

  useEffect(() => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    const { signal } = controller;
    setLoading(true);

    const loadHealth = () =>
      fetchHealth(signal)
        .then((data) => {
          if (signal.aborted) return;
          healthOkRef.current = true;
          setHealth(data);
          setHealthError(null);
        })
        .catch((error: unknown) => {
          if (signal.aborted || isAbortError(error)) return;
          healthOkRef.current = false;
          setHealthError(toApiError(error));
        });

    /** Resolves true when /stats succeeded. */
    const loadStats = (syncHealth: boolean) =>
      fetchStats(signal)
        .then((data) => {
          if (signal.aborted) return false;
          setStats(data);
          setStatsError(null);
          if (syncHealth) {
            setHealth((prev) => (prev ? { ...prev, totals: data.totals, last_synced_at: data.last_synced_at } : prev));
          }
          return true;
        })
        .catch((error: unknown) => {
          if (signal.aborted || isAbortError(error)) return false;
          setStatsError(toApiError(error));
          return false;
        });

    const statsFirst = nonce > 0 && healthOkRef.current;
    const task = statsFirst
      ? loadStats(true).then((ok) => (ok || signal.aborted ? undefined : loadHealth()))
      : Promise.allSettled([loadHealth(), loadStats(false)]);

    void task.then(() => {
      if (!signal.aborted) setLoading(false);
    });

    return () => controller.abort();
  }, [nonce]);

  const refresh = useCallback(() => setNonce((n) => n + 1), []);

  return { health, stats, healthError, statsError, loading, refresh };
}
