/** Loads /health (no token) and /stats (token-protected) and exposes a manual refresh. */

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

  useEffect(() => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    setLoading(true);

    const healthTask = fetchHealth(controller.signal)
      .then((data) => {
        setHealth(data);
        setHealthError(null);
      })
      .catch((error: unknown) => {
        if (!isAbortError(error)) setHealthError(toApiError(error));
      });

    const statsTask = fetchStats(controller.signal)
      .then((data) => {
        setStats(data);
        setStatsError(null);
      })
      .catch((error: unknown) => {
        if (!isAbortError(error)) setStatsError(toApiError(error));
      });

    void Promise.allSettled([healthTask, statsTask]).then(() => {
      if (!controller.signal.aborted) setLoading(false);
    });

    return () => controller.abort();
  }, [nonce]);

  const refresh = useCallback(() => setNonce((n) => n + 1), []);

  return { health, stats, healthError, statsError, loading, refresh };
}
