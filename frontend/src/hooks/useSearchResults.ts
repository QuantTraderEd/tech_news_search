/** Runs GET /api/v1/search whenever the effective query changes, cancelling superseded requests. */

import { useEffect, useMemo, useState } from 'react';

import { ApiError, isAbortError, searchContents } from '../api/client';
import type { SearchParams, SearchResponse } from '../types/search';

export interface SearchResultsState {
  data: SearchResponse | null;
  loading: boolean;
  error: ApiError | null;
}

export function useSearchResults(params: SearchParams, enabled: boolean, refreshToken: number): SearchResultsState {
  const [data, setData] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);

  // Stable dependency: re-run only when the serialized request actually changes.
  const requestKey = useMemo(() => JSON.stringify(params), [params]);

  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    searchContents(JSON.parse(requestKey) as SearchParams, controller.signal)
      .then((response) => {
        setData(response);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (isAbortError(err)) return;
        setError(err instanceof ApiError ? err : new ApiError(0, err instanceof Error ? err.message : String(err)));
        setLoading(false);
      });

    return () => controller.abort();
  }, [requestKey, enabled, refreshToken]);

  return { data, loading, error };
}
