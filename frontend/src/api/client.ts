/**
 * Fetch client for the separated FastAPI backend (`/api/v1`).
 *
 * - `VITE_API_BASE_URL` selects an absolute API origin (e.g. https://api.example.com). When unset the
 *   SPA calls relative `/api/v1/...`, served by the Vite dev proxy, nginx, or a Firebase rewrite.
 * - Every call accepts an `AbortSignal` so superseded searches / closed drawers cancel in-flight requests.
 * - Optional `X-Access-Token` (APP_ACCESS_TOKEN) and `X-Sync-Token` (SYNC_API_TOKEN) headers are read
 *   from `localStorage` (configured in the sync modal) and sent only when present.
 * - `streamRagAnswer` reads `POST /api/v1/rag/ask` (`stream: true`) as SSE via `fetch` + `ReadableStream`.
 */

import type {
  ApiErrorBody,
  BriefingPeriod,
  BriefingResponse,
  BriefingSummaryRequest,
  BriefingSummaryResponse,
  ContentDetail,
  HealthResponse,
  RagAskRequest,
  RagAskResponse,
  RagStreamDeltaData,
  RagStreamDoneData,
  RagStreamErrorData,
  RagStreamReferencesData,
  RagStreamSuggestionsData,
  SearchParams,
  SearchResponse,
  SimilarContentsResponse,
  StatsResponse,
  SyncRequest,
  SyncResponse,
} from '../types/search';
import { parseComparisonEcho, parseConversationEcho, parseRagStreamEvent, parseSuggestionList, readSseStream } from './sse';

export const API_PREFIX = '/api/v1';

// ---------------------------------------------------------------------------------------------
// Base URL resolution
// ---------------------------------------------------------------------------------------------

/**
 * Normalize a configured API origin: trims whitespace and trailing slashes, and tolerates values
 * that already include the `/api/v1` prefix. Empty → relative URLs.
 */
export function resolveApiBase(raw: string | null | undefined): string {
  let base = (raw ?? '').trim();
  base = base.replace(/\/+$/, '');
  base = base.replace(/\/api\/v1$/i, '');
  return base.replace(/\/+$/, '');
}

export const API_BASE_URL: string = resolveApiBase(import.meta.env.VITE_API_BASE_URL);

export type QueryValue = string | number | boolean | null | undefined;

/** Build `${base}/api/v1${path}?query`, skipping null / undefined / empty-string params. */
export function buildApiUrl(path: string, query?: Record<string, QueryValue>, base: string = API_BASE_URL): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  let url = `${base}${API_PREFIX}${normalizedPath}`;
  if (query) {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(query)) {
      if (value === null || value === undefined) continue;
      const str = typeof value === 'string' ? value : String(value);
      if (str === '') continue;
      params.append(key, str);
    }
    const qs = params.toString();
    if (qs) url += `?${qs}`;
  }
  return url;
}

// ---------------------------------------------------------------------------------------------
// Optional token storage (localStorage)
// ---------------------------------------------------------------------------------------------

export type TokenKind = 'access' | 'sync';

const TOKEN_STORAGE_KEYS: Record<TokenKind, string> = {
  access: 'tech_news_search.access_token',
  sync: 'tech_news_search.sync_token',
};

function getStorage(): Storage | null {
  try {
    return typeof window !== 'undefined' && window.localStorage ? window.localStorage : null;
  } catch {
    return null; // Disabled storage (privacy mode / sandboxed iframe)
  }
}

export function getStoredToken(kind: TokenKind): string {
  try {
    return getStorage()?.getItem(TOKEN_STORAGE_KEYS[kind])?.trim() ?? '';
  } catch {
    return '';
  }
}

export function setStoredToken(kind: TokenKind, value: string): void {
  const storage = getStorage();
  if (!storage) return;
  try {
    const trimmed = value.trim();
    if (trimmed) storage.setItem(TOKEN_STORAGE_KEYS[kind], trimmed);
    else storage.removeItem(TOKEN_STORAGE_KEYS[kind]);
  } catch {
    /* quota / disabled storage: ignore */
  }
}

/** Build request headers, attaching optional tokens only when configured. */
export function buildHeaders(options: { json?: boolean; accept?: string; includeSyncToken?: boolean } = {}): Headers {
  const headers = new Headers();
  headers.set('Accept', options.accept ?? 'application/json');
  if (options.json) headers.set('Content-Type', 'application/json');
  const accessToken = getStoredToken('access');
  if (accessToken) headers.set('X-Access-Token', accessToken);
  if (options.includeSyncToken) {
    const syncToken = getStoredToken('sync');
    if (syncToken) headers.set('X-Sync-Token', syncToken);
  }
  return headers;
}

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }

  /** 401: APP_ACCESS_TOKEN / SYNC_API_TOKEN required or invalid. */
  get isAuthError(): boolean {
    return this.status === 401;
  }
}

export function isAbortError(error: unknown): boolean {
  return (
    (error instanceof DOMException && error.name === 'AbortError') ||
    (error instanceof Error && error.name === 'AbortError')
  );
}

function describeDetail(body: ApiErrorBody | null): string | null {
  if (!body || body.detail === undefined || body.detail === null) return null;
  if (typeof body.detail === 'string') return body.detail;
  if (Array.isArray(body.detail)) {
    const parts = body.detail
      .map((d) => {
        const loc = Array.isArray(d.loc) ? d.loc.filter((p) => p !== 'body' && p !== 'query').join('.') : '';
        return [loc, d.msg].filter(Boolean).join(': ');
      })
      .filter(Boolean);
    return parts.length > 0 ? parts.join(' / ') : null;
  }
  return null;
}

const STATUS_HINTS: Record<number, string> = {
  401: '접근 토큰이 필요하거나 올바르지 않습니다. [데이터 동기화] → 토큰 설정에서 토큰을 입력해 주세요.',
  404: '요청한 항목을 찾을 수 없습니다.',
  409: '다른 동기화 작업이 이미 진행 중입니다. 잠시 후 다시 시도해 주세요.',
  502: '백엔드 게이트웨이 오류가 발생했습니다.',
  503: '서비스를 일시적으로 사용할 수 없습니다.',
};

export async function toApiError(response: Response): Promise<ApiError> {
  let body: ApiErrorBody | null = null;
  try {
    const text = await response.text();
    body = text ? (JSON.parse(text) as ApiErrorBody) : null;
  } catch {
    body = null;
  }
  const detail =
    describeDetail(body) ??
    STATUS_HINTS[response.status] ??
    `요청 처리 중 오류가 발생했습니다 (HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ''}).`;
  return new ApiError(response.status, detail);
}

function networkError(): ApiError {
  const target = API_BASE_URL || '(현재 오리진의 /api 프록시)';
  return new ApiError(0, `백엔드 API 서버에 연결할 수 없습니다: ${target}. 백엔드(:8080) 실행 상태를 확인해 주세요.`);
}

// ---------------------------------------------------------------------------------------------
// Core request helper
// ---------------------------------------------------------------------------------------------

interface RequestOptions {
  method?: 'GET' | 'POST';
  query?: Record<string, QueryValue>;
  body?: unknown;
  signal?: AbortSignal;
  includeSyncToken?: boolean;
}

export async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = 'GET', query, body, signal, includeSyncToken } = options;
  const hasBody = body !== undefined;
  let response: Response;
  try {
    response = await fetch(buildApiUrl(path, query), {
      method,
      headers: buildHeaders({ json: hasBody, includeSyncToken }),
      body: hasBody ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw networkError();
  }
  if (!response.ok) throw await toApiError(response);
  return (await response.json()) as T;
}

// ---------------------------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------------------------

/** GET /api/v1/health (never requires a token). */
export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health', { signal });
}

/** GET /api/v1/stats — totals, news media, X users, Telegram channels, categories, date range. */
export function fetchStats(signal?: AbortSignal): Promise<StatsResponse> {
  return requestJson<StatsResponse>('/stats', { signal });
}

/** GET /api/v1/search */
export function searchContents(params: SearchParams, signal?: AbortSignal): Promise<SearchResponse> {
  const query: Record<string, QueryValue> = {
    q: params.q,
    source_type: params.source_type,
    media: params.media,
    twitter_user: params.twitter_user,
    telegram_channel: params.telegram_channel,
    category: params.category,
    date_from: params.date_from,
    date_to: params.date_to,
    has_summary: params.has_summary,
    has_images: params.has_images,
    expand_synonyms: params.expand_synonyms,
    sort: params.sort,
    page: params.page,
    size: params.size,
  };
  return requestJson<SearchResponse>('/search', { query, signal });
}

/** GET /api/v1/contents/{content_id} */
export function fetchContentDetail(contentId: number, signal?: AbortSignal): Promise<ContentDetail> {
  return requestJson<ContentDetail>(`/contents/${encodeURIComponent(String(contentId))}`, { signal });
}

/** GET /api/v1/contents/{id}/similar — related posts from other sources (F2-1). Older APIs answer 404. */
export function fetchSimilarContents(contentId: number, signal?: AbortSignal, limit = 6): Promise<SimilarContentsResponse> {
  return requestJson<SimilarContentsResponse>(`/contents/${encodeURIComponent(String(contentId))}/similar`, {
    query: { limit, cross_source: true },
    signal,
  });
}

/** GET /api/v1/briefing: issues several sources covered in the period (F1-3). Older APIs answer 404. */
export function fetchBriefing(period: BriefingPeriod, signal?: AbortSignal, date?: string | null): Promise<BriefingResponse> {
  return requestJson<BriefingResponse>('/briefing', { query: { period, date }, signal });
}

/** POST /api/v1/briefing/summary: AI summary of one issue (one Gemini generation unless the server has it cached). */
export function requestBriefingSummary(payload: BriefingSummaryRequest, signal?: AbortSignal): Promise<BriefingSummaryResponse> {
  return requestJson<BriefingSummaryResponse>('/briefing/summary', { method: 'POST', body: payload, signal });
}

/** POST /api/v1/sync (sends X-Sync-Token when configured). */
export function triggerSync(payload: SyncRequest, signal?: AbortSignal): Promise<SyncResponse> {
  return requestJson<SyncResponse>('/sync', { method: 'POST', body: payload, signal, includeSyncToken: true });
}

/** POST /api/v1/rag/ask (non-streaming JSON). */
export function askRag(payload: RagAskRequest, signal?: AbortSignal): Promise<RagAskResponse> {
  return requestJson<RagAskResponse>('/rag/ask', { method: 'POST', body: { ...payload, stream: false }, signal });
}

// ---------------------------------------------------------------------------------------------
// RAG SSE streaming
// ---------------------------------------------------------------------------------------------

export interface RagStreamHandlers {
  onReferences?: (data: RagStreamReferencesData) => void;
  onDelta?: (data: RagStreamDeltaData, fullText: string) => void;
  onDone?: (data: RagStreamDoneData) => void;
  /** F1-1: suggested follow-up questions, after `done` (only when the request carried `conversation`). */
  onSuggestions?: (data: RagStreamSuggestionsData) => void;
  onError?: (data: RagStreamErrorData) => void;
}

export interface RagStreamResult {
  answer: string;
  references: RagStreamReferencesData | null;
  done: RagStreamDoneData | null;
  error: RagStreamErrorData | null;
  /** F1-1: suggested follow-up questions (absent / null when none were sent). */
  suggestions?: string[] | null;
}

/**
 * POST /api/v1/rag/ask with `stream: true` and dispatch `references` → `delta`* → `done` (→ `suggestions`) | `error`
 * events in real time. Resolves with the accumulated result once the stream closes.
 * HTTP-level failures (401/422/503 before streaming starts) reject with `ApiError`; aborting the
 * signal rejects with an `AbortError`.
 */
export async function streamRagAnswer(
  payload: RagAskRequest,
  handlers: RagStreamHandlers = {},
  signal?: AbortSignal,
): Promise<RagStreamResult> {
  let response: Response;
  try {
    response = await fetch(buildApiUrl('/rag/ask'), {
      method: 'POST',
      headers: buildHeaders({ json: true, accept: 'text/event-stream' }),
      body: JSON.stringify({ ...payload, stream: true }),
      signal,
    });
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw networkError();
  }
  if (!response.ok) throw await toApiError(response);

  const result: RagStreamResult = { answer: '', references: null, done: null, error: null };

  // Defensive fallback: a proxy/backend that ignores `stream` and returns plain JSON.
  const contentType = response.headers.get('content-type') ?? '';
  if (contentType.includes('application/json') || !response.body) {
    const json = (await response.json()) as RagAskResponse;
    result.references = {
      question: json.question,
      expanded_keywords: json.expanded_keywords,
      retrieved_count: json.retrieved_count,
      references: json.references,
    };
    const conversation = parseConversationEcho(json.conversation);
    if (conversation) result.references.conversation = conversation;
    const comparison = parseComparisonEcho(json.comparison);
    if (comparison) result.references.comparison = comparison;
    handlers.onReferences?.(result.references);
    result.answer = json.answer;
    handlers.onDelta?.({ text: json.answer }, result.answer);
    result.done = {
      cited_indices: json.references.filter((r) => r.cited).map((r) => r.ref_index),
      cited_count: json.cited_count,
      model: json.model,
      elapsed_ms: json.elapsed_ms,
      finish_reason: json.finish_reason ?? null,
      truncated: json.truncated === true,
    };
    handlers.onDone?.(result.done);
    const suggestions = parseSuggestionList(json.suggested_questions);
    if (suggestions && suggestions.length > 0) {
      result.suggestions = suggestions;
      handlers.onSuggestions?.({ questions: suggestions });
    }
    return result;
  }

  await readSseStream(response.body, (message) => {
    const event = parseRagStreamEvent(message);
    if (!event) return;
    switch (event.event) {
      case 'references':
        result.references = event.data;
        handlers.onReferences?.(event.data);
        break;
      case 'delta':
        result.answer += event.data.text;
        handlers.onDelta?.(event.data, result.answer);
        break;
      case 'done':
        result.done = event.data;
        handlers.onDone?.(event.data);
        break;
      case 'suggestions':
        result.suggestions = event.data.questions;
        handlers.onSuggestions?.(event.data);
        break;
      case 'error':
        result.error = event.data;
        handlers.onError?.(event.data);
        break;
    }
  });

  return result;
}
