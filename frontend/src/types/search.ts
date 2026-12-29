/**
 * Strict TypeScript mirrors of backend/app/api/schemas.py (Pydantic v2).
 *
 * Conventions:
 * - Response models: every field is always serialized by FastAPI (defaults included), so fields are
 *   required here; `X | None` in Python becomes `X | null`.
 * - Request models: fields that carry a Python default are optional (`?`) because the backend fills them.
 * - `dict[str, Any]` becomes `Record<string, unknown>` (narrow with helpers before use).
 */

// ---------------------------------------------------------------------------------------------
// Shared literals
// ---------------------------------------------------------------------------------------------

export type SourceType = 'news' | 'twitter' | 'telegram';
export type SourceTypeFilter = 'all' | SourceType;
export type SortOrder = 'relevance' | 'latest' | 'oldest' | 'views' | 'forwards';
export type SyncSource = 'local' | 'gcs';
export type SyncScope = 'all' | SourceType;

export const SOURCE_TYPES: readonly SourceType[] = ['news', 'twitter', 'telegram'] as const;

/** True for engagement sort options that only apply to the Telegram tab (F2-4). */
export function isTelegramOnlySort(sort: SortOrder | null | undefined): boolean {
  return sort === 'views' || sort === 'forwards';
}

// ---------------------------------------------------------------------------------------------
// GET /api/v1/health
// ---------------------------------------------------------------------------------------------

/** schemas.TotalsModel */
export interface TotalsModel {
  all: number;
  news: number;
  twitter: number;
  telegram: number;
  embedded: number;
}

/** schemas.HealthResponse */
export interface HealthResponse {
  status: string;
  storage_mode: string;
  totals: TotalsModel;
  last_synced_at: string | null;
}

// ---------------------------------------------------------------------------------------------
// GET /api/v1/search
// ---------------------------------------------------------------------------------------------

/** schemas.SearchFacets */
export interface SearchFacets {
  all: number;
  news: number;
  twitter: number;
  telegram: number;
}

/** schemas.SearchQueryEcho */
export interface SearchQueryEcho {
  q: string;
  expanded_terms: string[];
  source_type: string;
  media: string;
  twitter_user: string;
  telegram_channel: string;
  category: string;
  date_from: string | null;
  date_to: string | null;
  has_summary: boolean;
  /** Absent in answers from an API older than this filter. */
  has_images?: boolean;
  expand_synonyms: boolean;
  sort: SortOrder;
}

/** schemas.SearchItem */
export interface SearchItem {
  id: number;
  source_type: SourceType;
  source: string;
  source_label: string;
  source_group: string;
  categories: string[];
  author: string;
  published_date: string;
  published_at: string;
  title: string;
  url: string;
  snippet: string;
  has_summary: boolean;
  summary: string | null;
  image_count: number;
  metadata: Record<string, unknown>;
}

/** schemas.SearchResponse */
export interface SearchResponse {
  total: number;
  facets: SearchFacets;
  page: number;
  size: number;
  total_pages: number;
  query: SearchQueryEcho;
  elapsed_ms: number;
  items: SearchItem[];
}

/** Query parameters accepted by GET /api/v1/search (routes.search_contents). */
export interface SearchParams {
  q?: string;
  source_type?: string;
  media?: string;
  twitter_user?: string;
  telegram_channel?: string;
  category?: string;
  date_from?: string | null;
  date_to?: string | null;
  has_summary?: boolean;
  /** X posts with images only; sent only when on. */
  has_images?: boolean;
  expand_synonyms?: boolean;
  sort?: SortOrder | null;
  page?: number;
  size?: number;
}

// ---------------------------------------------------------------------------------------------
// GET /api/v1/contents/{content_id}
// ---------------------------------------------------------------------------------------------

/** schemas.ContentDetail */
export interface ContentDetail {
  id: number;
  canonical_url: string;
  url: string;
  external_id: string | null;
  source_type: SourceType;
  source: string;
  source_label: string;
  source_group: string;
  categories: string[];
  author: string;
  published_date: string;
  published_at: string;
  title: string;
  has_summary: boolean;
  summary: string | null;
  clean_content: string;
  original_text: string;
  image_urls: string[];
  metadata: Record<string, unknown>;
  collected_ymd: string;
  created_at: string;
  updated_at: string;
}

// ---------------------------------------------------------------------------------------------
// GET /api/v1/contents/{id}/similar (F2-1)
// ---------------------------------------------------------------------------------------------

/** Statuses the API documents; the client hides the section for anything but `ok` (unknown values included). */
export type SimilarStatus = 'ok' | 'too_short' | 'no_embedding' | 'unavailable' | 'disabled';

/** schemas.SimilarContentItem (`score` is for debugging only and never rendered) */
export interface SimilarContentItem {
  id: number;
  source_type: SourceType;
  source: string;
  source_label: string;
  published_date: string;
  published_at: string;
  title: string;
  url: string;
  score: number;
}

/** schemas.SimilarContentsResponse */
export interface SimilarContentsResponse {
  content_id: number;
  status: SimilarStatus;
  items: SimilarContentItem[];
}

// ---------------------------------------------------------------------------------------------
// GET /api/v1/briefing, POST /api/v1/briefing/summary (F1-3)
// ---------------------------------------------------------------------------------------------

export type BriefingPeriod = 'daily' | 'weekly';
export type BriefingStatus = 'ok' | 'empty' | 'unavailable' | 'disabled';

/** schemas.BriefingDocModel (`score` is for debugging only and never rendered) */
export interface BriefingDoc {
  /** Citation number of the document inside its issue: 1..K. */
  number: number;
  id: number;
  source_type: SourceType;
  source: string;
  source_label: string;
  published_date: string;
  published_at: string;
  title: string;
  url: string;
  score: number;
}

/** schemas.BriefingIssueModel */
export interface BriefingIssue {
  /** 12 hex digits derived from the document ids; identifies the issue in a summary request. */
  key: string;
  rank: number;
  /** Provisional title (title of the seed document) until a summary supplies one. */
  title: string;
  source_count: number;
  doc_count: number;
  /** Source types without a document are absent. */
  type_counts: Partial<Record<SourceType, number>>;
  first_date: string;
  last_date: string;
  docs: BriefingDoc[];
}

/** schemas.BriefingResponse: dates may be null unless `status` is `ok`. */
export interface BriefingResponse {
  status: BriefingStatus;
  period: BriefingPeriod;
  date: string | null;
  date_from: string | null;
  date_to: string | null;
  doc_count: number;
  eligible_count: number;
  truncated: boolean;
  summary_enabled: boolean;
  issues: BriefingIssue[];
}

/** schemas.BriefingSummaryRequest: `date` is the `date` of the briefing on screen. */
export interface BriefingSummaryRequest {
  period: BriefingPeriod;
  date: string | null;
  key: string;
}

export type BriefingSummaryStatus = 'ok' | 'stale' | 'disabled' | 'unavailable' | 'failed';

/** schemas.BriefingSummaryResponse: text fields are null and `cited` is empty unless `status` is `ok`. */
export interface BriefingSummaryResponse {
  key: string;
  status: BriefingSummaryStatus;
  title: string | null;
  overview: string | null;
  views: Record<SourceType, string | null>;
  cited: number[];
  model: string | null;
  cached: boolean;
  elapsed_ms: number;
}

// ---------------------------------------------------------------------------------------------
// GET /api/v1/stats
// ---------------------------------------------------------------------------------------------

/** schemas.NewsSourceStat */
export interface NewsSourceStat {
  source: string;
  label: string;
  count: number;
}

/** schemas.TwitterUserStat */
export interface TwitterUserStat {
  source: string;
  label: string;
  group: string;
  count: number;
}

/** schemas.TelegramChannelStat */
export interface TelegramChannelStat {
  source: string;
  label: string;
  count: number;
}

/** schemas.CategoryStat */
export interface CategoryStat {
  category: string;
  count: number;
}

/** schemas.DateRangeModel */
export interface DateRangeModel {
  min_date: string | null;
  max_date: string | null;
}

/** schemas.RetentionInfo (I5-6): documents published before floor_date are in monthly archive files. */
export interface RetentionInfo {
  /** YYYY-MM-01 */
  floor_date: string;
  retention_months: number;
  last_roll_at?: string | null;
}

/** schemas.StatsResponse */
export interface StatsResponse {
  totals: TotalsModel;
  news_sources: NewsSourceStat[];
  twitter_users: TwitterUserStat[];
  telegram_channels: TelegramChannelStat[];
  categories: CategoryStat[];
  date_range: DateRangeModel;
  last_synced_at: string | null;
  /** null / absent: no retention floor yet (or an older backend) — the UI then stays as before. */
  retention?: RetentionInfo | null;
}

// ---------------------------------------------------------------------------------------------
// POST /api/v1/sync
// ---------------------------------------------------------------------------------------------

/** schemas.SyncRequest (fields with backend defaults are optional). */
export interface SyncRequest {
  source?: SyncSource;
  scope?: string;
  date_from?: string | null;
  date_to?: string | null;
  force?: boolean;
  upload_snapshot?: boolean;
  embed?: boolean;
  /** 1 ≤ max_embed ≤ 20000 */
  max_embed?: number | null;
  /** Preview only: compare file metadata with synced_files; no download/DB write/embedding/upload. */
  dry_run?: boolean;
  /** Client-driven paging options (I4-2 2·3단계). */
  /** 0 skips file ingestion (embed/finalize-only); 1..5000 limits files per page; null = unlimited. */
  max_files?: number | null;
  /** Deterministic cursor token returned by the previous file page. */
  cursor?: string | null;
  /** Short-TTL server cached plan ID from dry_run or the first file page. */
  plan_id?: string | null;
  /** Soft server time budget per page in seconds (1..540). */
  time_budget_sec?: number | null;
  /** False on intermediate pages (skip FTS optimize, sync_history, snapshot upload); true on final call. */
  finalize?: boolean;
}

/** schemas.SyncResponse */
export interface SyncResponse {
  sync_source: SyncSource;
  date_range: string;
  content_scope: string;
  scanned_files: number;
  skipped_files: number;
  processed_files: number;
  inserted_count: number;
  updated_count: number;
  upserted_count: number;
  unchanged_count: number;
  skipped_records: number;
  embedded_count: number;
  by_source_type: Record<string, number>;
  /** e.g. `uploaded`, `reloaded+uploaded`; dry run: `reload_pending` when a newer snapshot would be reloaded first. */
  snapshot_action: string | null;
  snapshot_generation?: number | null;
  snapshot_reload?: string | null;
  elapsed_ms: number;
  errors: string[];
  // File plan & dry-run preview (I4-2). Optional so an older backend that omits them stays compatible.
  // scanned_files = skipped_files + pending_files, pending_files = new_files + changed_files + forced_files
  dry_run?: boolean;
  /** Files a real run processes (all scanned files when force=true). */
  pending_files?: number;
  /** file_key not yet in synced_files. */
  new_files?: number;
  /** Known file whose fingerprint changed. */
  changed_files?: number;
  /** Same fingerprint, re-ingested only because force=true. */
  forced_files?: number;
  pending_by_source_type?: Record<string, number>;
  /** Dry run only: documents already in the DB without an embedding. */
  pending_embeds?: number;
  // Client-driven paging state (I4-2 2·3단계). Optional for backward compatibility with older backends.
  plan_id?: string | null;
  next_cursor?: string | null;
  has_more_files?: boolean;
  remaining_files?: number;
  has_more_embeds?: boolean;
  remaining_embeds?: number;
  has_more?: boolean;
  retry_after_sec?: number | null;
  finalized?: boolean;
  // Retention floor (I5-6). Optional: an older backend omits them, and without a floor they stay 0 / null.
  /** New documents not inserted because they were published before retention_floor. */
  skipped_retention?: number;
  /** YYYY-MM-01, or null when no floor is enforced. */
  retention_floor?: string | null;
}

// ---------------------------------------------------------------------------------------------
// POST /api/v1/rag/ask
// ---------------------------------------------------------------------------------------------

/** schemas.RagAskRequest (fields with backend defaults are optional). */
export interface RagAskRequest {
  /** 1..500 chars */
  question: string;
  source_type?: string;
  media?: string;
  twitter_user?: string;
  telegram_channel?: string;
  category?: string;
  date_from?: string | null;
  date_to?: string | null;
  has_summary?: boolean;
  /** 1 ≤ top_k ≤ 25 (default 12) */
  top_k?: number;
  stream?: boolean;
  /** F1-1 follow-up context. `{turns: []}` marks the first turn of a conversation; absent = single question. */
  conversation?: RagConversationInput;
  /** F1-2: present = the server may answer an "A vs B" question as a comparison; absent = plain analysis. */
  compare?: RagCompareInput;
}

/** schemas.RagCompare: no options yet, its presence turns the automatic detection on (F1-2). */
export type RagCompareInput = Record<string, never>;

/** F1-1: how a follow-up retrieves its documents (`auto` = server rule). */
export type RagFollowupMode = 'auto' | 'reanalyze' | 'search';

/** One entry of the conversation's reference table (citation number → contents.id). */
export interface RagConversationRef {
  ref_index: number;
  id: number;
}

/** A finished earlier turn as the client saw it (`answer` = head of the answer, context only). */
export interface RagConversationTurnInput {
  question: string;
  answer: string;
  ref_indices: number[];
  cited: number[];
}

/** schemas.RagConversation */
export interface RagConversationInput {
  turns: RagConversationTurnInput[];
  references: RagConversationRef[];
  mode: RagFollowupMode;
  suggest: boolean;
}

/** `conversation` echo of the `references` event / JSON response (only backends with F1-1 send it). */
export interface RagConversationEcho {
  turn: number;
  mode: 'reanalyze' | 'search';
  mode_reason: string;
  requested_mode: RagFollowupMode;
  ref_indices: number[];
  new_ref_indices: number[];
  missing_ref_indices: number[];
  dropped_ref_indices: number[];
  max_turns: number;
  suggest: boolean;
}

/** One retrieval group of a comparison (F1-2). */
export interface RagComparisonGroup {
  /** Compared subjects in question order; 'joint' = documents found with the whole question. */
  key: 'A' | 'B' | 'C' | 'joint';
  name: string;
  /** Search text that found this group's documents. */
  query: string;
  /** Citation numbers that belong to this group. */
  ref_indices: number[];
  /** Documents this group's search returned before merging. */
  found: number;
}

/** `comparison` echo of the `references` event / JSON response (only for requests that carried `compare`). */
export interface RagComparisonEcho {
  applied: boolean;
  /** null when not applied. */
  kind: 'subject' | null;
  /** Detection rule when applied, otherwise why it was not. */
  reason: string;
  /** Empty when not applied. */
  groups: RagComparisonGroup[];
}

/** schemas.RagReference */
export interface RagReference {
  ref_index: number;
  id: number;
  cited: boolean;
  source_type: SourceType;
  source: string;
  source_label: string;
  published_date: string;
  published_at: string;
  title: string;
  relevant_text: string;
  url: string;
  categories: string[];
  metadata: Record<string, unknown>;
  vector_score: number | null;
  rrf_score: number;
}

/** schemas.RagAskResponse */
export interface RagAskResponse {
  question: string;
  answer: string;
  references: RagReference[];
  expanded_keywords: string[];
  retrieved_count: number;
  cited_count: number;
  model: string;
  elapsed_ms: number;
  /** Gemini finish reason ("STOP", "MAX_TOKENS", ...); null/absent when unknown (older backends). */
  finish_reason?: string | null;
  /** True when generation ended abnormally and the answer may be cut off. */
  truncated?: boolean;
  /** F1-1: present only for requests that carried `conversation` (new backends). */
  conversation?: RagConversationEcho;
  suggested_questions?: string[];
  /** F1-2: present only for requests that carried `compare` (new backends). */
  comparison?: RagComparisonEcho;
}

// ---------------------------------------------------------------------------------------------
// POST /api/v1/rag/ask (stream: true) — SSE event payloads (backend/app/rag/service.ask_stream)
// ---------------------------------------------------------------------------------------------

/** `event: references` — DB-verified references emitted before generation starts. */
export interface RagStreamReferencesData {
  question: string;
  expanded_keywords: string[];
  retrieved_count: number;
  references: RagReference[];
  /** F1-1 echo; undefined = the backend does not support follow-up questions. */
  conversation?: RagConversationEcho;
  /** F1-2 echo; undefined = `compare` was not sent, or the backend does not support it or has it off. */
  comparison?: RagComparisonEcho;
}

/** `event: suggestions` — up to 3 suggested follow-up questions, sent after `done` (F1-1). */
export interface RagStreamSuggestionsData {
  questions: string[];
}

/** `event: delta` — incremental answer text chunk. */
export interface RagStreamDeltaData {
  text: string;
}

/** `event: done` — final citation summary + how generation ended. */
export interface RagStreamDoneData {
  cited_indices: number[];
  cited_count: number;
  model: string;
  elapsed_ms: number;
  /** Gemini finish reason ("STOP", "MAX_TOKENS", ...); null when the backend did not report one. */
  finish_reason: string | null;
  /** True when generation ended abnormally (e.g. output token limit) and the answer may be cut off. */
  truncated: boolean;
}

/** `event: error` — generation / configuration failure. */
export interface RagStreamErrorData {
  detail: string;
}

export type RagStreamEvent =
  | { event: 'references'; data: RagStreamReferencesData }
  | { event: 'delta'; data: RagStreamDeltaData }
  | { event: 'done'; data: RagStreamDoneData }
  | { event: 'suggestions'; data: RagStreamSuggestionsData }
  | { event: 'error'; data: RagStreamErrorData };

// ---------------------------------------------------------------------------------------------
// Error body (FastAPI HTTPException / validation error)
// ---------------------------------------------------------------------------------------------

export interface ApiErrorBody {
  detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>;
}

// ---------------------------------------------------------------------------------------------
// Narrowed metadata helpers
// ---------------------------------------------------------------------------------------------

/** Telegram `metadata` JSON preserved by the normalizer. */
export interface TelegramMetadata {
  views: number | null;
  forwards: number | null;
  has_media: boolean;
  media_type: string | null;
}

function asFiniteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** Safely narrow an untyped `metadata` dict to the Telegram shape. */
export function readTelegramMetadata(metadata: Record<string, unknown> | null | undefined): TelegramMetadata {
  const meta = metadata ?? {};
  const mediaType = meta.media_type;
  return {
    views: asFiniteNumber(meta.views),
    forwards: asFiniteNumber(meta.forwards),
    has_media: meta.has_media === true,
    media_type: typeof mediaType === 'string' && mediaType.trim() ? mediaType : null,
  };
}
