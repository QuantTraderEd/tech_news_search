import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { RagStreamDeltaData, RagStreamDoneData, RagStreamReferencesData } from '../types/search';
import {
  ApiError,
  buildApiUrl,
  buildHeaders,
  fetchBriefing,
  fetchContentDetail,
  getStoredToken,
  isAbortError,
  requestBriefingSummary,
  resolveApiBase,
  searchContents,
  setStoredToken,
  streamRagAnswer,
  triggerSync,
} from './client';

function sseResponse(body: string, sliceSize = 9): Response {
  const bytes = new TextEncoder().encode(body);
  let offset = 0;
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (offset >= bytes.length) {
        controller.close();
        return;
      }
      controller.enqueue(bytes.slice(offset, offset + sliceSize));
      offset += sliceSize;
    },
  });
  return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream; charset=utf-8' } });
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

const fetchMock = vi.fn<typeof fetch>();

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal('fetch', fetchMock);
  window.localStorage.clear();
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe('base URL handling', () => {
  it('normalizes VITE_API_BASE_URL values', () => {
    expect(resolveApiBase(undefined)).toBe('');
    expect(resolveApiBase('  ')).toBe('');
    expect(resolveApiBase('https://api.example.com/')).toBe('https://api.example.com');
    expect(resolveApiBase('https://api.example.com/api/v1/')).toBe('https://api.example.com');
    expect(resolveApiBase('http://127.0.0.1:8080//')).toBe('http://127.0.0.1:8080');
  });

  it('builds relative /api/v1 URLs by default and absolute URLs with a base', () => {
    expect(buildApiUrl('/health')).toBe('/api/v1/health');
    expect(buildApiUrl('stats', undefined, 'https://api.example.com')).toBe('https://api.example.com/api/v1/stats');
  });

  it('encodes query params and skips null / undefined / empty values', () => {
    const url = buildApiUrl('/search', { q: '엔비디아 HBM', media: 'zdnet,etnews', date_from: null, date_to: undefined, sort: '', page: 2, has_summary: false });
    const [path, qs] = url.split('?');
    expect(path).toBe('/api/v1/search');
    const params = new URLSearchParams(qs);
    expect(Object.fromEntries(params)).toEqual({ q: '엔비디아 HBM', media: 'zdnet,etnews', page: '2', has_summary: 'false' });
  });
});

describe('token headers', () => {
  it('sends no auth headers when tokens are not configured', () => {
    const headers = buildHeaders({ includeSyncToken: true });
    expect(headers.has('X-Access-Token')).toBe(false);
    expect(headers.has('X-Sync-Token')).toBe(false);
  });

  it('stores tokens in localStorage and attaches them (sync token only when requested)', () => {
    setStoredToken('access', '  acc-123 ');
    setStoredToken('sync', 'sync-456');
    expect(getStoredToken('access')).toBe('acc-123');
    expect(buildHeaders().get('X-Access-Token')).toBe('acc-123');
    expect(buildHeaders().has('X-Sync-Token')).toBe(false);
    expect(buildHeaders({ includeSyncToken: true }).get('X-Sync-Token')).toBe('sync-456');
    setStoredToken('access', '');
    expect(getStoredToken('access')).toBe('');
  });

  it('passes X-Access-Token on search and X-Sync-Token on sync requests', async () => {
    setStoredToken('access', 'acc');
    setStoredToken('sync', 'syn');
    fetchMock.mockResolvedValueOnce(jsonResponse({ total: 0, items: [] }));
    await searchContents({ q: 'HBM', telegram_channel: 'bumgore' });
    const [searchUrl, searchInit] = fetchMock.mock.calls[0]!;
    expect(String(searchUrl)).toBe('/api/v1/search?q=HBM&telegram_channel=bumgore');
    const searchHeaders = new Headers(searchInit?.headers);
    expect(searchHeaders.get('X-Access-Token')).toBe('acc');
    expect(searchHeaders.has('X-Sync-Token')).toBe(false);

    fetchMock.mockResolvedValueOnce(jsonResponse({ sync_source: 'gcs' }));
    await triggerSync({ source: 'gcs', scope: 'telegram', embed: true });
    const [syncUrl, syncInit] = fetchMock.mock.calls[1]!;
    expect(String(syncUrl)).toBe('/api/v1/sync');
    expect(syncInit?.method).toBe('POST');
    expect(JSON.parse(String(syncInit?.body))).toEqual({ source: 'gcs', scope: 'telegram', embed: true });
    const syncHeaders = new Headers(syncInit?.headers);
    expect(syncHeaders.get('X-Sync-Token')).toBe('syn');
    expect(syncHeaders.get('Content-Type')).toBe('application/json');
  });
});

describe('search query string (F2-4)', () => {
  it('sends has_images right after has_summary, and only when it is set', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ total: 0, items: [] }));
    await searchContents({ source_type: 'twitter', has_summary: false, has_images: true, expand_synonyms: true });
    fetchMock.mockResolvedValueOnce(jsonResponse({ total: 0, items: [] }));
    await searchContents({ source_type: 'twitter', has_summary: false, expand_synonyms: true });
    expect(String(fetchMock.mock.calls[0]![0])).toBe(
      '/api/v1/search?source_type=twitter&has_summary=false&has_images=true&expand_synonyms=true',
    );
    expect(String(fetchMock.mock.calls[1]![0])).toBe('/api/v1/search?source_type=twitter&has_summary=false&expand_synonyms=true');
  });
});

describe('error handling', () => {
  it('maps FastAPI string details to ApiError', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: 'Content 99 not found.' }, 404));
    const error = await fetchContentDetail(99).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(404);
    expect((error as ApiError).detail).toBe('Content 99 not found.');
  });

  it('flattens validation error arrays and flags auth errors', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: [{ loc: ['query', 'page'], msg: 'Input should be greater than 0' }] }, 422));
    await expect(searchContents({ page: 0 })).rejects.toMatchObject({ status: 422, detail: 'page: Input should be greater than 0' });

    fetchMock.mockResolvedValueOnce(new Response('', { status: 401 }));
    const authError = (await searchContents({}).catch((e: unknown) => e)) as ApiError;
    expect(authError.isAuthError).toBe(true);
    expect(authError.detail).toContain('토큰');
  });

  it('converts network failures into a friendly ApiError but rethrows aborts untouched', async () => {
    fetchMock.mockRejectedValueOnce(new TypeError('Failed to fetch'));
    await expect(searchContents({})).rejects.toMatchObject({ status: 0 });

    fetchMock.mockRejectedValueOnce(new DOMException('The operation was aborted.', 'AbortError'));
    const aborted = await searchContents({}).catch((e: unknown) => e);
    expect(isAbortError(aborted)).toBe(true);
  });
});

describe('streamRagAnswer', () => {
  const references = [
    {
      ref_index: 1,
      id: 512,
      cited: false,
      source_type: 'telegram',
      source: 'bumgore',
      source_label: '시장이야기 by 제이슨 (@bumgore)',
      published_date: '2026-10-01',
      published_at: '2026-10-01T23:15:18+00:00',
      title: '메모리 마켓 업데이트',
      relevant_text: 'DRAM/NAND 계약가격 강세 지속',
      url: 'https://t.me/bumgore/55036',
      categories: [],
      metadata: { views: 4360, forwards: 54 },
      vector_score: 0.8,
      rrf_score: 0.03,
    },
  ];
  const body =
    `event: references\ndata: ${JSON.stringify({ question: 'DRAM 가격', expanded_keywords: ['DRAM'], retrieved_count: 1, references })}\n\n` +
    `event: delta\ndata: ${JSON.stringify({ text: '### 요약\n' })}\n\n` +
    `event: delta\ndata: ${JSON.stringify({ text: '- 계약가 상승세 [1]' })}\n\n` +
    `event: done\ndata: ${JSON.stringify({ cited_indices: [1], cited_count: 1, model: 'gemini-3.8-flash', elapsed_ms: 980 })}\n\n`;

  it('POSTs stream:true and dispatches references → delta → done in order', async () => {
    setStoredToken('access', 'acc');
    fetchMock.mockResolvedValueOnce(sseResponse(body, 7));
    const calls: string[] = [];
    let refs: RagStreamReferencesData | null = null;
    const deltas: Array<[RagStreamDeltaData, string]> = [];
    let done: RagStreamDoneData | null = null;

    const result = await streamRagAnswer(
      { question: 'DRAM 가격', telegram_channel: 'bumgore', top_k: 8 },
      {
        onReferences: (d) => {
          calls.push('references');
          refs = d;
        },
        onDelta: (d, full) => {
          calls.push('delta');
          deltas.push([d, full]);
        },
        onDone: (d) => {
          calls.push('done');
          done = d;
        },
        onError: () => calls.push('error'),
      },
    );

    const [url, init] = fetchMock.mock.calls[0]!;
    expect(String(url)).toBe('/api/v1/rag/ask');
    expect(init?.method).toBe('POST');
    expect(JSON.parse(String(init?.body))).toEqual({ question: 'DRAM 가격', telegram_channel: 'bumgore', top_k: 8, stream: true });
    const headers = new Headers(init?.headers);
    expect(headers.get('Accept')).toBe('text/event-stream');
    expect(headers.get('X-Access-Token')).toBe('acc');

    expect(calls).toEqual(['references', 'delta', 'delta', 'done']);
    expect(refs!.references[0]!.url).toBe('https://t.me/bumgore/55036');
    expect(deltas.map(([, full]) => full)).toEqual(['### 요약\n', '### 요약\n- 계약가 상승세 [1]']);
    expect(done!.cited_indices).toEqual([1]);
    expect(result.answer).toBe('### 요약\n- 계약가 상승세 [1]');
    expect(result.error).toBeNull();
  });

  it('reports `event: error` frames through onError and the result', async () => {
    fetchMock.mockResolvedValueOnce(sseResponse(`event: error\ndata: {"detail":"RAG 생성 오류: quota"}\n\n`));
    const errors: string[] = [];
    const result = await streamRagAnswer({ question: 'x' }, { onError: (d) => errors.push(d.detail) });
    expect(errors).toEqual(['RAG 생성 오류: quota']);
    expect(result.error?.detail).toBe('RAG 생성 오류: quota');
    expect(result.done).toBeNull();
  });

  it('passes truncation info from SSE done events and the JSON fallback', async () => {
    fetchMock.mockResolvedValueOnce(
      sseResponse(
        `event: delta\ndata: {"text":"장기 평균(약 5"}\n\n` +
          `event: done\ndata: {"cited_indices":[],"cited_count":0,"model":"m","elapsed_ms":1,"finish_reason":"MAX_TOKENS","truncated":true}\n\n`,
      ),
    );
    const streamed = await streamRagAnswer({ question: 'x' });
    expect(streamed.done).toMatchObject({ finish_reason: 'MAX_TOKENS', truncated: true });

    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        question: 'x',
        answer: '부분 답변',
        references: [],
        expanded_keywords: [],
        retrieved_count: 0,
        cited_count: 0,
        model: 'm',
        elapsed_ms: 1,
        finish_reason: 'MAX_TOKENS',
        truncated: true,
      }),
    );
    const fallback = await streamRagAnswer({ question: 'x' });
    expect(fallback.done).toMatchObject({ finish_reason: 'MAX_TOKENS', truncated: true });
  });

  it('rejects with ApiError on HTTP errors before streaming', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: 'question must not be empty.' }, 422));
    await expect(streamRagAnswer({ question: ' ' })).rejects.toMatchObject({ status: 422, detail: 'question must not be empty.' });
  });

  it('falls back to a JSON (non-stream) response', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        question: 'q',
        answer: '답변 [1]',
        references: [{ ...references[0], cited: true }],
        expanded_keywords: [],
        retrieved_count: 1,
        cited_count: 1,
        model: 'm',
        elapsed_ms: 5,
      }),
    );
    const result = await streamRagAnswer({ question: 'q' });
    expect(result.answer).toBe('답변 [1]');
    expect(result.done?.cited_indices).toEqual([1]);
  });

  it('sends conversation as-is and dispatches suggestions after done (F1-1)', async () => {
    const echo = {
      turn: 2,
      mode: 'reanalyze',
      mode_reason: 'reanalyze_cue',
      requested_mode: 'auto',
      ref_indices: [1],
      new_ref_indices: [],
      missing_ref_indices: [],
      dropped_ref_indices: [],
      max_turns: 5,
      suggest: true,
    };
    const conversation = {
      turns: [{ question: 'DRAM 가격', answer: '상승 [1]', ref_indices: [1], cited: [1] }],
      references: [{ ref_index: 1, id: 512 }],
      mode: 'auto' as const,
      suggest: true,
    };
    fetchMock.mockResolvedValueOnce(
      sseResponse(
        `event: references\ndata: ${JSON.stringify({ question: 'q', expanded_keywords: [], retrieved_count: 1, references, conversation: echo })}\n\n` +
          `event: delta\ndata: {"text":"표 [1]"}\n\n` +
          `event: done\ndata: {"cited_indices":[1],"cited_count":1,"model":"m","elapsed_ms":1}\n\n` +
          `event: suggestions\ndata: {"questions":["마이크론만 보면?"]}\n\n`,
      ),
    );
    const calls: string[] = [];
    let refs: RagStreamReferencesData | null = null;
    const result = await streamRagAnswer(
      { question: '그중 표로', top_k: 8, conversation },
      {
        onReferences: (d) => {
          calls.push('references');
          refs = d;
        },
        onDone: () => calls.push('done'),
        onSuggestions: (d) => calls.push(`suggestions:${d.questions.join('|')}`),
      },
    );
    const [, init] = fetchMock.mock.calls[0]!;
    expect(JSON.parse(String(init?.body))).toEqual({ question: '그중 표로', top_k: 8, conversation, stream: true });
    expect(calls).toEqual(['references', 'done', 'suggestions:마이크론만 보면?']);
    expect(refs!.conversation).toEqual(echo);
    expect(result.suggestions).toEqual(['마이크론만 보면?']);
  });

  it('passes the echo and suggested_questions through the JSON fallback (F1-1)', async () => {
    const echo = {
      turn: 1,
      mode: 'search',
      mode_reason: 'first_turn',
      requested_mode: 'auto',
      ref_indices: [1],
      new_ref_indices: [1],
      missing_ref_indices: [],
      dropped_ref_indices: [],
      max_turns: 5,
      suggest: true,
    };
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        question: 'q',
        answer: '답변 [1]',
        references,
        expanded_keywords: [],
        retrieved_count: 1,
        cited_count: 1,
        model: 'm',
        elapsed_ms: 5,
        conversation: echo,
        suggested_questions: ['칩 1', '칩 2'],
      }),
    );
    const suggestions: string[][] = [];
    const result = await streamRagAnswer(
      { question: 'q', conversation: { turns: [], references: [], mode: 'auto', suggest: true } },
      { onSuggestions: (d) => suggestions.push(d.questions) },
    );
    expect(result.references?.conversation).toEqual(echo);
    expect(result.suggestions).toEqual(['칩 1', '칩 2']);
    expect(suggestions).toEqual([['칩 1', '칩 2']]);
  });

  it('passes the comparison echo through the SSE decoder and the JSON fallback (F1-2)', async () => {
    const applied = {
      applied: true,
      kind: 'subject',
      reason: 'vs_connector',
      groups: [
        { key: 'A', name: '엔비디아 블랙웰', query: '엔비디아 블랙웰 성능', ref_indices: [1, 2, 3, 4], found: 12 },
        { key: 'B', name: '구글 TPU', query: '구글 TPU 성능', ref_indices: [], found: 0 },
        { key: 'C', name: 'AMD MI450', query: 'AMD MI450 성능', ref_indices: [5], found: 3 },
        { key: 'joint', name: '공통', query: '엔비디아 블랙웰 vs 구글 TPU vs AMD MI450 성능', ref_indices: [6, 7], found: 12 },
      ],
    };
    const base = { question: 'q', expanded_keywords: [], retrieved_count: 1, references };
    const receive = async (response: Response): Promise<RagStreamReferencesData> => {
      fetchMock.mockResolvedValueOnce(response);
      const onReferences = vi.fn<(data: RagStreamReferencesData) => void>();
      await streamRagAnswer({ question: 'q', compare: {} }, { onReferences });
      expect(onReferences).toHaveBeenCalledTimes(1);
      return onReferences.mock.calls[0]![0];
    };
    const viaSse = (extra: object) =>
      receive(
        sseResponse(
          `event: references\ndata: ${JSON.stringify({ ...base, ...extra })}\n\n` +
            `event: done\ndata: {"cited_indices":[],"cited_count":0,"model":"m","elapsed_ms":1}\n\n`,
        ),
      );
    const viaJson = (extra: object) =>
      receive(jsonResponse({ ...base, answer: '답변', cited_count: 0, model: 'm', elapsed_ms: 1, ...extra }));

    const [groupA] = applied.groups;
    const malformed: unknown[] = [
      null,
      'subject',
      [applied],
      { ...applied, applied: 'true' },
      { ...applied, groups: undefined },
      { ...applied, groups: { A: groupA } },
      { ...applied, groups: [groupA, null] },
      { ...applied, groups: [{ ...groupA, key: 'D' }] },
      { ...applied, groups: [{ ...groupA, name: undefined }] },
      { ...applied, groups: [{ ...groupA, query: 1 }] },
      { ...applied, groups: [{ ...groupA, ref_indices: ['1', '2'] }] },
      { ...applied, groups: [{ ...groupA, ref_indices: [1.5] }] },
      { ...applied, groups: [{ ...groupA, ref_indices: 1 }] },
      { ...applied, groups: [{ ...groupA, found: undefined }] },
    ];
    for (const via of [viaSse, viaJson]) {
      expect((await via({ comparison: applied })).comparison).toEqual(applied);
      const skipped = { applied: false, kind: null, reason: 'no_cue', groups: [] };
      expect((await via({ comparison: skipped })).comparison).toEqual(skipped);

      // Old backend, or a malformed echo: the plain analysis screen, with the documents intact.
      expect('comparison' in (await via({}))).toBe(false);
      for (const comparison of malformed) {
        const data = await via({ comparison });
        expect('comparison' in data, JSON.stringify(comparison)).toBe(false);
        expect(data.references).toHaveLength(1);
      }
    }
  });

  it('honours AbortController cancellation', async () => {
    const controller = new AbortController();
    fetchMock.mockImplementationOnce((_input, init) => {
      const signal = init?.signal;
      const stream = new ReadableStream<Uint8Array>({
        start(ctrl) {
          ctrl.enqueue(new TextEncoder().encode(`event: delta\ndata: {"text":"부분"}\n\n`));
          signal?.addEventListener('abort', () => ctrl.error(new DOMException('The operation was aborted.', 'AbortError')));
        },
      });
      return Promise.resolve(new Response(stream, { headers: { 'Content-Type': 'text/event-stream' } }));
    });

    const deltas: string[] = [];
    const promise = streamRagAnswer({ question: 'q' }, { onDelta: (d) => deltas.push(d.text) }, controller.signal);
    await vi.waitFor(() => expect(deltas).toEqual(['부분']));
    controller.abort();
    const error = await promise.catch((e: unknown) => e);
    expect(isAbortError(error)).toBe(true);
  });
});

describe('trend briefing endpoints (F1-3)', () => {
  it('F2: fetchBriefing sends the period, and the date only when given', async () => {
    fetchMock.mockImplementation(() => Promise.resolve(jsonResponse({ status: 'empty' })));
    const { signal } = new AbortController();
    await fetchBriefing('weekly', signal);
    await fetchBriefing('daily', undefined, '2026-12-22');
    await fetchBriefing('daily', undefined, null);
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      '/api/v1/briefing?period=weekly',
      '/api/v1/briefing?period=daily&date=2026-12-22',
      '/api/v1/briefing?period=daily',
    ]);
    expect(fetchMock.mock.calls[0]![1]).toMatchObject({ method: 'GET', signal });
  });

  it('F2: requestBriefingSummary posts period, date and key', async () => {
    fetchMock.mockImplementation(() => Promise.resolve(jsonResponse({ status: 'stale' })));
    const { signal } = new AbortController();
    await requestBriefingSummary({ period: 'daily', date: '2026-12-23', key: 'ad23fd482fa5' }, signal);
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe('/api/v1/briefing/summary');
    expect(init).toMatchObject({ method: 'POST', signal });
    expect(JSON.parse(String(init!.body))).toEqual({ period: 'daily', date: '2026-12-23', key: 'ad23fd482fa5' });
  });
});
