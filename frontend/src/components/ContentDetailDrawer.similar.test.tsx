import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { ContentDetail, SimilarContentItem } from '../types/search';
import { ContentDetailDrawer, type DetailTarget } from './ContentDetailDrawer';

/**
 * F2-1 "related posts from other sources" in the detail drawer, through the real API client and a `fetch` stub
 * (plan 7.2). The stub serves GET /contents/{id} from DETAILS and GET /contents/{id}/similar from `similar`.
 */

const SECTION_TITLE = /관련 뉴스 · X · 텔레그램 글/;
const EMPTY_TEXT = '관련된 다른 출처 글을 찾지 못했습니다.';
const ERROR_TEXT = '관련 글을 불러오지 못했습니다.';

function detail(id: number, patch: Partial<ContentDetail> = {}): ContentDetail {
  return {
    id,
    canonical_url: `https://www.thelec.kr/news/articleView.html?idxno=${id}`,
    url: `https://www.thelec.kr/news/articleView.html?idxno=${id}`,
    external_id: null,
    source_type: 'news',
    source: 'thelec',
    source_label: '디일렉',
    source_group: 'media',
    categories: [],
    author: '',
    published_date: '2026-12-09',
    published_at: '2026-12-09T01:00:00+00:00',
    title: `문서 ${id}`,
    has_summary: false,
    summary: null,
    clean_content: `문서 ${id}의 본문입니다.`,
    original_text: '',
    image_urls: [],
    metadata: {},
    collected_ymd: '20261209',
    created_at: '2026-12-09T02:00:00Z',
    updated_at: '2026-12-09T02:00:00Z',
    ...patch,
  };
}

const DETAILS: Record<number, ContentDetail> = {
  7: detail(7, { title: 'HBM4 수율 개선', clean_content: 'HBM4 수율이 개선됐다. 고객 인증이 진행 중이다.' }),
  44932: detail(44932, {
    source_type: 'telegram',
    source: 'd_ticker',
    source_label: '딘스티커 (@d_ticker)',
    title: 'HBM4 공급 확대 소식',
    clean_content: 'HBM4 공급이 확대된다는 텔레그램 글 본문.',
  }),
  42212: detail(42212, { source_type: 'twitter', source: 'wallstengine', source_label: '@wallstengine', title: '월스트리트 엔진 글' }),
  8: detail(8, { title: '다른 기사 8' }),
};

const ITEMS: SimilarContentItem[] = [
  {
    id: 44932,
    source_type: 'telegram',
    source: 'd_ticker',
    source_label: '딘스티커 (@d_ticker)',
    published_date: '2026-12-05',
    published_at: '2026-12-05T00:06:53+00:00',
    title: 'HBM4 공급 확대 소식',
    url: 'https://t.me/d_ticker/4324',
    score: 0.8868,
  },
  {
    id: 42212,
    source_type: 'twitter',
    source: 'wallstengine',
    source_label: '@wallstengine',
    published_date: '2026-12-04',
    published_at: '2026-12-04T21:15:14.000Z',
    title: '월스트리트 엔진 글',
    url: 'https://x.com/wallstengine/status/1',
    score: 0.8678,
  },
];

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

type Responder = (id: number, signal: AbortSignal | undefined) => Promise<Response> | Response;

const abortError = () => new DOMException('The operation was aborted.', 'AbortError');

/** Pending until aborted (then rejects like fetch) or until `release` is called. */
function controllable() {
  let release!: (response: Response) => void;
  const responder: Responder = (_id, signal) =>
    new Promise<Response>((resolve, reject) => {
      release = resolve;
      signal?.addEventListener('abort', () => reject(abortError()));
    });
  return { responder, release: (response: Response) => release(response) };
}

const fetchMock = vi.fn<typeof fetch>();
let detailResponder: Responder;
let similarResponder: Responder;

const requests = () => fetchMock.mock.calls.map(([input]) => String(input));
const similarRequests = () => requests().filter((url) => url.includes('/similar'));
const similarSignals = () =>
  fetchMock.mock.calls.filter(([input]) => String(input).includes('/similar')).map(([, init]) => init?.signal as AbortSignal);

const okBody = (id: number, items: SimilarContentItem[] = ITEMS) => json({ content_id: id, status: 'ok', items });

beforeEach(() => {
  fetchMock.mockReset();
  detailResponder = (id) => (DETAILS[id] ? json(DETAILS[id]) : json({ detail: `Content ${id} not found.` }, 404));
  similarResponder = (id) => okBody(id);
  fetchMock.mockImplementation(async (input, init) => {
    const url = new URL(String(input), 'http://localhost');
    const match = /^\/api\/v1\/contents\/(\d+)(\/similar)?$/.exec(url.pathname);
    if (!match) throw new Error(`unexpected request ${url}`);
    const id = Number(match[1]);
    return match[2] ? similarResponder(id, init?.signal ?? undefined) : detailResponder(id, init?.signal ?? undefined);
  });
  vi.stubGlobal('fetch', fetchMock);
  window.localStorage.clear();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

function renderDrawer(target: DetailTarget | null = { id: 7, terms: ['HBM4'] }) {
  const onClose = vi.fn();
  const utils = render(<ContentDetailDrawer target={target} onClose={onClose} />);
  return { ...utils, onClose };
}

const scrollBody = () => screen.getByRole('dialog').querySelector<HTMLElement>('.overflow-y-auto')!;
const heading = () => screen.getByRole('heading', { level: 2 });
const marks = () => screen.getByRole('dialog').querySelectorAll('mark').length;

async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

describe('ContentDetailDrawer similar contents (F2-1)', () => {
  it('requests similar contents once, only after the detail arrived (7.2-1)', async () => {
    const gate = controllable();
    detailResponder = gate.responder;
    renderDrawer();
    await waitFor(() => expect(requests()).toEqual(['/api/v1/contents/7']));
    await settle();
    expect(similarRequests()).toHaveLength(0);

    await act(async () => gate.release(json(DETAILS[7])));
    await screen.findByText(SECTION_TITLE);
    expect(similarRequests()).toEqual(['/api/v1/contents/7/similar?limit=6&cross_source=true']);
  });

  it.each([
    [500, { detail: 'boom' }],
    [404, { detail: 'Content 7 not found.' }],
  ])('sends no similar request when the detail fails with %s (7.2-2)', async (code, body) => {
    detailResponder = () => json(body, code);
    renderDrawer();
    await screen.findByRole('button', { name: '다시 시도' });
    await settle();
    expect(similarRequests()).toHaveLength(0);
    expect(screen.queryByText(SECTION_TITLE)).toBeNull();
  });

  it('lists title, source badge and date without the score (7.2-3)', async () => {
    renderDrawer();
    const title = await screen.findByText(SECTION_TITLE);
    const section = title.closest('section')!;
    const buttons = within(section).getAllByRole('button');
    expect(buttons).toHaveLength(2);
    expect(within(buttons[0]!).getByText('HBM4 공급 확대 소식')).toBeTruthy();
    expect(within(buttons[0]!).getByTitle('딘스티커 (@d_ticker)')).toBeTruthy();
    expect(within(buttons[0]!).getByText('2026-12-05')).toBeTruthy();
    expect(within(buttons[1]!).getByText(/@wallstengine/)).toBeTruthy();
    expect(section.textContent).not.toContain('0.8868');
    expect(section.textContent).not.toContain('0.87');
    expect(section.querySelector('a')).toBeNull(); // no outbound link: open it in the drawer first
    expect(within(section).queryByText(/HBM4/)?.querySelector('mark') ?? null).toBeNull();
  });

  it('shows a single hint line for an empty ok list (7.2-4)', async () => {
    similarResponder = (id) => okBody(id, []);
    renderDrawer();
    expect(await screen.findByText(EMPTY_TEXT)).toBeTruthy();
    expect(screen.getByText(SECTION_TITLE)).toBeTruthy();
  });

  it.each([
    ['404 (older API)', () => json({ detail: 'Not Found' }, 404)],
    ['401', () => json({ detail: 'Invalid or missing access token.' }, 401)],
    ['disabled', (id: number) => json({ content_id: id, status: 'disabled', items: [] })],
    ['unavailable', (id: number) => json({ content_id: id, status: 'unavailable', items: [] })],
    ['too_short', (id: number) => json({ content_id: id, status: 'too_short', items: [] })],
    ['no_embedding', (id: number) => json({ content_id: id, status: 'no_embedding', items: [] })],
    ['an unknown status', (id: number) => json({ content_id: id, status: 'something_new', items: [] })],
  ])('removes the section for %s and keeps the body (7.2-5)', async (_label, responder) => {
    similarResponder = responder;
    renderDrawer();
    await screen.findByText('기사 전문');
    await waitFor(() => expect(similarRequests()).toHaveLength(1));
    await settle();
    expect(screen.queryByText(SECTION_TITLE)).toBeNull();
    expect(screen.queryByText(ERROR_TEXT)).toBeNull();
    expect(screen.getByText('기사 전문')).toBeTruthy();
  });

  it('offers a retry after a server error and then lists the items (7.2-6)', async () => {
    similarResponder = () => json({ detail: 'Internal Server Error' }, 500);
    renderDrawer();
    expect(await screen.findByText(ERROR_TEXT)).toBeTruthy();
    const section = screen.getByText(SECTION_TITLE).closest('section')!;
    similarResponder = (id) => okBody(id);
    fireEvent.click(within(section).getByRole('button', { name: '다시 시도' }));
    expect(await screen.findByText('월스트리트 엔진 글')).toBeTruthy();
    expect(similarRequests()).toHaveLength(2);
    expect(screen.queryByText(ERROR_TEXT)).toBeNull();
  });

  it('opens a related post in place, without highlight, focusing the title (7.2-7)', async () => {
    renderDrawer();
    await screen.findByText(SECTION_TITLE);
    expect(marks()).toBeGreaterThan(0);
    expect(screen.queryByRole('button', { name: /이전 글로/ })).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: /HBM4 공급 확대 소식/ }));
    await waitFor(() => expect(heading().textContent).toBe('HBM4 공급 확대 소식'));
    expect(screen.getByRole('button', { name: /이전 글로/ })).toBeTruthy();
    expect(marks()).toBe(0);
    await waitFor(() => expect(document.activeElement).toBe(heading()));
    expect(requests()).toContain('/api/v1/contents/44932');
    await waitFor(() => expect(similarRequests().at(-1)).toBe('/api/v1/contents/44932/similar?limit=6&cross_source=true'));
  });

  it('goes back to the previous post with its terms and scroll position (7.2-8)', async () => {
    renderDrawer();
    await screen.findByText(SECTION_TITLE);
    scrollBody().scrollTop = 420;

    fireEvent.click(screen.getByRole('button', { name: /HBM4 공급 확대 소식/ }));
    await waitFor(() => expect(heading().textContent).toBe('HBM4 공급 확대 소식'));
    expect(scrollBody().scrollTop).toBe(0);
    await screen.findByText(SECTION_TITLE); // the related post's own related list

    fireEvent.click(screen.getByRole('button', { name: /이전 글로/ }));
    await waitFor(() => expect(heading().textContent).toBe('HBM4 수율 개선'));
    expect(marks()).toBeGreaterThan(0);
    await waitFor(() => expect(scrollBody().scrollTop).toBe(420));
    expect(screen.queryByRole('button', { name: /이전 글로/ })).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(heading()));
  });

  it('closes the whole drawer on ESC from a related post and restores the opener focus (7.2-9)', async () => {
    const opener = document.createElement('button');
    opener.textContent = 'opener';
    document.body.appendChild(opener);
    opener.focus();
    const onClose = vi.fn();
    const { rerender } = render(<ContentDetailDrawer target={{ id: 7, terms: ['HBM4'] }} onClose={onClose} />);
    await screen.findByText(SECTION_TITLE);
    fireEvent.click(screen.getByRole('button', { name: /HBM4 공급 확대 소식/ }));
    await waitFor(() => expect(heading().textContent).toBe('HBM4 공급 확대 소식'));

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(heading().textContent).toBe('HBM4 공급 확대 소식'); // not one step back
    rerender(<ContentDetailDrawer target={null} onClose={onClose} />);
    expect(document.activeElement).toBe(opener);
    opener.remove();
  });

  it('aborts the pending similar request on a quick move and ignores its late answer (7.2-10)', async () => {
    let late!: (response: Response) => void;
    similarResponder = (id) =>
      id === 7
        ? new Promise<Response>((resolve) => {
            late = resolve; // ignores the abort: simulates a response already on the wire
          })
        : okBody(id, [ITEMS[1]!]);
    const onClose = vi.fn();
    const { rerender } = render(<ContentDetailDrawer target={{ id: 7, terms: [] }} onClose={onClose} />);
    await waitFor(() => expect(similarRequests()).toHaveLength(1));

    rerender(<ContentDetailDrawer target={{ id: 8, terms: [] }} onClose={onClose} />);
    expect(similarSignals()[0]!.aborted).toBe(true);
    await waitFor(() => expect(heading().textContent).toBe('다른 기사 8'));
    await screen.findByText('월스트리트 엔진 글');
    await act(async () => late(okBody(7, [ITEMS[0]!])));
    await settle();
    expect(screen.queryByText('HBM4 공급 확대 소식')).toBeNull();
    expect(screen.getByText('월스트리트 엔진 글')).toBeTruthy();
  });

  it('requests again after closing and reopening (7.2-11)', async () => {
    const onClose = vi.fn();
    const { rerender } = render(<ContentDetailDrawer target={{ id: 7, terms: [] }} onClose={onClose} />);
    await screen.findByText(SECTION_TITLE);
    rerender(<ContentDetailDrawer target={null} onClose={onClose} />);
    rerender(<ContentDetailDrawer target={{ id: 7, terms: [] }} onClose={onClose} />);
    await screen.findByText(SECTION_TITLE);
    expect(similarRequests()).toHaveLength(2);
  });

  it('clears the in-drawer trail when the app opens another post (7.2-12)', async () => {
    const onClose = vi.fn();
    const { rerender } = render(<ContentDetailDrawer target={{ id: 7, terms: ['HBM4'] }} onClose={onClose} />);
    await screen.findByText(SECTION_TITLE);
    fireEvent.click(screen.getByRole('button', { name: /HBM4 공급 확대 소식/ }));
    await screen.findByRole('button', { name: /이전 글로/ });

    rerender(<ContentDetailDrawer target={{ id: 8, terms: [] }} onClose={onClose} />);
    await waitFor(() => expect(heading().textContent).toBe('다른 기사 8'));
    expect(screen.queryByRole('button', { name: /이전 글로/ })).toBeNull();
  });
});
