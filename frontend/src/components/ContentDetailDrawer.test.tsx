import { fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { ContentDetail } from '../types/search';
import { TELEGRAM_SUMMARY_NOTE } from '../utils/sources';
import { ContentDetailDrawer } from './ContentDetailDrawer';

// fetchSimilarContents (F2-1): the drawer asks for related posts after the detail arrives; kept pending here.
const api = vi.hoisted(() => ({ fetchContentDetail: vi.fn(), fetchSimilarContents: vi.fn() }));

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>();
  return { ...actual, ...api };
});

// Real collector output (tech_news_telegram, bornlupin #21577 on 2026-12-13).
const TELEGRAM_SUMMARY =
  '* TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정\n' +
  '* 리얼텍 등 IC 설계 업체들, 원가 상승 반영해 고객사 대상 공급가 인상 계획\n' +
  '* 한국 파운드리 생산 축소와 주문 이동으로 성숙 공정 수급이 빠듯해진 상황';

function detail(patch: Partial<ContentDetail> = {}): ContentDetail {
  return {
    id: 21577,
    canonical_url: 'https://t.me/bornlupin/21577',
    url: 'https://t.me/bornlupin/21577',
    external_id: '21577',
    source_type: 'telegram',
    source: 'bornlupin',
    source_label: '@bornlupin',
    source_group: 'telegram',
    categories: [],
    author: '@bornlupin',
    published_date: '2026-12-13',
    published_at: '2026-12-13T23:26:09+00:00',
    title: '파운드리·IC 설계 단가 내년 1분기에도 인상… 반도체 시장 수요 여전',
    has_summary: true,
    summary: TELEGRAM_SUMMARY,
    clean_content: '파운드리·IC 설계 단가 내년 1분기에도 인상… 반도체 시장 수요 여전\n\n가격 인상 동향 및 시장 의미',
    original_text: '',
    image_urls: [],
    metadata: { views: 6943, forwards: 53, has_media: true, media_type: 'web link' },
    collected_ymd: '20261213',
    created_at: '2026-12-14T00:21:24Z',
    updated_at: '2026-12-14T00:21:24Z',
    ...patch,
  };
}

const NEWS_DETAIL: Partial<ContentDetail> = {
  id: 7,
  canonical_url: 'https://www.thelec.kr/news/articleView.html?idxno=7',
  url: 'https://www.thelec.kr/news/articleView.html?idxno=7',
  external_id: null,
  source_type: 'news',
  source: 'thelec',
  source_label: '디일렉',
  source_group: 'media',
  categories: ['반도체'],
  author: '이기종',
  title: 'HBM4 수율 개선',
  summary: '- HBM4 수율이 개선됐습니다.\n- 고객 인증이 진행 중입니다.\n- 내년 양산 예정입니다.',
  clean_content: 'HBM4 수율이 개선됐다.',
  metadata: {},
};

const following = (a: Node, b: Node) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);

describe('ContentDetailDrawer Telegram AI summary (I3-2)', () => {
  beforeEach(() => {
    api.fetchContentDetail.mockReset();
    api.fetchSimilarContents.mockReset().mockImplementation(() => new Promise(() => {}));
  });

  it('shows the summary box before the message body, with the note under the lines', async () => {
    api.fetchContentDetail.mockResolvedValue(detail());
    render(<ContentDetailDrawer target={{ id: 21577, terms: [] }} onClose={vi.fn()} />);

    const note = await screen.findByText(TELEGRAM_SUMMARY_NOTE);
    const boxTitle = screen.getByText('AI 3줄 요약');
    const body = screen.getByText('메시지 전문');
    const channel = screen.getByText('채널');
    expect(following(channel, boxTitle)).toBe(true);
    expect(following(boxTitle, note)).toBe(true);
    expect(following(note, body)).toBe(true);

    const box = boxTitle.closest('section');
    expect(box).not.toBeNull();
    expect(note.closest('section')).toBe(box);
    const lines = Array.from(box!.querySelectorAll('li')).map((li) => li.textContent);
    expect(lines).toEqual([
      'TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정',
      '리얼텍 등 IC 설계 업체들, 원가 상승 반영해 고객사 대상 공급가 인상 계획',
      '한국 파운드리 생산 축소와 주문 이동으로 성숙 공정 수급이 빠듯해진 상황',
    ]);
    expect(following(box!.querySelector('ul')!, note)).toBe(true);
  });

  it('shows neither the box nor the note for a Telegram post without a summary', async () => {
    api.fetchContentDetail.mockResolvedValue(detail({ has_summary: false, summary: null }));
    render(<ContentDetailDrawer target={{ id: 21577, terms: [] }} onClose={vi.fn()} />);
    await screen.findByText('메시지 전문');
    expect(screen.queryByText('AI 3줄 요약')).toBeNull();
    expect(screen.queryByText(TELEGRAM_SUMMARY_NOTE)).toBeNull();
  });

  it('keeps news summaries without the note', async () => {
    api.fetchContentDetail.mockResolvedValue(detail(NEWS_DETAIL));
    render(<ContentDetailDrawer target={{ id: 7, terms: [] }} onClose={vi.fn()} />);
    await screen.findByText('기사 전문');
    const box = screen.getByText('AI 3줄 요약').closest('section');
    expect(box!.querySelectorAll('li')).toHaveLength(3);
    expect(screen.queryByText(TELEGRAM_SUMMARY_NOTE)).toBeNull();
  });
});

describe('ContentDetailDrawer X post body (F2-1 follow-up)', () => {
  const X: Partial<ContentDetail> = {
    id: 9,
    url: 'https://x.com/DrNHJ/status/9',
    source_type: 'twitter',
    source: 'drnhj',
    source_label: '@DrNHJ',
    source_group: '1st',
    title: '메타 일부 서비스 장애',
    summary: null,
    metadata: {},
  };
  const NOTE = /영문 원문만 수집되었습니다/;

  beforeEach(() => {
    api.fetchContentDetail.mockReset();
    api.fetchSimilarContents.mockReset().mockImplementation(() => new Promise(() => {}));
  });

  async function open(patch: Partial<ContentDetail>) {
    api.fetchContentDetail.mockResolvedValue(detail({ ...X, ...patch }));
    render(<ContentDetailDrawer target={{ id: 9, terms: [] }} onClose={vi.fn()} />);
    await screen.findByText('메타 일부 서비스 장애');
  }

  it('shows a post written in Korean once, with its ticker lines joined and without the English-only note', async () => {
    const text = '메타( \n$META\n ) 대변인: 일부 서비스에 장애가 발생했습니다.';
    await open({ clean_content: text, original_text: text });
    expect(screen.getByText('게시글 전문')).toBeTruthy();
    expect(screen.getByText('메타( $META ) 대변인: 일부 서비스에 장애가 발생했습니다.')).toBeTruthy();
    expect(screen.queryByText(NOTE)).toBeNull();
    expect(screen.queryByText(/Original Post/)).toBeNull();
  });

  it('keeps the note and the original box for an untranslated English post', async () => {
    const text = 'Meta services are down.';
    await open({ clean_content: text, original_text: text });
    expect(screen.getByText(NOTE)).toBeTruthy();
    expect(screen.getByText(/Original Post/)).toBeTruthy();
    expect(screen.queryByText('게시글 전문')).toBeNull();
  });

  it('keeps the translation and the original box for a translated post', async () => {
    await open({ clean_content: '메타 서비스에 장애가 발생했습니다.', original_text: 'Meta services are down.' });
    expect(screen.getByText('한국어 번역 전문')).toBeTruthy();
    expect(screen.getByText(/Original Post/)).toBeTruthy();
    expect(screen.queryByText('게시글 전문')).toBeNull();
  });
});

describe('ContentDetailDrawer focus trap (F2-1 후속)', () => {
  const X_WITH_IMAGES: Partial<ContentDetail> = {
    id: 9,
    source_type: 'twitter',
    source: 'semianalysis_',
    source_label: '@SemiAnalysis_',
    source_group: 'primary',
    url: 'https://x.com/SemiAnalysis_/status/9',
    has_summary: false,
    summary: null,
    clean_content: 'HBM4 로드맵',
    original_text: 'HBM4 roadmap',
    image_urls: ['https://pbs.twimg.com/media/a.jpg', 'https://pbs.twimg.com/media/b.jpg'],
    metadata: {},
  };

  beforeEach(() => {
    api.fetchContentDetail.mockReset();
    api.fetchSimilarContents.mockReset().mockImplementation(() => new Promise(() => {}));
  });

  it('keeps Tab inside the drawer: the last control wraps to the close button and back', async () => {
    api.fetchContentDetail.mockResolvedValue(detail());
    render(<ContentDetailDrawer target={{ id: 21577, terms: [] }} onClose={() => {}} />);
    const link = await screen.findByRole('link', { name: /텔레그램 원문 열기/ });
    const close = screen.getByRole('button', { name: '닫기 (ESC)' });

    link.focus();
    expect(fireEvent.keyDown(link, { key: 'Tab' })).toBe(false);
    expect(document.activeElement).toBe(close);

    expect(fireEvent.keyDown(close, { key: 'Tab', shiftKey: true })).toBe(false);
    expect(document.activeElement).toBe(link);
  });

  it('moves focus into the image viewer, keeps Tab there, and returns it to the thumbnail on close', async () => {
    api.fetchContentDetail.mockResolvedValue(detail(X_WITH_IMAGES));
    render(<ContentDetailDrawer target={{ id: 9, terms: [] }} onClose={() => {}} />);
    const thumb = await screen.findByRole('button', { name: '이미지 1 크게 보기' });
    thumb.focus();
    fireEvent.click(thumb);

    const closeViewer = screen.getByRole('button', { name: '이미지 닫기' });
    const next = screen.getByRole('button', { name: '다음 이미지' });
    expect(document.activeElement).toBe(closeViewer);

    next.focus();
    expect(fireEvent.keyDown(next, { key: 'Tab' })).toBe(false);
    expect(document.activeElement).toBe(closeViewer);

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: '이미지 뷰어' })).toBeNull();
    expect(document.activeElement).toBe(thumb);
  });

  it('moves focus to the drawer close button when a broken image closes the viewer and removes its thumbnail', async () => {
    api.fetchContentDetail.mockResolvedValue(detail(X_WITH_IMAGES));
    render(<ContentDetailDrawer target={{ id: 9, terms: [] }} onClose={() => {}} />);
    const thumb = await screen.findByRole('button', { name: '이미지 1 크게 보기' });
    thumb.focus();
    fireEvent.click(thumb);

    fireEvent.error(within(screen.getByRole('dialog', { name: '이미지 뷰어' })).getByRole('img'));
    expect(screen.queryByRole('dialog', { name: '이미지 뷰어' })).toBeNull();
    expect(screen.queryByRole('button', { name: '이미지 1 크게 보기' })).toBeNull();
    expect(document.activeElement).toBe(screen.getByRole('button', { name: '닫기 (ESC)' }));
  });

  it('still returns focus to the element that opened the drawer', async () => {
    api.fetchContentDetail.mockResolvedValue(detail());
    const opener = document.createElement('button');
    document.body.appendChild(opener);
    opener.focus();
    const { rerender } = render(<ContentDetailDrawer target={{ id: 21577, terms: [] }} onClose={() => {}} />);
    await screen.findByRole('link', { name: /텔레그램 원문 열기/ });
    rerender(<ContentDetailDrawer target={null} onClose={() => {}} />);
    expect(document.activeElement).toBe(opener);
    opener.remove();
  });
});
