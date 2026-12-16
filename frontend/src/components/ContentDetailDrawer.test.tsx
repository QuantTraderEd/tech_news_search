import { render, screen } from '@testing-library/react';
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
