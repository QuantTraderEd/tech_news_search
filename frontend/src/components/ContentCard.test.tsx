import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { SearchItem, SortOrder } from '../types/search';
import { TELEGRAM_SUMMARY_NOTE } from '../utils/sources';
import { ContentCard } from './ContentCard';

// Real collector output (tech_news_telegram, bornlupin #21577 on 2026-12-13).
const TELEGRAM_SUMMARY =
  '* TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정\n' +
  '* 리얼텍 등 IC 설계 업체들, 원가 상승 반영해 고객사 대상 공급가 인상 계획\n' +
  '* 한국 파운드리 생산 축소와 주문 이동으로 성숙 공정 수급이 빠듯해진 상황';

function item(patch: Partial<SearchItem> = {}): SearchItem {
  return {
    id: 21577,
    source_type: 'telegram',
    source: 'bornlupin',
    source_label: '@bornlupin',
    source_group: 'telegram',
    categories: [],
    author: '@bornlupin',
    published_date: '2026-12-13',
    published_at: '2026-12-13T23:26:09+00:00',
    title: '파운드리·IC 설계 단가 내년 1분기에도 인상… 반도체 시장 수요 여전',
    url: 'https://t.me/bornlupin/21577',
    snippet: '가격 인상 동향 및 시장 의미',
    has_summary: true,
    summary: TELEGRAM_SUMMARY,
    image_count: 0,
    metadata: { views: 6943, forwards: 53, has_media: true, media_type: 'web link' },
    ...patch,
  };
}

const NEWS_ITEM: Partial<SearchItem> = {
  id: 7,
  source_type: 'news',
  source: 'thelec',
  source_label: '디일렉',
  source_group: 'media',
  categories: ['반도체'],
  author: '이기종',
  title: 'HBM4 수율 개선',
  url: 'https://www.thelec.kr/news/articleView.html?idxno=7',
  summary: '- HBM4 수율이 개선됐습니다.\n- 고객 인증이 진행 중입니다.\n- 내년 양산 예정입니다.',
  metadata: {},
};

function renderCard(data: SearchItem, activeSort?: SortOrder) {
  return render(<ContentCard item={data} terms={[]} activeSort={activeSort} onOpenDetail={vi.fn()} />);
}

describe('ContentCard Telegram AI summary (I3-2)', () => {
  it('shows the badge and a collapsed summary button, then the three lines and the note when expanded', () => {
    renderCard(item());
    expect(screen.getByText('AI 요약')).toBeTruthy();
    const toggle = screen.getByRole('button', { name: /AI 3줄 요약/ });
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    // Collapsed by default, like news / X.
    expect(screen.queryByText('TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정')).toBeNull();
    expect(screen.queryByText(TELEGRAM_SUMMARY_NOTE)).toBeNull();

    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    const lines = screen.getAllByRole('listitem').map((li) => li.textContent);
    expect(lines).toEqual([
      'TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정',
      '리얼텍 등 IC 설계 업체들, 원가 상승 반영해 고객사 대상 공급가 인상 계획',
      '한국 파운드리 생산 축소와 주문 이동으로 성숙 공정 수급이 빠듯해진 상황',
    ]);
    const note = screen.getByText(TELEGRAM_SUMMARY_NOTE);
    expect(note.textContent).toBe('AI가 긴 글을 줄인 요약입니다. 수치와 출처는 원문에서 확인하세요.');
    // The note sits below the summary lines inside the expanded box.
    const list = screen.getByRole('list');
    expect(note.parentElement).toBe(list.parentElement);
    expect(list.compareDocumentPosition(note) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('renders no badge, button or note for a Telegram post without a summary', () => {
    const { container } = renderCard(item({ has_summary: false, summary: null }));
    expect(screen.queryByText('AI 요약')).toBeNull();
    expect(screen.queryByRole('button', { name: /AI 3줄 요약/ })).toBeNull();
    expect(container.textContent).not.toContain(TELEGRAM_SUMMARY_NOTE);
  });

  it('never adds the note to news or X summaries', () => {
    for (const patch of [NEWS_ITEM, { ...NEWS_ITEM, source_type: 'twitter' as const, source: 'semianalysis_' }]) {
      const { container, unmount } = renderCard(item(patch));
      fireEvent.click(screen.getByRole('button', { name: /AI 3줄 요약/ }));
      expect(screen.getAllByRole('listitem')).toHaveLength(3);
      expect(container.textContent).not.toContain(TELEGRAM_SUMMARY_NOTE);
      unmount();
    }
  });
});

describe('ContentCard Telegram engagement metric highlight (F2-4)', () => {
  it('highlights only the views badge with distinct ring and aria-label when activeSort is views', () => {
    renderCard(item(), 'views');
    const views = screen.getByTitle('조회수');
    const forwards = screen.getByTitle('공유수');
    expect(views.textContent).toContain('6,943');
    expect(views.className).toContain('bg-sky-100/70');
    expect(views.className).toContain('ring-sky-200');
    expect(views.className).toContain('font-semibold');
    expect(views.className).toContain('text-sky-800');
    expect(views.getAttribute('aria-label')).toBe('조회수 6,943 (현재 정렬 기준)');
    expect(forwards.textContent).toContain('53');
    expect(forwards.className).not.toContain('bg-sky-100/70');
    expect(forwards.getAttribute('aria-label')).toBe('공유수 53');
  });

  it('highlights only the forwards badge with distinct ring and aria-label when activeSort is forwards', () => {
    renderCard(item(), 'forwards');
    const views = screen.getByTitle('조회수');
    const forwards = screen.getByTitle('공유수');
    expect(forwards.textContent).toContain('53');
    expect(forwards.className).toContain('bg-sky-100/70');
    expect(forwards.className).toContain('ring-sky-200');
    expect(forwards.className).toContain('font-semibold');
    expect(forwards.className).toContain('text-sky-800');
    expect(forwards.getAttribute('aria-label')).toBe('공유수 53 (현재 정렬 기준)');
    expect(views.className).not.toContain('bg-sky-100/70');
    expect(views.getAttribute('aria-label')).toBe('조회수 6,943');
  });

  it('highlights the active badge even when the metric value is 0 (not falsy)', () => {
    const zeroMeta = { views: 0, forwards: 0, has_media: false, media_type: null };
    const { unmount } = renderCard(item({ metadata: zeroMeta }), 'forwards');
    const forwardsZero = screen.getByTitle('공유수');
    expect(forwardsZero.textContent).toContain('0');
    expect(forwardsZero.className).toContain('bg-sky-100/70');
    expect(forwardsZero.className).toContain('font-semibold');
    expect(forwardsZero.getAttribute('aria-label')).toBe('공유수 0 (현재 정렬 기준)');
    expect(screen.getByTitle('조회수').className).not.toContain('bg-sky-100/70');
    expect(screen.getByTitle('조회수').getAttribute('aria-label')).toBe('조회수 0');
    unmount();

    renderCard(item({ metadata: zeroMeta }), 'views');
    const viewsZero = screen.getByTitle('조회수');
    expect(viewsZero.textContent).toContain('0');
    expect(viewsZero.className).toContain('bg-sky-100/70');
    expect(viewsZero.className).toContain('font-semibold');
    expect(viewsZero.getAttribute('aria-label')).toBe('조회수 0 (현재 정렬 기준)');
    expect(screen.getByTitle('공유수').className).not.toContain('bg-sky-100/70');
    expect(screen.getByTitle('공유수').getAttribute('aria-label')).toBe('공유수 0');
  });

  it('keeps default styling and plain aria-label when activeSort is omitted or latest', () => {
    for (const sort of [undefined, 'latest'] as const) {
      const { unmount } = renderCard(item(), sort);
      const views = screen.getByTitle('조회수');
      const forwards = screen.getByTitle('공유수');
      expect(views.className).not.toContain('bg-sky-100/70');
      expect(forwards.className).not.toContain('bg-sky-100/70');
      expect(views.getAttribute('aria-label')).toBe('조회수 6,943');
      expect(forwards.getAttribute('aria-label')).toBe('공유수 53');
      unmount();
    }
  });
});

describe('ContentCard X image count badge (F2-4 relies on it)', () => {
  const X_ITEM: Partial<SearchItem> = { source_type: 'twitter', source: 'wallstengine', source_label: '@wallstengine', metadata: {} };

  it('shows the number of attached images on an X card', () => {
    renderCard(item({ ...X_ITEM, image_count: 3 }));
    expect(screen.getByTitle('첨부 이미지').textContent).toBe('3');
  });

  it('shows no badge without images or on other source types', () => {
    for (const patch of [{ ...X_ITEM, image_count: 0 }, { image_count: 2 }, { ...NEWS_ITEM, image_count: 2 }]) {
      const { unmount } = renderCard(item(patch));
      expect(screen.queryByTitle('첨부 이미지')).toBeNull();
      unmount();
    }
  });
});
