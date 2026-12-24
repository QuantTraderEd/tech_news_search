import { fireEvent, render, screen, within } from '@testing-library/react';
import { useState } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  advance,
  fakeBriefingTimers,
  issueKey,
  makeBriefing,
  makeDoc,
  makeEmptyBriefing,
  makeIssue,
  makeNoSummary,
  makeSummary,
  stubFetch,
  type FetchStub,
} from '../test/briefing';
import type { BriefingPeriod, BriefingResponse } from '../types/search';
import { BRIEFING_SKELETON_DELAY_MS, BriefingView } from './BriefingView';

let api: FetchStub;
const handlers = { onOpenDetail: vi.fn(), onAsk: vi.fn(), onAuthHelp: vi.fn() };

beforeEach(() => {
  fakeBriefingTimers();
  api = stubFetch();
  for (const handler of Object.values(handlers)) handler.mockReset();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

/** The app owns the period. */
function Harness() {
  const [period, setPeriod] = useState<BriefingPeriod>('daily');
  return <BriefingView period={period} onPeriodChange={setPeriod} refreshToken={0} {...handlers} />;
}
const renderView = () => render(<Harness />);

async function renderBriefing(body: BriefingResponse) {
  const view = renderView();
  await api.loadBriefing(body);
  return view;
}

const card = (rank: number) => screen.getAllByRole('article')[rank - 1]!;
const tab = (name: string) => screen.getByRole('tab', { name });
const skeletons = (container: HTMLElement) => container.querySelectorAll('.skeleton').length;

const SUMMARY_NOTE = 'AI가 대표 글을 요약한 내용이라 틀릴 수 있습니다. 번호를 눌러 원문을 확인하세요.';

const issue = makeIssue(2, {
  title: '엔비디아 협력사 이비덴, 2035년까지 물량 마감',
  docs: [
    makeDoc(1, { id: 147154, title: '엔비디아 협력사 이비덴, 2035년까지 물량 마감 원문' }),
    makeDoc(2, { id: 147206, title: '이비덴 증설 계획' }),
    makeDoc(3, { id: 145016, source_type: 'telegram', source: 'd_ticker', source_label: '딘스티커 (@d_ticker)', title: '패키지기판 완판' }),
  ],
});

describe('BriefingView', () => {
  it('F11: shows rank, provisional title, counts per source type and the documents, but no score', async () => {
    const { container } = await renderBriefing(makeBriefing(0, { issues: [makeIssue(1), issue] }));

    expect(screen.getByRole('heading', { name: '트렌드 브리핑' })).toBeTruthy();
    expect(screen.getByText('2026-12-22 ~ 2026-12-23 · 글 438건에서 여러 출처가 함께 다룬 이슈')).toBeTruthy();
    const second = within(card(2));
    expect(second.getByText('2위')).toBeTruthy();
    expect(second.getByRole('heading', { name: issue.title })).toBeTruthy();
    expect(second.getByText('출처 7곳 · 글 8건')).toBeTruthy();
    expect(second.getByText('X 6건')).toBeTruthy();
    expect(second.getByText('텔레그램 2건')).toBeTruthy();
    // A type without documents is left out: "none" would claim nobody covered it, which the grouping cannot know.
    expect(second.queryByText(/뉴스 \d|없음/)).toBeNull();
    expect(second.getByText('텔레그램 2건').parentElement!.textContent).toBe('✈️텔레그램 2건'); // same glyph as SourceBadge
    expect(container.textContent).not.toMatch(/📰|📊/u);
    for (const doc of issue.docs) expect(second.getByText(doc.title)).toBeTruthy();
    expect(second.getByText('✈️ 딘스티커')).toBeTruthy();
    expect(container.textContent).not.toContain('0.85');
  });

  it('F12: replaces the title, shows the overview and only the views that have text', async () => {
    const { container } = await renderBriefing(makeBriefing(0, { issues: [issue] }));
    const first = () => within(card(1));
    expect(container.querySelector('article [aria-busy="true"]')).toBeTruthy();
    expect(skeletons(container)).toBe(2);
    expect(screen.queryByText(SUMMARY_NOTE)).toBeNull();

    await api.summaryFor(issue.key).respond(
      makeSummary(issue.key, {
        title: '이비덴 기판 완판',
        overview: '물량이 마감됐다. [2][12]',
        views: { news: null, twitter: '증설에 주목했다. [1]', telegram: '수혜를 짚었다. [3]' },
      }),
    );
    expect(first().getByRole('heading', { name: '이비덴 기판 완판' })).toBeTruthy();
    expect(first().queryByRole('heading', { name: issue.title })).toBeNull();
    expect(first().getByText(/물량이 마감됐다/)).toBeTruthy();
    expect(first().getByText('X 시각')).toBeTruthy();
    expect(first().getByText('텔레그램 시각')).toBeTruthy();
    expect(first().queryByText('뉴스 보도')).toBeNull();
    expect(skeletons(container)).toBe(0);
    expect(first().getByText(SUMMARY_NOTE).parentElement!.lastElementChild!.textContent).toBe(SUMMARY_NOTE);

    const badge = first().getByRole('button', { name: '근거 문서 2번으로 이동' });
    expect(badge.getAttribute('title')).toContain('이비덴 증설 계획');
    fireEvent.click(badge);
    expect(handlers.onOpenDetail.mock.calls).toEqual([[147206]]);
    expect(first().queryByRole('button', { name: '근거 문서 12번으로 이동' })).toBeNull();
    expect(card(1).textContent).toContain('[12]');
  });

  it('F12: lists the views in the order news, X, Telegram', async () => {
    await renderBriefing(makeBriefing(0, { issues: [issue] }));
    await api.summaryFor(issue.key).respond(makeSummary(issue.key, { views: { telegram: '셋째', twitter: '둘째', news: '첫째' } }));
    const labels = within(card(1)).getAllByText(/^(뉴스 보도|X 시각|텔레그램 시각)$/);
    expect(labels.map((l) => l.parentElement!.textContent)).toEqual(['뉴스 보도첫째', 'X 시각둘째', '텔레그램 시각셋째']);
  });

  it('F13: clicking a document title opens that document', async () => {
    await renderBriefing(makeBriefing(0, { issues: [issue] }));
    fireEvent.click(screen.getByText('패키지기판 완판'));
    expect(handlers.onOpenDetail.mock.calls).toEqual([[145016]]);
  });

  it('F14: asks with the title on screen and the window of the briefing', async () => {
    await renderBriefing(makeBriefing(0, { issues: [issue] }));
    const ask = () => fireEvent.click(screen.getByRole('button', { name: 'AI 분석으로 이어 묻기' }));
    ask();
    expect(handlers.onAsk).toHaveBeenLastCalledWith(`${issue.title} 관련 핵심 내용과 시사점을 정리해줘`, '2026-12-22', '2026-12-23');
    await api.summaryFor(issue.key).respond(makeSummary(issue.key, { title: '이비덴 기판 완판' }));
    ask();
    expect(handlers.onAsk).toHaveBeenLastCalledWith('이비덴 기판 완판 관련 핵심 내용과 시사점을 정리해줘', '2026-12-22', '2026-12-23');
  });

  it('F14: shortens a very long title, not the request itself', async () => {
    await renderBriefing(makeBriefing(0, { issues: [makeIssue(1, { title: '가'.repeat(600) })] }));
    fireEvent.click(screen.getByRole('button', { name: 'AI 분석으로 이어 묻기' }));
    const question = String(handlers.onAsk.mock.calls[0]![0]);
    expect(question).toHaveLength(500);
    expect(question.endsWith(' 관련 핵심 내용과 시사점을 정리해줘')).toBe(true);
  });

  it('F15: switches the period and explains a truncated window', async () => {
    await renderBriefing(makeBriefing(2));
    expect(screen.getByRole('tablist', { name: '기간' })).toBeTruthy();
    expect(tab('일간').getAttribute('aria-selected')).toBe('true');
    expect(screen.queryByText(/최근 5,000건만/)).toBeNull();

    fireEvent.click(tab('주간'));
    expect(tab('주간').getAttribute('aria-selected')).toBe('true');
    expect(tab('일간').getAttribute('aria-selected')).toBe('false');
    expect(screen.queryAllByRole('article')).toHaveLength(0);
    expect(api.briefings().at(-1)!.params.get('period')).toBe('weekly');

    await api.briefings().at(-1)!.respond(makeBriefing(1, { period: 'weekly', truncated: true }));
    expect(screen.getAllByRole('article')).toHaveLength(1);
    expect(screen.getByText('글이 많아 최근 5,000건만 반영했습니다.')).toBeTruthy();
  });

  it.each([
    ['empty', '이 기간에 여러 출처가 함께 다룬 이슈가 없습니다.', false],
    ['unavailable', '지금은 브리핑을 계산할 수 없습니다(데이터 동기화 중일 수 있습니다).', true],
    ['disabled', '트렌드 브리핑이 꺼져 있습니다.', false],
  ] as const)('F16: explains the status %s', async (status, message, retryable) => {
    await renderBriefing(makeEmptyBriefing(status));
    expect(screen.getByText(message)).toBeTruthy();
    expect(screen.queryByText(/null/)).toBeNull();
    const retry = screen.queryByRole('button', { name: '다시 시도' });
    expect(retry !== null).toBe(retryable);
    if (retry) {
      fireEvent.click(retry);
      expect(api.briefings()).toHaveLength(2);
    }
  });

  it('F16: explains an older API, a missing token and any other error', async () => {
    const first = renderView();
    await api.briefings()[0]!.respond({ detail: 'Not Found' }, 404);
    expect(screen.getByText('서버가 아직 트렌드 브리핑을 지원하지 않습니다.')).toBeTruthy();
    first.unmount();

    const second = renderView();
    await api.briefings()[1]!.respond({ detail: 'Unauthorized' }, 401);
    fireEvent.click(screen.getByRole('button', { name: '접근 토큰 설정' }));
    expect(handlers.onAuthHelp).toHaveBeenCalledTimes(1);
    second.unmount();

    renderView();
    await api.briefings()[2]!.respond({ detail: 'x' }, 500);
    expect(screen.getByText('브리핑을 불러오지 못했습니다.')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: '다시 시도' }));
    expect(api.briefings()).toHaveLength(4);
  });

  it('offers a retry on the failed issue only and hides the area when summaries are off', async () => {
    await renderBriefing(makeBriefing(2));
    await api.summaryFor(issueKey(1)).respond(makeNoSummary(issueKey(1), 'failed'));
    await api.summaryFor(issueKey(2)).respond(makeNoSummary(issueKey(2), 'disabled'));
    expect(within(card(1)).getByText('요약을 만들지 못했습니다.')).toBeTruthy();
    expect(within(card(1)).getByText('이슈 1 대표 글 1')).toBeTruthy();
    expect(screen.queryByText(SUMMARY_NOTE)).toBeNull();
    expect(within(card(2)).queryByText('AI 요약')).toBeNull();
    expect(card(2).querySelector('.skeleton')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: '다시 시도' }));
    expect(api.summaries().map((c) => c.body?.key)).toEqual([issueKey(1), issueKey(2), issueKey(1)]);
  });

  it('is busy at once but shows the three placeholder cards only after a delay', () => {
    const { container } = renderView();
    const busy = container.querySelector('[aria-busy="true"]')!;
    expect(busy).toBeTruthy();
    expect(busy.children).toHaveLength(0);
    advance(BRIEFING_SKELETON_DELAY_MS);
    expect(busy.children).toHaveLength(3);
  });
});
