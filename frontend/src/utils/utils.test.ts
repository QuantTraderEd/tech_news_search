import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';

import { readTelegramMetadata, type RagReference } from '../types/search';
import { detectDatePreset, getPresetRange, isValidIsoDate, shiftIsoDate, toUtcIsoDate } from './date';
import { formatCompact, formatDateTime, formatRelativeTime, shortChannelLabel, splitParagraphs, splitSummaryLines } from './format';
import { buildPageItems } from './pagination';
import { describeIncompleteAnswer, incompleteReasonFromDone, mergeCitedOrder, orderReferences } from './rag';
import { telegramHandle, telegramMediaLabel } from './sources';
import { displayUrl, safeExternalUrl } from './url';

describe('pagination', () => {
  it('lists all pages when few', () => {
    expect(buildPageItems(1, 0)).toEqual([]);
    expect(buildPageItems(3, 5)).toEqual([1, 2, 3, 4, 5]);
  });

  it('inserts ellipses around the current window', () => {
    expect(buildPageItems(1, 20)).toEqual([1, 2, 3, 4, 5, 'ellipsis-right', 20]);
    expect(buildPageItems(10, 20)).toEqual([1, 'ellipsis-left', 9, 10, 11, 'ellipsis-right', 20]);
    expect(buildPageItems(20, 20)).toEqual([1, 'ellipsis-left', 16, 17, 18, 19, 20]);
    expect(buildPageItems(99, 20)).toEqual([1, 'ellipsis-left', 16, 17, 18, 19, 20]);
  });
});

describe('dates', () => {
  it('validates strict calendar dates', () => {
    expect(isValidIsoDate('2026-02-28')).toBe(true);
    expect(isValidIsoDate('2026-02-29')).toBe(false);
    expect(isValidIsoDate('2026-2-1')).toBe(false);
    expect(isValidIsoDate('')).toBe(false);
  });

  // Stored `published_date` is a UTC date, so "today" is the UTC date wherever the browser is (F2-7).
  // Each case runs with the machine clock in four zones: a UTC build machine alone cannot tell UTC from local.
  describe.each([
    ['UTC', 0],
    ['Asia/Seoul', -540],
    ['America/Los_Angeles', 480],
    ['Pacific/Kiritimati', -840],
  ])('period presets with the machine clock in %s', (zone, offsetMinutes) => {
    beforeAll(() => {
      vi.stubEnv('TZ', zone);
    });
    afterAll(() => {
      vi.unstubAllEnvs();
    });

    it('runs in that zone', () => {
      expect(new Date('2027-01-01T15:30:00Z').getTimezoneOffset()).toBe(offsetMinutes);
    });

    it('takes today from the UTC calendar: the day turns at 09:00 in Seoul', () => {
      expect(toUtcIsoDate(new Date('2027-01-01T15:30:00Z'))).toBe('2027-01-01'); // 2027-01-02 00:30 KST
      expect(toUtcIsoDate(new Date('2027-01-01T23:59:59Z'))).toBe('2027-01-01'); // 2027-01-02 08:59:59 KST
      expect(toUtcIsoDate(new Date('2027-01-02T00:00:00Z'))).toBe('2027-01-02'); // 2027-01-02 09:00:00 KST
      expect(toUtcIsoDate(new Date('2026-12-31T23:30:00Z'))).toBe('2026-12-31'); // 2027-01-01 08:30 KST
      expect(toUtcIsoDate(new Date('2027-03-01T08:00:00Z'))).toBe('2027-03-01'); // 2027-03-01 00:00 PST
    });

    it('computes inclusive preset ranges ending on the UTC date and detects them back', () => {
      const now = new Date('2026-12-05T00:30:00Z');
      expect(shiftIsoDate('2026-03-01', -1)).toBe('2026-02-28');
      expect(getPresetRange('today', now)).toEqual({ date_from: '2026-12-05', date_to: '2026-12-05' });
      expect(getPresetRange('7d', now)).toEqual({ date_from: '2026-11-29', date_to: '2026-12-05' });
      expect(getPresetRange('30d', now)).toEqual({ date_from: '2026-11-06', date_to: '2026-12-05' });
      expect(getPresetRange('all', now)).toEqual({ date_from: '', date_to: '' });
      expect(detectDatePreset('', '', now)).toBe('all');
      expect(detectDatePreset('2026-12-03', '2026-12-05', now)).toBe('3d');
      expect(detectDatePreset('2026-11-01', '2026-11-30', now)).toBe('custom');
      expect(detectDatePreset('2026-11-01', '', now)).toBe('custom');
    });

    it('keeps every preset on the UTC date before 09:00 in Seoul and moves them together at 09:00', () => {
      const early = new Date('2027-01-01T23:30:00Z'); // 2027-01-02 08:30 KST
      expect(getPresetRange('today', early)).toEqual({ date_from: '2027-01-01', date_to: '2027-01-01' });
      expect(getPresetRange('3d', early)).toEqual({ date_from: '2026-12-30', date_to: '2027-01-01' });
      expect(getPresetRange('7d', early)).toEqual({ date_from: '2026-12-26', date_to: '2027-01-01' });
      expect(getPresetRange('30d', early)).toEqual({ date_from: '2026-12-03', date_to: '2027-01-01' });
      expect(detectDatePreset('2027-01-01', '2027-01-01', early)).toBe('today');
      expect(detectDatePreset('2027-01-02', '2027-01-02', early)).toBe('custom'); // the Seoul date is not today yet

      const late = new Date('2027-01-02T01:00:00Z'); // 2027-01-02 10:00 KST
      expect(getPresetRange('today', late)).toEqual({ date_from: '2027-01-02', date_to: '2027-01-02' });
      expect(getPresetRange('3d', late)).toEqual({ date_from: '2026-12-31', date_to: '2027-01-02' });
      expect(detectDatePreset('2027-01-01', '2027-01-01', late)).toBe('custom'); // a 오늘 link from before 09:00
    });
  });
});

describe('format', () => {
  it('formats timestamps in KST and keeps date-only values', () => {
    expect(formatDateTime('2026-10-01T23:15:18+00:00')).toBe('2026-10-02 08:15');
    expect(formatDateTime('2026-11-22T21:55:07.000Z')).toBe('2026-11-23 06:55');
    expect(formatDateTime('2026-11-13')).toBe('2026-11-13');
    expect(formatDateTime('not-a-dateT')).toBe('not-a-dateT');
    expect(formatDateTime(null)).toBe('');
  });

  it('formats relative times', () => {
    const now = new Date('2026-12-05T06:00:00Z');
    expect(formatRelativeTime('2026-12-05T05:59:30Z', now)).toBe('방금 전');
    expect(formatRelativeTime('2026-12-05T05:15:00Z', now)).toBe('45분 전');
    expect(formatRelativeTime('2026-12-04T06:01:39Z', now)).toBe('23시간 전');
    expect(formatRelativeTime('2026-12-01T06:00:00Z', now)).toBe('4일 전');
  });

  it('formats compact counts', () => {
    expect(formatCompact(8792)).toBe('8,792');
    expect(formatCompact(12_345)).toBe('1.2만');
    expect(formatCompact(250_000)).toBe('25만');
  });

  it('splits AI summaries into clean bullet lines', () => {
    expect(splitSummaryLines('* 첫째 문장\n* 둘째 문장\n\n- 셋째\n1. 넷째')).toEqual(['첫째 문장', '둘째 문장', '셋째', '넷째']);
    expect(splitSummaryLines(null)).toEqual([]);
  });

  it('splits a real Telegram collector summary into three lines (I3-2)', () => {
    // tech_news_telegram output for bornlupin #21577 (2026-12-13): three "* " lines.
    const telegramSummary =
      '* TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정\n' +
      '* 리얼텍 등 IC 설계 업체들, 원가 상승 반영해 고객사 대상 공급가 인상 계획\n' +
      '* 한국 파운드리 생산 축소와 주문 이동으로 성숙 공정 수급이 빠듯해진 상황';
    expect(splitSummaryLines(telegramSummary)).toEqual([
      'TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정',
      '리얼텍 등 IC 설계 업체들, 원가 상승 반영해 고객사 대상 공급가 인상 계획',
      '한국 파운드리 생산 축소와 주문 이동으로 성숙 공정 수급이 빠듯해진 상황',
    ]);
  });

  it('splits paragraphs on blank lines', () => {
    expect(splitParagraphs('a\nb\n\n\nc\r\n\r\nd')).toEqual(['a\nb', 'c', 'd']);
  });

  it('shortens Telegram channel labels and extracts handles', () => {
    expect(shortChannelLabel('시장이야기 by 제이슨 (@bumgore)')).toBe('시장이야기 by 제이슨');
    expect(shortChannelLabel('@bornlupin')).toBe('@bornlupin');
    expect(telegramHandle('딘스티커 (@d_ticker)', 'd_ticker')).toBe('@d_ticker');
    expect(telegramHandle('@Samsung_Global_AI_SW', 'samsung_global_ai_sw')).toBe('@Samsung_Global_AI_SW');
    expect(telegramHandle('Unknown', 'newchan')).toBe('@newchan');
  });
});

describe('url safety', () => {
  it('only allows http(s) URLs', () => {
    expect(safeExternalUrl('https://t.me/bumgore/55036')).toBe('https://t.me/bumgore/55036');
    expect(safeExternalUrl(' http://zdnet.co.kr/view/?no=1 ')).toBe('http://zdnet.co.kr/view/?no=1');
    expect(safeExternalUrl('javascript:alert(1)')).toBeNull();
    expect(safeExternalUrl('data:text/html,<script>alert(1)</script>')).toBeNull();
    expect(safeExternalUrl('/relative/path')).toBeNull();
    expect(safeExternalUrl('')).toBeNull();
  });

  it('displays compact URLs', () => {
    expect(displayUrl('https://x.com/SemiAnalysis_/status/1234567890')).toBe('x.com/SemiAnalysis_/status/1234567890');
    expect(displayUrl('https://example.com/')).toBe('example.com');
    expect(displayUrl(`https://example.com/${'a'.repeat(100)}`, 20)).toHaveLength(20);
  });
});

describe('telegram metadata narrowing', () => {
  it('reads typed values and ignores garbage', () => {
    expect(readTelegramMetadata({ views: 4360, forwards: 54, has_media: true, media_type: 'photo' })).toEqual({
      views: 4360,
      forwards: 54,
      has_media: true,
      media_type: 'photo',
    });
    expect(readTelegramMetadata({ views: '10', forwards: null, media_type: '' })).toEqual({
      views: null,
      forwards: null,
      has_media: false,
      media_type: null,
    });
    expect(telegramMediaLabel('web link')).toBe('🔗 웹 링크');
    expect(telegramMediaLabel(null)).toBeNull();
  });
});

describe('RAG reference ordering', () => {
  const ref = (n: number): RagReference => ({
    ref_index: n,
    id: 100 + n,
    cited: false,
    source_type: 'news',
    source: 'zdnet',
    source_label: 'ZDNet Korea',
    published_date: '2026-11-01',
    published_at: '2026-11-01',
    title: `t${n}`,
    relevant_text: '',
    url: `https://zdnet.co.kr/${n}`,
    categories: [],
    metadata: {},
    vector_score: null,
    rrf_score: 0,
  });

  it('merges live citations with done-event indices', () => {
    expect(mergeCitedOrder('a [3] b [1]', [1, 3, 2], 4)).toEqual([3, 1, 2]);
    expect(mergeCitedOrder('', [5, 2], 4)).toEqual([2]);
  });

  it('puts cited references first in citation order, then the rest by rank', () => {
    const { cited, others } = orderReferences([ref(4), ref(1), ref(3), ref(2)], [3, 1, 9]);
    expect(cited.map((r) => r.ref_index)).toEqual([3, 1]);
    expect(others.map((r) => r.ref_index)).toEqual([2, 4]);
  });
});

describe('RAG answer completeness', () => {
  it('maps done events to an incomplete reason', () => {
    expect(incompleteReasonFromDone({ finish_reason: 'STOP', truncated: false })).toBeNull();
    expect(incompleteReasonFromDone({ finish_reason: null, truncated: false })).toBeNull();
    expect(incompleteReasonFromDone({ finish_reason: 'MAX_TOKENS', truncated: true })).toBe('max_tokens');
    expect(incompleteReasonFromDone({ finish_reason: 'SAFETY', truncated: true })).toBe('model_stopped');
  });

  it('describes each incomplete reason for the user', () => {
    expect(describeIncompleteAnswer('max_tokens', 'MAX_TOKENS')).toContain('출력 길이 제한');
    expect(describeIncompleteAnswer('model_stopped', 'SAFETY')).toContain('사유: SAFETY');
    expect(describeIncompleteAnswer('model_stopped', null)).not.toContain('사유');
    expect(describeIncompleteAnswer('disconnected', null)).toContain('연결');
  });
});
