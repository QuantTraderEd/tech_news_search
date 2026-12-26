/** Static source metadata, quick-chip presets, and per-source visual styles. */

import type { SourceType, SourceTypeFilter } from '../types/search';

export interface MediaOption {
  source: string;
  label: string;
}

/** Mirrors backend config.NEWS_MEDIA_LABELS (fallback when /stats has not loaded). */
export const NEWS_MEDIA_OPTIONS: readonly MediaOption[] = [
  { source: 'zdnet', label: 'ZDNet Korea' },
  { source: 'thelec', label: '디일렉' },
  { source: 'etnews', label: '전자신문' },
];

/** Mirrors backend config.NEWS_FILE_METADATA section labels. */
export const NEWS_CATEGORIES: readonly string[] = ['반도체', '컴퓨팅', '자동차', '배터리', '전자', 'SW', 'IT'];

export const KEYWORD_QUICK_CHIPS: readonly string[] = ['엔비디아', 'HBM', 'SK하이닉스', '삼성전자', 'TSMC', 'DRAM', 'CoWoS'];

export const RAG_QUICK_CHIPS: readonly string[] = [
  'DRAM 가격 추이 및 분석',
  '최신 AI 모델 성능 평가 분석',
  '엔비디아 HBM 공급망 및 패키징 동향',
  '엔비디아 블랙웰 vs 구글 TPU 비교',
];

/** I3-2: note under the Telegram AI summary (card + detail) and the summary-filter hint on the Telegram tab. */
export const TELEGRAM_SUMMARY_NOTE = 'AI가 긴 글을 줄인 요약입니다. 수치와 출처는 원문에서 확인하세요.';
export const TELEGRAM_SUMMARY_FILTER_HINT = '텔레그램은 700자 이상 긴 글에만 AI 요약이 있습니다.';

export interface SourceTypeMeta {
  tabLabel: string;
  shortLabel: string;
  glyph: string;
}

export const SOURCE_TYPE_META: Record<SourceTypeFilter, SourceTypeMeta> = {
  all: { tabLabel: '전체 통합', shortLabel: '전체', glyph: '◎' },
  news: { tabLabel: '뉴스 기사', shortLabel: '뉴스', glyph: '📰' },
  twitter: { tabLabel: '𝕏 트위터', shortLabel: 'X', glyph: '𝕏' },
  telegram: { tabLabel: '✈️ 텔레그램', shortLabel: '텔레그램', glyph: '✈️' },
};

/** Tailwind classes for news media badges (brand-ish colors). */
const MEDIA_BADGE_CLASSES: Record<string, string> = {
  zdnet: 'bg-red-50 text-red-700 ring-red-200',
  thelec: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  etnews: 'bg-blue-50 text-blue-700 ring-blue-200',
};

export function mediaBadgeClass(source: string): string {
  return MEDIA_BADGE_CLASSES[source.toLowerCase()] ?? 'bg-slate-100 text-slate-700 ring-slate-200';
}

/** Badge style per source type (X = dark, Telegram = sky). */
export function sourceBadgeClass(sourceType: SourceType, source: string): string {
  switch (sourceType) {
    case 'news':
      return mediaBadgeClass(source);
    case 'twitter':
      return 'bg-slate-900 text-white ring-slate-900';
    case 'telegram':
      return 'bg-sky-50 text-sky-700 ring-sky-200';
  }
}

/** Left accent bar color per source type for cards. */
export function sourceAccentClass(sourceType: SourceType, source: string): string {
  if (sourceType === 'twitter') return 'before:bg-slate-800';
  if (sourceType === 'telegram') return 'before:bg-sky-400';
  switch (source.toLowerCase()) {
    case 'zdnet':
      return 'before:bg-red-400';
    case 'thelec':
      return 'before:bg-emerald-400';
    case 'etnews':
      return 'before:bg-blue-400';
    default:
      return 'before:bg-slate-300';
  }
}

export function twitterGroupLabel(group: string): string | null {
  switch (group) {
    case '1st':
      return '1차 그룹';
    case '2nd':
      return '2차 그룹';
    case 'extra':
      return '추가 계정';
    default:
      return null;
  }
}

const TELEGRAM_MEDIA_LABELS: Record<string, string> = {
  photo: '📷 사진',
  video: '🎬 동영상',
  document: '📎 문서',
  'web link': '🔗 웹 링크',
  'other media': '📦 기타 미디어',
};

export function telegramMediaLabel(mediaType: string | null): string | null {
  if (!mediaType) return null;
  return TELEGRAM_MEDIA_LABELS[mediaType.toLowerCase()] ?? `📦 ${mediaType}`;
}

export function originalLinkLabel(sourceType: SourceType): string {
  switch (sourceType) {
    case 'news':
      return '언론사 원문 열기';
    case 'twitter':
      return 'X에서 원문 보기';
    case 'telegram':
      return '텔레그램 원문 열기 (t.me)';
  }
}

/** "시장이야기 by 제이슨 (@bumgore)" → "@bumgore"; "@bornlupin" → "@bornlupin"; else "@{source}". */
export function telegramHandle(label: string, source: string): string {
  const match = /\(@([^)]+)\)\s*$/.exec(label);
  if (match?.[1]) return `@${match[1]}`;
  if (label.startsWith('@')) return label;
  return `@${source}`;
}
