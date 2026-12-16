/** Display formatting helpers (numbers, timestamps, labels, AI summary lines). */

const numberFormatter = new Intl.NumberFormat('ko-KR');

export function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '0';
  return numberFormatter.format(value);
}

/** Compact count for badges: 1,234 → 1.2천, 12,345 → 1.2만. */
export function formatCompact(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '0';
  if (Math.abs(value) < 10_000) return numberFormatter.format(value);
  return `${(value / 10_000).toFixed(value >= 100_000 ? 0 : 1).replace(/\.0$/, '')}만`;
}

const dateTimeFormatter = new Intl.DateTimeFormat('ko-KR', {
  timeZone: 'Asia/Seoul',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
});

function partsToString(date: Date): string {
  const parts = Object.fromEntries(dateTimeFormatter.formatToParts(date).map((p) => [p.type, p.value]));
  const hour = parts.hour === '24' ? '00' : parts.hour;
  return `${parts.year}-${parts.month}-${parts.day} ${hour}:${parts.minute}`;
}

/**
 * Format a backend timestamp for display (KST).
 * - date-only (`2026-10-01`, news) → returned as-is
 * - ISO-8601 with time (`2026-10-01T23:15:18+00:00`, X / Telegram) → `2026-10-02 08:15`
 */
export function formatDateTime(value: string | null | undefined): string {
  if (!value) return '';
  if (!value.includes('T')) return value;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return partsToString(date);
}

/** Human relative time in Korean ("3분 전", "2시간 전", "5일 전"), falling back to an absolute date. */
export function formatRelativeTime(value: string | null | undefined, now: Date = new Date()): string {
  if (!value) return '';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  const diffSec = Math.round((now.getTime() - date.getTime()) / 1000);
  if (diffSec < 0) return formatDateTime(value);
  if (diffSec < 60) return '방금 전';
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}분 전`;
  const diffHour = Math.floor(diffMin / 60);
  if (diffHour < 24) return `${diffHour}시간 전`;
  const diffDay = Math.floor(diffHour / 24);
  if (diffDay < 30) return `${diffDay}일 전`;
  return formatDateTime(value);
}

/** Split an AI summary ("* a\n* b\n- c") into clean bullet lines. */
export function splitSummaryLines(summary: string | null | undefined): string[] {
  if (!summary) return [];
  return summary
    .split(/\r?\n/)
    .map((line) => line.replace(/^\s*(?:[*\-•·]|\d+[.)])\s+/, '').trim())
    .filter((line) => line.length > 0);
}

/** Split long body text into paragraphs (blank-line separated; single newlines kept inside). */
export function splitParagraphs(text: string | null | undefined): string[] {
  if (!text) return [];
  return text
    .replace(/\r\n?/g, '\n')
    .split(/\n{2,}/)
    .map((p) => p.trim())
    .filter((p) => p.length > 0);
}

/** "시장이야기 by 제이슨 (@bumgore)" → "시장이야기 by 제이슨"; "@bornlupin" stays. */
export function shortChannelLabel(label: string): string {
  const stripped = label.replace(/\s*\(@[^)]+\)\s*$/, '').trim();
  return stripped || label;
}

/** Truncate text to `max` characters with an ellipsis. */
export function truncate(text: string, max: number): string {
  if (text.length <= max) return text;
  return `${text.slice(0, Math.max(0, max - 1)).trimEnd()}…`;
}

/** The text was written in Korean (2+ Hangul syllables). Other X originals have no Hangul at all. */
export function hasKoreanText(text: string): boolean {
  return (text.match(/[가-힣]/g)?.length ?? 0) >= 2;
}

/**
 * Collected X originals put every inline $ticker / @handle on its own line (`메타( \n$META\n ) 대변인`). Join those
 * lines again. Only breaks next to a space or closing punctuation are joined, so the author's own line breaks
 * (`$ANT\n앞으로 …`, blank lines) stay.
 */
export function joinInlineTags(text: string): string {
  return text
    .replace(/[ \t]+\n(?=[$@][A-Za-z_])/g, ' ')
    .replace(/([$@][A-Za-z_][\w.]*)\n(?=[ \t]*[,.)\]:;!?]|[ \t]+\S)/g, '$1');
}
