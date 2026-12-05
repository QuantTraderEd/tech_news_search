/** Date helpers for YYYY-MM-DD filters and period presets (local calendar dates). */

export const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

/** True for a real calendar date in strict `YYYY-MM-DD` form. */
export function isValidIsoDate(value: string | null | undefined): value is string {
  if (!value || !ISO_DATE_RE.test(value)) return false;
  const [y, m, d] = value.split('-').map(Number) as [number, number, number];
  const date = new Date(Date.UTC(y, m - 1, d));
  return date.getUTCFullYear() === y && date.getUTCMonth() === m - 1 && date.getUTCDate() === d;
}

function pad2(n: number): string {
  return String(n).padStart(2, '0');
}

/** Local calendar date of `now` as YYYY-MM-DD. */
export function toIsoDate(now: Date = new Date()): string {
  return `${now.getFullYear()}-${pad2(now.getMonth() + 1)}-${pad2(now.getDate())}`;
}

/** Add `days` (may be negative) to a YYYY-MM-DD date. */
export function shiftIsoDate(iso: string, days: number): string {
  const [y, m, d] = iso.split('-').map(Number) as [number, number, number];
  const date = new Date(Date.UTC(y, m - 1, d + days));
  return `${date.getUTCFullYear()}-${pad2(date.getUTCMonth() + 1)}-${pad2(date.getUTCDate())}`;
}

export type DatePresetKey = 'all' | 'today' | '3d' | '7d' | '30d' | 'custom';

export interface DatePreset {
  key: DatePresetKey;
  label: string;
  /** Inclusive day span ending today; null = no bound. */
  days: number | null;
}

export const DATE_PRESETS: readonly DatePreset[] = [
  { key: 'all', label: '전체', days: null },
  { key: 'today', label: '오늘', days: 1 },
  { key: '3d', label: '최근 3일', days: 3 },
  { key: '7d', label: '최근 7일', days: 7 },
  { key: '30d', label: '최근 30일', days: 30 },
  { key: 'custom', label: '직접 입력', days: null },
];

export interface DateRange {
  date_from: string;
  date_to: string;
}

/** Inclusive range for a preset ("최근 7일" = today-6 .. today). `all`/`custom` → empty range. */
export function getPresetRange(key: DatePresetKey, now: Date = new Date()): DateRange {
  const preset = DATE_PRESETS.find((p) => p.key === key);
  if (!preset || preset.days === null) return { date_from: '', date_to: '' };
  const today = toIsoDate(now);
  return { date_from: shiftIsoDate(today, -(preset.days - 1)), date_to: today };
}

/** Infer which preset a (date_from, date_to) pair corresponds to. */
export function detectDatePreset(dateFrom: string, dateTo: string, now: Date = new Date()): DatePresetKey {
  if (!dateFrom && !dateTo) return 'all';
  for (const preset of DATE_PRESETS) {
    if (preset.days === null) continue;
    const range = getPresetRange(preset.key, now);
    if (range.date_from === dateFrom && range.date_to === dateTo) return preset.key;
  }
  return 'custom';
}
