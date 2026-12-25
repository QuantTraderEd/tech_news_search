/** I4-3: rules for pinned detail sources (Telegram channels / X accounts). Pure functions, no `window` access. */

export type PinKind = 'telegram' | 'twitter';

export const PIN_STORAGE_KEYS: Record<PinKind, string> = {
  telegram: 'tech_news_search.pinned.telegram',
  twitter: 'tech_news_search.pinned.twitter',
};

/** End of a pinned chip's `title`. */
export const PIN_REORDER_HINT = '끌어서 순서 변경 (Shift+←/→)';

/** Guard against a runaway stored list, not a limit shown to the user. */
export const MAX_STORED_PINS = 200;
const MAX_PIN_CHARS = 100;

/** Stored JSON → pin list. Anything unusable is dropped; broken data gives an empty list. */
export function parsePins(raw: string | null | undefined): string[] {
  if (!raw) return [];
  let data: unknown;
  try {
    data = JSON.parse(raw);
  } catch {
    return [];
  }
  if (!Array.isArray(data)) return [];
  const pins = new Set<string>();
  for (const item of data) {
    if (typeof item !== 'string') continue;
    const source = item.trim();
    if (source && source.length <= MAX_PIN_CHARS) pins.add(source);
  }
  return [...pins].slice(0, MAX_STORED_PINS);
}

/** Unpin `source`, or pin it at the end (the oldest pins go first beyond `MAX_STORED_PINS`). */
export function togglePin(pins: readonly string[], source: string): string[] {
  if (pins.includes(source)) return pins.filter((pin) => pin !== source);
  return [...pins, source].slice(-MAX_STORED_PINS);
}

/** Move `source` to `target`'s place: just after it when moving forward, just before it when moving backward. */
export function movePin(pins: readonly string[], source: string, target: string): string[] {
  const from = pins.indexOf(source);
  const to = pins.indexOf(target);
  const next = [...pins];
  if (from < 0 || to < 0 || from === to) return next;
  next.splice(from, 1);
  // Removing an earlier `source` shifts `target` left by one, so index `to` is then the slot right after it.
  next.splice(to, 0, source);
  return next;
}

/** Dropdown order: pinned rows first in pin order, the rest as given. Repeated rows of a source are all kept. */
export function orderByPins<T extends { source: string }>(items: readonly T[], pins: readonly string[]): T[] {
  const rank = new Map(pins.map((pin, index) => [pin, index]));
  const rankOf = (item: T) => rank.get(item.source) ?? pins.length;
  return [...items].sort((a, b) => rankOf(a) - rankOf(b));
}

/**
 * Quick chips: pins, then the top of `sorted` (already in count order) up to `quickCount` chips in total,
 * then selected sources not shown yet. Each source appears once, as its first row in `sorted`.
 */
export function pickQuickChips<T extends { source: string }>(
  sorted: readonly T[],
  pins: readonly string[],
  selected: readonly string[],
  quickCount: number,
): T[] {
  const bySource = new Map<string, T>();
  for (const item of sorted) if (!bySource.has(item.source)) bySource.set(item.source, item);

  const chips = new Set(pins.filter((pin) => bySource.has(pin)));
  for (const source of bySource.keys()) {
    if (chips.size >= quickCount) break;
    chips.add(source);
  }
  const selectedSet = new Set(selected);
  for (const source of bySource.keys()) if (selectedSet.has(source)) chips.add(source);

  return [...chips].map((source) => bySource.get(source)!);
}
