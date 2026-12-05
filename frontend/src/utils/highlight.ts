/**
 * XSS-safe highlight segmentation: text is split into plain/match string segments by a regex built
 * from escaped search terms. Callers render segments as React text nodes (never as HTML).
 */

export interface HighlightSegment {
  text: string;
  match: boolean;
}

const REGEX_SPECIAL_CHARS = /[.*+?^${}()|[\]\\/-]/g;

export function escapeRegExp(value: string): string {
  return value.replace(REGEX_SPECIAL_CHARS, '\\$&');
}

const MAX_TERMS = 40;
const MAX_TERM_LENGTH = 100;

/** Trim, dedupe case-insensitively, drop empties, and order longest-first (longest match wins). */
export function normalizeHighlightTerms(terms: ReadonlyArray<string | null | undefined>): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  for (const raw of terms) {
    if (typeof raw !== 'string') continue;
    const term = raw.trim().slice(0, MAX_TERM_LENGTH);
    if (!term) continue;
    const key = term.toLocaleLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(term);
  }
  result.sort((a, b) => b.length - a.length);
  return result.slice(0, MAX_TERMS);
}

/** Highlight terms from a raw query: whitespace tokens with surrounding quotes stripped. */
export function termsFromQuery(query: string | null | undefined): string[] {
  if (!query) return [];
  return query
    .split(/\s+/)
    .map((t) => t.replace(/^["'“”‘’]+|["'“”‘’]+$/g, ''))
    .filter((t) => t.length > 0);
}

/** Split `text` into ordered segments; concatenating segment texts always reproduces `text`. */
export function splitHighlightSegments(
  text: string | null | undefined,
  terms: ReadonlyArray<string | null | undefined>,
): HighlightSegment[] {
  const source = text ?? '';
  if (!source) return [];
  const normalized = normalizeHighlightTerms(terms);
  if (normalized.length === 0) return [{ text: source, match: false }];

  const pattern = new RegExp(`(${normalized.map(escapeRegExp).join('|')})`, 'gi');
  const parts = source.split(pattern);
  const segments: HighlightSegment[] = [];
  parts.forEach((part, index) => {
    if (!part) return;
    // With a single capturing group, odd indices of split() are the matched delimiters.
    const match = index % 2 === 1;
    const last = segments[segments.length - 1];
    if (last && last.match === match) last.text += part;
    else segments.push({ text: part, match });
  });
  return segments;
}
