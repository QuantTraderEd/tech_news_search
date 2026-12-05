/**
 * Lightweight, XSS-safe Markdown subset parser for streamed RAG reports.
 *
 * Produces a plain data structure (no HTML strings) that React renders as elements:
 * headings (#..####), bullet / ordered lists (with one nesting level), blockquotes, horizontal
 * rules, paragraphs, and inline **bold**, `code`, and citation badges `[1]`, `[1, 2]`.
 * Unclosed markers during streaming simply render as literal text until completed.
 */

export type InlineToken =
  | { type: 'text'; text: string }
  | { type: 'bold'; children: InlineToken[] }
  | { type: 'code'; text: string }
  | { type: 'cite'; indices: number[]; raw: string };

export interface ListItem {
  depth: number;
  inline: InlineToken[];
}

export type MarkdownBlock =
  | { type: 'heading'; level: 1 | 2 | 3 | 4; inline: InlineToken[] }
  | { type: 'paragraph'; lines: InlineToken[][] }
  | { type: 'list'; ordered: boolean; start: number; items: ListItem[] }
  | { type: 'quote'; lines: InlineToken[][] }
  | { type: 'hr' };

/** Same grammar as backend `_CITATION_GROUP_RE`: [1] or [1, 2, 3]. */
export const CITATION_GROUP_RE = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

/** Parse valid 1-based citation numbers in first-seen order (mirrors backend extract_cited_indices). */
export function extractCitedIndices(text: string, maxIndex: number): number[] {
  if (!text || maxIndex <= 0) return [];
  const seen = new Set<number>();
  const cited: number[] = [];
  for (const match of text.matchAll(CITATION_GROUP_RE)) {
    for (const raw of (match[1] ?? '').split(',')) {
      const num = Number.parseInt(raw.trim(), 10);
      if (num >= 1 && num <= maxIndex && !seen.has(num)) {
        seen.add(num);
        cited.push(num);
      }
    }
  }
  return cited;
}

const INLINE_RE = /\*\*(.+?)\*\*|__(.+?)__|`([^`\n]+?)`|\[(\d+(?:\s*,\s*\d+)*)\]/g;

export function parseInline(text: string): InlineToken[] {
  const tokens: InlineToken[] = [];
  let lastIndex = 0;
  const pushText = (value: string) => {
    if (!value) return;
    const last = tokens[tokens.length - 1];
    if (last && last.type === 'text') last.text += value;
    else tokens.push({ type: 'text', text: value });
  };

  for (const match of text.matchAll(INLINE_RE)) {
    const index = match.index ?? 0;
    pushText(text.slice(lastIndex, index));
    const [raw, bold1, bold2, code, cite] = match;
    if (bold1 !== undefined || bold2 !== undefined) {
      tokens.push({ type: 'bold', children: parseInline(bold1 ?? bold2 ?? '') });
    } else if (code !== undefined) {
      tokens.push({ type: 'code', text: code });
    } else if (cite !== undefined) {
      const indices = cite
        .split(',')
        .map((n) => Number.parseInt(n.trim(), 10))
        .filter((n) => Number.isInteger(n) && n > 0);
      tokens.push({ type: 'cite', indices, raw });
    }
    lastIndex = index + raw.length;
  }
  pushText(text.slice(lastIndex));
  return tokens;
}

const HEADING_RE = /^(#{1,6})\s+(.*?)\s*#*\s*$/;
const BULLET_RE = /^(\s*)[-*+•]\s+(.*)$/;
const ORDERED_RE = /^(\s*)(\d{1,3})[.)]\s+(.*)$/;
const QUOTE_RE = /^\s*>\s?(.*)$/;
const HR_RE = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;

function indentDepth(indent: string): number {
  const width = indent.replace(/\t/g, '    ').length;
  return width >= 2 ? 1 : 0;
}

type ListBlock = Extract<MarkdownBlock, { type: 'list' }>;

/** Accumulates blocks; at most one of paragraph / list / quote is open at any time. */
class BlockBuilder {
  private readonly blocks: MarkdownBlock[] = [];
  private paragraph: InlineToken[][] | null = null;
  private list: ListBlock | null = null;
  private quote: InlineToken[][] | null = null;

  /** Close open containers except `keep`. */
  flush(keep?: 'paragraph' | 'list' | 'quote'): void {
    if (keep !== 'paragraph' && this.paragraph) {
      this.blocks.push({ type: 'paragraph', lines: this.paragraph });
      this.paragraph = null;
    }
    if (keep !== 'list' && this.list) {
      this.blocks.push(this.list);
      this.list = null;
    }
    if (keep !== 'quote' && this.quote) {
      this.blocks.push({ type: 'quote', lines: this.quote });
      this.quote = null;
    }
  }

  addBlock(block: MarkdownBlock): void {
    this.flush();
    this.blocks.push(block);
  }

  addListItem(ordered: boolean, start: number, depth: number, inline: InlineToken[]): void {
    this.flush('list');
    if (!this.list || (depth === 0 && this.list.ordered !== ordered)) {
      if (this.list) this.blocks.push(this.list);
      this.list = { type: 'list', ordered, start: ordered ? start : 1, items: [] };
    }
    this.list.items.push({ depth, inline });
  }

  /** Append a wrapped (indented, marker-less) line to the last list item. */
  continueListItem(text: string): boolean {
    const lastItem = this.list?.items[this.list.items.length - 1];
    if (!lastItem) return false;
    for (const token of [{ type: 'text', text: ' ' } as InlineToken, ...parseInline(text)]) {
      const prev = lastItem.inline[lastItem.inline.length - 1];
      if (token.type === 'text' && prev?.type === 'text') prev.text += token.text;
      else lastItem.inline.push(token);
    }
    return true;
  }

  addQuoteLine(inline: InlineToken[]): void {
    this.flush('quote');
    this.quote = this.quote ?? [];
    this.quote.push(inline);
  }

  addParagraphLine(inline: InlineToken[]): void {
    this.flush('paragraph');
    this.paragraph = this.paragraph ?? [];
    this.paragraph.push(inline);
  }

  finish(): MarkdownBlock[] {
    this.flush();
    return this.blocks;
  }
}

export function parseMarkdown(source: string): MarkdownBlock[] {
  const lines = (source ?? '').replace(/\r\n?/g, '\n').split('\n');
  const builder = new BlockBuilder();

  for (const line of lines) {
    if (!line.trim()) {
      builder.flush();
      continue;
    }

    if (HR_RE.test(line)) {
      builder.addBlock({ type: 'hr' });
      continue;
    }

    const heading = HEADING_RE.exec(line);
    if (heading) {
      const level = Math.min(Math.max((heading[1] ?? '#').length, 1), 4) as 1 | 2 | 3 | 4;
      builder.addBlock({ type: 'heading', level, inline: parseInline(heading[2] ?? '') });
      continue;
    }

    const bullet = BULLET_RE.exec(line);
    if (bullet) {
      builder.addListItem(false, 1, indentDepth(bullet[1] ?? ''), parseInline(bullet[2] ?? ''));
      continue;
    }

    const ordered = ORDERED_RE.exec(line);
    if (ordered) {
      const start = Number.parseInt(ordered[2] ?? '1', 10);
      builder.addListItem(true, start, indentDepth(ordered[1] ?? ''), parseInline(ordered[3] ?? ''));
      continue;
    }

    const quote = QUOTE_RE.exec(line);
    if (quote) {
      builder.addQuoteLine(parseInline(quote[1] ?? ''));
      continue;
    }

    if (/^\s{2,}\S/.test(line) && builder.continueListItem(line.trim())) {
      continue;
    }

    builder.addParagraphLine(parseInline(line.trim()));
  }

  return builder.finish();
}
