/**
 * Lightweight, XSS-safe Markdown subset parser for streamed RAG reports.
 *
 * Produces a plain data structure (no HTML strings) that React renders as elements:
 * headings (#..####), bullet / ordered lists (with one nesting level), blockquotes, horizontal
 * rules, GFM pipe tables, fenced code blocks (``` / ~~~), paragraphs, and inline **bold**, *emphasis*,
 * `code`, `<br>` line breaks, and citation badges `[1]`, `[1, 2]`. Any other HTML tag stays literal text.
 * Unclosed markers during streaming simply render as literal text until completed; an unclosed code
 * fence renders as an open code block, and a table appears as soon as its delimiter row starts.
 */

export type InlineToken =
  | { type: 'text'; text: string }
  | { type: 'bold'; children: InlineToken[] }
  | { type: 'em'; children: InlineToken[] }
  | { type: 'br' }
  | { type: 'code'; text: string }
  | { type: 'cite'; indices: number[]; raw: string };

export interface ListItem {
  depth: number;
  inline: InlineToken[];
}

/** Column alignment from the GFM delimiter row (`null` = unspecified, rendered left-aligned). */
export type TableAlign = 'left' | 'center' | 'right' | null;

export type MarkdownBlock =
  | { type: 'heading'; level: 1 | 2 | 3 | 4; inline: InlineToken[] }
  | { type: 'paragraph'; lines: InlineToken[][] }
  | { type: 'list'; ordered: boolean; start: number; items: ListItem[] }
  | { type: 'quote'; lines: InlineToken[][] }
  | { type: 'hr' }
  /** Every row (and `align`) is normalized to `header.length` columns. */
  | { type: 'table'; align: TableAlign[]; header: InlineToken[][]; rows: InlineToken[][][] }
  /** Raw code (no markdown parsing). `closed` is false while the closing fence has not arrived yet. */
  | { type: 'code_block'; language: string; code: string; closed: boolean };

/** Same grammar as backend `_CITATION_GROUP_RE`: [1] or [1, 2, 3]. */
export const CITATION_GROUP_RE = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

/**
 * Parse valid 1-based citation numbers in first-seen order (mirrors backend extract_cited_indices).
 * `allowed` (F1-1 follow-up turns) further restricts the result to the numbers of that turn's documents.
 */
export function extractCitedIndices(text: string, maxIndex: number, allowed?: ReadonlySet<number>): number[] {
  if (!text || maxIndex <= 0) return [];
  const seen = new Set<number>();
  const cited: number[] = [];
  for (const match of text.matchAll(CITATION_GROUP_RE)) {
    for (const raw of (match[1] ?? '').split(',')) {
      const num = Number.parseInt(raw.trim(), 10);
      if (num >= 1 && num <= maxIndex && !seen.has(num) && (!allowed || allowed.has(num))) {
        seen.add(num);
        cited.push(num);
      }
    }
  }
  return cited;
}

/**
 * Alternatives: bold (`**` / `__`), code, citation, line-break tag, emphasis. Emphasis is deliberately narrow so
 * that multiplication signs (`256*256*2`, `2 * 3`), footnote asterisks (`10억 달러*`) and escaped ones (`\*`)
 * stay literal.
 * No lookbehind: browsers without it (Safari < 16.4) would reject the whole bundle as a syntax error, so
 * `parseInline` checks the character before an opening `*` itself.
 */
const INLINE_RE =
  /\*\*(.+?)\*\*|__(.+?)__|`([^`\n]+?)`|\[(\d+(?:\s*,\s*\d+)*)\]|(<[bB][rR](?: ?\/)?>)|\*(?!\s)([^*\n]*[^*\s\\])\*(?![A-Za-z0-9*])/g;
const EM_BLOCKING_PREV_RE = /[A-Za-z0-9*\\]/;

export function parseInline(text: string): InlineToken[] {
  const tokens: InlineToken[] = [];
  let lastIndex = 0;
  const pushText = (value: string) => {
    if (!value) return;
    const last = tokens[tokens.length - 1];
    if (last && last.type === 'text') last.text += value;
    else tokens.push({ type: 'text', text: value });
  };

  // Own copy per call: `lastIndex` is moved by hand below and must not leak into the recursive calls.
  const re = new RegExp(INLINE_RE);
  for (let match = re.exec(text); match; match = re.exec(text)) {
    const index = match.index;
    const [raw, bold1, bold2, code, cite, br, em] = match;
    if (em !== undefined && EM_BLOCKING_PREV_RE.test(text.charAt(index - 1))) {
      // Not an opening `*`: rescan right after it so that tokens inside the rejected span survive.
      re.lastIndex = index + 1;
      continue;
    }
    pushText(text.slice(lastIndex, index));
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
    } else if (br !== undefined) {
      tokens.push({ type: 'br' });
    } else if (em !== undefined) {
      tokens.push({ type: 'em', children: parseInline(em) });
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

// ---------------------------------------------------------------------------------------------
// Fenced code blocks
// ---------------------------------------------------------------------------------------------

/** Opening fence: indent, ``` or ~~~ (3+), optional info string (no backticks for ``` fences). */
const FENCE_OPEN_RE = /^(\s*)(`{3,}|~{3,})\s*(.*)$/;

interface FenceOpen {
  indent: number;
  marker: string;
  language: string;
}

function matchFenceOpen(line: string): FenceOpen | null {
  const m = FENCE_OPEN_RE.exec(line);
  if (!m) return null;
  const marker = m[2] ?? '';
  const info = (m[3] ?? '').trim();
  if (marker.startsWith('`') && info.includes('`')) return null;
  const language = info.split(/\s+/)[0]?.replace(/^\{+|\}+$/g, '') ?? '';
  return { indent: (m[1] ?? '').replace(/\t/g, '    ').length, marker, language };
}

function isFenceClose(line: string, open: FenceOpen): boolean {
  const trimmed = line.trim();
  const ch = open.marker.charAt(0);
  if (trimmed.length < open.marker.length) return false;
  for (const c of trimmed) if (c !== ch) return false;
  return true;
}

/** Remove up to `width` leading spaces (the opening fence's indentation), as CommonMark does. */
function stripIndent(line: string, width: number): string {
  let i = 0;
  while (i < width && i < line.length && line[i] === ' ') i += 1;
  return line.slice(i);
}

/** Consume a fenced code block starting at `start`; returns the block and the index of its last line. */
function consumeFence(lines: string[], start: number, open: FenceOpen): { block: MarkdownBlock; end: number } {
  const body: string[] = [];
  let i = start + 1;
  let closed = false;
  for (; i < lines.length; i += 1) {
    const line = lines[i] ?? '';
    if (isFenceClose(line, open)) {
      closed = true;
      break;
    }
    body.push(stripIndent(line, open.indent));
  }
  // Streaming (no closing fence yet): drop the empty artifact after a trailing newline.
  if (!closed && body.length > 0 && body[body.length - 1] === '') body.pop();
  return {
    block: { type: 'code_block', language: open.language, code: body.join('\n'), closed },
    end: closed ? i : lines.length - 1,
  };
}

// ---------------------------------------------------------------------------------------------
// GFM pipe tables
// ---------------------------------------------------------------------------------------------

const DELIMITER_CELL_RE = /^:?-+:?$/;
/** A delimiter row still being typed (streaming): only pipes, colons, dashes and spaces. */
const DELIMITER_PREFIX_RE = /^[\s|:-]*$/;

function hasUnescapedPipe(line: string): boolean {
  for (let i = 0; i < line.length; i += 1) {
    if (line[i] === '\\') i += 1;
    else if (line[i] === '|') return true;
  }
  return false;
}

/**
 * Split a table row into trimmed cells on unescaped pipes. Optional leading / trailing pipes are
 * dropped and `\|` becomes a literal `|` inside the cell (other backslashes are kept verbatim).
 */
export function splitTableRow(line: string): string[] {
  let text = line.trim();
  if (text.startsWith('|')) text = text.slice(1);
  if (text.endsWith('|') && !text.endsWith('\\|')) text = text.slice(0, -1);

  const cells: string[] = [];
  let cell = '';
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === '\\' && text[i + 1] === '|') {
      cell += '|';
      i += 1;
    } else if (ch === '|') {
      cells.push(cell.trim());
      cell = '';
    } else {
      cell += ch;
    }
  }
  cells.push(cell.trim());
  return cells;
}

function cellAlign(cell: string): TableAlign {
  const left = cell.startsWith(':');
  const right = cell.length > 1 && cell.endsWith(':');
  if (left && right) return 'center';
  if (right) return 'right';
  if (left) return 'left';
  return null;
}

/**
 * Parse a delimiter row (`| --- | :---: | ---: |`). When `partial` (last line of a streamed
 * document), a delimiter row that is still being typed is accepted; only complete cells contribute
 * an alignment. Returns null when the line is not a delimiter row.
 */
function parseDelimiterRow(line: string, partial: boolean): TableAlign[] | null {
  if (!line.includes('|')) return null;
  const cells = splitTableRow(line);
  if (cells.every((c) => DELIMITER_CELL_RE.test(c))) return cells.map(cellAlign);
  if (partial && DELIMITER_PREFIX_RE.test(line)) {
    return cells.map((c) => (DELIMITER_CELL_RE.test(c) ? cellAlign(c) : null));
  }
  return null;
}

function normalizeCells<T>(cells: T[], width: number, fill: () => T): T[] {
  const out = cells.slice(0, width);
  while (out.length < width) out.push(fill());
  return out;
}

const rowToInline = (line: string, width: number): InlineToken[][] =>
  normalizeCells(
    splitTableRow(line).map((cell) => parseInline(cell)),
    width,
    () => [],
  );

/**
 * Try to read a table whose header is `lines[start]`. Returns null unless the next line is a
 * delimiter row; otherwise returns the table block and the index of its last consumed line.
 */
function consumeTable(lines: string[], start: number): { block: MarkdownBlock; end: number } | null {
  const headerLine = lines[start] ?? '';
  const delimiterIndex = start + 1;
  if (!hasUnescapedPipe(headerLine) || delimiterIndex >= lines.length) return null;
  const delimiterAlign = parseDelimiterRow(lines[delimiterIndex] ?? '', delimiterIndex === lines.length - 1);
  if (!delimiterAlign) return null;

  const header = splitTableRow(headerLine).map((cell) => parseInline(cell));
  const width = header.length;
  const align = normalizeCells(delimiterAlign, width, () => null);
  const rows: InlineToken[][][] = [];

  let end = delimiterIndex;
  for (let i = delimiterIndex + 1; i < lines.length; i += 1) {
    const line = lines[i] ?? '';
    if (!line.trim() || !hasUnescapedPipe(line)) break;
    if (HEADING_RE.test(line) || QUOTE_RE.test(line) || matchFenceOpen(line)) break;
    end = i;
    // A row that has only just started streaming (`|`) would flash an empty row; skip it.
    if (line.trim() === '|' && i === lines.length - 1) continue;
    rows.push(rowToInline(line, width));
  }
  return { block: { type: 'table', align, header, rows }, end };
}

export function parseMarkdown(source: string): MarkdownBlock[] {
  const lines = (source ?? '').replace(/\r\n?/g, '\n').split('\n');
  const builder = new BlockBuilder();

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index] ?? '';

    const fence = matchFenceOpen(line);
    if (fence) {
      const { block, end } = consumeFence(lines, index, fence);
      builder.addBlock(block);
      index = end;
      continue;
    }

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

    const table = consumeTable(lines, index);
    if (table) {
      builder.addBlock(table.block);
      index = table.end;
      continue;
    }

    if (/^\s{2,}\S/.test(line) && builder.continueListItem(line.trim())) {
      continue;
    }

    builder.addParagraphLine(parseInline(line.trim()));
  }

  return builder.finish();
}
