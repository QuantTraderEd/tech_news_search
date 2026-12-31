/**
 * F1-4: AI analysis → standalone Markdown document with a `## 참고 출처` section (copy / .md download).
 *
 * Pure functions only (no DOM). Citation numbers are written exactly as on screen: F1-1 keeps a number pointing at
 * the same document for the whole conversation, so a merged conversation needs no renumbering. Only the documents an
 * answer validly cites (the screen's rule, `turnCitedOrder`) are listed, in ascending number order.
 */

import type { RagSession, RagTurn } from '../hooks/useRagStream';
import { SOURCE_TYPES, type RagAskRequest, type RagReference } from '../types/search';
import { formatDateTime, shortChannelLabel, truncate } from './format';
import { comparisonGroupLabel, isTurnRunning, turnCitedOrder, type RagIncompleteReason } from './rag';
import { NEWS_MEDIA_OPTIONS, SOURCE_TYPE_META } from './sources';
import { safeExternalUrl } from './url';

/** Longest reference title written to the sources list (characters). */
const MAX_TITLE_CHARS = 200;
/** Question part of the file name (UTF-8 bytes; Hangul is 3 bytes per character). */
const MAX_FILENAME_QUESTION_BYTES = 90;

// ---------------------------------------------------------------------------------------------
// Inline text and block helpers
// ---------------------------------------------------------------------------------------------

const INTRAWORD_RE = /[\p{L}\p{N}]/u;

/**
 * Plain text → one line of literal Markdown text: line breaks / runs of whitespace fold into one space, and
 * characters that start inline syntax are backslash-escaped (`[ ]` links, `* _ ~` emphasis with `_` only at word
 * edges, `` ` `` code, `< >` HTML / autolinks, `|` tables, `#` headings and Obsidian tags, `$` Obsidian math, `&`
 * only before an entity).
 */
export function escapeMarkdownInline(text: string): string {
  return (
    text
      .replace(/\s+/g, ' ')
      .trim()
      .replace(/[\\`*[\]<>|#~$]/g, '\\$&')
      // `_` between two letters / digits (`The_AI_Investor`, `260209_Global`) cannot open or close emphasis.
      .replace(/_/g, (_m, at: number, all: string) =>
        INTRAWORD_RE.test(all[at - 1] ?? '') && INTRAWORD_RE.test(all[at + 1] ?? '') ? '_' : '\\_',
      )
      .replace(/&(?=#?[A-Za-z0-9]+;)/g, '\\&')
  );
}

const FENCE_OPEN_RE = /^( {0,3})(`{3,}|~{3,})(.*)$/;
const FENCE_CLOSE_RE = /^ {0,3}(`{3,}|~{3,})[ \t]*$/;

/** Walk the lines of `markdown`, reporting for each line whether it is inside (or delimits) a fenced code block. */
function scanFences(markdown: string, onLine: (line: string, inFence: boolean) => void): { indent: string; fence: string } | null {
  let open: { indent: string; fence: string } | null = null;
  for (const line of markdown.split('\n')) {
    if (open) {
      const close = FENCE_CLOSE_RE.exec(line);
      if (close && close[1]![0] === open.fence[0] && close[1]!.length >= open.fence.length) open = null;
      onLine(line, true);
      continue;
    }
    const start = FENCE_OPEN_RE.exec(line);
    // A backtick fence's info string may not contain a backtick (CommonMark), otherwise it is inline code.
    if (start && !(start[2]![0] === '`' && start[3]!.includes('`'))) {
      open = { indent: start[1]!, fence: start[2]! };
      onLine(line, true);
      continue;
    }
    onLine(line, false);
  }
  return open;
}

/**
 * Close a fenced code block left open (an answer cut off mid-code) with the opener's indentation, character and
 * length, so whatever follows (the sources section, the next turn) is not swallowed into the code block.
 */
export function closeOpenFences(markdown: string): { text: string; closed: boolean } {
  const open = scanFences(markdown, () => {});
  if (!open) return { text: markdown, closed: false };
  return { text: `${markdown.replace(/\n*$/, '')}\n${open.indent}${open.fence}`, closed: true };
}

const ATX_HEADING_RE = /^( {0,3})(#{1,6})(?=[ \t]|$)/;

/** Push ATX headings outside code down so the shallowest one is at least `minLevel` (capped at h6). */
export function shiftHeadings(markdown: string, minLevel: number): string {
  let shallowest = 7;
  scanFences(markdown, (line, inFence) => {
    const m = inFence ? null : ATX_HEADING_RE.exec(line);
    if (m) shallowest = Math.min(shallowest, m[2]!.length);
  });
  const shift = shallowest <= 6 ? Math.max(0, minLevel - shallowest) : 0;
  if (shift === 0) return markdown;
  const out: string[] = [];
  scanFences(markdown, (line, inFence) => {
    const m = inFence ? null : ATX_HEADING_RE.exec(line);
    out.push(m ? `${m[1]}${'#'.repeat(Math.min(6, m[2]!.length + shift))}${line.slice(m[0].length)}` : line);
  });
  return out.join('\n');
}

/** Answer text ready to sit inside a larger document: LF line endings, no trailing blank lines, fences closed. */
function prepareAnswer(answer: string, minHeadingLevel: number): string {
  const normalized = answer
    .replace(/\r\n?/g, '\n')
    .replace(/^(?:[ \t]*\n)+/, '')
    .replace(/\s+$/, '');
  return closeOpenFences(shiftHeadings(normalized, minHeadingLevel)).text;
}

// ---------------------------------------------------------------------------------------------
// Header pieces
// ---------------------------------------------------------------------------------------------

function kstDateTime(epochMs: number): string {
  return formatDateTime(new Date(epochMs).toISOString());
}

/** KST calendar date of a reference (published_at carries the time; published_date is the news date). */
function referenceDate(ref: RagReference): string {
  const value = ref.published_at || ref.published_date;
  return value ? formatDateTime(value).slice(0, 10) : '';
}

/** One sources line: `- [n] [source] title (YYYY-MM-DD) - <url>`. */
export function formatReferenceLine(ref: RagReference): string {
  const label = escapeMarkdownInline(shortChannelLabel(ref.source_label || '') || ref.source || '');
  const title = escapeMarkdownInline(truncate(ref.title.replace(/\s+/g, ' ').trim(), MAX_TITLE_CHARS)) || '(제목 없음)';
  const date = referenceDate(ref);
  // URL.href is percent-encoded, so it never holds spaces or < >; the <…> autolink keeps ( ) and _ inside the link.
  const url = safeExternalUrl(ref.url);
  return `- [${ref.ref_index}] [${label}] ${title}${date ? ` (${date})` : ''} - ${url ? `<${url}>` : '원문 URL 없음'}`;
}

function csvValues(value: string | undefined): string[] {
  if (!value || value === 'all') return [];
  return value
    .split(',')
    .map((v) => v.trim())
    .filter(Boolean);
}

/** The filters a conversation ran with (its `baseRequest`, not the current screen), in one short line. */
export function describeRagFilters(request: RagAskRequest): string {
  const list = (values: string[]) => values.map(escapeMarkdownInline).join(', ');
  // One type, or several joined (`twitter,telegram`, F2-6); without a known type it reads as 전체.
  const wanted = (request.source_type ?? '').split(',').map((part) => part.trim().toLowerCase());
  const types = SOURCE_TYPES.filter((type) => wanted.includes(type));
  const scope = types.map((type) => SOURCE_TYPE_META[type].shortLabel).join(' + ') || SOURCE_TYPE_META.all.shortLabel;
  const parts = [`출처 ${scope}`];
  const media = csvValues(request.media).map((code) => NEWS_MEDIA_OPTIONS.find((m) => m.source === code)?.label ?? code);
  if (media.length) parts.push(`매체 ${list(media)}`);
  const users = csvValues(request.twitter_user).map((u) => (u.startsWith('@') ? u : `@${u}`));
  if (users.length) parts.push(`X 계정 ${list(users)}`);
  const channels = csvValues(request.telegram_channel);
  if (channels.length) parts.push(`텔레그램 채널 ${list(channels)}`);
  const categories = csvValues(request.category);
  if (categories.length) parts.push(`분류 ${list(categories)}`);
  // Dates are ISO (YYYY-MM-DD) from the URL state; anything else is escaped like other values.
  const from = escapeMarkdownInline(request.date_from || '');
  const to = escapeMarkdownInline(request.date_to || '');
  parts.push(`기간 ${from || to ? `${from}${from ? ' ' : ''}~${to ? ` ${to}` : ''}` : '전체'}`);
  if (request.has_summary) parts.push('AI 요약 있는 글만');
  return parts.join(' · ');
}

/** `- 비교: …` header line naming the compared sides (empty unless the first turn was answered as a comparison). */
function comparisonHeader(session: RagSession): string[] {
  const comparison = session.turns[0]!.comparison;
  if (!comparison?.applied) return [];
  const sides = comparison.groups.filter((group) => group.key !== 'joint');
  return [`- 비교: ${sides.map((group) => `${comparisonGroupLabel(group)} ${escapeMarkdownInline(group.name)}`).join(' · ')}`];
}

const INCOMPLETE_TEXT: Record<RagIncompleteReason, (finishReason: string | null) => string> = {
  max_tokens: () => '출력 길이 제한에 도달해 답변이 중간에 끊겼습니다.',
  model_stopped: (reason) => `모델이 답변 생성을 중단했습니다${reason ? ` (사유: ${reason})` : ''}. 내용이 완결되지 않았을 수 있습니다.`,
  disconnected: () => '서버 연결이 도중에 끊겨 답변이 완결되지 않았을 수 있습니다.',
};

/** `> ⚠️ …` line for an answer that did not finish normally (null = finished). */
function incompleteNote(turn: RagTurn): string | null {
  let text: string | null = null;
  if (turn.status === 'aborted') text = '사용자가 생성을 중지했습니다. 중지 전까지 생성된 내용만 담겨 있습니다.';
  else if (turn.status === 'error') text = `오류로 중단되었습니다${turn.error ? ` (${turn.error.replace(/\s+/g, ' ').trim()})` : ''}.`;
  else if (turn.incomplete) text = INCOMPLETE_TEXT[turn.incomplete](turn.finishReason);
  return text === null ? null : `> ⚠️ 미완결 답변: ${escapeMarkdownInline(text)}`;
}

/** Turn heading number as on screen: done turns before this one + 1 (an aborted / failed turn does not count). */
function conversationTurnNumber(session: RagSession, index: number): number {
  return session.turns.slice(0, index).filter((t) => t.status === 'done').length + 1;
}

/** Valid citations of a turn, ascending, mapped to its documents (falls back to the conversation's table). */
function citedReferences(session: RagSession, turns: readonly RagTurn[]): RagReference[] {
  const byIndex = new Map<number, RagReference>();
  for (const turn of turns) {
    const isFirst = session.turns.indexOf(turn) === 0;
    for (const n of turnCitedOrder(turn, isFirst)) {
      if (byIndex.has(n)) continue;
      const ref = turn.references.find((r) => r.ref_index === n) ?? session.references[n];
      if (ref) byIndex.set(n, ref);
    }
  }
  return [...byIndex.values()].sort((a, b) => a.ref_index - b.ref_index);
}

function sourcesSection(refs: readonly RagReference[], emptyText: string): string[] {
  return ['## 참고 출처', '', ...(refs.length ? refs.map(formatReferenceLine) : [emptyText])];
}

/** Join lines into the final text with exactly one trailing newline (blank lines inside answers are kept). */
function finish(lines: readonly string[]): string {
  return `${lines.join('\n').replace(/\s+$/, '')}\n`;
}

// ---------------------------------------------------------------------------------------------
// Documents
// ---------------------------------------------------------------------------------------------

/** One turn as a document: `# question`, short header, answer, `## 참고 출처`. */
export function buildTurnMarkdown(session: RagSession, index: number): string {
  const turn = session.turns[index]!;
  const sources = citedReferences(session, [turn]);
  const header = [`- 분석 시각: ${kstDateTime(turn.startedAt)} (KST)`];
  if (index > 0) {
    header.push(`- 대화: ${escapeMarkdownInline(session.turns[0]!.question)} → 후속 질문 ${conversationTurnNumber(session, index)}`);
  }
  header.push(`- 조건: ${describeRagFilters(session.baseRequest)}`);
  if (index === 0) header.push(...comparisonHeader(session));
  if (turn.model) header.push(`- 모델: ${escapeMarkdownInline(turn.model)}`);
  header.push(`- 인용: 근거 문서 ${turn.references.length}건 중 ${sources.length}건`);
  const note = incompleteNote(turn);
  return finish([
    `# ${escapeMarkdownInline(turn.question)}`,
    '',
    ...header,
    '',
    ...(note ? [note, ''] : []),
    turn.answer.trim() ? prepareAnswer(turn.answer, 2) : '(답변 없음)',
    '',
    ...sourcesSection(sources, '이 답변이 인용한 출처가 없습니다.'),
  ]);
}

/** The whole conversation: every question and answer in order, then one merged `## 참고 출처`. */
export function buildConversationMarkdown(session: RagSession): string {
  const turns = session.turns;
  const sources = citedReferences(session, turns);
  const models = [...new Set(turns.map((t) => t.model).filter((m): m is string => Boolean(m)))];
  const lines = [
    `# AI 분석 대화: ${escapeMarkdownInline(turns[0]!.question)}`,
    '',
    `- 분석 시각: ${kstDateTime(turns[0]!.startedAt)} (KST)`,
    `- 조건: ${describeRagFilters(session.baseRequest)}`,
    ...comparisonHeader(session),
    ...(models.length ? [`- 모델: ${models.map(escapeMarkdownInline).join(', ')}`] : []),
    `- 질문: ${turns.length}개 (첫 질문 + 후속 질문 ${turns.length - 1}개)`,
    '',
  ];
  turns.forEach((turn, index) => {
    const heading = index === 0 ? '질문' : `후속 질문 ${conversationTurnNumber(session, index)}`;
    const note = incompleteNote(turn);
    lines.push(
      `## ${heading}: ${escapeMarkdownInline(turn.question)}`,
      '',
      ...(note ? [note, ''] : []),
      turn.answer.trim() ? prepareAnswer(turn.answer, 3) : '(답변 없음)',
      '',
    );
  });
  lines.push(...sourcesSection(sources, '이 대화의 답변이 인용한 출처가 없습니다.'));
  return finish(lines);
}

/** A turn can be exported once it stopped running and has some answer text. */
export function canExportTurn(turn: RagTurn): boolean {
  return !isTurnRunning(turn) && turn.answer.trim() !== '';
}

/** The conversation export is offered for 2+ turns, none running, and at least one answer. */
export function canExportConversation(session: RagSession): boolean {
  return session.turns.length >= 2 && !session.turns.some(isTurnRunning) && session.turns.some((t) => t.answer.trim() !== '');
}

// ---------------------------------------------------------------------------------------------
// File name
// ---------------------------------------------------------------------------------------------

function truncateUtf8(text: string, maxBytes: number): string {
  const encoder = new TextEncoder();
  let bytes = 0;
  let out = '';
  for (const ch of text) {
    bytes += encoder.encode(ch).length;
    if (bytes > maxBytes) break;
    out += ch;
  }
  return out;
}

/**
 * `AI분석_<KST date>_<question>[_<suffix>].md`. Only letters, digits and `-` survive (no `\ / : * ? " < > |`,
 * control characters, emoji or dots), runs become one `_`, and the question part is cut at 90 UTF-8 bytes on a
 * character boundary.
 */
export function ragExportFilename(question: string, startedAt: number, suffix = ''): string {
  const cleaned = question
    .normalize('NFC')
    .replace(/[^\p{L}\p{N}-]+/gu, '_')
    .replace(/^_+|_+$/g, '');
  const part = truncateUtf8(cleaned, MAX_FILENAME_QUESTION_BYTES).replace(/_+$/, '') || '질문';
  const date = kstDateTime(startedAt).slice(0, 10);
  return `AI분석_${date}_${part}${suffix ? `_${suffix}` : ''}.md`;
}

/**
 * File name of one turn: the conversation's first question names it, and a follow-up adds `_후속N` (its number on
 * screen), so short follow-ups ("표로 정리해줘") stay recognizable and sort next to the conversation's other files.
 */
export function turnExportFilename(session: RagSession, index: number): string {
  const turn = session.turns[index]!;
  const suffix = index === 0 ? '' : `후속${conversationTurnNumber(session, index)}`;
  return ragExportFilename(session.turns[0]!.question, turn.startedAt, suffix);
}

/** File name of the whole conversation: `…_<first question>_대화.md`. */
export function conversationExportFilename(session: RagSession): string {
  return ragExportFilename(session.turns[0]!.question, session.turns[0]!.startedAt, '대화');
}
