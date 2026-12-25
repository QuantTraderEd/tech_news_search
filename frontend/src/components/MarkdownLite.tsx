import { Fragment, memo, useMemo, type ReactNode } from 'react';

import { parseMarkdown, type InlineToken, type MarkdownBlock, type TableAlign } from '../utils/markdown';

export interface MarkdownLiteProps {
  text: string;
  /** Number of available references; citations outside 1..refCount render as plain text. */
  refCount: number;
  /**
   * F1-1: exact set of citable numbers (a follow-up turn's documents). When given, only these become badges and
   * `refCount` is ignored; without it every number in 1..refCount is citable (unchanged behaviour).
   */
  citable?: ReadonlySet<number>;
  onCite?: (index: number) => void;
  /** Tooltip text per citation index (e.g. reference title). */
  citeTitle?: (index: number) => string | undefined;
  /** Append a blinking caret (live streaming). */
  streaming?: boolean;
}

function renderInline(
  tokens: InlineToken[],
  ctx: Pick<MarkdownLiteProps, 'refCount' | 'citable' | 'onCite' | 'citeTitle'>,
  keyPrefix: string,
): ReactNode[] {
  return tokens.map((token, i) => {
    const key = `${keyPrefix}-${i}`;
    switch (token.type) {
      case 'text':
        return <Fragment key={key}>{token.text}</Fragment>;
      case 'bold':
        return (
          <strong key={key} className="font-semibold text-slate-900">
            {renderInline(token.children, ctx, key)}
          </strong>
        );
      case 'em':
        return (
          <em key={key} className="italic">
            {renderInline(token.children, ctx, key)}
          </em>
        );
      case 'br':
        return <br key={key} />;
      case 'code':
        return (
          <code key={key} className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[0.85em] text-slate-800">
            {token.text}
          </code>
        );
      case 'cite': {
        const valid = token.indices.filter((n) => (ctx.citable ? ctx.citable.has(n) : n >= 1 && n <= ctx.refCount));
        if (valid.length === 0) return <Fragment key={key}>{token.raw}</Fragment>;
        return (
          <span key={key} className="mx-0.5 inline-flex gap-0.5 align-baseline">
            {valid.map((n) => (
              <button
                key={n}
                type="button"
                className="cite-badge"
                onClick={() => ctx.onCite?.(n)}
                title={ctx.citeTitle?.(n) ?? `근거 문서 [${n}]로 이동`}
                aria-label={`근거 문서 ${n}번으로 이동`}
              >
                {n}
              </button>
            ))}
          </span>
        );
      }
    }
  });
}

const ALIGN_CLASS: Record<'left' | 'center' | 'right', string> = {
  left: 'text-left',
  center: 'text-center',
  right: 'text-right tabular-nums',
};

const alignClass = (align: TableAlign | undefined): string => ALIGN_CLASS[align ?? 'left'];

/** Restrict a fence info word to safe class-name characters (`c++`, `objective-c`, `c#`, `x.y`). */
const languageClass = (language: string): string | undefined => {
  const safe = language.replace(/[^\w+#.-]/g, '');
  return safe ? `language-${safe}` : undefined;
};

function renderBlock(block: MarkdownBlock, index: number, ctx: Pick<MarkdownLiteProps, 'refCount' | 'citable' | 'onCite' | 'citeTitle'>) {
  const key = `b${index}`;
  switch (block.type) {
    case 'heading': {
      const content = renderInline(block.inline, ctx, key);
      if (block.level <= 2) {
        return (
          <h3 key={key} className="mt-5 mb-2 text-lg font-bold text-slate-900 first:mt-0">
            {content}
          </h3>
        );
      }
      return (
        <h4 key={key} className="mt-4 mb-1.5 flex items-center gap-2 text-[15px] font-bold text-slate-900 first:mt-0">
          <span className="h-4 w-1 rounded-full bg-indigo-500" aria-hidden />
          {/* One flex item: a <br> placed directly in the flex container would not break the line. */}
          <span className="min-w-0">{content}</span>
        </h4>
      );
    }
    case 'paragraph':
      return (
        <p key={key} className="my-2 leading-7 text-slate-700">
          {block.lines.map((line, i) => (
            <Fragment key={i}>
              {/* A line that already ends with <br> must not break twice. */}
              {i > 0 && block.lines[i - 1]?.at(-1)?.type !== 'br' && <br />}
              {renderInline(line, ctx, `${key}-${i}`)}
            </Fragment>
          ))}
        </p>
      );
    case 'list': {
      let ordinal = block.start - 1;
      return (
        <ul key={key} className="my-2 space-y-1.5">
          {block.items.map((item, i) => {
            if (item.depth === 0) ordinal += 1;
            const marker = block.ordered && item.depth === 0 ? `${ordinal}.` : item.depth === 0 ? '•' : '◦';
            return (
              <li key={i} className={`flex gap-2 leading-7 text-slate-700 ${item.depth > 0 ? 'ml-6' : ''}`}>
                <span
                  className={`shrink-0 select-none ${block.ordered && item.depth === 0 ? 'min-w-5 font-semibold text-indigo-600' : 'text-indigo-400'}`}
                  aria-hidden
                >
                  {marker}
                </span>
                <span className="min-w-0">{renderInline(item.inline, ctx, `${key}-${i}`)}</span>
              </li>
            );
          })}
        </ul>
      );
    }
    case 'quote':
      return (
        <blockquote key={key} className="my-3 border-l-4 border-indigo-200 bg-indigo-50/50 py-1.5 pl-3 text-slate-600">
          {block.lines.map((line, i) => (
            <p key={i} className="leading-7">
              {renderInline(line, ctx, `${key}-${i}`)}
            </p>
          ))}
        </blockquote>
      );
    case 'hr':
      return <hr key={key} className="my-4 border-slate-200" />;
    case 'table':
      return (
        <div key={key} className="md-table-wrap my-3 overflow-x-auto rounded-xl border border-slate-200 bg-white">
          <table className="md-table min-w-full border-collapse text-sm">
            <thead className="bg-slate-50">
              <tr>
                {block.header.map((cell, c) => (
                  <th
                    key={c}
                    scope="col"
                    className={`border-b border-slate-200 px-3 py-2 font-semibold whitespace-nowrap text-slate-900 ${alignClass(block.align[c])}`}
                  >
                    {renderInline(cell, ctx, `${key}-h${c}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {block.rows.map((row, r) => (
                <tr key={r} className="even:bg-slate-50/60">
                  {row.map((cell, c) => (
                    <td key={c} className={`px-3 py-2 align-top leading-6 text-slate-700 ${alignClass(block.align[c])}`}>
                      {renderInline(cell, ctx, `${key}-${r}-${c}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    case 'code_block':
      return (
        <div
          key={key}
          className="md-code my-3 overflow-hidden rounded-xl border border-slate-800 bg-slate-900"
          data-closed={block.closed ? undefined : 'false'}
        >
          {block.language && (
            <div className="border-b border-slate-700/70 px-4 py-1.5 font-mono text-[11px] tracking-wide text-slate-400 select-none">
              {block.language}
            </div>
          )}
          <pre className="overflow-x-auto px-4 py-3 text-[13px] leading-6 text-slate-100">
            <code className={`font-mono ${languageClass(block.language) ?? ''}`.trim()}>{block.code}</code>
          </pre>
        </div>
      );
  }
}

/** Safe Markdown-subset renderer (React elements only) with clickable `[n]` citation badges. */
function MarkdownLiteImpl({ text, refCount, citable, onCite, citeTitle, streaming = false }: MarkdownLiteProps) {
  const blocks = useMemo(() => parseMarkdown(text), [text]);
  const ctx = { refCount, citable, onCite, citeTitle };
  return (
    <div className="rag-report text-[15px]">
      {blocks.map((block, i) => renderBlock(block, i, ctx))}
      {streaming && <span className="stream-caret" aria-hidden />}
    </div>
  );
}

export const MarkdownLite = memo(MarkdownLiteImpl);
export default MarkdownLite;
