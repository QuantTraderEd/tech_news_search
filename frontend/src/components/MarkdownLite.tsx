import { Fragment, memo, useMemo, type ReactNode } from 'react';

import { parseMarkdown, type InlineToken, type MarkdownBlock } from '../utils/markdown';

export interface MarkdownLiteProps {
  text: string;
  /** Number of available references; citations outside 1..refCount render as plain text. */
  refCount: number;
  onCite?: (index: number) => void;
  /** Tooltip text per citation index (e.g. reference title). */
  citeTitle?: (index: number) => string | undefined;
  /** Append a blinking caret (live streaming). */
  streaming?: boolean;
}

function renderInline(
  tokens: InlineToken[],
  ctx: Pick<MarkdownLiteProps, 'refCount' | 'onCite' | 'citeTitle'>,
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
      case 'code':
        return (
          <code key={key} className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[0.85em] text-slate-800">
            {token.text}
          </code>
        );
      case 'cite': {
        const valid = token.indices.filter((n) => n >= 1 && n <= ctx.refCount);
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

function renderBlock(block: MarkdownBlock, index: number, ctx: Pick<MarkdownLiteProps, 'refCount' | 'onCite' | 'citeTitle'>) {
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
          {content}
        </h4>
      );
    }
    case 'paragraph':
      return (
        <p key={key} className="my-2 leading-7 text-slate-700">
          {block.lines.map((line, i) => (
            <Fragment key={i}>
              {i > 0 && <br />}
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
  }
}

/** Safe Markdown-subset renderer (React elements only) with clickable `[n]` citation badges. */
function MarkdownLiteImpl({ text, refCount, onCite, citeTitle, streaming = false }: MarkdownLiteProps) {
  const blocks = useMemo(() => parseMarkdown(text), [text]);
  const ctx = { refCount, onCite, citeTitle };
  return (
    <div className="rag-report text-[15px]">
      {blocks.map((block, i) => renderBlock(block, i, ctx))}
      {streaming && <span className="stream-caret" aria-hidden />}
    </div>
  );
}

export const MarkdownLite = memo(MarkdownLiteImpl);
export default MarkdownLite;
