import { memo, useMemo } from 'react';

import { splitHighlightSegments } from '../utils/highlight';

export interface HighlightTextProps {
  text: string | null | undefined;
  terms: ReadonlyArray<string>;
  className?: string;
  markClassName?: string;
}

/**
 * XSS-safe search-term highlighter.
 *
 * The text is split into plain / matched segments with an escaped-term regex and rendered as React
 * text nodes inside `<span>` / `<mark>` — no `dangerouslySetInnerHTML`, so markup in backend data
 * (e.g. `<script>`) is always displayed literally.
 */
function HighlightTextImpl({ text, terms, className, markClassName }: HighlightTextProps) {
  const segments = useMemo(() => splitHighlightSegments(text, terms), [text, terms]);
  if (segments.length === 0) return null;
  return (
    <span className={className}>
      {segments.map((segment, index) =>
        segment.match ? (
          <mark key={index} className={markClassName ?? 'search-hit'}>
            {segment.text}
          </mark>
        ) : (
          <span key={index}>{segment.text}</span>
        ),
      )}
    </span>
  );
}

export const HighlightText = memo(HighlightTextImpl);
export default HighlightText;
