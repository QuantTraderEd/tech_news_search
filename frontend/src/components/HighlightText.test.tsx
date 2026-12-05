import { render } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { escapeRegExp, normalizeHighlightTerms, splitHighlightSegments, termsFromQuery } from '../utils/highlight';
import { HighlightText } from './HighlightText';

const joined = (segments: Array<{ text: string }>) => segments.map((s) => s.text).join('');

describe('splitHighlightSegments', () => {
  it('splits text into plain / matched segments case-insensitively', () => {
    const segments = splitHighlightSegments('NVIDIA와 nvidia, 엔비디아 HBM', ['nvidia', '엔비디아']);
    expect(segments).toEqual([
      { text: 'NVIDIA', match: true },
      { text: '와 ', match: false },
      { text: 'nvidia', match: true },
      { text: ', ', match: false },
      { text: '엔비디아', match: true },
      { text: ' HBM', match: false },
    ]);
  });

  it('always reproduces the original text exactly', () => {
    const text = 'SK하이닉스 HBM3E 12단 · TSMC CoWoS-L 증설 (2026-11-01) [1]';
    const segments = splitHighlightSegments(text, ['HBM', 'CoWoS', '하이닉스', '[1]']);
    expect(joined(segments)).toBe(text);
  });

  it('prefers the longest overlapping term', () => {
    const segments = splitHighlightSegments('HBM3E와 HBM', ['HBM', 'HBM3E']);
    expect(segments.filter((s) => s.match).map((s) => s.text)).toEqual(['HBM3E', 'HBM']);
  });

  it('treats regex metacharacters literally', () => {
    const special = ['C++', '(주)', '$LITE', 'a.b', '[1]', '\\d+', '^', '|', '*', '?', '/x/', '-'];
    for (const term of special) {
      expect(() => splitHighlightSegments(`x ${term} y`, [term])).not.toThrow();
      const matches = splitHighlightSegments(`x ${term} y`, [term]).filter((s) => s.match);
      expect(matches.map((s) => s.text)).toEqual([term]);
    }
    // `a.b` must not match `axb`, `\d+` must not match digits.
    expect(splitHighlightSegments('axb a.b', ['a.b']).filter((s) => s.match).map((s) => s.text)).toEqual(['a.b']);
    expect(splitHighlightSegments('123 \\d+', ['\\d+']).filter((s) => s.match).map((s) => s.text)).toEqual(['\\d+']);
  });

  it('handles empty input, empty / whitespace / duplicate terms', () => {
    expect(splitHighlightSegments('', ['a'])).toEqual([]);
    expect(splitHighlightSegments(null, ['a'])).toEqual([]);
    expect(splitHighlightSegments('plain text', [])).toEqual([{ text: 'plain text', match: false }]);
    expect(splitHighlightSegments('plain text', ['', '   ', null, undefined])).toEqual([{ text: 'plain text', match: false }]);
    expect(normalizeHighlightTerms(['HBM', 'hbm', ' HBM ', 'DRAM'])).toEqual(['DRAM', 'HBM']);
  });

  it('merges adjacent matches into one segment', () => {
    expect(splitHighlightSegments('HBMHBM!', ['HBM'])).toEqual([
      { text: 'HBMHBM', match: true },
      { text: '!', match: false },
    ]);
  });

  it('escapeRegExp produces a literal pattern', () => {
    const raw = '.*+?^${}()|[]\\/-';
    expect(new RegExp(escapeRegExp(raw)).test(raw)).toBe(true);
  });

  it('termsFromQuery splits whitespace and strips quotes', () => {
    expect(termsFromQuery('  "엔비디아"  HBM \'TSMC\' ')).toEqual(['엔비디아', 'HBM', 'TSMC']);
    expect(termsFromQuery('')).toEqual([]);
  });
});

describe('<HighlightText />', () => {
  it('wraps matches in <mark> elements', () => {
    const { container } = render(<HighlightText text="삼성전자 HBM 공급, SK하이닉스 HBM 증설" terms={['HBM']} />);
    const marks = container.querySelectorAll('mark');
    expect(marks).toHaveLength(2);
    expect([...marks].map((m) => m.textContent)).toEqual(['HBM', 'HBM']);
    expect(container.textContent).toBe('삼성전자 HBM 공급, SK하이닉스 HBM 증설');
  });

  it('renders HTML-like content as inert text (XSS-safe)', () => {
    const malicious = '<img src=x onerror="alert(1)"><script>alert("xss")</script> HBM <b>bold</b>';
    const { container } = render(<HighlightText text={malicious} terms={['script', 'HBM', '<b>']} />);
    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('b')).toBeNull();
    expect(container.textContent).toBe(malicious);
    expect([...container.querySelectorAll('mark')].map((m) => m.textContent)).toEqual(['script', 'script', 'HBM', '<b>']);
  });

  it('renders nothing for empty text and plain text without terms', () => {
    const { container, rerender } = render(<HighlightText text="" terms={['a']} />);
    expect(container.innerHTML).toBe('');
    rerender(<HighlightText text="no terms" terms={[]} />);
    expect(container.querySelectorAll('mark')).toHaveLength(0);
    expect(container.textContent).toBe('no terms');
  });

  it('applies custom mark class names', () => {
    const { container } = render(<HighlightText text="Original Post HBM" terms={['hbm']} markClassName="search-hit-dark" />);
    expect(container.querySelector('mark')?.className).toBe('search-hit-dark');
  });
});
