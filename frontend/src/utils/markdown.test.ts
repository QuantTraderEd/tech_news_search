import { describe, expect, it } from 'vitest';

import { extractCitedIndices, parseInline, parseMarkdown } from './markdown';

describe('extractCitedIndices (mirrors backend)', () => {
  it('parses [n] and [n, m] groups in first-seen order, deduped and bounded', () => {
    expect(extractCitedIndices('A [2] B [1, 3] C [2][4] D [13]', 4)).toEqual([2, 1, 3, 4]);
    expect(extractCitedIndices('no citations', 5)).toEqual([]);
    expect(extractCitedIndices('[1]', 0)).toEqual([]);
    expect(extractCitedIndices('[0] [abc] [1,]', 3)).toEqual([]);
  });
});

describe('parseInline', () => {
  it('tokenizes bold, code, and citations', () => {
    expect(parseInline('**HBM3E** 공급 `CoWoS-L` 확대 [1, 2]')).toEqual([
      { type: 'bold', children: [{ type: 'text', text: 'HBM3E' }] },
      { type: 'text', text: ' 공급 ' },
      { type: 'code', text: 'CoWoS-L' },
      { type: 'text', text: ' 확대 ' },
      { type: 'cite', indices: [1, 2], raw: '[1, 2]' },
    ]);
  });

  it('parses citations inside bold text', () => {
    expect(parseInline('**가격 상승 [3]**')).toEqual([
      {
        type: 'bold',
        children: [
          { type: 'text', text: '가격 상승 ' },
          { type: 'cite', indices: [3], raw: '[3]' },
        ],
      },
    ]);
  });

  it('keeps unclosed markers (mid-stream) as literal text', () => {
    expect(parseInline('**미완성 볼드 [')).toEqual([{ type: 'text', text: '**미완성 볼드 [' }]);
  });

  it('leaves markdown links and HTML as plain text', () => {
    expect(parseInline('<b>x</b> [링크](javascript:alert(1))')).toEqual([{ type: 'text', text: '<b>x</b> [링크](javascript:alert(1))' }]);
  });
});

describe('parseMarkdown', () => {
  it('parses a typical streamed RAG report', () => {
    const report = [
      '### 핵심 추이',
      '- DRAM 계약가 **상승** [1]',
      '- HBM 공급 부족 지속 [2, 3]',
      '  (2026-11-01 기준)',
      '',
      '### 시사점',
      '1. 메모리 업황 개선',
      '2. 장비 투자 확대 [4]',
      '',
      '> 참고 문서가 부족한 영역은 추가 확인 필요',
      '---',
      '결론 문단 첫 줄',
      '둘째 줄 [1]',
    ].join('\n');

    const blocks = parseMarkdown(report);
    expect(blocks.map((b) => b.type)).toEqual(['heading', 'list', 'heading', 'list', 'quote', 'hr', 'paragraph']);

    const firstList = blocks[1];
    expect(firstList?.type).toBe('list');
    if (firstList?.type === 'list') {
      expect(firstList.ordered).toBe(false);
      expect(firstList.items).toHaveLength(2);
      // Wrapped continuation line is merged into the previous item.
      expect(firstList.items[1]?.inline.at(-1)).toEqual({ type: 'text', text: ' (2026-11-01 기준)' });
    }

    const ordered = blocks[3];
    if (ordered?.type === 'list') {
      expect(ordered.ordered).toBe(true);
      expect(ordered.start).toBe(1);
      expect(ordered.items).toHaveLength(2);
    }

    const paragraph = blocks[6];
    if (paragraph?.type === 'paragraph') expect(paragraph.lines).toHaveLength(2);
  });

  it('handles headings levels, nested bullets, CRLF, and empty input', () => {
    expect(parseMarkdown('')).toEqual([]);
    const blocks = parseMarkdown('# 제목\r\n## 부제\r\n- a\r\n  - b\r\n');
    expect(blocks[0]).toMatchObject({ type: 'heading', level: 1 });
    expect(blocks[1]).toMatchObject({ type: 'heading', level: 2 });
    expect(blocks[2]).toMatchObject({ type: 'list', items: [{ depth: 0 }, { depth: 1 }] });
  });

  it('starts a new list when switching between ordered and bullet at depth 0', () => {
    const blocks = parseMarkdown('- a\n1. b');
    expect(blocks.map((b) => (b.type === 'list' ? (b.ordered ? 'ol' : 'ul') : b.type))).toEqual(['ul', 'ol']);
  });
});
