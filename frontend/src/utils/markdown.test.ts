import { describe, expect, it } from 'vitest';

import { extractCitedIndices, parseInline, parseMarkdown, splitTableRow, type InlineToken, type MarkdownBlock } from './markdown';

type TableBlock = Extract<MarkdownBlock, { type: 'table' }>;
type CodeBlock = Extract<MarkdownBlock, { type: 'code_block' }>;

const txt = (text: string): InlineToken[] => [{ type: 'text', text }];

function onlyTable(source: string): TableBlock {
  const blocks = parseMarkdown(source);
  const table = blocks.find((b): b is TableBlock => b.type === 'table');
  if (!table) throw new Error(`no table in: ${JSON.stringify(blocks.map((b) => b.type))}`);
  return table;
}

function onlyCode(source: string): CodeBlock {
  const blocks = parseMarkdown(source);
  const code = blocks.find((b): b is CodeBlock => b.type === 'code_block');
  if (!code) throw new Error(`no code block in: ${JSON.stringify(blocks.map((b) => b.type))}`);
  return code;
}

/** Plain-text view of table cells for compact assertions. */
const cellText = (cell: InlineToken[]): string =>
  cell
    .map((t) => {
      if (t.type === 'text' || t.type === 'code') return t.text;
      if (t.type === 'cite') return t.raw;
      return t.type === 'br' ? '\n' : cellText(t.children);
    })
    .join('');

describe('extractCitedIndices (mirrors backend)', () => {
  it('parses [n] and [n, m] groups in first-seen order, deduped and bounded', () => {
    expect(extractCitedIndices('A [2] B [1, 3] C [2][4] D [13]', 4)).toEqual([2, 1, 3, 4]);
    expect(extractCitedIndices('no citations', 5)).toEqual([]);
    expect(extractCitedIndices('[1]', 0)).toEqual([]);
    expect(extractCitedIndices('[0] [abc] [1,]', 3)).toEqual([]);
  });

  it('keeps only the allowed numbers of a follow-up turn (F1-1, plan N7)', () => {
    expect(extractCitedIndices('[13][2]', 13, new Set([13]))).toEqual([13]);
    expect(extractCitedIndices('A [3][4][13]', 13, new Set([1, 3, 5, 13]))).toEqual([3, 13]);
    expect(extractCitedIndices('[3, 4, 13]', 13, new Set<number>())).toEqual([]);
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

  describe('line-break tags', () => {
    const broken: InlineToken[] = [{ type: 'text', text: 'a' }, { type: 'br' }, { type: 'text', text: 'b' }];

    it.each(['a<br>b', 'a<br/>b', 'a<br />b', 'a<BR>b'])('turns the tag in %s into a br token', (source) => {
      expect(parseInline(source)).toEqual(broken);
    });

    it('keeps the tag literal inside inline code', () => {
      expect(parseInline('`a<br>b`')).toEqual([{ type: 'code', text: 'a<br>b' }]);
    });

    it('breaks the line inside bold and emphasis', () => {
      expect(parseInline('**a<br>b**')).toEqual([{ type: 'bold', children: broken }]);
      expect(parseInline('*a<br>b*')).toEqual([{ type: 'em', children: broken }]);
    });

    it.each(['a<b>c</b>', '<script>x</script>', '<br onclick=x>', '< br>'])('leaves %s as plain text', (source) => {
      expect(parseInline(source)).toEqual(txt(source));
    });
  });

  describe('single-asterisk emphasis', () => {
    it('tokenizes *text* and parses citations and code inside it', () => {
      expect(parseInline('*근거 없음*')).toEqual([{ type: 'em', children: txt('근거 없음') }]);
      expect(parseInline('수치는 *문서에 없음* [3]')).toEqual([
        { type: 'text', text: '수치는 ' },
        { type: 'em', children: txt('문서에 없음') },
        { type: 'text', text: ' ' },
        { type: 'cite', indices: [3], raw: '[3]' },
      ]);
      expect(parseInline('*a [1] `b`*')).toEqual([
        {
          type: 'em',
          children: [
            { type: 'text', text: 'a ' },
            { type: 'cite', indices: [1], raw: '[1]' },
            { type: 'text', text: ' ' },
            { type: 'code', text: 'b' },
          ],
        },
      ]);
      expect(parseInline('*a [1] b*')).toEqual([
        {
          type: 'em',
          children: [
            { type: 'text', text: 'a ' },
            { type: 'cite', indices: [1], raw: '[1]' },
            { type: 'text', text: ' b' },
          ],
        },
      ]);
    });

    it('allows brackets and Korean letters right outside the asterisks', () => {
      expect(parseInline('(*추정치*)')).toEqual([
        { type: 'text', text: '(' },
        { type: 'em', children: txt('추정치') },
        { type: 'text', text: ')' },
      ]);
      expect(parseInline('값은*추정*이다')).toEqual([
        { type: 'text', text: '값은' },
        { type: 'em', children: txt('추정') },
        { type: 'text', text: '이다' },
      ]);
    });

    it.each(['256*256*2', '2 * 3 * 4', 'a*b*c', '매출 10억 달러* (추정)', '*닫히지 않음', '*a *', '*a*b', '*a*1', '5*a*', '* a*'])(
      'leaves %s as plain text',
      (source) => {
        expect(parseInline(source)).toEqual(txt(source));
      },
    );

    it('opens right after a citation', () => {
      expect(parseInline('[1]*x*')).toEqual([
        { type: 'cite', indices: [1], raw: '[1]' },
        { type: 'em', children: txt('x') },
      ]);
    });

    it.each([
      ['a*b [1] *c*', ' '],
      ['a*b [1]* *c*', '* '],
    ])('keeps the citation and emphasis after the rejected asterisk in %s', (source, between) => {
      expect(parseInline(source)).toEqual([
        { type: 'text', text: 'a*b ' },
        { type: 'cite', indices: [1], raw: '[1]' },
        { type: 'text', text: between },
        { type: 'em', children: txt('c') },
      ]);
    });

    it.each(['**a*', '*a**'])('leaves the unbalanced %s as plain text', (source) => {
      expect(parseInline(source)).toEqual(txt(source));
    });

    it.each(['가\\*나\\*', '\\*글*', '*글\\*'])('leaves the backslash-escaped %s as plain text', (source) => {
      expect(parseInline(source)).toEqual(txt(source));
    });

    it('still finds emphasis after an escaped asterisk', () => {
      expect(parseInline('\\*a* *b*')).toEqual([
        { type: 'text', text: '\\*a* ' },
        { type: 'em', children: txt('b') },
      ]);
    });

    it('does not change **bold**', () => {
      expect(parseInline('**굵게**')).toEqual([{ type: 'bold', children: txt('굵게') }]);
      expect(parseInline('**a** *b*')).toEqual([
        { type: 'bold', children: txt('a') },
        { type: 'text', text: ' ' },
        { type: 'em', children: txt('b') },
      ]);
    });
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

describe('splitTableRow', () => {
  it('handles optional outer pipes and escaped pipes', () => {
    expect(splitTableRow('| a | b |')).toEqual(['a', 'b']);
    expect(splitTableRow('a | b')).toEqual(['a', 'b']);
    expect(splitTableRow('| a | b')).toEqual(['a', 'b']);
    expect(splitTableRow('| `a \\| b` | c\\|d |')).toEqual(['`a | b`', 'c|d']);
    expect(splitTableRow('| a | b \\|')).toEqual(['a', 'b |']);
    expect(splitTableRow('| | x |')).toEqual(['', 'x']);
  });
});

describe('parseMarkdown — GFM tables', () => {
  const basic = ['| 구분 | 삼성전자 | SK하이닉스 |', '| --- | --- | --- |', '| HBM 점유율 | 35% | 53% |', '| 영업이익 | 9.2조 | 7.0조 |'].join('\n');

  it('parses a basic table into header + rows', () => {
    const blocks = parseMarkdown(basic);
    expect(blocks).toHaveLength(1);
    const table = onlyTable(basic);
    expect(table.align).toEqual([null, null, null]);
    expect(table.header).toEqual([txt('구분'), txt('삼성전자'), txt('SK하이닉스')]);
    expect(table.rows.map((row) => row.map(cellText))).toEqual([
      ['HBM 점유율', '35%', '53%'],
      ['영업이익', '9.2조', '7.0조'],
    ]);
  });

  it('reads left / center / right / default alignments', () => {
    const table = onlyTable('| a | b | c | d |\n| :--- | :---: | ---: | --- |\n| 1 | 2 | 3 | 4 |');
    expect(table.align).toEqual(['left', 'center', 'right', null]);
    expect(onlyTable('| a | b |\n|:-:|-:|').align).toEqual(['center', 'right']);
  });

  it('accepts rows without leading / trailing pipes', () => {
    const table = onlyTable('구분 | 1Q | 2Q\n--- | :---: | ---:\nDRAM | +5% | +8%\n| NAND | -2% | +1% |');
    expect(table.align).toEqual([null, 'center', 'right']);
    expect(table.header.map(cellText)).toEqual(['구분', '1Q', '2Q']);
    expect(table.rows.map((row) => row.map(cellText))).toEqual([
      ['DRAM', '+5%', '+8%'],
      ['NAND', '-2%', '+1%'],
    ]);
  });

  it('keeps escaped pipes inside a single cell', () => {
    const table = onlyTable('| 식 | 설명 |\n|---|---|\n| `a \\| b` | A 또는 B \\| 둘 다 |');
    expect(table.rows[0]).toEqual([[{ type: 'code', text: 'a | b' }], txt('A 또는 B | 둘 다')]);
  });

  it('pads short rows and truncates long rows to the header width', () => {
    const table = onlyTable('| a | b | c |\n|---|---|---|\n| 1 |\n| 1 | 2 | 3 | 4 | 5 |');
    expect(table.rows.map((row) => row.map(cellText))).toEqual([
      ['1', '', ''],
      ['1', '2', '3'],
    ]);
    expect(table.rows[0]?.[1]).toEqual([]);
  });

  it('normalizes a delimiter row whose cell count differs from the header', () => {
    expect(onlyTable('| a | b | c |\n|:---:|---:|\n| 1 | 2 | 3 |').align).toEqual(['center', 'right', null]);
    expect(onlyTable('| a |\n|---|:-:|---:|').align).toEqual([null]);
  });

  it('parses bold, inline code, and citations inside cells', () => {
    const table = onlyTable('| 항목 | 내용 |\n|---|---|\n| **HBM3E** | `CoWoS-L` 증설 [1, 2] |');
    expect(table.rows[0]).toEqual([
      [{ type: 'bold', children: txt('HBM3E') }],
      [
        { type: 'code', text: 'CoWoS-L' },
        { type: 'text', text: ' 증설 ' },
        { type: 'cite', indices: [1, 2], raw: '[1, 2]' },
      ],
    ]);
  });

  it('splits a cell into lines on <br> and keeps its citations', () => {
    const table = onlyTable('| 항목 | 내용 |\n|---|---|\n| 수율 | - 1c D램: 50~60% [3]<br>- 최종 수율은 더 낮음 [10] |');
    expect(table.rows[0]?.[1]).toEqual([
      { type: 'text', text: '- 1c D램: 50~60% ' },
      { type: 'cite', indices: [3], raw: '[3]' },
      { type: 'br' },
      { type: 'text', text: '- 최종 수율은 더 낮음 ' },
      { type: 'cite', indices: [10], raw: '[10]' },
    ]);
  });

  it('does not treat a pipe line without a delimiter row as a table', () => {
    expect(parseMarkdown('A | B 비교\n다음 줄').map((b) => b.type)).toEqual(['paragraph']);
    expect(parseMarkdown('| a | b |\n| c | d |').map((b) => b.type)).toEqual(['paragraph']);
    // Headings and list items win over a following delimiter-looking line.
    expect(parseMarkdown('# A | B\n|---|---|').map((b) => b.type)[0]).toBe('heading');
  });

  it('closes the surrounding paragraph and transitions to headings / lists / paragraphs', () => {
    const source = [
      '### 가격 비교',
      '아래는 비교표입니다 [1]',
      '| 구분 | 값 |',
      '|---|---|',
      '| DRAM | 10 |',
      '',
      '- 시사점 [2]',
      '| x | y |',
      '|---|---|',
      '| 1 | 2 |',
      '결론 문단',
      '## 다음',
    ].join('\n');
    const blocks = parseMarkdown(source);
    expect(blocks.map((b) => b.type)).toEqual(['heading', 'paragraph', 'table', 'list', 'table', 'paragraph', 'heading']);
    const table = blocks[4] as TableBlock;
    expect(table.rows).toHaveLength(1); // pipe-less "결론 문단" ends the table
  });

  it('ends the table on a blank line, heading, quote, or fence', () => {
    const head = '| a | b |\n|---|---|\n| 1 | 2 |\n';
    expect(parseMarkdown(`${head}\n| 3 | 4 |`).map((b) => b.type)).toEqual(['table', 'paragraph']);
    expect(parseMarkdown(`${head}## 제목 | x`).map((b) => b.type)).toEqual(['table', 'heading']);
    expect(parseMarkdown(`${head}> 인용 | x`).map((b) => b.type)).toEqual(['table', 'quote']);
    expect(parseMarkdown(`${head}\`\`\`\ncode | x\n\`\`\``).map((b) => b.type)).toEqual(['table', 'code_block']);
  });

  describe('streaming (incremental prefixes)', () => {
    it('renders a lone header line as a paragraph until the delimiter row starts', () => {
      expect(parseMarkdown('| 구분 | 삼성').map((b) => b.type)).toEqual(['paragraph']);
      expect(parseMarkdown('| 구분 | 삼성 |').map((b) => b.type)).toEqual(['paragraph']);
      expect(parseMarkdown('| 구분 | 삼성 |\n').map((b) => b.type)).toEqual(['paragraph']);
    });

    it('switches to a header-only table while the delimiter row is still being typed', () => {
      for (const partial of ['|', '| -', '| --- | :', '|---|:-', '| --- | :---: |']) {
        const table = onlyTable(`앞 문단\n| 구분 | 삼성 | 하이닉스 |\n${partial}`);
        expect(table.header.map(cellText)).toEqual(['구분', '삼성', '하이닉스']);
        expect(table.rows).toEqual([]);
        expect(table.align).toHaveLength(3);
      }
      expect(onlyTable('| a | b | c |\n| :-: | --').align).toEqual(['center', null, null]);
      // A partial delimiter row is only accepted as the very last line.
      expect(parseMarkdown('| a | b |\n| :\n다음').map((b) => b.type)).toEqual(['paragraph']);
    });

    it('renders an in-progress last row without losing content', () => {
      const head = '| 구분 | Q1 | Q2 |\n|---|---|---|\n| DRAM | 1 | 2 |\n';
      expect(onlyTable(`${head}| NAND | 3`).rows.map((row) => row.map(cellText))).toEqual([
        ['DRAM', '1', '2'],
        ['NAND', '3', ''],
      ]);
      expect(onlyTable(`${head}| NAND | 3 | **4`).rows[1]?.map(cellText)).toEqual(['NAND', '3', '**4']);
      // A row that has only just begun (`|`) is skipped instead of flashing an empty row.
      expect(onlyTable(`${head}|`).rows).toHaveLength(1);
    });

    it('converges to the final table for every streamed prefix', () => {
      const full = '### 표\n| a | b |\n| :-- | --: |\n| 1 | 2 [1] |\n| 3 | 4 |\n\n끝';
      for (let n = 0; n <= full.length; n += 1) {
        expect(() => parseMarkdown(full.slice(0, n))).not.toThrow();
      }
      const blocks = parseMarkdown(full);
      expect(blocks.map((b) => b.type)).toEqual(['heading', 'table', 'paragraph']);
      expect((blocks[1] as TableBlock).align).toEqual(['left', 'right']);
    });
  });
});

describe('parseMarkdown — fenced code blocks', () => {
  it('parses fences with and without a language', () => {
    expect(onlyCode('```python\nprint("hi")\n```')).toEqual({ type: 'code_block', language: 'python', code: 'print("hi")', closed: true });
    expect(onlyCode('```\nplain\n```')).toMatchObject({ language: '', code: 'plain', closed: true });
    expect(onlyCode('~~~json\n{"a": 1}\n~~~')).toMatchObject({ language: 'json', code: '{"a": 1}', closed: true });
    expect(onlyCode('``` ts title="x.ts"\nconst a = 1;\n```').language).toBe('ts');
  });

  it('keeps markdown syntax, blank lines, and indentation literal inside the block', () => {
    const code = ['# not a heading', '- not a list', '| a | b |', '|---|---|', '**not bold** [1] `x`', '', '    indented();', '\tTabbed', '> quote'].join(
      '\n',
    );
    const blocks = parseMarkdown(`앞 문단\n\`\`\`md\n${code}\n\`\`\`\n뒤 문단 [1]`);
    expect(blocks.map((b) => b.type)).toEqual(['paragraph', 'code_block', 'paragraph']);
    expect((blocks[1] as CodeBlock).code).toBe(code);
  });

  it('keeps <br> and *x* literal inside the block', () => {
    expect(onlyCode('```\na<br>b\n*x*\n```').code).toBe('a<br>b\n*x*');
  });

  it('requires a closing fence of the same char and at least the same length', () => {
    expect(onlyCode('````\n```\ninner\n```\n````').code).toBe('```\ninner\n```');
    expect(onlyCode('~~~\n```\n~~~').code).toBe('```');
    expect(parseMarkdown('```\na\n```  \n뒤').map((b) => b.type)).toEqual(['code_block', 'paragraph']);
  });

  it('strips the opening fence indentation (fence under a list item)', () => {
    const blocks = parseMarkdown('- 예시:\n  ```sh\n  ls -al\n    nested\n  ```\n- 다음');
    expect(blocks.map((b) => b.type)).toEqual(['list', 'code_block', 'list']);
    expect((blocks[1] as CodeBlock).code).toBe('ls -al\n  nested');
  });

  it('renders an unclosed fence (streaming) as an open block to the end', () => {
    expect(onlyCode('설명\n```python\ndef f():\n    return 1')).toEqual({
      type: 'code_block',
      language: 'python',
      code: 'def f():\n    return 1',
      closed: false,
    });
    expect(onlyCode('```python\nx = 1\n')).toMatchObject({ code: 'x = 1', closed: false });
    expect(onlyCode('```')).toMatchObject({ language: '', code: '', closed: false });
    expect(onlyCode('```py\nx\n``').code).toBe('x\n``');
    expect(parseMarkdown('```\n# a\n\n- b').map((b) => b.type)).toEqual(['code_block']);
  });

  it('supports empty code blocks', () => {
    expect(onlyCode('```\n```')).toEqual({ type: 'code_block', language: '', code: '', closed: true });
    expect(onlyCode('```js\n\n```')).toMatchObject({ code: '', closed: true });
  });

  it('does not open a fence when the backtick info string contains a backtick', () => {
    expect(parseMarkdown('```js``` text').map((b) => b.type)).toEqual(['paragraph']);
  });
});

describe('parseMarkdown — XSS safety', () => {
  const payloads = ['<script>alert(1)</script>', '<img src=x onerror=alert(1)>', '<a href="javascript:alert(1)">x</a>'];

  it('keeps HTML in table cells as plain text tokens', () => {
    for (const payload of payloads) {
      const table = onlyTable(`| h |\n|---|\n| ${payload} |`);
      expect(table.rows[0]).toEqual([txt(payload)]);
    }
    expect(onlyTable('| <b>head</b> |\n|---|').header).toEqual([txt('<b>head</b>')]);
  });

  it('keeps HTML in code blocks as a raw string', () => {
    const code = payloads.join('\n');
    expect(onlyCode(`\`\`\`html\n${code}\n\`\`\``).code).toBe(code);
  });
});
