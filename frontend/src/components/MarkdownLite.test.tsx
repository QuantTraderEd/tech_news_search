import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { MarkdownLite } from './MarkdownLite';

const TABLE = [
  '### 메모리 3사 비교',
  '| 구분 | 점유율 | 영업이익 |',
  '| :--- | :---: | ---: |',
  '| **SK하이닉스** | 53% [2] | 7.0조 |',
  '| 삼성전자 | `HBM3E` 35% | 9.2조 [1, 3] |',
  '| 마이크론 | 12% [9] |',
].join('\n');

describe('MarkdownLite — tables', () => {
  it('renders a scrollable <table> with thead / tbody and alignment classes', () => {
    const { container } = render(<MarkdownLite text={TABLE} refCount={3} />);
    const table = container.querySelector('table');
    expect(table).not.toBeNull();
    expect(table?.parentElement?.className).toContain('overflow-x-auto');
    expect(table?.parentElement?.className).toContain('rounded-xl');

    const headers = within(table as HTMLElement).getAllByRole('columnheader');
    expect(headers.map((h) => h.textContent)).toEqual(['구분', '점유율', '영업이익']);
    expect(headers[0]?.className).toContain('text-left');
    expect(headers[1]?.className).toContain('text-center');
    expect(headers[2]?.className).toContain('text-right');
    expect(table?.querySelector('thead')).not.toBeNull();

    const bodyRows = table?.querySelectorAll('tbody tr') ?? [];
    expect(bodyRows).toHaveLength(3);
    const lastCells = bodyRows[2]?.querySelectorAll('td') ?? [];
    expect(lastCells).toHaveLength(3); // short row padded to header width
    expect(lastCells[2]?.textContent).toBe('');
    expect(lastCells[1]?.className).toContain('text-center');

    const firstCells = bodyRows[0]?.querySelectorAll('td') ?? [];
    expect(firstCells[0]?.querySelector('strong')?.textContent).toBe('SK하이닉스');
    expect(bodyRows[1]?.querySelector('td code')?.textContent).toBe('HBM3E');
    expect(firstCells[2]?.className).toContain('text-right');
  });

  it('turns [n] citations inside cells into clickable badges that call onCite', () => {
    const onCite = vi.fn();
    const { container } = render(<MarkdownLite text={TABLE} refCount={3} onCite={onCite} />);
    const table = container.querySelector('table') as HTMLElement;

    fireEvent.click(within(table).getByRole('button', { name: '근거 문서 2번으로 이동' }));
    expect(onCite).toHaveBeenCalledWith(2);

    fireEvent.click(within(table).getByRole('button', { name: '근거 문서 3번으로 이동' }));
    expect(onCite).toHaveBeenLastCalledWith(3);

    expect(within(table).getAllByRole('button').map((b) => b.textContent)).toEqual(['2', '1', '3']);
    // Out-of-range citation stays plain text.
    expect(table.textContent).toContain('[9]');
  });

  it('renders a header line as a paragraph until the delimiter row arrives (streaming)', () => {
    const { container, rerender } = render(<MarkdownLite text="| 구분 | 값 |" refCount={0} streaming />);
    expect(container.querySelector('table')).toBeNull();
    expect(container.querySelector('p')?.textContent).toBe('| 구분 | 값 |');

    rerender(<MarkdownLite text={'| 구분 | 값 |\n| --'} refCount={0} streaming />);
    expect(container.querySelector('table')).not.toBeNull();
    expect(container.querySelectorAll('tbody tr')).toHaveLength(0);

    rerender(<MarkdownLite text={'| 구분 | 값 |\n| --- | --- |\n| DRAM | 1'} refCount={0} streaming />);
    expect(Array.from(container.querySelectorAll('tbody td')).map((td) => td.textContent)).toEqual(['DRAM', '1']);
  });
});

describe('MarkdownLite — fenced code blocks', () => {
  it('renders <pre><code> with a language label and literal content', () => {
    const code = 'def f(x):\n    # [1] 주석 | **x**\n    return x';
    const onCite = vi.fn();
    const { container } = render(<MarkdownLite text={`예시 [1]\n\`\`\`python\n${code}\n\`\`\``} refCount={3} onCite={onCite} />);

    const codeEl = container.querySelector('pre > code');
    expect(codeEl).not.toBeNull();
    expect(codeEl?.textContent).toBe(code);
    expect(codeEl?.className).toContain('language-python');
    expect(screen.getByText('python')).toBeTruthy();

    // Only the [1] outside the code block becomes a badge.
    expect(screen.getAllByRole('button')).toHaveLength(1);
    expect(codeEl?.querySelector('button, strong, h3, h4')).toBeNull();
  });

  it('omits the language label when none is given and renders an unclosed fence while streaming', () => {
    const { container } = render(<MarkdownLite text={'```\nconst a = 1;\n- b'} refCount={0} streaming />);
    const block = container.querySelector('.md-code');
    expect(block?.querySelectorAll(':scope > div')).toHaveLength(0);
    expect(container.querySelector('pre > code')?.textContent).toBe('const a = 1;\n- b');
    expect(container.querySelector('ul')).toBeNull();
  });
});

describe('MarkdownLite — XSS safety', () => {
  it('renders HTML in table cells and code blocks as text, never as elements', () => {
    const payload = '<img src=x onerror="alert(1)"><script>alert(2)</script>';
    const { container } = render(
      <MarkdownLite text={`| h |\n|---|\n| ${payload} |\n\n\`\`\`html\n${payload}\n\`\`\``} refCount={0} />,
    );
    expect(container.querySelector('img, script')).toBeNull();
    expect(container.querySelector('td')?.textContent).toBe(payload);
    expect(container.querySelector('pre code')?.textContent).toBe(payload);
  });
});

describe('MarkdownLite — follow-up citable set (F1-1)', () => {
  it('turns only the numbers of the turn into badges; other numbers stay plain text', () => {
    const onCite = vi.fn();
    const { container } = render(
      <MarkdownLite text="새 문서 [13]과 이전 번호 [2] 비교" refCount={13} citable={new Set([1, 13])} onCite={onCite} />,
    );
    const buttons = within(container).getAllByRole('button');
    expect(buttons.map((b) => b.textContent)).toEqual(['13']);
    fireEvent.click(screen.getByRole('button', { name: '근거 문서 13번으로 이동' }));
    expect(onCite).toHaveBeenCalledWith(13);
    expect(container.textContent).toContain('[2]');
  });
});
