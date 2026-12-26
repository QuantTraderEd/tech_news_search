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

/** Rows copied verbatim from a recorded comparison answer (F1-2). */
const RECORDED_COMPARE_TABLE = [
  '| 비교 항목 | 삼성전자 (A) | SK하이닉스 (B) |',
  '| :--- | :--- | :--- |',
  '| **핵심 공정 노드 (D램/로직)** | - 코어 다이: 1c D램 적용 [3], [10]<br>- 로직(베이스) 다이: 파운드리 4나노 선제 채택 [4], [10] | - HBM4 베이스 다이: TSMC 12나노 위탁 [7]<br>- (차세대 HBM4E: 1c D램 및 TSMC 3나노 계획) [7] |',
  '| **수율 현황 및 목표** | - 1c D램 수율: 약 50~60% 내외 (70% 미달) [3], [10]<br>- 최종 패키징 수율은 이보다 더 낮을 것으로 예상 [10] | - HBM4 수율 목표: 80~90% 수준 [10]<br>- 성숙한 HBM3 수준에 근접한 수율 달성 [5] |',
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

describe('MarkdownLite — line breaks and emphasis', () => {
  it('renders <br> in a table cell as a line break', () => {
    const { container } = render(<MarkdownLite text={'| 항목 | 내용 |\n|---|---|\n| 수율 | - 50~60% [3]<br>- 더 낮음 |'} refCount={3} />);
    const cell = container.querySelectorAll('td')[1];
    expect(cell?.querySelectorAll('br')).toHaveLength(1);
    expect(cell?.textContent).toBe('- 50~60% 3- 더 낮음');
  });

  it.each([
    ['가\n나', 1],
    ['가<br>\n나', 1],
    ['가<br><br>\n나', 2],
    ['가<br>나\n다', 2],
  ])('does not double the line break when a paragraph line ends with <br>: %j', (text, count) => {
    const { container } = render(<MarkdownLite text={text} refCount={0} />);
    expect(container.querySelectorAll('p')).toHaveLength(1);
    expect(container.querySelectorAll('p br')).toHaveLength(count);
  });

  it('renders *text* as <em> without the asterisks', () => {
    const { container } = render(<MarkdownLite text="수치는 *근거 없음*" refCount={0} />);
    expect(container.querySelector('em')?.textContent).toBe('근거 없음');
    expect(container.textContent).toBe('수치는 근거 없음');
  });

  it('keeps heading content in one flex item so that <br> between elements still breaks the line', () => {
    const { container } = render(<MarkdownLite text="### **가**<br>**나**" refCount={0} />);
    const heading = container.querySelector('h4');
    expect(heading?.children).toHaveLength(2); // accent bar + content
    expect(Array.from(heading?.children[1]?.children ?? []).map((el) => el.tagName)).toEqual(['STRONG', 'BR', 'STRONG']);
  });

  it('renders every <br> of a recorded comparison answer', () => {
    const { container } = render(<MarkdownLite text={RECORDED_COMPARE_TABLE} refCount={12} />);
    expect(container.querySelectorAll('tbody tr')).toHaveLength(2);
    expect(Array.from(container.querySelectorAll('td')).map((td) => td.querySelectorAll('br').length)).toEqual([0, 1, 1, 0, 1, 1]);
    expect(container.textContent).not.toContain('<br');
  });
});

describe('MarkdownLite — XSS safety', () => {
  it.each(['<script>alert(1)</script>', '<img src=x onerror=alert(1)>'])('shows %s as text', (payload) => {
    const { container } = render(<MarkdownLite text={payload} refCount={0} />);
    expect(container.querySelectorAll('script, img')).toHaveLength(0);
    expect(container.textContent).toBe(payload);
  });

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
