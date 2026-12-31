import { fireEvent, render, screen } from '@testing-library/react';
import { cleanup } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { MultiSelectDropdown, type MultiSelectDropdownProps, type MultiSelectOption } from './MultiSelectDropdown';

const OPTIONS: MultiSelectOption[] = [
  { value: 'bumgore', label: '시장이야기 by 제이슨', secondary: '@bumgore', count: 584 },
  { value: 'd_ticker', label: '딘스티커', secondary: '@d_ticker', count: 1114 },
];

function openDropdown(props: Partial<MultiSelectDropdownProps> = {}) {
  const onChange = vi.fn<MultiSelectDropdownProps['onChange']>();
  render(<MultiSelectDropdown label="채널 검색" options={OPTIONS} selected={[]} onChange={onChange} {...props} />);
  fireEvent.click(screen.getByRole('button', { name: /채널 검색/ }));
  return { onChange };
}
const pin = (label: string) => screen.getByLabelText(`${label} 고정`);

describe('MultiSelectDropdown pin buttons (I4-3)', () => {
  it('renders no pin buttons unless onTogglePin is given', () => {
    openDropdown({ pinned: ['bumgore'] });
    expect(screen.getAllByRole('option')).toHaveLength(2);
    expect(screen.queryByLabelText(/고정$/)).toBeNull();
  });

  it('shows the pin state on each row', () => {
    openDropdown({ pinned: ['d_ticker'], onTogglePin: vi.fn() });
    expect(pin('시장이야기 by 제이슨').getAttribute('aria-pressed')).toBe('false');
    expect(pin('시장이야기 by 제이슨').getAttribute('title')).toBe('빠른 칩 맨 앞에 고정');
    expect(pin('딘스티커').getAttribute('aria-pressed')).toBe('true');
    expect(pin('딘스티커').getAttribute('title')).toBe('고정 해제');
    expect(pin('딘스티커').getAttribute('type')).toBe('button');
    expect(pin('딘스티커').closest('button button')).toBeNull();
  });

  it('fills the icon of a pinned row only, and hovering a pin button highlights its row', () => {
    openDropdown({ pinned: ['bumgore'], onTogglePin: vi.fn() });
    const icon = (label: string) => pin(label).querySelector('svg')!.getAttribute('class');
    expect(icon('시장이야기 by 제이슨')).toContain('fill-current');
    expect(pin('시장이야기 by 제이슨').className).toContain('text-amber-500');
    expect(icon('딘스티커')).not.toContain('fill-current');
    expect(pin('딘스티커').className).not.toContain('text-amber-500');

    const row = pin('딘스티커').closest('li')!;
    expect(row.className).not.toContain('bg-slate-100');
    fireEvent.mouseOver(pin('딘스티커'));
    expect(row.className).toContain('bg-slate-100');
  });

  it('pins without selecting and selects without pinning', () => {
    const onTogglePin = vi.fn();
    const { onChange } = openDropdown({ pinned: [], onTogglePin });

    fireEvent.click(pin('시장이야기 by 제이슨'));
    expect(onTogglePin).toHaveBeenCalledTimes(1);
    expect(onTogglePin).toHaveBeenCalledWith('bumgore');
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole('listbox')).toBeTruthy();

    fireEvent.click(screen.getByText('시장이야기 by 제이슨'));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith(['bumgore']);
    expect(onTogglePin).toHaveBeenCalledTimes(1);
  });

  it('keeps keyboard selection working with pin buttons present', () => {
    const { onChange } = openDropdown({ pinned: [], onTogglePin: vi.fn() });
    const input = screen.getByRole('searchbox');
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(onChange).toHaveBeenCalledWith(['d_ticker']);
  });

  it('Enter on a focused pin button does not select the highlighted row', () => {
    const { onChange } = openDropdown({ pinned: [], onTogglePin: vi.fn() });
    const button = pin('딘스티커');
    button.focus();
    expect(document.activeElement).toBe(button);
    fireEvent.keyDown(button, { key: 'Enter' });
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole('listbox')).toBeTruthy();
  });

  it('Escape on a focused pin button closes the dropdown', () => {
    const onOpenChange = vi.fn();
    openDropdown({ pinned: [], onTogglePin: vi.fn(), onOpenChange });
    const button = pin('딘스티커');
    button.focus();
    expect(onOpenChange).toHaveBeenLastCalledWith(true);
    fireEvent.keyDown(button, { key: 'Escape' });
    expect(onOpenChange).toHaveBeenLastCalledWith(false);
    expect(screen.queryByRole('listbox')).toBeNull();
  });

  it('reports open and close', () => {
    const onOpenChange = vi.fn();
    openDropdown({ onOpenChange });
    expect(onOpenChange).toHaveBeenLastCalledWith(true);
    fireEvent.click(screen.getByRole('button', { name: '닫기' }));
    expect(onOpenChange).toHaveBeenLastCalledWith(false);
    fireEvent.click(screen.getByRole('button', { name: /채널 검색/ }));
    fireEvent.keyDown(screen.getByRole('searchbox'), { key: 'Escape' });
    expect(onOpenChange).toHaveBeenLastCalledWith(false);
  });
});

describe('MultiSelectDropdown rows sharing a value (I4-3)', () => {
  afterEach(() => vi.restoreAllMocks());

  // `/stats` can list one X account twice (another group, or another spelling of its name).
  const TWICE: MultiSelectOption[] = [
    { value: 'wallstengine', label: '@wallstengine' },
    { value: 'news2082680', label: '@news2082680', tag: '1차' },
    { value: 'benbajarin', label: '@BenBajarin' },
    { value: 'news2082680', label: '@news2082680', tag: '2차' },
  ];
  const rows = () => screen.queryAllByRole('option').map((o) => o.textContent);
  const search = (query: string) => fireEvent.change(screen.getByRole('searchbox'), { target: { value: query } });

  it('lists exactly the search result at every step, without duplicate key warnings', () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    const all = ['@wallstengine', '@news20826801차', '@BenBajarin', '@news20826802차'];
    openDropdown({ options: TWICE });
    expect(rows()).toEqual(all);
    search('wall');
    expect(rows()).toEqual(['@wallstengine']);
    search('ben');
    expect(rows()).toEqual(['@BenBajarin']);
    search('news');
    expect(rows()).toEqual(['@news20826801차', '@news20826802차']);
    search('');
    expect(rows()).toEqual(all);
    expect(consoleError.mock.calls.filter((args) => args.join(' ').includes('same key'))).toEqual([]);
  });

  it('keeps the same row element when a search hides the other row of its value', () => {
    openDropdown({
      options: [
        { value: 'arronwei3n', label: '@Arronwei3n', secondary: 'first' },
        { value: 'arronwei3n', label: '@arronwei3n', secondary: 'second' },
      ],
    });
    const second = screen.getAllByRole('option')[1];
    search('second');
    expect(screen.getAllByRole('option')).toHaveLength(1);
    expect(screen.getByRole('option')).toBe(second);
  });
});

describe('MultiSelectDropdown 전체 선택 (F2-6)', () => {
  const allButton = () => screen.queryByRole('button', { name: '전체 선택' });
  const trigger = () => screen.getByRole('button', { name: /채널 검색/ });

  it('is offered only when allValue is given', () => {
    openDropdown();
    expect(allButton()).toBeNull();
    expect(screen.getByText(/^전체 · 2\/2$/)).toBeTruthy();
  });

  it('turns the whole type on with one click, off with another', () => {
    const { onChange } = openDropdown({ allValue: 'all' });
    expect(allButton()!.getAttribute('aria-pressed')).toBe('false');
    expect(screen.getByText(/^선택 없음 · 2\/2$/)).toBeTruthy();
    fireEvent.click(allButton()!);
    expect(onChange).toHaveBeenLastCalledWith(['all']);
  });

  it('shows the whole type as on: badge, pressed button, no option checked', () => {
    const { onChange } = openDropdown({ allValue: 'all', selected: ['all'] });
    expect(allButton()!.getAttribute('aria-pressed')).toBe('true');
    expect(trigger().textContent).toContain('전체');
    expect(trigger().getAttribute('title')).toBe('전체 선택');
    expect(screen.getAllByRole('option').map((option) => option.getAttribute('aria-selected'))).toEqual(['false', 'false']);
    expect(screen.getByText(/^전체 선택됨 · 2\/2$/)).toBeTruthy();

    fireEvent.click(allButton()!);
    expect(onChange).toHaveBeenLastCalledWith([]);
  });

  it('replaces the whole type when one option or a group is picked, and 초기화 clears it', () => {
    const { onChange } = openDropdown({
      allValue: 'all',
      selected: ['all'],
      bulkActions: [{ label: '1차 그룹', values: ['bumgore', 'd_ticker'] }],
    });
    fireEvent.click(screen.getByRole('option', { name: /딘스티커/ }).querySelector('button')!);
    expect(onChange).toHaveBeenLastCalledWith(['d_ticker']);
    fireEvent.click(screen.getByRole('button', { name: /1차 그룹/ }));
    expect(onChange).toHaveBeenLastCalledWith(['bumgore', 'd_ticker']);
    const reset = screen.getByRole<HTMLButtonElement>('button', { name: '초기화' });
    expect(reset.disabled).toBe(false);
    fireEvent.click(reset);
    expect(onChange).toHaveBeenLastCalledWith([]);
  });

  it('replaces picked options when turned on, and Enter on a row replaces the whole type', () => {
    const picked = openDropdown({ allValue: 'all', selected: ['bumgore'] });
    fireEvent.click(allButton()!);
    expect(picked.onChange).toHaveBeenLastCalledWith(['all']);
    cleanup();

    const on = openDropdown({ allValue: 'all', selected: ['all'] });
    fireEvent.keyDown(screen.getByRole('searchbox'), { key: 'Enter' });
    expect(on.onChange).toHaveBeenCalledTimes(1);
    expect(on.onChange).toHaveBeenLastCalledWith(['bumgore']);
  });
});
