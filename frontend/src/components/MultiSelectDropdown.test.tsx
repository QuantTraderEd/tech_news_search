import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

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
