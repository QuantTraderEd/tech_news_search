import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { TelegramChannelStat } from '../types/search';
import { PIN_STORAGE_KEYS } from '../utils/pinnedSources';
import { TelegramChannelSelector, type TelegramChannelSelectorProps } from './TelegramChannelSelector';

const KEY = PIN_STORAGE_KEYS.telegram;
// 건수 120, 110, …, 10. 표시명이 `@source`라 칩 글자가 `@source` + 건수다.
// 건수를 떼는 정규식 때문에 이름이 숫자로 끝나지 않는 채널만 쓴다.
const CHANNELS: TelegramChannelStat[] = [
  'aether', 'valjuman', 'badonions', 'cahier', 'meritz', 'bornlupin', 'one_going', 'samsung_ai', 'growth_semi', 'd_ticker', 'kkkontemp', 'bumgore',
].map((source, i) => ({ source, label: `@${source}`, count: 120 - i * 10 }));
const TOP8 = ['@aether', '@valjuman', '@badonions', '@cahier', '@meritz', '@bornlupin', '@one_going', '@samsung_ai'];

function renderSelector(props: Partial<TelegramChannelSelectorProps> = {}) {
  const onChange = vi.fn<TelegramChannelSelectorProps['onChange']>();
  render(<TelegramChannelSelector channels={CHANNELS} selected={[]} onChange={onChange} {...props} />);
  return { onChange };
}
const withoutCount = (text: string | null) => (text ?? '').replace(/\d+$/, '');
/** 칩 줄의 글자("전체" 포함). 핀 버튼(`aria-label` 있음)은 뺀다. */
const chips = () =>
  screen
    .getAllByRole('button')
    .filter((b) => b.hasAttribute('aria-pressed') && !b.hasAttribute('aria-label'))
    .map((b) => withoutCount(b.textContent));
const optionLabels = () => screen.getAllByRole('option').map((o) => withoutCount(o.textContent));
const pin = (label: string) => screen.getByLabelText(`${label} 고정`);
const openDropdown = (name: RegExp = /채널 검색/) => fireEvent.click(screen.getByRole('button', { name }));
const closeDropdown = () => fireEvent.click(screen.getByRole('button', { name: '닫기' }));

describe('TelegramChannelSelector pins (I4-3)', () => {
  beforeEach(() => window.localStorage.clear());

  it('shows the top 8 by count when nothing is pinned (as before)', () => {
    renderSelector();
    expect(chips()).toEqual(['전체', ...TOP8]);
    openDropdown();
    expect(optionLabels().slice(0, 3)).toEqual(['@aether', '@valjuman', '@badonions']);
  });

  it('puts stored pins first, in pin order, inside the 8 slots', () => {
    window.localStorage.setItem(KEY, '["bumgore","d_ticker"]');
    renderSelector();
    expect(chips()).toEqual(['전체', '고정됨@bumgore', '고정됨@d_ticker', ...TOP8.slice(0, 6)]);
    const icons = (name: RegExp) => [...screen.getByRole('button', { name }).querySelectorAll('svg')];
    expect(icons(/@bumgore/).map((icon) => icon.getAttribute('aria-hidden'))).toEqual(['true']);
    expect(icons(/@aether/)).toEqual([]);
  });

  it('pins from the dropdown: saved at once, layout follows when the dropdown closes', () => {
    const { onChange } = renderSelector();
    openDropdown();
    fireEvent.click(pin('@bumgore'));

    expect(pin('@bumgore').getAttribute('aria-pressed')).toBe('true');
    expect(window.localStorage.getItem(KEY)).toBe('["bumgore"]');
    expect(chips()).toEqual(['전체', ...TOP8]);
    expect(optionLabels()[0]).toBe('@aether');

    closeDropdown();
    expect(chips()).toEqual(['전체', '고정됨@bumgore', ...TOP8.slice(0, 7)]);
    expect(onChange).not.toHaveBeenCalled();

    openDropdown();
    expect(optionLabels().slice(0, 2)).toEqual(['@bumgore', '@aether']);
  });

  it('unpins from the dropdown', () => {
    window.localStorage.setItem(KEY, '["bumgore","d_ticker"]');
    renderSelector();
    openDropdown();
    fireEvent.click(pin('@bumgore'));
    closeDropdown();
    expect(chips()).toEqual(['전체', '고정됨@d_ticker', ...TOP8.slice(0, 7)]);
    expect(window.localStorage.getItem(KEY)).toBe('["d_ticker"]');
  });

  it('a pinned channel missing from /stats is not drawn and stays stored, also after another toggle', () => {
    window.localStorage.setItem(KEY, '["gone","bumgore"]');
    renderSelector();
    expect(chips()).toEqual(['전체', '고정됨@bumgore', ...TOP8.slice(0, 7)]);
    expect(window.localStorage.getItem(KEY)).toBe('["gone","bumgore"]');

    openDropdown();
    fireEvent.click(pin('@d_ticker'));
    expect(window.localStorage.getItem(KEY)).toBe('["gone","bumgore","d_ticker"]');
  });

  it('draws no channel chips while the list is loading and keeps the stored pins', () => {
    window.localStorage.setItem(KEY, '["bumgore"]');
    renderSelector({ channels: null });
    expect(chips()).toEqual(['전체']);
    expect(window.localStorage.getItem(KEY)).toBe('["bumgore"]');
  });

  it('a pinned and selected channel is one chip; clicking it changes the filter, not the pin', () => {
    window.localStorage.setItem(KEY, '["bumgore"]');
    const { onChange } = renderSelector({ selected: ['bumgore', 'kkkontemp'] });
    expect(chips()).toEqual(['전체', '고정됨@bumgore', ...TOP8.slice(0, 7), '@kkkontemp']);

    const chip = screen.getByRole('button', { name: /고정됨\s*@bumgore/ });
    expect(chip.getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(chip);
    expect(onChange).toHaveBeenCalledWith(['kkkontemp']);
    expect(window.localStorage.getItem(KEY)).toBe('["bumgore"]');
  });

  it('compact variant: no chips, pin buttons and a pinned-first list in the dropdown', () => {
    window.localStorage.setItem(KEY, '["d_ticker"]');
    renderSelector({ variant: 'compact' });
    expect(chips()).toEqual([]);
    openDropdown(/텔레그램 채널/);
    expect(optionLabels().slice(0, 2)).toEqual(['@d_ticker', '@aether']);
    expect(pin('@d_ticker').getAttribute('aria-pressed')).toBe('true');
  });

  it('pressing a chip right after pinning selects that chip: the row moves only after the click', () => {
    const { onChange } = renderSelector();
    openDropdown();
    fireEvent.click(pin('@bumgore'));
    const chip = screen.getByRole('button', { name: /@valjuman/, pressed: false, description: '@valjuman' });

    fireEvent.pointerDown(chip, { pointerId: 1, button: 0, isPrimary: true });
    fireEvent.mouseDown(chip);
    expect(screen.queryByRole('listbox')).toBeNull();
    expect(chips()).toEqual(['전체', ...TOP8]);

    fireEvent.pointerUp(chip, { pointerId: 1 });
    fireEvent.mouseUp(chip);
    expect(chips()).toEqual(['전체', ...TOP8]);
    fireEvent.click(chip);
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith(['valjuman']);
    expect(chips()).toEqual(['전체', '고정됨@bumgore', ...TOP8.slice(0, 7)]);
  });
});

describe('TelegramChannelSelector 전체 선택 (F2-6)', () => {
  beforeEach(() => window.localStorage.clear());

  it('offers 전체 선택 in the 전체 통합 dropdown only', () => {
    const { onChange } = renderSelector({ variant: 'compact' });
    openDropdown(/텔레그램 채널/);
    fireEvent.click(screen.getByRole('button', { name: '전체 선택' }));
    expect(onChange).toHaveBeenLastCalledWith(['all']);
  });

  it('ignores the marker on the Telegram tab', () => {
    const { onChange } = renderSelector({ selected: ['all'] });
    expect(chips()).toEqual(['전체', ...TOP8]);
    expect(screen.getByRole('button', { name: '전체' }).getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(screen.getByRole('button', { name: /@aether/ }));
    expect(onChange).toHaveBeenLastCalledWith(['aether']);
    openDropdown();
    expect(screen.queryByRole('button', { name: '전체 선택' })).toBeNull();
  });
});
