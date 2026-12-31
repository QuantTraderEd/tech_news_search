import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { TwitterUserStat } from '../types/search';
import { PIN_STORAGE_KEYS } from '../utils/pinnedSources';
import { TwitterUserSelector, type TwitterUserSelectorProps } from './TwitterUserSelector';

const KEY = PIN_STORAGE_KEYS.twitter;
// 표시명이 숫자로 끝나지 않는 계정만 쓴다(건수를 떼는 정규식). `arronwei3n`은 운영 `/stats`에서 실제로 두 줄이다.
const USERS: TwitterUserStat[] = [
  { source: 'wallstengine', label: '@wallstengine', group: '1st', count: 120 },
  { source: 'benbajarin', label: '@BenBajarin', group: '1st', count: 110 },
  { source: 'drnhj', label: '@DrNHJ', group: '2nd', count: 100 },
  { source: 'sawyermerritt', label: '@SawyerMerritt', group: '2nd', count: 90 },
  { source: 'kimmonismus', label: '@kimmonismus', group: '2nd', count: 80 },
  { source: 'mweinbach', label: '@mweinbach', group: '1st', count: 70 },
  { source: 'the_ai_investor', label: '@The_AI_Investor', group: '2nd', count: 60 },
  { source: 'semivision_tw', label: '@semivision_tw', group: '2nd', count: 50 },
  { source: 'arronwei3n', label: '@Arronwei3n', group: 'extra', count: 40 },
  { source: 'sssjeffpu', label: '@SSSJeffPu', group: '1st', count: 30 },
  { source: 'arronwei3n', label: '@arronwei3n', group: 'extra', count: 20 },
];
const TOP8 = ['@wallstengine', '@BenBajarin', '@DrNHJ', '@SawyerMerritt', '@kimmonismus', '@mweinbach', '@The_AI_Investor', '@semivision_tw'];

function renderSelector(props: Partial<TwitterUserSelectorProps> = {}) {
  const onChange = vi.fn<TwitterUserSelectorProps['onChange']>();
  const { unmount } = render(<TwitterUserSelector users={USERS} selected={[]} onChange={onChange} {...props} />);
  return { onChange, unmount };
}
const withoutCount = (text: string | null) => (text ?? '').replace(/\d+$/, '');
/** 칩 줄의 글자("전체" 포함). 핀 버튼(`aria-label` 있음)은 뺀다. */
const chips = () =>
  screen
    .getAllByRole('button')
    .filter((b) => b.hasAttribute('aria-pressed') && !b.hasAttribute('aria-label'))
    .map((b) => withoutCount(b.textContent));
const optionLabels = () => screen.getAllByRole('option').map((o) => o.textContent);
const pin = (label: string) => screen.getByLabelText(`${label} 고정`);
const openDropdown = (name: RegExp) => fireEvent.click(screen.getByRole('button', { name }));
const closeDropdown = () => fireEvent.click(screen.getByRole('button', { name: '닫기' }));

describe('TwitterUserSelector pins (I4-3)', () => {
  beforeEach(() => window.localStorage.clear());

  it('uses its own storage key', () => {
    window.localStorage.setItem(PIN_STORAGE_KEYS.telegram, '["sssjeffpu"]');
    const first = renderSelector();
    expect(chips()).toEqual(['전체', ...TOP8]);
    first.unmount();

    window.localStorage.setItem(KEY, '["sssjeffpu"]');
    renderSelector();
    expect(chips()).toEqual(['전체', '고정됨@SSSJeffPu', ...TOP8.slice(0, 7)]);
  });

  it('a source listed twice by /stats is one chip when pinned or selected', () => {
    const mine = () => chips().filter((c) => c.toLowerCase().includes('arronwei3n'));
    window.localStorage.setItem(KEY, '["arronwei3n"]');
    const pinned = renderSelector();
    expect(mine()).toEqual(['고정됨@Arronwei3n']);
    pinned.unmount();

    window.localStorage.clear();
    renderSelector({ selected: ['arronwei3n'] });
    expect(mine()).toEqual(['@Arronwei3n']);
  });

  it('keeps the group buttons and puts pinned accounts first in the list', () => {
    window.localStorage.setItem(KEY, '["sssjeffpu"]');
    renderSelector();
    openDropdown(/계정 검색/);
    expect(screen.getByRole('button', { name: '1차 그룹 (4)' })).toBeTruthy();
    expect(screen.getByRole('button', { name: '2차 그룹 (5)' })).toBeTruthy();
    expect(screen.getAllByRole('option')[0]!.textContent).toContain('@SSSJeffPu');
    expect(pin('@SSSJeffPu').getAttribute('aria-pressed')).toBe('true');
  });

  it('pins from the dropdown: saved at once, layout follows when the dropdown closes', () => {
    const { onChange } = renderSelector();
    openDropdown(/계정 검색/);
    const before = optionLabels();
    expect(before[0]).toContain('@wallstengine');
    fireEvent.click(pin('@SSSJeffPu'));

    expect(pin('@SSSJeffPu').getAttribute('aria-pressed')).toBe('true');
    expect(window.localStorage.getItem(KEY)).toBe('["sssjeffpu"]');
    expect(chips()).toEqual(['전체', ...TOP8]);
    expect(optionLabels()).toEqual(before);

    closeDropdown();
    expect(chips()).toEqual(['전체', '고정됨@SSSJeffPu', ...TOP8.slice(0, 7)]);

    openDropdown(/계정 검색/);
    expect(optionLabels()[0]).toContain('@SSSJeffPu');
    expect(optionLabels()[1]).toContain('@wallstengine');
    expect(onChange).not.toHaveBeenCalled();
  });

  it('reorders its own pins with Shift+arrow and marks pinned chips as draggable', () => {
    window.localStorage.setItem(KEY, '["sssjeffpu","drnhj"]');
    renderSelector();
    const chip = (source: string) => document.querySelector<HTMLElement>(`[data-pin-source="${source}"] button`)!;
    expect(chip('drnhj').getAttribute('title')).toBe('2차 그룹 · 끌어서 순서 변경 (Shift+←/→)');
    chip('sssjeffpu').focus();
    fireEvent.keyDown(chip('sssjeffpu'), { key: 'ArrowRight', shiftKey: true });
    expect(chips().slice(0, 3)).toEqual(['전체', '고정됨@DrNHJ', '고정됨@SSSJeffPu']);
    expect(window.localStorage.getItem(KEY)).toBe('["drnhj","sssjeffpu"]');
    expect(window.localStorage.getItem(PIN_STORAGE_KEYS.telegram)).toBeNull();
  });

  it('a drag reorders without selecting, and a keyboard move is announced', () => {
    window.localStorage.setItem(KEY, '["sssjeffpu","drnhj"]');
    const { onChange } = renderSelector();
    const chip = (source: string) => document.querySelector<HTMLElement>(`[data-pin-source="${source}"] button`)!;
    document.elementFromPoint = () => chip('drnhj'); // jsdom has no layout
    try {
      fireEvent.pointerDown(chip('sssjeffpu'), { clientX: 10, clientY: 10, pointerId: 1, button: 0, isPrimary: true });
      fireEvent.pointerMove(document.body, { clientX: 120, clientY: 10, pointerId: 1, buttons: 1 });
      fireEvent.pointerUp(document.body, { clientX: 120, clientY: 10, pointerId: 1 });
    } finally {
      Reflect.deleteProperty(document, 'elementFromPoint');
    }
    fireEvent.click(chip('sssjeffpu')); // the click a browser fires right after pointerup
    expect(onChange).not.toHaveBeenCalled();
    expect(window.localStorage.getItem(KEY)).toBe('["drnhj","sssjeffpu"]');

    fireEvent.keyDown(chip('sssjeffpu'), { key: 'ArrowLeft', shiftKey: true });
    expect(screen.getByText('2개 중 1번째로 옮겼습니다').getAttribute('aria-live')).toBe('polite');
  });

  it('titles: the hint only on pinned chips, no group part for an unknown group', () => {
    window.localStorage.setItem(KEY, '["nogroup","drnhj"]');
    renderSelector({ users: [...USERS, { source: 'nogroup', label: '@nogroup', group: '', count: 1 }] });
    const title = (name: RegExp) => screen.getByRole('button', { name }).getAttribute('title');
    expect(title(/@nogroup/)).toBe('끌어서 순서 변경 (Shift+←/→)');
    expect(title(/@wallstengine/)).toBe('1차 그룹');
  });

  it('compact variant draws only the dropdown', () => {
    window.localStorage.setItem(KEY, '["sssjeffpu"]');
    renderSelector({ variant: 'compact' });
    expect(chips()).toEqual([]);
    openDropdown(/𝕏 사용자/);
    expect(optionLabels()[0]).toContain('@SSSJeffPu');
  });
});

describe('TwitterUserSelector 전체 선택 (F2-6)', () => {
  beforeEach(() => window.localStorage.clear());

  it('offers 전체 선택 in the 전체 통합 dropdown and shows it as on', () => {
    const onChange = vi.fn();
    render(<TwitterUserSelector users={USERS} selected={['all']} onChange={onChange} variant="compact" />);
    const trigger = screen.getByRole('button', { name: /𝕏 사용자/ });
    expect(trigger.textContent).toContain('전체');
    fireEvent.click(trigger);
    expect(screen.getByRole('button', { name: '전체 선택' }).getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(screen.getByRole('button', { name: '전체 선택' }));
    expect(onChange).toHaveBeenLastCalledWith([]);
  });

  it('does not offer it on the X tab, where the marker is not a pick', () => {
    const onChange = vi.fn();
    render(<TwitterUserSelector users={USERS} selected={['all']} onChange={onChange} />);
    expect(screen.getByRole('button', { name: '전체' }).getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(screen.getByRole('button', { name: /@wallstengine/ }));
    expect(onChange).toHaveBeenLastCalledWith(['wallstengine']);
    fireEvent.click(screen.getByRole('button', { name: /계정 검색/ }));
    expect(screen.queryByRole('button', { name: '전체 선택' })).toBeNull();
    expect(screen.getByText(/^전체 · /)).toBeTruthy();
  });
});
