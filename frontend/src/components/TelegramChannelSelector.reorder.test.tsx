import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { TelegramChannelStat } from '../types/search';
import { PIN_STORAGE_KEYS } from '../utils/pinnedSources';
import { TelegramChannelSelector, type TelegramChannelSelectorProps } from './TelegramChannelSelector';

const KEY = PIN_STORAGE_KEYS.telegram;
const CHANNELS: TelegramChannelStat[] = [
  'aether', 'valjuman', 'badonions', 'cahier', 'meritz', 'bornlupin', 'one_going', 'samsung_ai', 'growth_semi', 'd_ticker', 'kkkontemp', 'bumgore',
].map((source, i) => ({ source, label: `@${source}`, count: 120 - i * 10 }));

function renderSelector(pins: string[], props: Partial<TelegramChannelSelectorProps> = {}) {
  window.localStorage.setItem(KEY, JSON.stringify(pins));
  const onChange = vi.fn<TelegramChannelSelectorProps['onChange']>();
  const { unmount } = render(<TelegramChannelSelector channels={CHANNELS} selected={[]} onChange={onChange} {...props} />);
  return { onChange, unmount };
}
const slot = (source: string) => document.querySelector<HTMLElement>(`[data-pin-source="${source}"]`)!;
const chipOf = (source: string) => slot(source).querySelector('button')!;
const pinnedOrder = () => [...document.querySelectorAll('[data-pin-source]')].map((el) => el.getAttribute('data-pin-source'));
const stored = () => window.localStorage.getItem(KEY);

// jsdom has no layout, so each test says which element is under the pointer.
let under: Element | null = null;
const press = (source: string) => fireEvent.pointerDown(chipOf(source), { clientX: 10, clientY: 10, pointerId: 1, button: 0, isPrimary: true });
const moveTo = (target: Element | null, clientX: number, clientY: number) => {
  under = target;
  fireEvent.pointerMove(document.body, { clientX, clientY, pointerId: 1, buttons: 1 });
};
const release = () => fireEvent.pointerUp(document.body, { pointerId: 1 });
const shift = (source: string, key: 'ArrowLeft' | 'ArrowRight') => fireEvent.keyDown(chipOf(source), { key, shiftKey: true });

describe('TelegramChannelSelector pin order (I4-3)', () => {
  beforeEach(() => {
    window.localStorage.clear();
    under = null;
    document.elementFromPoint = () => under;
  });
  afterEach(() => {
    Reflect.deleteProperty(document, 'elementFromPoint');
  });

  it('drags a pinned chip onto another one; the click that follows is swallowed', async () => {
    const { onChange } = renderSelector(['bumgore', 'd_ticker', 'kkkontemp']);
    press('bumgore');
    moveTo(chipOf('kkkontemp'), 200, 12);

    expect(slot('bumgore').hasAttribute('data-dragging')).toBe(true);
    expect(slot('bumgore').style.transform).toBe('translate(190px, 2px)');
    expect(slot('kkkontemp').getAttribute('data-drop')).toBe('after');
    expect(stored()).toBe('["bumgore","d_ticker","kkkontemp"]');

    release();
    expect(pinnedOrder()).toEqual(['d_ticker', 'kkkontemp', 'bumgore']);
    expect(stored()).toBe('["d_ticker","kkkontemp","bumgore"]');
    expect(document.querySelector('[data-dragging], [data-drop]')).toBeNull();

    fireEvent.click(chipOf('bumgore')); // the click a browser fires right after pointerup
    expect(onChange).not.toHaveBeenCalled();
    await new Promise((resolve) => setTimeout(resolve, 0));
    fireEvent.click(chipOf('bumgore'));
    expect(onChange).toHaveBeenCalledWith(['bumgore']);
  });

  it('dragging backward lands before the target', () => {
    renderSelector(['bumgore', 'd_ticker', 'kkkontemp']);
    press('kkkontemp');
    moveTo(chipOf('bumgore'), -150, 10);
    expect(slot('bumgore').getAttribute('data-drop')).toBe('before');
    release();
    expect(pinnedOrder()).toEqual(['kkkontemp', 'bumgore', 'd_ticker']);
  });

  it('a press that moves less than 5px stays a click', () => {
    const { onChange } = renderSelector(['bumgore', 'd_ticker']);
    press('bumgore');
    moveTo(chipOf('d_ticker'), 13, 12);
    expect(document.querySelector('[data-dragging]')).toBeNull();
    release();
    fireEvent.click(chipOf('bumgore'));
    expect(pinnedOrder()).toEqual(['bumgore', 'd_ticker']);
    expect(onChange).toHaveBeenCalledWith(['bumgore']);
  });

  it.each([
    [15, 10, true],
    [10, 15, true],
    [14, 10, false],
    [10, 14, false],
  ])('a press at (10, 10) moved to (%i, %i): drag is %s (5px in any direction)', (x, y, isDrag) => {
    renderSelector(['bumgore', 'd_ticker']);
    press('bumgore');
    moveTo(null, x, y);
    expect(slot('bumgore').hasAttribute('data-dragging')).toBe(isDrag);
    release();
  });

  it('dropping anywhere but a pinned chip changes nothing', () => {
    const { onChange } = renderSelector(['bumgore', 'd_ticker']);
    press('bumgore');
    moveTo(screen.getByRole('button', { name: /@aether/ }), 300, 10);
    expect(slot('bumgore').hasAttribute('data-dragging')).toBe(true);
    expect(document.querySelector('[data-drop]')).toBeNull();
    release();
    press('bumgore');
    moveTo(null, 10, 300);
    release();
    expect(pinnedOrder()).toEqual(['bumgore', 'd_ticker']);
    expect(stored()).toBe('["bumgore","d_ticker"]');
    expect(onChange).not.toHaveBeenCalled();
  });

  it('the click guard clears by itself when no click follows the drag', async () => {
    const { onChange } = renderSelector(['bumgore', 'd_ticker']);
    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    release();
    await new Promise((resolve) => setTimeout(resolve, 0));
    fireEvent.click(chipOf('d_ticker'));
    expect(onChange).toHaveBeenCalledWith(['d_ticker']);
  });

  it('Escape and pointercancel abandon the drag', () => {
    renderSelector(['bumgore', 'd_ticker']);
    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    fireEvent.keyDown(document.body, { key: 'Escape' });
    expect(document.querySelector('[data-dragging], [data-drop]')).toBeNull();
    release();
    expect(pinnedOrder()).toEqual(['bumgore', 'd_ticker']);

    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    fireEvent.pointerCancel(document.body, { pointerId: 1 });
    expect(document.querySelector('[data-dragging], [data-drop]')).toBeNull();
    expect(pinnedOrder()).toEqual(['bumgore', 'd_ticker']);
  });

  it('a key other than Escape leaves the drag alone, and the row text is not selectable meanwhile', () => {
    renderSelector(['bumgore', 'd_ticker']);
    expect(slot('bumgore').closest('.select-none')).toBeNull();
    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    fireEvent.keyDown(document.body, { key: 'a' });
    expect(slot('bumgore').hasAttribute('data-dragging')).toBe(true);
    expect(slot('bumgore').closest('.select-none')).not.toBeNull();
    release();
    expect(slot('bumgore').closest('.select-none')).toBeNull();
  });

  it('after Escape the click fired by the release is swallowed, and only that one', async () => {
    const { onChange } = renderSelector(['bumgore', 'd_ticker']);
    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    fireEvent.keyDown(document.body, { key: 'Escape' });
    moveTo(chipOf('d_ticker'), 125, 10); // the button is still down: the drag must not come back
    expect(document.querySelector('[data-dragging], [data-drop]')).toBeNull();
    release();
    fireEvent.click(chipOf('bumgore'));
    expect(onChange).not.toHaveBeenCalled();
    expect(stored()).toBe('["bumgore","d_ticker"]');
    await new Promise((resolve) => setTimeout(resolve, 0));
    fireEvent.click(chipOf('bumgore'));
    expect(onChange).toHaveBeenCalledWith(['bumgore']);
  });

  it('a drag that only hits its own slot has no target and stores nothing', () => {
    renderSelector(['bumgore', 'd_ticker']);
    const setItem = vi.spyOn(Storage.prototype, 'setItem');
    press('bumgore');
    moveTo(chipOf('bumgore'), 16, 10); // a browser reports the slot itself on the first move
    expect(slot('bumgore').hasAttribute('data-dragging')).toBe(true);
    expect(document.querySelector('[data-drop]')).toBeNull();
    release();
    expect(setItem).not.toHaveBeenCalled();
  });

  it('a move without a pressed button abandons the drag (its release was missed)', () => {
    const { onChange } = renderSelector(['bumgore', 'd_ticker']);
    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    fireEvent.pointerMove(document.body, { clientX: 125, clientY: 10, pointerId: 1, buttons: 0 });
    expect(document.querySelector('[data-dragging], [data-drop]')).toBeNull();
    moveTo(chipOf('d_ticker'), 130, 10); // that press is over: a later one must not bring it back
    expect(document.querySelector('[data-dragging]')).toBeNull();
    release();
    expect(stored()).toBe('["bumgore","d_ticker"]');
    fireEvent.click(chipOf('bumgore'));
    expect(onChange).toHaveBeenCalledWith(['bumgore']);
  });

  it('drops on the chip under the pointer at the release, not on the last one the pointer moved over', () => {
    renderSelector(['bumgore', 'd_ticker', 'kkkontemp']);
    const at: [number, number][] = [];
    document.elementFromPoint = (x, y) => {
      at.push([x, y]);
      return under;
    };
    const releaseOver = (target: Element | null) => {
      under = target; // the page scrolled under a still pointer
      fireEvent.pointerUp(document.body, { clientX: 120, clientY: 10, pointerId: 1 });
      expect(at.at(-1)).toEqual([120, 10]);
    };

    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    releaseOver(null);
    expect(pinnedOrder()).toEqual(['bumgore', 'd_ticker', 'kkkontemp']);

    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    releaseOver(chipOf('bumgore'));
    expect(pinnedOrder()).toEqual(['bumgore', 'd_ticker', 'kkkontemp']);

    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    releaseOver(chipOf('kkkontemp'));
    expect(pinnedOrder()).toEqual(['d_ticker', 'kkkontemp', 'bumgore']);
    expect(stored()).toBe('["d_ticker","kkkontemp","bumgore"]');
  });

  it('a new press clears a drag whose release was missed', () => {
    const { onChange } = renderSelector(['bumgore', 'd_ticker']);
    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    press('d_ticker');
    expect(document.querySelector('[data-dragging], [data-drop]')).toBeNull();
    release();
    fireEvent.click(chipOf('d_ticker'));
    expect(onChange).toHaveBeenCalledWith(['d_ticker']);
    expect(stored()).toBe('["bumgore","d_ticker"]');
  });

  it('the release or cancel of another pointer does not end the drag', () => {
    renderSelector(['bumgore', 'd_ticker']);
    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    fireEvent.pointerUp(document.body, { pointerId: 2 });
    fireEvent.pointerCancel(document.body, { pointerId: 2 });
    expect(slot('bumgore').hasAttribute('data-dragging')).toBe(true);
    expect(pinnedOrder()).toEqual(['bumgore', 'd_ticker']);
    release();
    expect(pinnedOrder()).toEqual(['d_ticker', 'bumgore']);
  });

  it('removes its window listeners when the selector unmounts mid-drag', () => {
    const { unmount } = renderSelector(['bumgore', 'd_ticker']);
    const removed = vi.spyOn(window, 'removeEventListener');
    press('bumgore');
    moveTo(chipOf('d_ticker'), 120, 10);
    unmount();
    expect(removed.mock.calls.map(([type]) => type)).toEqual(expect.arrayContaining(['pointermove', 'pointerup', 'pointercancel', 'keydown']));
    release();
    expect(stored()).toBe('["bumgore","d_ticker"]');
  });

  it('ignores other buttons and other pointers', () => {
    renderSelector(['bumgore', 'd_ticker']);
    fireEvent.pointerDown(chipOf('bumgore'), { clientX: 10, clientY: 10, pointerId: 1, button: 2, isPrimary: true });
    moveTo(chipOf('d_ticker'), 120, 10);
    expect(document.querySelector('[data-dragging]')).toBeNull();
    release();

    press('bumgore');
    under = chipOf('d_ticker');
    fireEvent.pointerMove(document.body, { clientX: 120, clientY: 10, pointerId: 2, buttons: 1 });
    expect(document.querySelector('[data-dragging]')).toBeNull();
    fireEvent.pointerUp(document.body, { pointerId: 2 });
    release();

    fireEvent.pointerDown(chipOf('bumgore'), { clientX: 10, clientY: 10, pointerId: 1, button: 0, isPrimary: false }); // a second finger
    moveTo(chipOf('d_ticker'), 120, 10);
    expect(document.querySelector('[data-dragging]')).toBeNull();
    release();
    expect(pinnedOrder()).toEqual(['bumgore', 'd_ticker']);
  });

  it('only pinned chips sit in a drag slot, and one pin alone is not draggable', () => {
    renderSelector(['bumgore', 'd_ticker']);
    expect(screen.getByRole('button', { name: /@aether/ }).closest('[data-pin-source]')).toBeNull();
    expect(slot('bumgore').className).toContain('touch-pan-y');
    expect(chipOf('bumgore').getAttribute('title')).toBe('@bumgore · 끌어서 순서 변경 (Shift+←/→)');
    expect(screen.getByRole('button', { name: /@aether/ }).getAttribute('title')).toBe('@aether');
  });

  it('one pin alone keeps every touch gesture and cannot be dragged', () => {
    renderSelector(['bumgore']);
    expect(slot('bumgore').className).not.toContain('touch-pan-y');
    press('bumgore');
    moveTo(screen.getByRole('button', { name: /@aether/ }), 300, 10);
    expect(document.querySelector('[data-dragging]')).toBeNull();
    release();
  });

  it('Shift+→ and Shift+← move the focused pinned chip, keep focus, and announce the place', () => {
    const { onChange } = renderSelector(['bumgore', 'gone', 'd_ticker', 'kkkontemp']);
    chipOf('bumgore').focus();

    shift('bumgore', 'ArrowRight');
    expect(pinnedOrder()).toEqual(['d_ticker', 'bumgore', 'kkkontemp']);
    expect(document.activeElement).toBe(chipOf('bumgore'));
    expect(screen.getByText('3개 중 2번째로 옮겼습니다').getAttribute('aria-live')).toBe('polite');

    shift('bumgore', 'ArrowRight');
    shift('bumgore', 'ArrowRight'); // already last: stays
    expect(pinnedOrder()).toEqual(['d_ticker', 'kkkontemp', 'bumgore']);
    expect(document.activeElement).toBe(chipOf('bumgore'));
    expect(stored()).toBe('["gone","d_ticker","kkkontemp","bumgore"]');

    shift('bumgore', 'ArrowLeft');
    expect(pinnedOrder()).toEqual(['d_ticker', 'bumgore', 'kkkontemp']);
    expect(screen.getByText('3개 중 2번째로 옮겼습니다')).toBeTruthy();

    fireEvent.keyDown(chipOf('bumgore'), { key: 'ArrowRight' }); // no Shift
    fireEvent.keyDown(screen.getByRole('button', { name: /@aether/ }), { key: 'ArrowRight', shiftKey: true }); // not pinned
    expect(pinnedOrder()).toEqual(['d_ticker', 'bumgore', 'kkkontemp']);
    expect(onChange).not.toHaveBeenCalled();
  });

  it('Shift+arrow on a pinned chip is taken from the browser; at the end of the row it announces nothing', () => {
    renderSelector(['bumgore', 'd_ticker']);
    expect(shift('d_ticker', 'ArrowRight')).toBe(false); // false: default prevented (text selection)
    expect(screen.queryByText(/번째로 옮겼습니다/)).toBeNull();
    expect(shift('d_ticker', 'ArrowLeft')).toBe(false);
    expect(screen.getByText('2개 중 1번째로 옮겼습니다')).toBeTruthy();
  });

  it.each(['altKey', 'ctrlKey', 'metaKey'])('Shift+arrow with %s is left to the browser', (modifier) => {
    renderSelector(['bumgore', 'd_ticker']);
    const notPrevented = fireEvent.keyDown(chipOf('bumgore'), { key: 'ArrowRight', shiftKey: true, [modifier]: true });
    expect(notPrevented).toBe(true);
    expect(pinnedOrder()).toEqual(['bumgore', 'd_ticker']);
  });

  it('Shift+→ keeps moving the chip while the dropdown is open', () => {
    renderSelector(['bumgore', 'd_ticker', 'kkkontemp']);
    fireEvent.click(screen.getByRole('button', { name: /채널 검색/ }));
    chipOf('bumgore').focus();
    shift('bumgore', 'ArrowRight');
    expect(pinnedOrder()).toEqual(['d_ticker', 'bumgore', 'kkkontemp']);
    shift('bumgore', 'ArrowRight');
    expect(pinnedOrder()).toEqual(['d_ticker', 'kkkontemp', 'bumgore']);
    expect(stored()).toBe('["d_ticker","kkkontemp","bumgore"]');
    expect(screen.getByText('3개 중 3번째로 옮겼습니다')).toBeTruthy();
    expect(screen.getByRole('listbox')).toBeTruthy();
  });
});
