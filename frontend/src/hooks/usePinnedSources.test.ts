import { act, fireEvent, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { PIN_STORAGE_KEYS } from '../utils/pinnedSources';
import { usePinnedSources } from './usePinnedSources';

const KEY = PIN_STORAGE_KEYS.telegram;

describe('usePinnedSources', () => {
  beforeEach(() => window.localStorage.clear());
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it('starts from the stored list and writes every toggle', () => {
    window.localStorage.setItem(KEY, '["bumgore"]');
    const { result } = renderHook(() => usePinnedSources('telegram'));
    expect(result.current.pins).toEqual(['bumgore']);
    expect(result.current.layoutPins).toEqual(['bumgore']);

    act(() => result.current.toggle('d_ticker'));
    expect(result.current.pins).toEqual(['bumgore', 'd_ticker']);
    expect(result.current.layoutPins).toEqual(['bumgore', 'd_ticker']);
    expect(window.localStorage.getItem(KEY)).toBe('["bumgore","d_ticker"]');

    act(() => result.current.toggle('bumgore'));
    act(() => result.current.toggle('d_ticker'));
    expect(result.current.pins).toEqual([]);
    expect(window.localStorage.getItem(KEY)).toBeNull();
  });

  it('keeps the two kinds apart', () => {
    const telegram = renderHook(() => usePinnedSources('telegram'));
    const twitter = renderHook(() => usePinnedSources('twitter'));
    act(() => telegram.result.current.toggle('bumgore'));
    expect(twitter.result.current.pins).toEqual([]);
    expect(window.localStorage.getItem(PIN_STORAGE_KEYS.twitter)).toBeNull();
  });

  it('starts empty on broken stored data and leaves it until a toggle', () => {
    window.localStorage.setItem(KEY, '{broken');
    const { result } = renderHook(() => usePinnedSources('telegram'));
    expect(result.current.pins).toEqual([]);
    expect(window.localStorage.getItem(KEY)).toBe('{broken');
    act(() => result.current.toggle('bumgore'));
    expect(window.localStorage.getItem(KEY)).toBe('["bumgore"]');
  });

  it('follows a change made in another browser tab', () => {
    const { result } = renderHook(() => usePinnedSources('telegram'));
    act(() => {
      window.localStorage.setItem(KEY, '["valjuman"]');
      window.dispatchEvent(new StorageEvent('storage', { key: KEY, newValue: '["valjuman"]' }));
    });
    expect(result.current.pins).toEqual(['valjuman']);

    act(() => {
      window.dispatchEvent(new StorageEvent('storage', { key: PIN_STORAGE_KEYS.twitter, newValue: '["x"]' }));
    });
    expect(result.current.pins).toEqual(['valjuman']);

    act(() => {
      window.localStorage.clear();
      window.dispatchEvent(new StorageEvent('storage', { key: null }));
    });
    expect(result.current.pins).toEqual([]);
  });

  it('a toggle after a change from another browser tab keeps that change', () => {
    const { result } = renderHook(() => usePinnedSources('telegram'));
    act(() => {
      window.localStorage.setItem(KEY, '["valjuman"]');
      window.dispatchEvent(new StorageEvent('storage', { key: KEY, newValue: '["valjuman"]' }));
    });
    act(() => result.current.toggle('bumgore'));
    expect(window.localStorage.getItem(KEY)).toBe('["valjuman","bumgore"]');
  });

  it('works in memory when storage throws', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new DOMException('denied', 'SecurityError');
    });
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });
    const { result } = renderHook(() => usePinnedSources('telegram'));
    expect(result.current.pins).toEqual([]);
    act(() => result.current.toggle('bumgore'));
    act(() => result.current.toggle('d_ticker'));
    expect(result.current.pins).toEqual(['bumgore', 'd_ticker']);
  });

  it('unpins the last pin in memory when storage refuses to remove the key', () => {
    window.localStorage.setItem(KEY, '["bumgore"]');
    vi.spyOn(Storage.prototype, 'removeItem').mockImplementation(() => {
      throw new DOMException('denied', 'SecurityError');
    });
    const { result } = renderHook(() => usePinnedSources('telegram'));
    act(() => result.current.toggle('bumgore'));
    expect(result.current.pins).toEqual([]);
  });

  it('holds layoutPins still while held and catches up on release', () => {
    const { result } = renderHook(() => usePinnedSources('telegram'));
    act(() => result.current.hold(true));
    act(() => result.current.toggle('bumgore'));
    expect(result.current.pins).toEqual(['bumgore']);
    expect(result.current.layoutPins).toEqual([]);
    expect(window.localStorage.getItem(KEY)).toBe('["bumgore"]');
    act(() => result.current.hold(false));
    expect(result.current.layoutPins).toEqual(['bumgore']);
  });

  it('a second hold(true) keeps the layout of the first one', () => {
    const { result } = renderHook(() => usePinnedSources('telegram'));
    act(() => result.current.hold(true));
    act(() => result.current.toggle('bumgore'));
    act(() => result.current.hold(true));
    expect(result.current.layoutPins).toEqual([]);
  });

  it('a change from another browser tab while held updates pins only; layoutPins follows on release', () => {
    window.localStorage.setItem(KEY, '["bumgore"]');
    const { result } = renderHook(() => usePinnedSources('telegram'));
    act(() => result.current.hold(true));
    act(() => {
      window.localStorage.setItem(KEY, '["valjuman","bumgore"]');
      window.dispatchEvent(new StorageEvent('storage', { key: KEY, newValue: '["valjuman","bumgore"]' }));
    });
    expect(result.current.pins).toEqual(['valjuman', 'bumgore']);
    expect(result.current.layoutPins).toEqual(['bumgore']);
    act(() => result.current.hold(false));
    expect(result.current.layoutPins).toEqual(['valjuman', 'bumgore']);
  });

  it('stops listening to other browser tabs after unmount', () => {
    const added = vi.spyOn(window, 'addEventListener');
    const removed = vi.spyOn(window, 'removeEventListener');
    const { unmount } = renderHook(() => usePinnedSources('telegram'));
    const onStorage = added.mock.calls.filter(([type]) => type === 'storage').map(([, handler]) => handler);
    expect(onStorage).toHaveLength(1);
    expect(removed).not.toHaveBeenCalledWith('storage', onStorage[0]);
    unmount();
    expect(removed).toHaveBeenCalledWith('storage', onStorage[0]);
  });

  it('move reorders the pins and writes them', () => {
    window.localStorage.setItem(KEY, '["bumgore","gone","d_ticker"]');
    const { result } = renderHook(() => usePinnedSources('telegram'));
    act(() => result.current.move('bumgore', 'd_ticker'));
    expect(result.current.pins).toEqual(['gone', 'd_ticker', 'bumgore']);
    expect(result.current.layoutPins).toEqual(['gone', 'd_ticker', 'bumgore']);
    expect(window.localStorage.getItem(KEY)).toBe('["gone","d_ticker","bumgore"]');
    act(() => result.current.move('bumgore', 'missing'));
    expect(window.localStorage.getItem(KEY)).toBe('["gone","d_ticker","bumgore"]');
  });

  it('move while held reorders the held layout too, in one render; a held toggle still waits', () => {
    window.localStorage.setItem(KEY, '["bumgore","d_ticker","kkkontemp"]');
    let renders = 0;
    const { result } = renderHook(() => {
      renders += 1;
      return usePinnedSources('telegram');
    });
    act(() => result.current.hold(true));
    act(() => result.current.toggle('valjuman'));
    const before = renders;
    act(() => result.current.move('bumgore', 'd_ticker'));
    expect(renders - before).toBe(1);
    expect(result.current.layoutPins).toEqual(['d_ticker', 'bumgore', 'kkkontemp']);
    expect(result.current.pins).toEqual(['d_ticker', 'bumgore', 'kkkontemp', 'valjuman']);
    expect(window.localStorage.getItem(KEY)).toBe('["d_ticker","bumgore","kkkontemp","valjuman"]');

    act(() => result.current.hold(false));
    expect(result.current.layoutPins).toEqual(['d_ticker', 'bumgore', 'kkkontemp', 'valjuman']);
  });

  it('changes pins and layoutPins in the same render (layoutPins never trails by a commit)', () => {
    let renders = 0;
    const { result } = renderHook(() => {
      renders += 1;
      return usePinnedSources('telegram');
    });
    const before = renders;
    act(() => result.current.toggle('bumgore'));
    expect(result.current.layoutPins).toEqual(['bumgore']);
    expect(renders - before).toBe(1);
  });

  it('keeps toggle, move and hold stable across renders', () => {
    const { result, rerender } = renderHook(() => usePinnedSources('telegram'));
    const { toggle, move, hold } = result.current;
    act(() => toggle('bumgore'));
    rerender();
    expect(result.current.toggle).toBe(toggle);
    expect(result.current.move).toBe(move);
    expect(result.current.hold).toBe(hold);
  });
});

describe('usePinnedSources: a press that closes the dropdown (I4-3)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    window.localStorage.clear();
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  const down = (pointerId = 1) => fireEvent.pointerDown(document.body, { pointerId });
  const touchDown = (pointerId: number, isPrimary: boolean) =>
    fireEvent.pointerDown(document.body, { pointerId, pointerType: 'touch', isPrimary });
  const up = (pointerId = 1) => fireEvent.pointerUp(document.body, { pointerId });
  const cancel = (pointerId = 1) => fireEvent.pointerCancel(document.body, { pointerId });
  const click = () => fireEvent.click(document.body);
  const wait = (ms: number) => act(() => vi.advanceTimersByTime(ms));

  /** Dropdown open, `bumgore` pinned in it: the layout is still empty. */
  function heldWithOnePin() {
    const rendered = renderHook(() => usePinnedSources('telegram'));
    act(() => rendered.result.current.hold(true));
    act(() => rendered.result.current.toggle('bumgore'));
    const { result } = rendered;
    return { ...rendered, hold: (held: boolean) => act(() => result.current.hold(held)), layout: () => result.current.layoutPins };
  }

  it('releases the layout after the click of that press, however long the press is', () => {
    const { hold, layout } = heldWithOnePin();
    down();
    hold(false);
    wait(5000);
    expect(layout()).toEqual([]);
    up();
    expect(layout()).toEqual([]);
    click();
    expect(layout()).toEqual(['bumgore']);
  });

  it('listens for that click in the bubble phase, so the clicked chip handles it before the layout changes', () => {
    // Not checked by reading the layout during the click: `act` would hide a release that came too early.
    const added = vi.spyOn(window, 'addEventListener');
    const removed = vi.spyOn(window, 'removeEventListener');
    const { unmount } = heldWithOnePin();
    const clicks = added.mock.calls.filter(([type]) => type === 'click');
    expect(clicks).toEqual([['click', expect.any(Function)]]);
    unmount();
    expect(removed.mock.calls.filter(([type]) => type === 'click')).toEqual(clicks);
  });

  it('releases the layout by itself when no click follows the release', () => {
    const { hold, layout } = heldWithOnePin();
    down();
    hold(false);
    up();
    wait(100); // a touch click may come a moment after pointerup
    expect(layout()).toEqual([]);
    wait(250);
    expect(layout()).toEqual(['bumgore']);
  });

  it('releases the layout at once on pointercancel', () => {
    const { hold, layout } = heldWithOnePin();
    down();
    hold(false);
    cancel();
    expect(layout()).toEqual(['bumgore']);
  });

  it('a new press while the release waits puts it off until that press is over', () => {
    const { hold, layout } = heldWithOnePin();
    down();
    hold(false);
    up();
    wait(300);
    down();
    wait(5000);
    click(); // the late click of the first press
    expect(layout()).toEqual([]);
    up();
    wait(300);
    expect(layout()).toEqual([]);
    click();
    expect(layout()).toEqual(['bumgore']);
  });

  it('waits until every pointer is up', () => {
    const { hold, layout } = heldWithOnePin();
    down(1);
    hold(false);
    down(2);
    up(2);
    wait(5000);
    expect(layout()).toEqual([]);
    down(3);
    cancel(3);
    expect(layout()).toEqual([]);
    up(1);
    click();
    expect(layout()).toEqual(['bumgore']);
  });

  it('a touch whose pointerup never came does not hold the layout after the next touch', () => {
    const { result } = renderHook(() => usePinnedSources('telegram'));
    touchDown(2, true);
    act(() => result.current.hold(true));
    act(() => result.current.toggle('bumgore'));
    touchDown(3, true);
    act(() => result.current.hold(false));
    expect(result.current.layoutPins).toEqual([]);
    up(3);
    click();
    expect(result.current.layoutPins).toEqual(['bumgore']);
    expect(result.current.layoutPins).toEqual(result.current.pins);
  });

  it('a second finger does not end the press of the first one', () => {
    const { hold, layout } = heldWithOnePin();
    touchDown(2, true);
    hold(false);
    touchDown(3, false);
    up(3);
    click();
    wait(5000);
    expect(layout()).toEqual([]);
    up(2);
    click();
    expect(layout()).toEqual(['bumgore']);
  });

  it('a primary press of another pointer type does not end a touch', () => {
    const { hold, layout } = heldWithOnePin();
    touchDown(2, true);
    hold(false);
    fireEvent.pointerDown(document.body, { pointerId: 1, pointerType: 'mouse', isPrimary: true });
    up(1);
    click();
    wait(5000);
    expect(layout()).toEqual([]);
    up(2);
    click();
    expect(layout()).toEqual(['bumgore']);
  });

  it('hold(true) while the release waits keeps the layout held', () => {
    const { hold, layout } = heldWithOnePin();
    down();
    hold(false);
    up();
    hold(true);
    wait(5000);
    click();
    expect(layout()).toEqual([]);
    hold(false);
    expect(layout()).toEqual(['bumgore']);
  });

  it('releases at once when no pointer is down, also right after a press', () => {
    const { hold, layout } = heldWithOnePin();
    down();
    up();
    hold(false);
    expect(layout()).toEqual(['bumgore']);
  });

  it('while the release waits, a move shows at once and toggles and other tabs still wait', () => {
    window.localStorage.setItem(KEY, '["d_ticker","kkkontemp"]');
    const { result } = renderHook(() => usePinnedSources('telegram'));
    act(() => result.current.hold(true));
    down();
    act(() => result.current.hold(false));
    act(() => result.current.toggle('bumgore'));
    act(() => result.current.move('d_ticker', 'kkkontemp'));
    expect(result.current.layoutPins).toEqual(['kkkontemp', 'd_ticker']);
    act(() => {
      window.localStorage.setItem(KEY, '["valjuman"]');
      window.dispatchEvent(new StorageEvent('storage', { key: KEY }));
    });
    expect(result.current.layoutPins).toEqual(['kkkontemp', 'd_ticker']);
    up();
    wait(350);
    expect(result.current.layoutPins).toEqual(['valjuman']);
    expect(result.current.layoutPins).toBe(result.current.pins);
  });

  it('unmounting while the release waits leaves no timer and no window listener', () => {
    const added = vi.spyOn(window, 'addEventListener');
    const removed = vi.spyOn(window, 'removeEventListener');
    const { hold, unmount } = heldWithOnePin();
    down();
    hold(false);
    up();
    expect(vi.getTimerCount()).toBe(1);
    unmount();
    expect(vi.getTimerCount()).toBe(0);
    for (const type of ['pointerdown', 'pointerup', 'pointercancel', 'click']) {
      const call = added.mock.calls.find(([t]) => t === type);
      expect(call, type).toBeDefined();
      expect(removed).toHaveBeenCalledWith(...call!);
    }
  });
});
