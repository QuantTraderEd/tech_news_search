import { act, renderHook } from '@testing-library/react';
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
    const { result, unmount } = renderHook(() => usePinnedSources('telegram'));
    unmount();
    window.localStorage.setItem(KEY, '["valjuman"]');
    // React ignores state updates after unmount, so a leaked listener shows only by reading the storage again.
    const getItem = vi.spyOn(Storage.prototype, 'getItem');
    act(() => {
      window.dispatchEvent(new StorageEvent('storage', { key: KEY, newValue: '["valjuman"]' }));
    });
    expect(getItem).not.toHaveBeenCalled();
    expect(result.current.pins).toEqual([]);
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
