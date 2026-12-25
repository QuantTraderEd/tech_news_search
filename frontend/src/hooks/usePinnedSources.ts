/**
 * I4-3: pinned detail sources of one kind, kept in this browser's `localStorage`.
 *
 * - Every storage access may throw (privacy mode, quota). Pins then live in memory for this page only.
 * - Pins missing from `/stats` are kept: this hook never compares the stored list with the source list.
 * - Changes made in another browser tab arrive through the `storage` event.
 */

import { useCallback, useEffect, useRef, useState } from 'react';

import { PIN_STORAGE_KEYS, movePin, parsePins, togglePin, type PinKind } from '../utils/pinnedSources';

export interface PinnedSources {
  /** Current pins in pin order. Pin icons are drawn from this. */
  pins: string[];
  /** Pins used for the chip row and list order. After `hold(true)` toggles wait until `hold(false)`; moves show at once. */
  layoutPins: string[];
  toggle: (source: string) => void;
  /** Move `source` to `target`'s place and store the new order. Applies to `layoutPins` even while held. */
  move: (source: string, target: string) => void;
  /** Pass to `MultiSelectDropdown`'s `onOpenChange`. */
  hold: (held: boolean) => void;
}

function readPins(kind: PinKind): string[] {
  try {
    return parsePins(window.localStorage.getItem(PIN_STORAGE_KEYS[kind]));
  } catch {
    return [];
  }
}

function writePins(kind: PinKind, pins: string[]): void {
  try {
    if (pins.length > 0) window.localStorage.setItem(PIN_STORAGE_KEYS[kind], JSON.stringify(pins));
    else window.localStorage.removeItem(PIN_STORAGE_KEYS[kind]);
  } catch {
    // Storage unavailable or full: the pins stay in memory.
  }
}

export function usePinnedSources(kind: PinKind): PinnedSources {
  const [pins, setPins] = useState(() => readPins(kind));
  // The pins at the moment `hold(true)` was called, plus later moves; null while not held.
  const [heldPins, setHeldPins] = useState<string[] | null>(null);
  // Latest pins for the callbacks, so they stay stable and storage is written outside state updaters.
  const pinsRef = useRef(pins);

  const apply = useCallback((next: string[]) => {
    pinsRef.current = next;
    setPins(next);
  }, []);

  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      // `key` is null when the whole storage was cleared.
      if (event.key === null || event.key === PIN_STORAGE_KEYS[kind]) apply(readPins(kind));
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, [kind, apply]);

  const toggle = useCallback(
    (source: string) => {
      const next = togglePin(pinsRef.current, source);
      writePins(kind, next);
      apply(next);
    },
    [kind, apply],
  );

  const move = useCallback(
    (source: string, target: string) => {
      const next = movePin(pinsRef.current, source, target);
      writePins(kind, next);
      apply(next);
      // Shift+arrow works on the chips while the dropdown is open: a frozen order would undo each move with the next one.
      setHeldPins((prev) => prev && movePin(prev, source, target));
    },
    [kind, apply],
  );

  const hold = useCallback((held: boolean) => {
    const current = pinsRef.current;
    setHeldPins((prev) => (held ? (prev ?? current) : null));
  }, []);

  // Derived here, not synced by an effect: a layout one commit late makes fast key repeats use the old order.
  return { pins, layoutPins: heldPins ?? pins, toggle, move, hold };
}
