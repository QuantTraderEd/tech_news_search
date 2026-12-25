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
  /**
   * Pins used for the chip row and list order. After `hold(true)` toggles wait until `hold(false)`; moves show at once.
   * A `hold(false)` while a pointer is down takes effect once that press is over.
   */
  layoutPins: string[];
  toggle: (source: string) => void;
  /** Move `source` to `target`'s place and store the new order. Applies to `layoutPins` even while held. */
  move: (source: string, target: string) => void;
  /** Pass to `MultiSelectDropdown`'s `onOpenChange`. */
  hold: (held: boolean) => void;
}

/** How long after `pointerup` a press counts as one without a `click` (a drag). A touch `click` comes in a later task. */
const CLICK_WAIT_MS = 350;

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
  /** Pointers that are down anywhere on the page: id to `pointerType`. */
  const pressedRef = useRef(new Map<number, string>());
  /** `hold(false)` came during a press and waits for the end of it. */
  const releasePendingRef = useRef(false);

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

  // A press outside the dropdown closes it before the press becomes a click. Laying the chips out again right then
  // would put another chip under the pointer, so the click would be lost or select that one.
  useEffect(() => {
    const pressed = pressedRef.current;
    let timer: number | undefined;
    const release = () => {
      window.clearTimeout(timer);
      if (!releasePendingRef.current) return;
      releasePendingRef.current = false;
      setHeldPins(null);
    };
    const onPointerDown = (event: PointerEvent) => {
      window.clearTimeout(timer);
      // A primary press means no other pointer of its type is down: one still listed lost its `pointerup`. Touch and pen
      // ids are new on every press, so nothing else would ever remove it.
      if (event.isPrimary) {
        pressed.forEach((type, id) => {
          if (type === event.pointerType) pressed.delete(id);
        });
      }
      pressed.set(event.pointerId, event.pointerType);
    };
    const onPointerUp = (event: PointerEvent) => {
      pressed.delete(event.pointerId);
      if (pressed.size > 0 || !releasePendingRef.current) return;
      window.clearTimeout(timer);
      timer = window.setTimeout(release, CLICK_WAIT_MS);
    };
    const onPointerCancel = (event: PointerEvent) => {
      pressed.delete(event.pointerId);
      if (pressed.size === 0) release();
    };
    const onClick = () => {
      if (pressed.size === 0) release();
    };
    // Capture: a handler that stops the event must not leave a pointer counted as down.
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('pointerup', onPointerUp, true);
    window.addEventListener('pointercancel', onPointerCancel, true);
    // Not capture: the clicked chip must get the event first.
    window.addEventListener('click', onClick);
    return () => {
      window.clearTimeout(timer);
      pressed.clear();
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('pointerup', onPointerUp, true);
      window.removeEventListener('pointercancel', onPointerCancel, true);
      window.removeEventListener('click', onClick);
    };
  }, []);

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
    releasePendingRef.current = !held && pressedRef.current.size > 0;
    if (releasePendingRef.current) return;
    const current = pinsRef.current;
    setHeldPins((prev) => (held ? (prev ?? current) : null));
  }, []);

  // Derived here, not synced by an effect: a layout one commit late makes fast key repeats use the old order.
  return { pins, layoutPins: heldPins ?? pins, toggle, move, hold };
}
