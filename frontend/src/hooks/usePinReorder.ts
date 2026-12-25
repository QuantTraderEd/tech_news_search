/**
 * I4-3: reorder the pinned chips of a chip row by dragging or with Shift+←/→.
 *
 * - Pointer Events, not HTML5 drag: Firefox does not start a native drag on a `<button>`, and touch needs the same code.
 * - On touch (`touch-pan-y`) a swipe that starts vertically scrolls: the browser takes it over with `pointercancel`,
 *   which abandons the drag. One that starts sideways is a drag and may then go to any line of the row.
 * - Knows nothing about storage: it only calls `onMove`.
 */

import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';

/** A press becomes a drag once the pointer is this far (px) from where it went down. Below that it stays a click. */
export const PIN_DRAG_THRESHOLD_PX = 5;

export interface PinSlotProps {
  'data-pin-source': string;
  'data-dragging'?: '';
  'data-drop'?: 'before' | 'after';
  className: string;
  style?: CSSProperties;
  onPointerDown: (event: ReactPointerEvent<HTMLElement>) => void;
  onKeyDown: (event: ReactKeyboardEvent<HTMLElement>) => void;
}

export interface PinReorder {
  /** Source being dragged, or null. */
  dragging: string | null;
  /** Spread on the chip row. */
  rowProps: { onClickCapture: (event: ReactMouseEvent<HTMLElement>) => void };
  /** Spread on the element that wraps one pinned chip (the slot). */
  slotProps: (source: string) => PinSlotProps;
  /** Text for an `aria-live` region after a keyboard move. Empty at first. */
  announcement: string;
}

interface DragState {
  source: string;
  dx: number;
  dy: number;
  /** Source of the slot under the pointer, or null. */
  over: string | null;
}

const SLOT_CLASS = 'inline-flex max-w-full shrink-0 rounded-full';

/**
 * Band on the side of the target slot where the chip will land. `::after` repeats it above the dragged chip (`z-10`),
 * which may cover the slot's own. The slot itself stays below: its chip would hide the dragged one.
 */
const DROP_CLASS =
  'relative data-[drop=before]:shadow-[-4px_0_0_0_var(--color-amber-500)] data-[drop=after]:shadow-[4px_0_0_0_var(--color-amber-500)] after:absolute after:inset-0 after:z-20 after:rounded-full after:[box-shadow:inherit]';

function pinSourceAt(x: number, y: number): string | null {
  return document.elementFromPoint(x, y)?.closest('[data-pin-source]')?.getAttribute('data-pin-source') ?? null;
}

/** `visible`: sources of the pins drawn in the row, in order. `onMove(source, target)`: move `source` to `target`'s place. */
export function usePinReorder(visible: readonly string[], onMove: (source: string, target: string) => void): PinReorder {
  const [drag, setDrag] = useState<DragState | null>(null);
  const [announcement, setAnnouncement] = useState('');
  /** Removes the `window` listeners of the current press; null when no pointer is down. */
  const detachRef = useRef<(() => void) | null>(null);
  const swallowClickRef = useRef(false);

  useEffect(() => () => detachRef.current?.(), []);

  const sortable = visible.length > 1;

  const startPress = (source: string, event: ReactPointerEvent<HTMLElement>) => {
    if (!sortable || event.button !== 0 || !event.isPrimary) return;
    // A press whose release never reached the page may have left its listeners and drag marks.
    detachRef.current?.();
    setDrag(null);
    const { pointerId, clientX: startX, clientY: startY } = event;
    let dragged = false;
    let abandoned = false;
    let over: string | null = null;

    const targetAt = (e: PointerEvent) => {
      const hit = pinSourceAt(e.clientX, e.clientY);
      // On the first move the dragged slot does not have `pointer-events: none` yet, so it can hit itself.
      return hit === source ? null : hit;
    };
    const onPointerMove = (e: PointerEvent) => {
      if (e.pointerId !== pointerId) return;
      if (e.buttons === 0) {
        // The release was missed. Its click is long gone, so there is none to swallow.
        detach();
        setDrag(null);
        return;
      }
      if (abandoned) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      if (!dragged && Math.hypot(dx, dy) < PIN_DRAG_THRESHOLD_PX) return;
      dragged = true;
      over = targetAt(e);
      setDrag({ source, dx, dy, over });
    };
    const abandon = () => {
      abandoned = true;
      over = null;
      setDrag(null);
    };
    const release = () => {
      detach();
      if (!dragged) return;
      setDrag(null);
      // The browser may fire `click` right after `pointerup`. The timer clears the flag when it does not reach the row.
      swallowClickRef.current = true;
      window.setTimeout(() => {
        swallowClickRef.current = false;
      }, 0);
      if (over !== null) onMove(source, over);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (e.pointerId !== pointerId) return;
      // The page may have scrolled under a still pointer since the last move.
      if (dragged && !abandoned) over = targetAt(e);
      release();
    };
    const onPointerCancel = (e: PointerEvent) => {
      if (e.pointerId !== pointerId) return;
      abandon();
      release();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      // Keep listening until the button is released: that release still fires a `click` to swallow.
      if (e.key === 'Escape' && dragged) abandon();
    };
    const detach = () => {
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      window.removeEventListener('pointercancel', onPointerCancel);
      window.removeEventListener('keydown', onKeyDown);
      detachRef.current = null;
    };

    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    window.addEventListener('pointercancel', onPointerCancel);
    window.addEventListener('keydown', onKeyDown);
    detachRef.current = detach;
  };

  const moveByKey = (source: string, event: ReactKeyboardEvent<HTMLElement>) => {
    if (!event.shiftKey || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault(); // Shift+arrow would extend a text selection
    const to = visible.indexOf(source) + (event.key === 'ArrowRight' ? 1 : -1);
    const target = visible[to];
    if (target === undefined) return;
    onMove(source, target);
    setAnnouncement(`${visible.length}개 중 ${to + 1}번째로 옮겼습니다`);
  };

  const onClickCapture = (event: ReactMouseEvent<HTMLElement>) => {
    if (!swallowClickRef.current) return;
    swallowClickRef.current = false;
    event.preventDefault();
    event.stopPropagation();
  };

  const slotProps = (source: string): PinSlotProps => {
    const isDragging = drag?.source === source;
    const props: PinSlotProps = {
      'data-pin-source': source,
      className: [
        SLOT_CLASS,
        sortable && 'touch-pan-y cursor-grab [&>button]:cursor-grab',
        isDragging && 'pointer-events-none relative z-10 opacity-70',
      ]
        .filter(Boolean)
        .join(' '),
      onPointerDown: (event) => startPress(source, event),
      onKeyDown: (event) => moveByKey(source, event),
    };
    if (isDragging) {
      props['data-dragging'] = '';
      props.style = { transform: `translate(${drag.dx}px, ${drag.dy}px)` };
    }
    if (drag?.over === source) {
      props.className += ` ${DROP_CLASS}`;
      props['data-drop'] = visible.indexOf(drag.source) < visible.indexOf(source) ? 'after' : 'before';
    }
    return props;
  };

  return { dragging: drag?.source ?? null, rowProps: { onClickCapture }, slotProps, announcement };
}
