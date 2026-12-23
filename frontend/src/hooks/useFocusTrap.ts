import { useEffect, type RefObject } from 'react';

export const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

/**
 * While `active`, keeps Tab / Shift+Tab inside `containerRef.current`. It only acts at the edges; moves between
 * controls inside the container are left to the browser. The container is read on every key press, so its content
 * (and the ref object itself) may change while the trap is active.
 */
export function useFocusTrap(containerRef: RefObject<HTMLElement | null>, active: boolean): void {
  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Tab' || event.altKey || event.ctrlKey || event.metaKey) return;
      const container = containerRef.current;
      if (container === null) return;

      const focusables = Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR));
      const current = document.activeElement;
      if (current !== null && container.contains(current)) {
        // Compare positions instead of looking `current` up in the list: it may be a tabindex=-1 heading.
        const ahead = event.shiftKey ? Node.DOCUMENT_POSITION_PRECEDING : Node.DOCUMENT_POSITION_FOLLOWING;
        if (focusables.some((element) => (current.compareDocumentPosition(element) & ahead) !== 0)) return;
      }

      // At an edge, outside the container (e.g. the focused control was removed), or nothing to focus.
      event.preventDefault();
      focusables.at(event.shiftKey ? -1 : 0)?.focus();
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [containerRef, active]);
}
