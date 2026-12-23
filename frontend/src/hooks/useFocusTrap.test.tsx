import { fireEvent, render, screen } from '@testing-library/react';
import { useRef } from 'react';
import { describe, expect, it } from 'vitest';

import { useFocusTrap } from './useFocusTrap';

function Harness({ active = true, single = false, empty = false }: { active?: boolean; single?: boolean; empty?: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  useFocusTrap(ref, active);
  return (
    <>
      <button>before</button>
      <div ref={ref}>
        <h2 tabIndex={-1}>title</h2>
        {!empty && <button>first</button>}
        {!empty && !single && (
          <>
            <a href="#x">middle</a>
            <button>last</button>
          </>
        )}
        <button disabled>disabled</button>
      </div>
      <button>after</button>
    </>
  );
}

const el = (name: string) => screen.getByText(name);
/** Presses Tab on `from` (focused first). True when the trap handled it (default prevented). */
const tab = (from: HTMLElement, shiftKey = false) => {
  from.focus();
  return !fireEvent.keyDown(from, { key: 'Tab', shiftKey });
};

describe('useFocusTrap', () => {
  it('wraps forward from the last enabled control to the first', () => {
    render(<Harness />);
    expect(tab(el('last'))).toBe(true);
    expect(document.activeElement).toBe(el('first'));
  });

  it('wraps backward from the first control to the last', () => {
    render(<Harness />);
    expect(tab(el('first'), true)).toBe(true);
    expect(document.activeElement).toBe(el('last'));
  });

  it('leaves moves between controls to the browser', () => {
    render(<Harness />);
    expect(tab(el('first'))).toBe(false);
    expect(tab(el('middle'), true)).toBe(false);
    expect(document.activeElement).toBe(el('middle'));
  });

  it('pulls focus in when it is outside the container', () => {
    render(<Harness />);
    expect(tab(el('after'))).toBe(true);
    expect(document.activeElement).toBe(el('first'));
    expect(tab(el('before'), true)).toBe(true);
    expect(document.activeElement).toBe(el('last'));
  });

  it('treats a tabindex=-1 element before the first control as the start', () => {
    render(<Harness />);
    expect(tab(el('title'), true)).toBe(true);
    expect(document.activeElement).toBe(el('last'));
    expect(tab(el('title'))).toBe(false);
  });

  it('keeps focus on the only control', () => {
    render(<Harness single />);
    expect(tab(el('first'))).toBe(true);
    expect(document.activeElement).toBe(el('first'));
    expect(tab(el('first'), true)).toBe(true);
    expect(document.activeElement).toBe(el('first'));
  });

  it('does nothing while inactive', () => {
    render(<Harness active={false} />);
    expect(tab(el('last'))).toBe(false);
    expect(document.activeElement).toBe(el('last'));
  });

  it('releases Tab once it is deactivated', () => {
    const { rerender } = render(<Harness />);
    expect(tab(el('last'))).toBe(true);
    rerender(<Harness active={false} />);
    expect(tab(el('last'))).toBe(false);
    expect(document.activeElement).toBe(el('last'));
  });

  it('holds focus in place when there is no enabled control', () => {
    render(<Harness empty />);
    for (const from of [el('title'), el('after')]) {
      expect(tab(from)).toBe(true);
      expect(tab(from, true)).toBe(true);
      expect(document.activeElement).toBe(from);
    }
  });

  it('ignores other keys and modified Tab', () => {
    render(<Harness />);
    el('last').focus();
    expect(fireEvent.keyDown(el('last'), { key: 'Enter' })).toBe(true);
    expect(fireEvent.keyDown(el('last'), { key: 'Tab', ctrlKey: true })).toBe(true);
    expect(document.activeElement).toBe(el('last'));
  });

  it.each(['altKey', 'metaKey'])('leaves %s+Tab to the system', (modifier) => {
    render(<Harness />);
    el('last').focus();
    expect(fireEvent.keyDown(el('last'), { key: 'Tab', [modifier]: true })).toBe(true);
    expect(document.activeElement).toBe(el('last'));
  });
});
