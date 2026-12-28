import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { Header } from './Header';

function renderHeader() {
  render(
    <Header
      health={null}
      stats={null}
      healthError={null}
      loading={false}
      syncOpen={false}
      syncSection="sync"
      onOpenSync={vi.fn()}
      onCloseSync={vi.fn()}
      onSynced={vi.fn()}
      onTokensSaved={vi.fn()}
      briefingActive={false}
      onToggleBriefing={vi.fn()}
    />,
  );
  return { logo: screen.getByRole<HTMLAnchorElement>('link', { name: 'Tech Radar 홈' }) };
}

// fireEvent returns false when a handler cancelled the event. The address here is already "/", so jsdom stays put.
describe('Header home link (I4-5, I4-6)', () => {
  it('wraps the icon and the title in one link to the site home', () => {
    const { logo } = renderHeader();
    expect(logo.getAttribute('href')).toBe('/');
    expect(logo.href).toBe(`${window.location.origin}/`);
    expect(logo.hasAttribute('target')).toBe(false);
    expect(screen.getByText('Tech Radar').closest('a')).toBe(logo);
    expect(logo.querySelector('svg')!.closest('a')).toBe(logo);
    // The name carries the words on screen, so voice control can call the logo by what it shows.
    expect(logo.getAttribute('aria-label')).toContain(screen.getByText('Tech Radar').textContent);
  });

  it('leaves the right-click menu to the browser', () => {
    const { logo } = renderHeader();
    expect(fireEvent.contextMenu(logo)).toBe(true);
    expect(fireEvent.contextMenu(screen.getByText('Tech Radar'))).toBe(true);
  });

  it('a plain click is left to the browser, which loads the home page again (I4-6)', () => {
    const { logo } = renderHeader();
    for (const target of [logo, screen.getByText('Tech Radar'), logo.querySelector('svg')!]) {
      expect(fireEvent.click(target)).toBe(true);
    }
  });

  it.each([
    ['Ctrl', { ctrlKey: true }],
    ['Meta', { metaKey: true }],
    ['Shift', { shiftKey: true }],
    ['Alt', { altKey: true }],
    ['the middle button', { button: 1 }],
  ])('a click with %s is left to the browser', (_name, init) => {
    const { logo } = renderHeader();
    expect(fireEvent.click(logo, init)).toBe(true);
  });

  it('has no attribute that changes what a click, Enter or a drag does', () => {
    const { logo } = renderHeader();
    for (const name of ['download', 'tabindex', 'target', 'rel', 'draggable', 'title']) expect(logo.hasAttribute(name)).toBe(false);
  });

  it('leaves Enter and the middle button to the browser', () => {
    const { logo } = renderHeader();
    expect(fireEvent.keyDown(logo, { key: 'Enter' })).toBe(true);
    expect(fireEvent(logo, new MouseEvent('auxclick', { button: 1, bubbles: true, cancelable: true }))).toBe(true);
  });
});
