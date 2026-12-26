import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { Header } from './Header';

function renderHeader() {
  const onHome = vi.fn();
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
      onHome={onHome}
      briefingActive={false}
      onToggleBriefing={vi.fn()}
    />,
  );
  return { onHome, logo: screen.getByRole<HTMLAnchorElement>('link', { name: 'Tech Radar 홈' }) };
}

describe('Header home link (I4-5)', () => {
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
    const { logo, onHome } = renderHeader();
    // fireEvent returns false when a handler cancelled the event.
    expect(fireEvent.contextMenu(logo)).toBe(true);
    expect(fireEvent.contextMenu(screen.getByText('Tech Radar'))).toBe(true);
    expect(onHome).not.toHaveBeenCalled();
  });

  it('a plain click goes home in place instead of loading the page', () => {
    const { logo, onHome } = renderHeader();
    expect(fireEvent.click(logo)).toBe(false);
    expect(onHome).toHaveBeenCalledTimes(1);
    expect(fireEvent.click(screen.getByText('Tech Radar'))).toBe(false);
    expect(onHome).toHaveBeenCalledTimes(2);
  });

  it.each([
    ['Ctrl', { ctrlKey: true }],
    ['Meta', { metaKey: true }],
    ['Shift', { shiftKey: true }],
    ['Alt', { altKey: true }],
    ['the middle button', { button: 1 }],
  ])('a click with %s is left to the browser', (_name, init) => {
    const { logo, onHome } = renderHeader();
    expect(fireEvent.click(logo, init)).toBe(true);
    expect(onHome).not.toHaveBeenCalled();
  });
});
