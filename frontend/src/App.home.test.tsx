import { act, createEvent, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';

const api = vi.hoisted(() => ({
  fetchHealth: vi.fn(),
  fetchStats: vi.fn(),
  searchContents: vi.fn(),
  streamRagAnswer: vi.fn(),
}));

vi.mock('./api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./api/client')>();
  return { ...actual, ...api };
});

const pending = () => new Promise<never>(() => {});
const FILTERED = '?q=HBM&source_type=telegram&telegram_channel=bumgore&date_from=2026-12-01&page=2';

const logo = () => screen.getByRole<HTMLAnchorElement>('link', { name: 'Tech Radar 홈' });
const searchInput = () => screen.getByRole<HTMLInputElement>('searchbox');
const address = () => `${window.location.pathname}${window.location.search}`;

/**
 * Click and report whether the browser would follow the link (true) or the app cancelled it (false).
 * jsdom cannot load a page, so the click is cancelled once React has had its turn.
 */
function clickLeftToBrowser(target: Element, init?: MouseEventInit): boolean {
  let followed = false;
  const afterReact = (event: Event) => {
    followed = !event.defaultPrevented;
    event.preventDefault();
  };
  window.addEventListener('click', afterReact);
  fireEvent.click(target, init);
  window.removeEventListener('click', afterReact);
  return followed;
}

describe('App header home link (I4-5)', () => {
  beforeEach(() => {
    for (const mock of Object.values(api)) mock.mockReset().mockImplementation(pending);
    window.history.replaceState(null, '', '/');
  });
  afterEach(() => {
    window.history.replaceState(null, '', '/');
  });

  it('a plain click clears the query and filters in one history entry; Back restores them', async () => {
    window.history.replaceState(null, '', `/${FILTERED}`);
    render(<App />);
    const entries = window.history.length;
    const searches = api.searchContents.mock.calls.length;

    expect(clickLeftToBrowser(logo())).toBe(false);
    expect(address()).toBe('/');
    expect(window.history.length).toBe(entries + 1);
    expect(searchInput().value).toBe('');
    expect(api.searchContents.mock.calls.length).toBe(searches + 1);
    expect(api.searchContents.mock.calls.at(-1)![0]).toMatchObject({ q: '', source_type: 'all', telegram_channel: 'all', page: 1 });

    act(() => window.history.back());
    await waitFor(() => expect(searchInput().value).toBe('HBM'));
    expect(address()).toBe(`/${FILTERED}`);
  });

  it('a plain click leaves the AI analysis screen for the first search screen', () => {
    window.history.replaceState(null, '', '/?mode=rag&q=HBM+%EC%A0%84%EB%A7%9D&source_type=news');
    render(<App />);
    expect(screen.getByRole('tab', { name: /AI 분석/ }).getAttribute('aria-selected')).toBe('true');
    expect(clickLeftToBrowser(logo())).toBe(false);
    expect(address()).toBe('/');
    expect(screen.getByRole('tab', { name: /키워드 검색/ }).getAttribute('aria-selected')).toBe('true');
    expect(api.streamRagAnswer).not.toHaveBeenCalled();
  });

  it('on the first screen a plain click adds no history entry and sends no request', () => {
    render(<App />);
    const entries = window.history.length;
    const searches = api.searchContents.mock.calls.length;

    expect(clickLeftToBrowser(logo())).toBe(false);
    expect(address()).toBe('/');
    expect(window.history.length).toBe(entries);
    expect(api.searchContents.mock.calls.length).toBe(searches);
  });

  it.each([
    ['Ctrl', { ctrlKey: true }],
    ['Meta', { metaKey: true }],
    ['Shift', { shiftKey: true }],
  ])('a %s-click is left to the browser and keeps this screen as it is', (_name, init) => {
    window.history.replaceState(null, '', `/${FILTERED}`);
    render(<App />);
    const entries = window.history.length;
    const searches = api.searchContents.mock.calls.length;

    expect(clickLeftToBrowser(logo(), init)).toBe(true);
    expect(address()).toBe(`/${FILTERED}`);
    expect(window.history.length).toBe(entries);
    expect(searchInput().value).toBe('HBM');
    expect(api.searchContents.mock.calls.length).toBe(searches);
  });

  it('links to the bare home while a filtered search is on screen', () => {
    window.history.replaceState(null, '', `/${FILTERED}`);
    render(<App />);
    expect(logo().href).toBe(`${window.location.origin}/`);
  });

  it('nothing in the app cancels the right-click menu on the icon or the title', () => {
    render(<App />);
    for (const target of [logo().querySelector('svg')!, screen.getByText('Tech Radar')]) {
      expect(fireEvent.contextMenu(target)).toBe(true);
    }
  });

  it('a plain click on the icon is handled by the app', () => {
    render(<App />);
    const icon = logo().querySelector('svg')!;
    // Read the event itself: clickLeftToBrowser listens on window, so it would miss a click stopped on its way up.
    const click = createEvent.click(icon);
    fireEvent(icon, click);
    expect(click.defaultPrevented).toBe(true);
  });
});
