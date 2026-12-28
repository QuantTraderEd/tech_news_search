import { createEvent, fireEvent, render, screen } from '@testing-library/react';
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
const RAG = '?mode=rag&q=HBM+%EC%A0%84%EB%A7%9D&source_type=news';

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

// I4-6: the logo is a plain link. The browser loads "/" again, which is what fetches the list and the counts anew;
// the app itself changes nothing in place. The reload itself is checked in a real browser (jsdom cannot load a page).
describe('App header home link (I4-5, I4-6)', () => {
  beforeEach(() => {
    for (const mock of Object.values(api)) mock.mockReset().mockImplementation(pending);
    window.history.replaceState(null, '', '/');
  });
  afterEach(() => {
    window.history.replaceState(null, '', '/');
  });

  it.each([
    ['plain', {}],
    ['Ctrl', { ctrlKey: true }],
    ['Meta', { metaKey: true }],
    ['Shift', { shiftKey: true }],
  ])('a %s click is left to the browser and changes nothing in place', (_name, init) => {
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

  it('a plain click on the AI analysis screen is left to the browser and starts no AI request', () => {
    window.history.replaceState(null, '', `/${RAG}`);
    render(<App />);
    expect(clickLeftToBrowser(logo())).toBe(true);
    expect(address()).toBe(`/${RAG}`);
    expect(screen.getByRole('tab', { name: /AI 분석/ }).getAttribute('aria-selected')).toBe('true');
    expect(api.streamRagAnswer).not.toHaveBeenCalled();
  });

  it('on the first screen a plain click is left to the browser too', () => {
    render(<App />);
    const entries = window.history.length;
    expect(clickLeftToBrowser(logo())).toBe(true);
    expect(address()).toBe('/');
    expect(window.history.length).toBe(entries);
  });

  it('a plain click on the icon is not cancelled on its way up', () => {
    render(<App />);
    const icon = logo().querySelector('svg')!;
    // Read the event itself: clickLeftToBrowser listens on window, so it would miss a click stopped on its way up.
    const click = createEvent.click(icon);
    fireEvent(icon, click);
    expect(click.defaultPrevented).toBe(false);
  });

  it('the page the link loads asks for the list, the health and the counts once each', () => {
    render(<App />);
    expect(address()).toBe('/');
    expect(api.searchContents).toHaveBeenCalledTimes(1);
    expect(api.searchContents.mock.calls.at(0)![0]).toMatchObject({ q: '', source_type: 'all', page: 1 });
    expect(api.fetchHealth).toHaveBeenCalledTimes(1);
    expect(api.fetchStats).toHaveBeenCalledTimes(1);
    expect(api.streamRagAnswer).not.toHaveBeenCalled();
  });

  it('opening an AI analysis address again starts no AI request', () => {
    // Back after the logo loads this address in a new page: the answer is gone, and nothing asks Gemini until the user does.
    window.history.replaceState(null, '', `/${RAG}`);
    render(<App />);
    expect(searchInput().value).toBe('HBM 전망');
    expect(api.streamRagAnswer).not.toHaveBeenCalled();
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
});
