import { describe, expect, it } from 'vitest';

import { MAX_STORED_PINS, PIN_STORAGE_KEYS, movePin, orderByPins, parsePins, pickQuickChips, togglePin } from './pinnedSources';

const ch = (source: string, count: number) => ({ source, label: source, count });
// 로컬 DB(2026-12-23)의 건수순 상위 12개 채널
const CHANNELS = [
  ch('aethersemiconductor', 7531), ch('valjuman', 7277), ch('badonions', 5060), ch('cahier_de_market', 3375),
  ch('meritz_tech', 2836), ch('bornlupin', 2725), ch('one_going', 2209), ch('samsung_global_ai_sw', 1383),
  ch('growth_semi', 1235), ch('d_ticker', 1114), ch('kkkontemp', 677), ch('bumgore', 584),
];
const names = (items: readonly { source: string }[]) => items.map((i) => i.source);
const TOP8 = names(CHANNELS.slice(0, 8));

it('storage keys never change: users would lose their pins', () => {
  expect(PIN_STORAGE_KEYS).toEqual({
    twitter: 'tech_news_search.pinned.twitter',
    telegram: 'tech_news_search.pinned.telegram',
  });
});

describe('parsePins', () => {
  it.each<[string | null | undefined, string[]]>([
    [null, []],
    [undefined, []],
    ['', []],
    ['not json', []],
    ['{"a":1}', []],
    ['"bumgore"', []],
    ['["bumgore","d_ticker"]', ['bumgore', 'd_ticker']],
    ['[" bumgore ", "", 3, null, ["x"], "bumgore", "d_ticker"]', ['bumgore', 'd_ticker']],
  ])('%s → %j', (raw, expected) => {
    expect(parsePins(raw)).toEqual(expected);
  });

  it('keeps at most MAX_STORED_PINS entries and drops over-long ones', () => {
    const many = Array.from({ length: 250 }, (_, i) => `u${i}`);
    expect(parsePins(JSON.stringify(many))).toEqual(many.slice(0, MAX_STORED_PINS));
    expect(parsePins(JSON.stringify(['a'.repeat(101), 'a'.repeat(100)]))).toEqual(['a'.repeat(100)]);
  });
});

describe('togglePin', () => {
  it('appends a new pin at the end and removes an existing one', () => {
    const pins = ['bumgore'];
    expect(togglePin([], 'bumgore')).toEqual(['bumgore']);
    expect(togglePin(pins, 'd_ticker')).toEqual(['bumgore', 'd_ticker']);
    expect(togglePin(['bumgore', 'd_ticker'], 'bumgore')).toEqual(['d_ticker']);
    expect(pins).toEqual(['bumgore']);
  });

  it('drops the oldest pin beyond MAX_STORED_PINS', () => {
    const full = Array.from({ length: MAX_STORED_PINS }, (_, i) => `u${i}`);
    const next = togglePin(full, 'new');
    expect(next).toHaveLength(MAX_STORED_PINS);
    expect(next[0]).toBe('u1');
    expect(next.at(-1)).toBe('new');
  });
});

describe('movePin', () => {
  it('moves forward to just after the target and backward to just before it', () => {
    expect(movePin(['a', 'b', 'c', 'd'], 'a', 'c')).toEqual(['b', 'c', 'a', 'd']);
    expect(movePin(['a', 'b', 'c', 'd'], 'd', 'b')).toEqual(['a', 'd', 'b', 'c']);
    expect(movePin(['a', 'b'], 'a', 'b')).toEqual(['b', 'a']);
  });

  it('keeps pins that are not drawn where they were among the others', () => {
    expect(movePin(['a', 'gone', 'b', 'c'], 'c', 'a')).toEqual(['c', 'a', 'gone', 'b']);
    expect(movePin(['a', 'gone', 'b'], 'a', 'b')).toEqual(['gone', 'b', 'a']);
  });

  it('changes nothing for the same or an unknown source, and does not mutate its input', () => {
    const pins = ['a', 'b', 'c'];
    expect(movePin(pins, 'a', 'a')).toEqual(pins);
    expect(movePin(pins, 'x', 'a')).toEqual(pins);
    expect(movePin(pins, 'a', 'x')).toEqual(pins);
    movePin(pins, 'a', 'c');
    expect(pins).toEqual(['a', 'b', 'c']);
  });
});

describe('orderByPins', () => {
  it('returns the same order without pins', () => {
    expect(orderByPins(CHANNELS, [])).toEqual(CHANNELS);
  });

  it('moves pinned rows to the front in pin order and keeps the rest in place', () => {
    const ordered = names(orderByPins(CHANNELS, ['bumgore', 'd_ticker']));
    expect(ordered).toHaveLength(CHANNELS.length);
    expect(ordered.slice(0, 4)).toEqual(['bumgore', 'd_ticker', 'aethersemiconductor', 'valjuman']);
    expect(ordered.slice(2)).toEqual(names(CHANNELS).filter((s) => s !== 'bumgore' && s !== 'd_ticker'));
  });

  it('ignores pins that are not in the list', () => {
    expect(orderByPins(CHANNELS, ['gone'])).toEqual(CHANNELS);
    expect(names(orderByPins(CHANNELS, ['gone', 'bumgore']))[0]).toBe('bumgore');
  });

  it('keeps both rows of a source that /stats lists twice', () => {
    const rows = [ch('a', 9000), ch('news2082680', 1263), ch('b', 500), ch('news2082680', 39)];
    expect(orderByPins(rows, ['news2082680']).map((r) => r.count)).toEqual([1263, 39, 9000, 500]);
  });
});

describe('pickQuickChips', () => {
  it('is the current behaviour without pins: top N by count, then selected ones outside it', () => {
    expect(names(pickQuickChips(CHANNELS, [], [], 8))).toEqual(TOP8);
    expect(names(pickQuickChips(CHANNELS, [], ['bumgore', 'valjuman'], 8))).toEqual([...TOP8, 'bumgore']);
  });

  it('puts pins first inside the N slots', () => {
    expect(names(pickQuickChips(CHANNELS, ['bumgore', 'd_ticker'], [], 8))).toEqual([
      'bumgore', 'd_ticker', 'aethersemiconductor', 'valjuman', 'badonions', 'cahier_de_market', 'meritz_tech', 'bornlupin',
    ]);
  });

  it('moves a pin that is already in the top N to the front', () => {
    expect(names(pickQuickChips(CHANNELS, ['badonions'], [], 8))).toEqual([
      'badonions', 'aethersemiconductor', 'valjuman', 'cahier_de_market', 'meritz_tech', 'bornlupin', 'one_going', 'samsung_global_ai_sw',
    ]);
  });

  it('shows every pin when there are more pins than slots', () => {
    const pins = names(CHANNELS).slice(2, 12);
    expect(names(pickQuickChips(CHANNELS, pins, [], 8))).toEqual(pins);
  });

  it('a pin missing from the list takes no slot', () => {
    expect(names(pickQuickChips(CHANNELS, ['gone', 'bumgore'], [], 8))).toEqual(['bumgore', ...TOP8.slice(0, 7)]);
  });

  it('keeps selected sources visible and never repeats a source', () => {
    expect(names(pickQuickChips(CHANNELS, ['bumgore', 'd_ticker'], ['one_going', 'bumgore'], 8))).toEqual([
      'bumgore', 'd_ticker', 'aethersemiconductor', 'valjuman', 'badonions', 'cahier_de_market', 'meritz_tech', 'bornlupin', 'one_going',
    ]);
    const twice = [...CHANNELS, ch('bumgore', 1)];
    expect(names(pickQuickChips(twice, ['bumgore'], ['bumgore'], 8)).filter((s) => s === 'bumgore')).toEqual(['bumgore']);
    expect(names(pickQuickChips(twice, [], ['bumgore'], 8)).filter((s) => s === 'bumgore')).toEqual(['bumgore']);
  });

  it('draws a source that /stats lists twice as its first row', () => {
    const twice = [...CHANNELS, ch('bumgore', 1)];
    expect(pickQuickChips(twice, ['bumgore'], [], 8)[0]).toEqual(ch('bumgore', 584));
    expect(pickQuickChips(twice, [], ['bumgore'], 8).at(-1)).toEqual(ch('bumgore', 584));
  });

  it('returns nothing for an empty list', () => {
    expect(pickQuickChips([], ['bumgore'], ['bumgore'], 8)).toEqual([]);
  });
});
