import { describe, expect, it } from 'vitest';

import {
  SOURCE_ALL,
  allTabScope,
  apiSourceType,
  isWholeType,
  listedSourceTypes,
  listsFromApiSpelling,
  pickedSources,
  wholeTypesFromApiSourceType,
  type SourceLists,
} from './sourceScope';

const lists = (patch: Partial<SourceLists> = {}): SourceLists => ({ media: [], twitter_user: [], telegram_channel: [], category: [], ...patch });
const ALL = [SOURCE_ALL];

describe('전체 선택 marker (F2-6)', () => {
  it('is the word the API reads as "no filter"', () => {
    expect(SOURCE_ALL).toBe('all');
    expect(isWholeType(ALL)).toBe(true);
    expect(isWholeType([])).toBe(false);
    expect(isWholeType(['wallstengine'])).toBe(false);
    expect(pickedSources(ALL)).toEqual([]);
    expect(pickedSources(['a', 'b'])).toEqual(['a', 'b']);
  });

  it('lists every type on the 전체 통합 tab until one is specified, then the specified ones', () => {
    expect(allTabScope(lists())).toEqual(['news', 'twitter', 'telegram']);
    expect(allTabScope(lists({ twitter_user: ALL }))).toEqual(['twitter']);
    expect(allTabScope(lists({ twitter_user: ALL, telegram_channel: ALL }))).toEqual(['twitter', 'telegram']);
    expect(allTabScope(lists({ media: ALL, telegram_channel: ['growth_semi'] }))).toEqual(['news', 'telegram']);
    expect(allTabScope(lists({ telegram_channel: ['growth_semi'] }))).toEqual(['telegram']);
    expect(allTabScope(lists({ category: ['반도체'], twitter_user: ALL }))).toEqual(['news', 'twitter']);
  });
});

describe('apiSourceType (F2-6)', () => {
  it.each<[string, Partial<SourceLists>, string]>([
    ['nothing picked', {}, 'all'],
    ['picked sources only: the API narrows by itself, as before', { twitter_user: ['a'], telegram_channel: ['b'] }, 'all'],
    ['X whole', { twitter_user: ALL }, 'twitter'],
    ['X whole + Telegram whole', { twitter_user: ALL, telegram_channel: ALL }, 'twitter,telegram'],
    ['news whole + Telegram whole', { media: ALL, telegram_channel: ALL }, 'news,telegram'],
    ['news whole + X whole', { media: ALL, twitter_user: ALL }, 'news,twitter'],
    ['X whole + a picked channel', { twitter_user: ALL, telegram_channel: ['growth_semi'] }, 'twitter,telegram'],
    ['Telegram whole + a picked account', { twitter_user: ['a'], telegram_channel: ALL }, 'twitter,telegram'],
    ['Telegram whole + a news section', { category: ['반도체'], telegram_channel: ALL }, 'news,telegram'],
    ['all three whole is the plain 전체', { media: ALL, twitter_user: ALL, telegram_channel: ALL }, 'all'],
    ['two whole + a picked medium keeps all three spelled out', { media: ['zdnet'], twitter_user: ALL, telegram_channel: ALL }, 'news,twitter,telegram'],
    ['all three whole + a news section', { media: ALL, twitter_user: ALL, telegram_channel: ALL, category: ['반도체'] }, 'news,twitter,telegram'],
  ])('%s', (_name, patch, expected) => {
    expect(apiSourceType('all', lists(patch))).toBe(expected);
  });

  it('leaves the single-type tabs alone', () => {
    expect(apiSourceType('twitter', lists({ twitter_user: ALL, telegram_channel: ALL }))).toBe('twitter');
    expect(apiSourceType('news', lists({ telegram_channel: ALL }))).toBe('news');
  });
});

describe('wholeTypesFromApiSourceType (F2-6)', () => {
  it('marks the listed types that have no picked source', () => {
    expect(wholeTypesFromApiSourceType('twitter,telegram', lists())).toEqual(['twitter', 'telegram']);
    expect(wholeTypesFromApiSourceType(' Telegram , TWITTER,bogus,all', lists())).toEqual(['twitter', 'telegram']);
    expect(wholeTypesFromApiSourceType('twitter,telegram', lists({ telegram_channel: ['growth_semi'] }))).toEqual(['twitter']);
    expect(wholeTypesFromApiSourceType('news,telegram', lists({ category: ['반도체'] }))).toEqual(['telegram']);
    expect(wholeTypesFromApiSourceType('news,twitter,telegram', lists({ media: ['zdnet'] }))).toEqual(['twitter', 'telegram']);
    expect(wholeTypesFromApiSourceType('twitter,telegram', lists({ twitter_user: ['a'], telegram_channel: ['b'] }))).toEqual([]);
  });

  it('marks nothing for all three types without a pick, and is null for one type or none', () => {
    expect(wholeTypesFromApiSourceType('news,twitter,telegram', lists())).toEqual([]);
    for (const raw of ['twitter', 'all', 'twitter,bogus', 'bogus', '', null, undefined]) {
      expect(wholeTypesFromApiSourceType(raw, lists())).toBeNull();
    }
  });
});

describe('listedSourceTypes (F2-6)', () => {
  it('lists the known types in the fixed order, whatever the order, case, spaces, repeats and unknown words', () => {
    expect(listedSourceTypes('twitter,telegram')).toEqual(['twitter', 'telegram']);
    expect(listedSourceTypes(' Telegram , TWITTER,bogus,all,twitter')).toEqual(['twitter', 'telegram']);
    expect(listedSourceTypes('telegram,twitter,news')).toEqual(['news', 'twitter', 'telegram']);
    expect(listedSourceTypes('all,twitter')).toEqual(['twitter']);
    for (const raw of ['all', 'bogus', ',', '', null, undefined]) expect(listedSourceTypes(raw)).toEqual([]);
  });
});

describe('listsFromApiSpelling (F2-6)', () => {
  const NO_FILTER = { media: ALL, twitter_user: ALL, telegram_channel: ALL };

  it.each<[string, string, Partial<SourceLists>, Partial<SourceLists>]>([
    ['`all` of a type not listed is no filter', 'twitter,telegram', NO_FILTER, { twitter_user: ALL, telegram_channel: ALL }],
    ['`all` next to a picked channel', 'news,telegram', { ...NO_FILTER, telegram_channel: ['growth_semi'] }, { media: ALL, telegram_channel: ['growth_semi'] }],
    ['`all` next to a picked account', 'twitter,telegram', { ...NO_FILTER, twitter_user: ['scaling01'] }, { twitter_user: ['scaling01'], telegram_channel: ALL }],
    ['media without news', 'twitter,telegram', { media: ['zdnet'] }, { twitter_user: ALL, telegram_channel: ALL }],
    ['a section without news', 'twitter,telegram', { category: ['반도체'] }, { twitter_user: ALL, telegram_channel: ALL }],
    ['an account without X', 'news,telegram', { twitter_user: ['scaling01'] }, { media: ALL, telegram_channel: ALL }],
    ['a channel without Telegram', 'news,twitter', { telegram_channel: ['growth_semi'] }, { media: ALL, twitter_user: ALL }],
    ['a section with news', 'news,telegram', { ...NO_FILTER, category: ['반도체'] }, { category: ['반도체'], telegram_channel: ALL }],
    ['all three types, no filter', 'news,twitter,telegram', NO_FILTER, {}],
    ['all three types, a picked medium', 'news,twitter,telegram', { media: ['zdnet'] }, { media: ['zdnet'], twitter_user: ALL, telegram_channel: ALL }],
    ['`source_type=all`, no filter', 'all', NO_FILTER, {}],
    ['`source_type=all`, a picked account', 'all', { ...NO_FILTER, twitter_user: ['scaling01'] }, { twitter_user: ['scaling01'] }],
    ['`source_type=all`, one list `all`', ' ALL ', { twitter_user: ALL }, {}],
    ['`source_type=all`, picks and a section stay', 'all', { media: ['zdnet'], category: ['반도체'] }, { media: ['zdnet'], category: ['반도체'] }],
  ])('%s', (_name, raw, given, expected) => {
    expect(listsFromApiSpelling(raw, lists(given))).toEqual(lists(expected));
  });

  it('is null for a `source_type` the app writes itself, for one known type and for unknown words', () => {
    for (const raw of [null, undefined, '', 'twitter', 'news', 'twitter,bogus', 'all,twitter', 'bogus', 'all,bogus']) {
      expect(listsFromApiSpelling(raw, lists({ twitter_user: ALL, telegram_channel: ALL }))).toBeNull();
      expect(listsFromApiSpelling(raw, lists({ media: ALL }))).toBeNull();
    }
  });
});
