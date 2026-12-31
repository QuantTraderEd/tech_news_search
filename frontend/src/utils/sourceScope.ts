/**
 * F2-6: `전체 선택`, "this whole source type", on the `전체 통합` tab.
 *
 * A source list (`media`, `twitter_user`, `telegram_channel`) that holds {@link SOURCE_ALL} stands for the whole type.
 * The marker lives in the screen state and the address (`?twitter_user=all`) and is never sent to the API as a source:
 * the request names the types in `source_type` instead (`twitter,telegram`), which the API already reads.
 */

import { SOURCE_TYPES, type SourceType } from '../types/search';

/** The value of a source list that stands for the whole type. The API reads the same word as "no filter". */
export const SOURCE_ALL = 'all';

export interface SourceLists {
  media: readonly string[];
  twitter_user: readonly string[];
  telegram_channel: readonly string[];
  category: readonly string[];
}

/** The list that picks the sources of each type. */
export const SOURCE_LIST_OF: Record<SourceType, 'media' | 'twitter_user' | 'telegram_channel'> = {
  news: 'media',
  twitter: 'twitter_user',
  telegram: 'telegram_channel',
};

/** `전체 선택` is on for this list. */
export function isWholeType(list: readonly string[]): boolean {
  return list.includes(SOURCE_ALL);
}

/** The sources picked one by one: the list without the marker. */
export function pickedSources(list: readonly string[]): string[] {
  return list.filter((value) => value !== SOURCE_ALL);
}

/** A type is specified by its source list, and news also by its sections. */
function isSpecified(lists: SourceLists, type: SourceType): boolean {
  return lists[SOURCE_LIST_OF[type]].length > 0 || (type === 'news' && lists.category.length > 0);
}

/** The types the `전체 통합` tab shows: the specified ones, or all three when none is. */
export function allTabScope(lists: SourceLists): SourceType[] {
  const specified = SOURCE_TYPES.filter((type) => isSpecified(lists, type));
  return specified.length > 0 ? specified : [...SOURCE_TYPES];
}

/**
 * `source_type` of an API request. It is the tab itself unless the tab is `전체 통합` and a type is marked whole: then
 * the scope is spelled out, because the API would otherwise keep only the types that have picked sources.
 */
export function apiSourceType(tab: 'all' | SourceType, lists: SourceLists): string {
  if (tab !== 'all' || !SOURCE_TYPES.some((type) => isWholeType(lists[SOURCE_LIST_OF[type]]))) return tab;
  const scope = allTabScope(lists);
  const narrowed = lists.category.length > 0 || SOURCE_TYPES.some((type) => pickedSources(lists[SOURCE_LIST_OF[type]]).length > 0);
  return scope.length === SOURCE_TYPES.length && !narrowed ? 'all' : scope.join(',');
}

/** The known types a `source_type` value lists, in SOURCE_TYPES order (`twitter, Telegram,bogus` → twitter, telegram). */
export function listedSourceTypes(raw: string | null | undefined): SourceType[] {
  const wanted = (raw ?? '').split(',').map((part) => part.trim().toLowerCase());
  return SOURCE_TYPES.filter((type) => wanted.includes(type));
}

/**
 * Reads a `source_type` in the API spelling (`twitter,telegram`): the listed types to mark whole, which are those not
 * already specified. Null unless at least two known types are listed. All three without a pick is the plain `전체`.
 */
export function wholeTypesFromApiSourceType(raw: string | null | undefined, lists: SourceLists): SourceType[] | null {
  const listed = listedSourceTypes(raw);
  if (listed.length < 2) return null;
  const whole = listed.filter((type) => !isSpecified(lists, type));
  return whole.length === SOURCE_TYPES.length ? [] : whole;
}

/**
 * Reads the lists of an address in the API spelling with the API's meaning. That is a `source_type` the app never writes
 * itself: exactly `all`, or two or more known types. There `all` in a list is "no filter", not the marker, and the lists
 * of the types left out of `source_type` do not apply. Null for any other address: its lists stay as they are.
 */
export function listsFromApiSpelling(raw: string | null | undefined, lists: SourceLists): Record<keyof SourceLists, string[]> | null {
  const listed = listedSourceTypes(raw);
  const exactlyAll = (raw ?? '').trim().toLowerCase() === SOURCE_ALL;
  if (listed.length < 2 && !exactlyAll) return null;
  const applies = (type: SourceType) => exactlyAll || listed.includes(type);
  const read = {
    media: applies('news') ? pickedSources(lists.media) : [],
    twitter_user: applies('twitter') ? pickedSources(lists.twitter_user) : [],
    telegram_channel: applies('telegram') ? pickedSources(lists.telegram_channel) : [],
    category: applies('news') ? [...lists.category] : [],
  };
  for (const type of wholeTypesFromApiSourceType(raw, read) ?? []) read[SOURCE_LIST_OF[type]] = [SOURCE_ALL];
  return read;
}
