import { Check, ChevronDown, Pin, Search, X } from 'lucide-react';
import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';

import { formatNumber } from '../utils/format';

export interface MultiSelectOption {
  value: string;
  label: string;
  /** Secondary text (e.g. `@channel`) shown under the label and included in search. */
  secondary?: string;
  count?: number;
  /** Small trailing tag (e.g. `1차`). */
  tag?: string;
}

export interface BulkAction {
  label: string;
  values: string[];
}

export interface MultiSelectDropdownProps {
  label: string;
  icon?: ReactNode;
  options: MultiSelectOption[];
  selected: string[];
  onChange: (next: string[]) => void;
  searchPlaceholder?: string;
  bulkActions?: BulkAction[];
  /**
   * The value of `selected` that stands for "every option". The `전체 선택` button renders only when this is given;
   * while it is on, `selected` is `[allValue]` and any other pick replaces it.
   */
  allValue?: string;
  emptyText?: string;
  align?: 'left' | 'right';
  disabled?: boolean;
  /** Pinned option values; only affects the pin buttons, never the option order. */
  pinned?: readonly string[];
  /** Pin buttons render only when this is given. */
  onTogglePin?: (value: string) => void;
  /** Called from an effect with the current state: once on mount (`false`), then on every open/close. Pass a stable function. */
  onOpenChange?: (open: boolean) => void;
}

function matches(option: MultiSelectOption, needle: string): boolean {
  if (!needle) return true;
  const hay = `${option.label} ${option.secondary ?? ''} ${option.value}`.toLowerCase();
  return needle
    .toLowerCase()
    .replace(/^@/, '')
    .split(/\s+/)
    .filter(Boolean)
    .every((part) => hay.includes(part));
}

/**
 * One row per option. Options may share a `value`, so the key adds the option's position among them. It is counted
 * over all options, not the search result, so a row keeps its key while the query changes.
 */
function toRows(options: MultiSelectOption[]): { key: string; option: MultiSelectOption }[] {
  const seen = new Map<string, number>();
  return options.map((option) => {
    const nth = seen.get(option.value) ?? 0;
    seen.set(option.value, nth + 1);
    return { key: `${option.value}:${nth}`, option };
  });
}

/**
 * Searchable multi-select dropdown with live filtering, per-option counts, bulk group toggles,
 * reset, outside-click / ESC close, and ↑/↓/Enter keyboard navigation.
 */
export function MultiSelectDropdown({
  label,
  icon,
  options,
  selected,
  onChange,
  searchPlaceholder = '검색…',
  bulkActions = [],
  allValue,
  emptyText = '검색 결과가 없습니다.',
  align = 'left',
  disabled = false,
  pinned,
  onTogglePin,
  onOpenChange,
}: MultiSelectDropdownProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const listId = useId();

  const selectedSet = useMemo(() => new Set(selected), [selected]);
  const whole = allValue !== undefined && selectedSet.has(allValue);
  const pinnedSet = useMemo(() => new Set(pinned), [pinned]);
  const rows = useMemo(() => toRows(options), [options]);
  const filtered = useMemo(() => rows.filter((row) => matches(row.option, query.trim())), [rows, query]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: MouseEvent | TouchEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('touchstart', onPointerDown);
    const timer = window.setTimeout(() => inputRef.current?.focus(), 0);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('touchstart', onPointerDown);
      window.clearTimeout(timer);
    };
  }, [open]);

  useEffect(() => {
    onOpenChange?.(open);
  }, [open, onOpenChange]);

  useEffect(() => setActiveIndex(0), [query, open]);

  useEffect(() => {
    if (!open) return;
    const el = listRef.current?.querySelector<HTMLElement>(`[data-index="${activeIndex}"]`);
    el?.scrollIntoView({ block: 'nearest' });
  }, [activeIndex, open]);

  const toggle = (value: string) => {
    if (whole) {
      onChange([value]);
      return;
    }
    onChange(selectedSet.has(value) ? selected.filter((v) => v !== value) : [...selected, value]);
  };

  const toggleBulk = (values: string[]) => {
    if (values.length === 0) return;
    if (whole) {
      onChange(values);
      return;
    }
    const allSelected = values.every((v) => selectedSet.has(v));
    if (allSelected) {
      const remove = new Set(values);
      onChange(selected.filter((v) => !remove.has(v)));
    } else {
      onChange([...selected, ...values.filter((v) => !selectedSet.has(v))]);
    }
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      setOpen(false);
      return;
    }
    if (!open) return;
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      setActiveIndex((i) => Math.min(i + 1, Math.max(filtered.length - 1, 0)));
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      setActiveIndex((i) => Math.max(i - 1, 0));
    } else if (event.key === 'Enter' && event.target === inputRef.current) {
      if (event.nativeEvent.isComposing) return;
      event.preventDefault();
      const row = filtered[activeIndex];
      if (row) toggle(row.option.value);
    }
  };

  // The marker is not a pick: it is neither counted nor listed.
  const count = whole ? 0 : selected.length;
  const selectedLabels = options.filter((o) => selectedSet.has(o.value)).map((o) => o.label);

  return (
    <div ref={rootRef} className="relative" onKeyDown={onKeyDown}>
      <button
        type="button"
        disabled={disabled}
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="listbox"
        aria-expanded={open}
        title={whole ? '전체 선택' : selectedLabels.length ? selectedLabels.join(', ') : undefined}
        className={`inline-flex h-9 items-center gap-1.5 rounded-lg border px-3 text-sm font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 disabled:opacity-50 ${
          whole || count > 0
            ? 'border-indigo-200 bg-indigo-50 text-indigo-700'
            : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50'
        }`}
      >
        {icon}
        <span className="whitespace-nowrap">{label}</span>
        {(whole || count > 0) && (
          <span className="rounded-full bg-indigo-600 px-1.5 text-[11px] font-semibold leading-5 text-white">
            {whole ? '전체' : count}
          </span>
        )}
        <ChevronDown className={`size-4 transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden />
      </button>

      {open && (
        <div
          className={`animate-pop-in absolute z-40 mt-2 w-[min(22rem,calc(100vw-2rem))] overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xl shadow-slate-900/10 ${
            align === 'right' ? 'right-0' : 'left-0'
          }`}
        >
          <div className="border-b border-slate-100 p-2.5">
            <label className="relative block">
              <span className="sr-only">{searchPlaceholder}</span>
              <Search className="pointer-events-none absolute left-2.5 top-1/2 size-4 -translate-y-1/2 text-slate-400" aria-hidden />
              <input
                ref={inputRef}
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={searchPlaceholder}
                aria-controls={listId}
                className="h-9 w-full rounded-lg border border-slate-200 bg-slate-50 pl-8 pr-8 text-sm outline-none transition focus:border-indigo-300 focus:bg-white focus:ring-2 focus:ring-indigo-100"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery('')}
                  className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-0.5 text-slate-400 hover:text-slate-600"
                  aria-label="검색어 지우기"
                >
                  <X className="size-3.5" aria-hidden />
                </button>
              )}
            </label>
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              {allValue !== undefined && (
                <button
                  type="button"
                  onClick={() => onChange(whole ? [] : [allValue])}
                  aria-pressed={whole}
                  className={`rounded-md px-2 py-1 text-xs font-medium ring-1 ring-inset transition disabled:opacity-40 ${
                    whole ? 'bg-indigo-600 text-white ring-indigo-600' : 'bg-white text-slate-600 ring-slate-200 hover:bg-slate-50'
                  }`}
                >
                  {whole && <Check className="-ml-0.5 mr-0.5 inline size-3" aria-hidden />}
                  전체 선택
                </button>
              )}
              {bulkActions.map((action) => {
                const all = action.values.length > 0 && action.values.every((v) => selectedSet.has(v));
                return (
                  <button
                    key={action.label}
                    type="button"
                    disabled={action.values.length === 0}
                    onClick={() => toggleBulk(action.values)}
                    className={`rounded-md px-2 py-1 text-xs font-medium ring-1 ring-inset transition disabled:opacity-40 ${
                      all ? 'bg-indigo-600 text-white ring-indigo-600' : 'bg-white text-slate-600 ring-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    {all && <Check className="-ml-0.5 mr-0.5 inline size-3" aria-hidden />}
                    {action.label} ({action.values.length})
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => onChange([])}
                disabled={count === 0 && !whole}
                className="ml-auto rounded-md px-2 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-700 disabled:opacity-40"
              >
                초기화
              </button>
            </div>
          </div>

          <ul ref={listRef} id={listId} role="listbox" aria-multiselectable="true" className="max-h-72 overflow-y-auto p-1.5">
            {filtered.length === 0 && <li className="px-3 py-6 text-center text-sm text-slate-400">{emptyText}</li>}
            {filtered.map(({ key, option }, index) => {
              const checked = selectedSet.has(option.value);
              const isPinned = pinnedSet.has(option.value);
              return (
                <li
                  key={key}
                  role="option"
                  aria-selected={checked}
                  data-index={index}
                  onMouseEnter={() => setActiveIndex(index)}
                  className={`flex items-center rounded-lg transition ${index === activeIndex ? 'bg-slate-100' : ''}`}
                >
                  <button
                    type="button"
                    onClick={() => toggle(option.value)}
                    className="flex min-w-0 flex-1 items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-sm"
                  >
                    <span
                      className={`flex size-4 shrink-0 items-center justify-center rounded border ${
                        checked ? 'border-indigo-600 bg-indigo-600 text-white' : 'border-slate-300 bg-white'
                      }`}
                      aria-hidden
                    >
                      {checked && <Check className="size-3" strokeWidth={3} />}
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className={`block truncate ${checked ? 'font-semibold text-slate-900' : 'text-slate-700'}`}>
                        {option.label}
                      </span>
                      {option.secondary && <span className="block truncate text-xs text-slate-400">{option.secondary}</span>}
                    </span>
                    {option.tag && (
                      <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-500">
                        {option.tag}
                      </span>
                    )}
                    {option.count !== undefined && (
                      <span className="shrink-0 tabular-nums text-xs text-slate-400">{formatNumber(option.count)}</span>
                    )}
                  </button>
                  {onTogglePin && (
                    <button
                      type="button"
                      onClick={() => onTogglePin(option.value)}
                      aria-pressed={isPinned}
                      aria-label={`${option.label} 고정`}
                      title={isPinned ? '고정 해제' : '빠른 칩 맨 앞에 고정'}
                      className={`mr-1 flex size-8 shrink-0 items-center justify-center rounded-lg transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                        isPinned ? 'text-amber-500' : 'text-slate-300 hover:text-slate-500'
                      }`}
                    >
                      <Pin className={`size-4 ${isPinned ? 'fill-current' : ''}`} aria-hidden />
                    </button>
                  )}
                </li>
              );
            })}
          </ul>

          <div className="flex items-center justify-between border-t border-slate-100 bg-slate-50/70 px-3 py-2 text-xs text-slate-500">
            <span>
              {whole ? '전체 선택됨' : count > 0 ? `${count}개 선택됨` : allValue !== undefined ? '선택 없음' : '전체'} ·{' '}
              {filtered.length}/{options.length}
            </span>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="rounded-md px-2 py-1 font-semibold text-indigo-600 hover:bg-indigo-50"
            >
              닫기
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default MultiSelectDropdown;
