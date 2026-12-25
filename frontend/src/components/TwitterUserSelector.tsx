import { AtSign } from 'lucide-react';
import { useMemo } from 'react';

import { usePinnedSources } from '../hooks/usePinnedSources';
import { usePinReorder } from '../hooks/usePinReorder';
import type { TwitterUserStat } from '../types/search';
import { PIN_REORDER_HINT, orderByPins, pickQuickChips } from '../utils/pinnedSources';
import { twitterGroupLabel } from '../utils/sources';
import { Chip } from './Chip';
import { MultiSelectDropdown, type MultiSelectOption } from './MultiSelectDropdown';

export interface TwitterUserSelectorProps {
  users: TwitterUserStat[] | null;
  selected: string[];
  onChange: (next: string[]) => void;
  /** `full`: quick chips + dropdown (X tab). `compact`: dropdown only (전체 통합 tab). */
  variant?: 'full' | 'compact';
  quickCount?: number;
}

/** X(@handle) filter: top-frequency quick chips + live-search multi-select with 1차/2차 group bulk select. */
export function TwitterUserSelector({ users, selected, onChange, variant = 'full', quickCount = 8 }: TwitterUserSelectorProps) {
  const sorted = useMemo(() => [...(users ?? [])].sort((a, b) => b.count - a.count || a.label.localeCompare(b.label)), [users]);

  const { pins, layoutPins, toggle: togglePin, move, hold } = usePinnedSources('twitter');

  const options: MultiSelectOption[] = useMemo(
    () =>
      orderByPins(sorted, layoutPins).map((u) => ({
        value: u.source,
        label: u.label.startsWith('@') ? u.label : `@${u.label}`,
        count: u.count,
        tag: twitterGroupLabel(u.group) ?? undefined,
      })),
    [sorted, layoutPins],
  );

  const bulkActions = useMemo(
    () => [
      { label: '1차 그룹', values: sorted.filter((u) => u.group === '1st').map((u) => u.source) },
      { label: '2차 그룹', values: sorted.filter((u) => u.group === '2nd').map((u) => u.source) },
    ],
    [sorted],
  );

  const dropdown = (
    <MultiSelectDropdown
      label={variant === 'compact' ? '𝕏 사용자' : '계정 검색'}
      icon={variant === 'compact' ? undefined : <AtSign className="size-4" aria-hidden />}
      options={options}
      selected={selected}
      onChange={onChange}
      pinned={pins}
      onTogglePin={togglePin}
      onOpenChange={hold}
      searchPlaceholder="@handle 검색 (예: SemiAnalysis)"
      bulkActions={bulkActions}
      emptyText={users === null ? '계정 목록을 불러오는 중…' : '일치하는 계정이 없습니다.'}
    />
  );

  const chips = pickQuickChips(sorted, layoutPins, selected, quickCount);
  const reorder = usePinReorder(
    chips.filter((u) => layoutPins.includes(u.source)).map((u) => u.source),
    move,
  );

  if (variant === 'compact') return dropdown;

  const toggle = (source: string) =>
    onChange(selected.includes(source) ? selected.filter((s) => s !== source) : [...selected, source]);

  return (
    <div className={`flex flex-wrap items-center gap-2 ${reorder.dragging ? 'select-none' : ''}`} {...reorder.rowProps}>
      <span className="w-10 shrink-0 text-xs font-semibold text-slate-500">계정</span>
      <Chip active={selected.length === 0} onClick={() => onChange([])} activeClassName="bg-slate-900 text-white ring-slate-900">
        전체
      </Chip>
      {chips.map((u) => {
        const pinned = layoutPins.includes(u.source);
        const group = twitterGroupLabel(u.group);
        const chip = (
          <Chip
            key={u.source}
            active={selected.includes(u.source)}
            onClick={() => toggle(u.source)}
            pinned={pinned}
            count={u.count}
            activeClassName="bg-slate-900 text-white ring-slate-900"
            title={pinned ? [group, PIN_REORDER_HINT].filter(Boolean).join(' · ') : (group ?? undefined)}
          >
            {u.label.startsWith('@') ? u.label : `@${u.label}`}
          </Chip>
        );
        if (!pinned) return chip;
        return (
          <span key={u.source} {...reorder.slotProps(u.source)}>
            {chip}
          </span>
        );
      })}
      <span className="sr-only" aria-live="polite">
        {reorder.announcement}
      </span>
      {users === null && <span className="text-xs text-slate-400">계정 목록을 불러오는 중…</span>}
      {dropdown}
    </div>
  );
}

export default TwitterUserSelector;
