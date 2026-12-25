import { Radio } from 'lucide-react';
import { useMemo } from 'react';

import { usePinnedSources } from '../hooks/usePinnedSources';
import { usePinReorder } from '../hooks/usePinReorder';
import type { TelegramChannelStat } from '../types/search';
import { shortChannelLabel } from '../utils/format';
import { PIN_REORDER_HINT, orderByPins, pickQuickChips } from '../utils/pinnedSources';
import { telegramHandle } from '../utils/sources';
import { Chip } from './Chip';
import { MultiSelectDropdown, type MultiSelectOption } from './MultiSelectDropdown';

export interface TelegramChannelSelectorProps {
  channels: TelegramChannelStat[] | null;
  selected: string[];
  onChange: (next: string[]) => void;
  /** `full`: quick chips + dropdown (Telegram tab). `compact`: dropdown only (전체 통합 tab). */
  variant?: 'full' | 'compact';
  quickCount?: number;
}

/** Telegram channel filter: main-channel quick chips + display-name / @channel live-search multi-select. */
export function TelegramChannelSelector({
  channels,
  selected,
  onChange,
  variant = 'full',
  quickCount = 8,
}: TelegramChannelSelectorProps) {
  const sorted = useMemo(
    () => [...(channels ?? [])].sort((a, b) => b.count - a.count || a.label.localeCompare(b.label)),
    [channels],
  );

  const { pins, layoutPins, toggle: togglePin, move, hold } = usePinnedSources('telegram');

  const options: MultiSelectOption[] = useMemo(
    () =>
      orderByPins(sorted, layoutPins).map((c) => {
        const short = shortChannelLabel(c.label);
        const handle = telegramHandle(c.label, c.source);
        return {
          value: c.source,
          label: short,
          secondary: short === handle ? undefined : handle,
          count: c.count,
        };
      }),
    [sorted, layoutPins],
  );

  const dropdown = (
    <MultiSelectDropdown
      label={variant === 'compact' ? '✈️ 텔레그램 채널' : '채널 검색'}
      icon={variant === 'compact' ? undefined : <Radio className="size-4" aria-hidden />}
      options={options}
      selected={selected}
      onChange={onChange}
      pinned={pins}
      onTogglePin={togglePin}
      onOpenChange={hold}
      searchPlaceholder="채널명 또는 @채널 검색"
      emptyText={channels === null ? '채널 목록을 불러오는 중…' : '일치하는 채널이 없습니다.'}
    />
  );

  const chips = pickQuickChips(sorted, layoutPins, selected, quickCount);
  const reorder = usePinReorder(
    chips.filter((c) => layoutPins.includes(c.source)).map((c) => c.source),
    move,
  );

  if (variant === 'compact') return dropdown;

  const toggle = (source: string) =>
    onChange(selected.includes(source) ? selected.filter((s) => s !== source) : [...selected, source]);

  return (
    <div className={`flex flex-wrap items-center gap-2 ${reorder.dragging ? 'select-none' : ''}`} {...reorder.rowProps}>
      <span className="w-10 shrink-0 text-xs font-semibold text-slate-500">채널</span>
      <Chip active={selected.length === 0} onClick={() => onChange([])} activeClassName="bg-sky-600 text-white ring-sky-600">
        전체
      </Chip>
      {chips.map((c) => {
        const pinned = layoutPins.includes(c.source);
        const chip = (
          <Chip
            key={c.source}
            active={selected.includes(c.source)}
            onClick={() => toggle(c.source)}
            pinned={pinned}
            count={c.count}
            activeClassName="bg-sky-600 text-white ring-sky-600"
            title={pinned ? `${c.label} · ${PIN_REORDER_HINT}` : c.label}
          >
            {shortChannelLabel(c.label)}
          </Chip>
        );
        if (!pinned) return chip;
        return (
          <span key={c.source} {...reorder.slotProps(c.source)}>
            {chip}
          </span>
        );
      })}
      <span className="sr-only" aria-live="polite">
        {reorder.announcement}
      </span>
      {channels === null && <span className="text-xs text-slate-400">채널 목록을 불러오는 중…</span>}
      {dropdown}
    </div>
  );
}

export default TelegramChannelSelector;
