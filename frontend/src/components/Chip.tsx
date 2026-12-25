import { Pin } from 'lucide-react';
import type { ReactNode } from 'react';

import { formatNumber } from '../utils/format';

export interface ChipProps {
  active: boolean;
  onClick: () => void;
  children: ReactNode;
  count?: number;
  /** Tailwind classes applied when active (defaults to indigo). */
  activeClassName?: string;
  title?: string;
  /** Shows a pin mark before the label (I4-3). */
  pinned?: boolean;
}

/** Toggleable filter chip with optional count. */
export function Chip({ active, onClick, children, count, activeClassName, title, pinned = false }: ChipProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      title={title}
      className={`inline-flex h-8 max-w-full shrink-0 items-center gap-1.5 rounded-full px-3 text-[13px] font-medium ring-1 ring-inset transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
        active
          ? (activeClassName ?? 'bg-indigo-600 text-white ring-indigo-600 shadow-sm shadow-indigo-600/20')
          : 'bg-white text-slate-600 ring-slate-200 hover:bg-slate-50 hover:text-slate-900'
      }`}
    >
      {pinned && (
        <>
          <Pin className="size-3 shrink-0" aria-hidden />
          <span className="sr-only">고정됨</span>
        </>
      )}
      <span className="truncate">{children}</span>
      {count !== undefined && (
        <span className={`tabular-nums text-[11px] ${active ? 'opacity-80' : 'text-slate-400'}`}>{formatNumber(count)}</span>
      )}
    </button>
  );
}

export default Chip;
