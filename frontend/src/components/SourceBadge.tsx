import type { SourceType } from '../types/search';
import { shortChannelLabel } from '../utils/format';
import { sourceBadgeClass } from '../utils/sources';

export interface SourceBadgeProps {
  sourceType: SourceType;
  source: string;
  label: string;
  size?: 'sm' | 'md';
  className?: string;
}

/** Source-specific badge: news = media color, X = dark `𝕏 @handle`, Telegram = sky `✈️ channel`. */
export function SourceBadge({ sourceType, source, label, size = 'sm', className = '' }: SourceBadgeProps) {
  const text =
    sourceType === 'twitter'
      ? `𝕏 ${label.startsWith('@') ? label : `@${label}`}`
      : sourceType === 'telegram'
        ? `✈️ ${shortChannelLabel(label)}`
        : label;
  const sizing = size === 'md' ? 'px-2.5 py-1 text-xs' : 'px-2 py-0.5 text-[11px]';
  return (
    <span
      title={label}
      className={`inline-flex max-w-[16rem] items-center gap-1 truncate rounded-md font-semibold ring-1 ring-inset ${sizing} ${sourceBadgeClass(sourceType, source)} ${className}`}
    >
      <span className="truncate">{text}</span>
    </span>
  );
}

export default SourceBadge;
