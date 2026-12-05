import { useMemo } from 'react';

import type { CategoryStat, NewsSourceStat } from '../types/search';
import { NEWS_CATEGORIES, NEWS_MEDIA_OPTIONS } from '../utils/sources';
import { Chip } from './Chip';

export interface NewsFilterBarProps {
  newsSources: NewsSourceStat[] | null;
  categories: CategoryStat[] | null;
  media: string[];
  category: string[];
  onChange: (patch: { media?: string[]; category?: string[] }) => void;
}

const MEDIA_ACTIVE: Record<string, string> = {
  zdnet: 'bg-red-600 text-white ring-red-600',
  thelec: 'bg-emerald-600 text-white ring-emerald-600',
  etnews: 'bg-blue-600 text-white ring-blue-600',
};

function toggleValue(list: string[], value: string): string[] {
  return list.includes(value) ? list.filter((v) => v !== value) : [...list, value];
}

/** News media multi-select chips (ZDNet Korea · 디일렉 · 전자신문) + 7 section chips. */
export function NewsFilterBar({ newsSources, categories, media, category, onChange }: NewsFilterBarProps) {
  const mediaOptions = useMemo(() => {
    const counts = new Map((newsSources ?? []).map((s) => [s.source, s]));
    const base = NEWS_MEDIA_OPTIONS.map((m) => ({ ...m, label: counts.get(m.source)?.label ?? m.label, count: counts.get(m.source)?.count }));
    const extra = (newsSources ?? [])
      .filter((s) => !NEWS_MEDIA_OPTIONS.some((m) => m.source === s.source))
      .map((s) => ({ source: s.source, label: s.label, count: s.count as number | undefined }));
    return [...base, ...extra];
  }, [newsSources]);

  const categoryOptions = useMemo(() => {
    const counts = new Map((categories ?? []).map((c) => [c.category, c.count]));
    const extra = (categories ?? []).map((c) => c.category).filter((c) => !NEWS_CATEGORIES.includes(c));
    return [...NEWS_CATEGORIES, ...extra].map((c) => ({ category: c, count: counts.get(c) }));
  }, [categories]);

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center gap-2">
        <span className="w-10 shrink-0 text-xs font-semibold text-slate-500">매체</span>
        <Chip active={media.length === 0} onClick={() => onChange({ media: [] })}>
          전체
        </Chip>
        {mediaOptions.map((m) => (
          <Chip
            key={m.source}
            active={media.includes(m.source)}
            onClick={() => onChange({ media: toggleValue(media, m.source) })}
            count={m.count}
            activeClassName={MEDIA_ACTIVE[m.source]}
          >
            {m.label}
          </Chip>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="w-10 shrink-0 text-xs font-semibold text-slate-500">섹션</span>
        <Chip active={category.length === 0} onClick={() => onChange({ category: [] })}>
          전체
        </Chip>
        {categoryOptions.map((c) => (
          <Chip
            key={c.category}
            active={category.includes(c.category)}
            onClick={() => onChange({ category: toggleValue(category, c.category) })}
            count={c.count}
          >
            {c.category}
          </Chip>
        ))}
      </div>
    </div>
  );
}

export default NewsFilterBar;
