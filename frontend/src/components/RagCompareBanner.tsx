import { TriangleAlert } from 'lucide-react';

import type { RagComparisonEcho, RagComparisonGroup } from '../types/search';
import { comparisonGroupLabel } from '../utils/rag';

export interface RagCompareBannerProps {
  comparison: RagComparisonEcho | null | undefined;
  /** Ask the same question again as a plain analysis (no button without it). */
  onDisable?: () => void;
}

function groupText(group: RagComparisonGroup): string {
  const label = comparisonGroupLabel(group);
  const count = `${group.ref_indices.length}건`;
  return group.key === 'joint' ? `${label} ${count}` : `${label} ${group.name} ${count}`;
}

/**
 * Warning for a compared side whose own search found at most one document (null = enough, or not a side).
 * Not `ref_indices`: a found document may be listed under another group.
 */
function thinSideWarning(group: RagComparisonGroup): string | null {
  if (group.key === 'joint' || group.found > 1) return null;
  const side = `${comparisonGroupLabel(group)}(${group.name})`;
  return group.found === 1 ? `${side} 근거가 1건뿐입니다.` : `${side} 근거 문서를 찾지 못했습니다.`;
}

/** F1-2: what an "A vs B" answer compared and how many documents each side got. Draws nothing unless applied. */
export function RagCompareBanner({ comparison, onDisable }: RagCompareBannerProps) {
  if (!comparison?.applied) return null;
  const warnings = comparison.groups.map(thinSideWarning).filter((w): w is string => w !== null);

  return (
    <div className="mt-2 space-y-1.5 rounded-lg bg-indigo-50 px-3 py-2 text-xs text-indigo-900 ring-1 ring-inset ring-indigo-100">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <p className="min-w-0 break-words leading-5">
          <span className="font-semibold text-indigo-700">비교 분석</span>
          {comparison.groups.map((group) => (
            <span key={group.key}>
              {' · '}
              <span title={`검색어: ${group.query}`}>{groupText(group)}</span>
            </span>
          ))}
        </p>
        {onDisable && (
          <button
            type="button"
            onClick={onDisable}
            className="ml-auto inline-flex h-7 shrink-0 items-center rounded-lg bg-white px-2.5 font-semibold text-indigo-700 ring-1 ring-indigo-200 hover:bg-indigo-100"
          >
            일반 분석으로 다시
          </button>
        )}
      </div>
      {warnings.map((warning) => (
        <p key={warning} className="flex items-start gap-1.5 text-amber-800">
          <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          <span className="min-w-0 break-words">{warning}</span>
        </p>
      ))}
    </div>
  );
}

export default RagCompareBanner;
