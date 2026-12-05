/** Page list builder with ellipsis gaps, e.g. [1, '…', 4, 5, 6, '…', 20]. */

export type PageItem = number | 'ellipsis-left' | 'ellipsis-right';

export function buildPageItems(current: number, totalPages: number, siblings = 1): PageItem[] {
  if (totalPages <= 0) return [];
  const page = Math.min(Math.max(1, Math.trunc(current)), totalPages);
  // first + last + current + 2*siblings + 2 ellipsis slots
  const maxSlots = siblings * 2 + 5;
  if (totalPages <= maxSlots) {
    return Array.from({ length: totalPages }, (_, i) => i + 1);
  }

  const left = Math.max(page - siblings, 1);
  const right = Math.min(page + siblings, totalPages);
  const showLeftGap = left > 3;
  const showRightGap = right < totalPages - 2;

  if (!showLeftGap && showRightGap) {
    const count = 3 + siblings * 2;
    return [...Array.from({ length: count }, (_, i) => i + 1), 'ellipsis-right', totalPages];
  }
  if (showLeftGap && !showRightGap) {
    const count = 3 + siblings * 2;
    return [1, 'ellipsis-left', ...Array.from({ length: count }, (_, i) => totalPages - count + 1 + i)];
  }
  const middle = Array.from({ length: right - left + 1 }, (_, i) => left + i);
  return [1, 'ellipsis-left', ...middle, 'ellipsis-right', totalPages];
}
