import { fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { SyncResponse } from '../types/search';
import { SyncModal } from './SyncModal';

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
}

function syncResponse(overrides: Partial<SyncResponse> = {}): SyncResponse {
  return {
    sync_source: 'gcs',
    date_range: '*..*',
    content_scope: 'all',
    scanned_files: 0,
    skipped_files: 0,
    processed_files: 0,
    inserted_count: 0,
    updated_count: 0,
    upserted_count: 0,
    unchanged_count: 0,
    skipped_records: 0,
    embedded_count: 0,
    by_source_type: { news: 0, twitter: 0, telegram: 0 },
    snapshot_action: null,
    snapshot_generation: null,
    snapshot_reload: null,
    elapsed_ms: 1234,
    errors: [],
    dry_run: false,
    pending_files: 0,
    new_files: 0,
    changed_files: 0,
    forced_files: 0,
    pending_by_source_type: { news: 0, twitter: 0, telegram: 0 },
    pending_embeds: 0,
    ...overrides,
  };
}

const fetchMock = vi.fn<typeof fetch>();

function renderModal() {
  const onSynced = vi.fn();
  render(<SyncModal open initialSection="sync" onClose={vi.fn()} onSynced={onSynced} onTokensSaved={vi.fn()} />);
  return { onSynced };
}

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal('fetch', fetchMock);
  window.localStorage.clear();
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe('SyncModal — retention floor (I5-6)', () => {
  it('notes the floor in the preview only when the backend sends one', async () => {
    const preview = syncResponse({ dry_run: true, scanned_files: 3, skipped_files: 1, pending_files: 2, new_files: 2 });
    fetchMock.mockResolvedValueOnce(jsonResponse({ ...preview, skipped_retention: 0, retention_floor: '2025-12-01' }));
    renderModal();
    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));
    const card = await screen.findByRole('region', { name: '사전 점검 결과' });
    expect(card.textContent).toContain('하한일 2025-12-01 이전 게시 글은 새로 넣지 않습니다 (미리보기에서는 셀 수 없음)');
  });

  it('shows no floor note in a preview without one', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(syncResponse({ dry_run: true, scanned_files: 1, pending_files: 1 })));
    renderModal();
    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));
    const card = await screen.findByRole('region', { name: '사전 점검 결과' });
    expect(card.textContent).not.toContain('하한일');
  });

  it('adds up skipped_retention over the pages and shows the last page floor', async () => {
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            dry_run: true,
            plan_id: 'p1',
            scanned_files: 150,
            pending_files: 150,
            new_files: 150,
            has_more_files: true,
            remaining_files: 150,
            retention_floor: '2025-12-01',
            skipped_retention: 0,
          }),
        ),
      )
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'p1',
            scanned_files: 150,
            processed_files: 100,
            inserted_count: 90,
            upserted_count: 90,
            next_cursor: 'c100',
            has_more_files: true,
            remaining_files: 50,
            has_more: true,
            finalized: false,
            retention_floor: '2025-12-01',
            skipped_retention: 7,
          }),
        ),
      )
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'p1',
            scanned_files: 150,
            processed_files: 50,
            inserted_count: 45,
            upserted_count: 45,
            has_more_files: false,
            remaining_files: 0,
            has_more: false,
            finalized: false,
            retention_floor: '2025-12-01',
            skipped_retention: 5,
          }),
        ),
      )
      .mockResolvedValueOnce(
        jsonResponse(syncResponse({ plan_id: 'p1', snapshot_action: 'uploaded', finalized: true, retention_floor: '2025-12-01', skipped_retention: 0 })),
      );
    const { onSynced } = renderModal();
    fireEvent.click(screen.getByRole('button', { name: /GCS 버킷/ }));
    fireEvent.click(screen.getByRole('button', { name: '동기화 실행' }));
    await screen.findByText(/동기화 완료 · 반영 135건/);

    expect(onSynced).toHaveBeenCalledWith(expect.objectContaining({ skipped_retention: 12, retention_floor: '2025-12-01' }));
    const label = screen.getByText('보관 기간 밖 제외');
    expect(label.parentElement?.textContent).toContain('12');
    expect(screen.getByText(/보관 하한일 2025-12-01/)).toBeTruthy();
  });

  it('keeps the result grid unchanged without a floor (older backend)', async () => {
    const preview = syncResponse({ dry_run: true, scanned_files: 1, pending_files: 1, new_files: 1 });
    const done = syncResponse({ scanned_files: 1, processed_files: 1, inserted_count: 1, upserted_count: 1, pending_files: 1 });
    fetchMock.mockResolvedValueOnce(jsonResponse(preview)).mockResolvedValueOnce(jsonResponse(done));
    renderModal();
    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));
    await screen.findByRole('region', { name: '사전 점검 결과' });
    fireEvent.click(screen.getByRole('button', { name: '동기화 실행' }));
    const doneText = await screen.findByText(/동기화 완료 · 반영 1건/);
    const panel = doneText.closest('section') ?? document.body;
    expect(within(panel as HTMLElement).queryByText('보관 기간 밖 제외')).toBeNull();
    expect(screen.queryByText(/보관 하한일/)).toBeNull();
  });
});
