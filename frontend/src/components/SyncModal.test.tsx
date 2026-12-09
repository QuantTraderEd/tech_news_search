import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { SyncResponse } from '../types/search';
import { SyncModal } from './SyncModal';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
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

const LARGE_PREVIEW = syncResponse({
  dry_run: true,
  scanned_files: 17788,
  skipped_files: 4040,
  pending_files: 13748,
  new_files: 13734,
  changed_files: 14,
  pending_by_source_type: { news: 4638, twitter: 7409, telegram: 1701 },
  pending_embeds: 321,
});

const fetchMock = vi.fn<typeof fetch>();

function requestBodies(): Array<Record<string, unknown>> {
  return fetchMock.mock.calls.map(([, init]) => JSON.parse(String(init?.body)) as Record<string, unknown>);
}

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

describe('SyncModal — dry-run preview', () => {
  it('sends dry_run: true, shows the preview card + large-batch warning, and does not call onSynced', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(LARGE_PREVIEW));
    const { onSynced } = renderModal();

    fireEvent.click(screen.getByRole('button', { name: /GCS 버킷/ }));
    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));

    const card = await screen.findByRole('region', { name: '사전 점검 결과' });
    expect(requestBodies()).toEqual([
      expect.objectContaining({ source: 'gcs', scope: 'all', force: false, dry_run: true }),
    ]);
    expect(String(fetchMock.mock.calls[0]?.[0])).toBe('/api/v1/sync');

    expect(card.textContent).toContain('미리보기 · DB 변경 없음');
    const cell = (label: string) => within(card).getByText(label).parentElement?.textContent ?? '';
    expect(cell('스캔 파일')).toContain('17,788');
    expect(cell('건너뜀(변경 없음)')).toContain('4,040');
    expect(cell('처리 예정 파일')).toContain('13,748');
    expect(cell('처리 예정 파일')).toContain('신규 13,734 · 변경 14');
    expect(cell('미임베딩 대기 문서')).toContain('321');
    expect(card.textContent).toContain('출처별 예정 파일: news 4,638 · twitter 7,409 · telegram 1,701');

    const warning = within(card).getByRole('alert');
    expect(warning.textContent).toContain('처리 예정 파일이 많습니다(13,748개)');
    expect(warning.textContent).toContain('scripts/sync_prod.sh');
    expect(warning.textContent).toContain('scripts/sync_local_db.sh');

    expect(onSynced).not.toHaveBeenCalled();
    expect(screen.queryByText(/동기화 완료/)).toBeNull();
  });

  it('then runs the real sync with dry_run: false, calls onSynced, and replaces the preview', async () => {
    const small = syncResponse({ dry_run: true, scanned_files: 3, skipped_files: 1, pending_files: 2, new_files: 1, changed_files: 1 });
    const done = syncResponse({ scanned_files: 3, skipped_files: 1, processed_files: 2, inserted_count: 2, upserted_count: 2, pending_files: 2 });
    fetchMock.mockResolvedValueOnce(jsonResponse(small)).mockResolvedValueOnce(jsonResponse(done));
    const { onSynced } = renderModal();

    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));
    const card = await screen.findByRole('region', { name: '사전 점검 결과' });
    expect(within(card).queryByRole('alert')).toBeNull(); // below the large-batch threshold
    expect(onSynced).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: '동기화 실행' }));
    await screen.findByText(/동기화 완료 · 반영 2건/);

    expect(requestBodies().map((body) => body.dry_run)).toEqual([true, false]);
    expect(onSynced).toHaveBeenCalledTimes(1);
    expect(onSynced).toHaveBeenCalledWith(expect.objectContaining({ dry_run: false, upserted_count: 2 }));
    expect(screen.queryByRole('region', { name: '사전 점검 결과' })).toBeNull();
  });

  it('says so when nothing is pending', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(syncResponse({ dry_run: true, scanned_files: 5, skipped_files: 5 })));
    renderModal();
    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));
    const card = await screen.findByRole('region', { name: '사전 점검 결과' });
    expect(card.textContent).toContain('처리할 신규·변경 파일이 없습니다.');
  });

  it.each([
    ['scope', () => fireEvent.click(screen.getByRole('button', { name: '✈️ 텔레그램' }))],
    ['force', () => fireEvent.click(screen.getByRole('switch', { name: /강제 재적재/ }))],
    ['date', () => fireEvent.change(screen.getByLabelText('동기화 시작일'), { target: { value: '2026-12-01' } })],
    ['source', () => fireEvent.click(screen.getByRole('button', { name: /GCS 버킷/ }))],
  ])('resets the preview when the %s condition changes', async (_name, change) => {
    fetchMock.mockResolvedValueOnce(jsonResponse(LARGE_PREVIEW));
    renderModal();
    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));
    await screen.findByRole('region', { name: '사전 점검 결과' });

    change();

    expect(screen.queryByRole('region', { name: '사전 점검 결과' })).toBeNull();
    expect(screen.getByText(/조건이 변경되어 이전 미리보기 결과를 초기화했습니다/)).toBeTruthy();
  });

  it('keeps the preview when only embedding options change', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(LARGE_PREVIEW));
    renderModal();
    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));
    await screen.findByRole('region', { name: '사전 점검 결과' });

    fireEvent.click(screen.getByRole('switch', { name: /임베딩 생성/ }));
    expect(screen.getByRole('region', { name: '사전 점검 결과' })).toBeTruthy();
  });

  it('treats a response without dry_run (older backend) as a real sync', async () => {
    const legacy = syncResponse({ processed_files: 3, inserted_count: 3, upserted_count: 3 });
    delete legacy.dry_run;
    fetchMock.mockResolvedValueOnce(jsonResponse(legacy));
    const { onSynced } = renderModal();

    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));
    await screen.findByText(/동기화 완료 · 반영 3건/);
    expect(onSynced).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/미리보기\(dry_run\)를 지원하지 않아 실제 동기화가 실행되었습니다/)).toBeTruthy();
    expect(screen.queryByRole('region', { name: '사전 점검 결과' })).toBeNull();
  });

  it('disables both actions while a preview is running', async () => {
    let resolve: (value: Response) => void = () => undefined;
    fetchMock.mockReturnValueOnce(new Promise<Response>((r) => (resolve = r)));
    renderModal();

    fireEvent.click(screen.getByRole('button', { name: '미리보기' }));
    const previewButton = await screen.findByRole('button', { name: '점검 중…' });
    expect((previewButton as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: '동기화 실행' }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/파일 목록만 확인합니다/)).toBeTruthy();

    resolve(jsonResponse(LARGE_PREVIEW));
    await waitFor(() => expect(screen.getByRole('button', { name: '미리보기' })).toBeTruthy());
  });
});

describe('SyncModal — client-driven paging (I4-2 2·3단계)', () => {
  it('runs 3-stage paged sync (plan -> file pages -> embed pages -> single finalize) and calls onSynced once', async () => {
    fetchMock
      // Stage 1: automatic dry_run plan (no fresh preview yet)
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            dry_run: true,
            plan_id: 'plan-abc',
            scanned_files: 150,
            skipped_files: 20,
            pending_files: 130,
            new_files: 130,
            pending_embeds: 60,
            has_more_files: true,
            remaining_files: 130,
            finalized: false,
          }),
        ),
      )
      // Stage 2, page 1: 100 files
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'plan-abc',
            scanned_files: 150,
            skipped_files: 20,
            processed_files: 100,
            inserted_count: 100,
            upserted_count: 100,
            by_source_type: { news: 60, twitter: 40, telegram: 0 },
            next_cursor: 'cur-100',
            has_more_files: true,
            remaining_files: 30,
            has_more: true,
            finalized: false,
          }),
        ),
      )
      // Stage 2, page 2: 30 files
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'plan-abc',
            scanned_files: 150,
            skipped_files: 20,
            processed_files: 30,
            inserted_count: 25,
            updated_count: 5,
            upserted_count: 30,
            by_source_type: { news: 0, twitter: 0, telegram: 30 },
            next_cursor: null,
            has_more_files: false,
            remaining_files: 0,
            has_more: false,
            finalized: false,
          }),
        ),
      )
      // Stage 3, embed page 1
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'plan-abc',
            embedded_count: 500,
            has_more_embeds: true,
            remaining_embeds: 120,
            has_more: true,
            finalized: false,
          }),
        ),
      )
      // Stage 3, embed page 2
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'plan-abc',
            embedded_count: 120,
            has_more_embeds: false,
            remaining_embeds: 0,
            has_more: false,
            finalized: false,
          }),
        ),
      )
      // Finalize once with snapshot upload
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'plan-abc',
            snapshot_action: 'uploaded',
            snapshot_generation: 9,
            finalized: true,
          }),
        ),
      );

    const { onSynced } = renderModal();
    fireEvent.click(screen.getByRole('button', { name: /GCS 버킷/ }));
    fireEvent.click(screen.getByRole('switch', { name: /임베딩 생성/ }));
    fireEvent.click(screen.getByRole('button', { name: '동기화 실행' }));

    await screen.findByText(/동기화 완료 · 반영 130건/);

    const bodies = requestBodies();
    expect(bodies).toHaveLength(6);
    expect(bodies[0]).toMatchObject({ source: 'gcs', dry_run: true });
    expect(bodies[1]).toMatchObject({
      dry_run: false,
      max_files: 100,
      cursor: null,
      plan_id: 'plan-abc',
      time_budget_sec: 30,
      embed: false,
      upload_snapshot: false,
      finalize: false,
    });
    expect(bodies[2]).toMatchObject({
      dry_run: false,
      max_files: 100,
      cursor: 'cur-100',
      plan_id: 'plan-abc',
      embed: false,
      upload_snapshot: false,
      finalize: false,
    });
    expect(bodies[3]).toMatchObject({
      dry_run: false,
      max_files: 0,
      plan_id: 'plan-abc',
      embed: true,
      max_embed: 500,
      upload_snapshot: false,
      finalize: false,
    });
    expect(bodies[4]).toMatchObject({
      dry_run: false,
      max_files: 0,
      plan_id: 'plan-abc',
      embed: true,
      max_embed: 500,
      upload_snapshot: false,
      finalize: false,
    });
    expect(bodies[5]).toMatchObject({
      dry_run: false,
      max_files: 0,
      plan_id: 'plan-abc',
      embed: false,
      upload_snapshot: true,
      finalize: true,
    });

    expect(onSynced).toHaveBeenCalledTimes(1);
    expect(onSynced).toHaveBeenCalledWith(
      expect.objectContaining({
        processed_files: 130,
        inserted_count: 125,
        updated_count: 5,
        upserted_count: 130,
        embedded_count: 620,
        snapshot_action: 'uploaded',
        snapshot_generation: 9,
      }),
    );
  });

  it('waits on 429 retry_after_sec and automatically resumes embedding', async () => {
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            dry_run: true,
            plan_id: 'plan-429',
            scanned_files: 2,
            skipped_files: 2,
            pending_files: 0,
            pending_embeds: 4,
            finalized: false,
          }),
        ),
      )
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'plan-429',
            embedded_count: 2,
            has_more_embeds: true,
            remaining_embeds: 2,
            retry_after_sec: 0.05,
            finalized: false,
          }),
        ),
      )
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'plan-429',
            embedded_count: 2,
            has_more_embeds: false,
            remaining_embeds: 0,
            retry_after_sec: null,
            finalized: false,
          }),
        ),
      )
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'plan-429',
            snapshot_action: 'uploaded',
            finalized: true,
          }),
        ),
      );

    const { onSynced } = renderModal();
    fireEvent.click(screen.getByRole('switch', { name: /임베딩 생성/ }));
    fireEvent.click(screen.getByRole('button', { name: '동기화 실행' }));

    await screen.findByText(/동기화 완료 · 반영 0건/);
    expect(requestBodies()).toHaveLength(4);
    expect(onSynced).toHaveBeenCalledTimes(1);
    expect(onSynced).toHaveBeenCalledWith(expect.objectContaining({ embedded_count: 4, snapshot_action: 'uploaded' }));
  });

  it('stops cleanly when [중지 및 현재까지 저장] is clicked, runs finalize once, and registers beforeunload', async () => {
    let resolvePage1: (r: Response) => void = () => undefined;
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            dry_run: true,
            plan_id: 'plan-stop',
            scanned_files: 200,
            pending_files: 200,
            has_more_files: true,
            remaining_files: 200,
            finalized: false,
          }),
        ),
      )
      .mockReturnValueOnce(new Promise<Response>((r) => (resolvePage1 = r)))
      .mockResolvedValueOnce(
        jsonResponse(
          syncResponse({
            plan_id: 'plan-stop',
            snapshot_action: 'uploaded',
            finalized: true,
          }),
        ),
      );

    const { onSynced } = renderModal();
    fireEvent.click(screen.getByRole('button', { name: '동기화 실행' }));

    const stopButton = await screen.findByRole('button', { name: '중지 및 현재까지 저장' });

    // beforeunload guard must be active while syncing.
    const unloadEvent = new Event('beforeunload', { cancelable: true });
    window.dispatchEvent(unloadEvent);
    expect(unloadEvent.defaultPrevented).toBe(true);

    fireEvent.click(stopButton);
    expect(screen.getByText(/중지 요청됨/)).toBeTruthy();

    resolvePage1(
      jsonResponse(
        syncResponse({
          plan_id: 'plan-stop',
          scanned_files: 200,
          processed_files: 100,
          inserted_count: 100,
          upserted_count: 100,
          next_cursor: 'cur-100',
          has_more_files: true,
          remaining_files: 100,
          finalized: false,
        }),
      ),
    );

    await screen.findByText(/중지됨 · 현재까지 반영 100건 저장 완료/);

    // Only plan -> page 1 -> finalize were sent (page 2 skipped).
    const bodies = requestBodies();
    expect(bodies).toHaveLength(3);
    expect(bodies[2]).toMatchObject({ max_files: 0, embed: false, finalize: true, upload_snapshot: true });
    expect(onSynced).toHaveBeenCalledTimes(1);
    expect(onSynced).toHaveBeenCalledWith(expect.objectContaining({ processed_files: 100, snapshot_action: 'uploaded' }));

    // beforeunload guard must be removed after completion.
    const afterEvent = new Event('beforeunload', { cancelable: true });
    window.dispatchEvent(afterEvent);
    expect(afterEvent.defaultPrevented).toBe(false);
  });
});
