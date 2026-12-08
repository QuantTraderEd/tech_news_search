import {
  Brain,
  CircleCheck,
  Cloud,
  Eye,
  EyeOff,
  HardDrive,
  KeyRound,
  LoaderCircle,
  RefreshCw,
  ScanSearch,
  ShieldCheck,
  TriangleAlert,
  X,
} from 'lucide-react';
import { useEffect, useId, useRef, useState, type ReactNode } from 'react';

import { ApiError, getStoredToken, setStoredToken, triggerSync } from '../api/client';
import { SOURCE_TYPES, type SyncRequest, type SyncResponse, type SyncScope, type SyncSource } from '../types/search';
import { isValidIsoDate } from '../utils/date';
import { formatNumber } from '../utils/format';

export type SyncModalSection = 'sync' | 'tokens';

export interface SyncModalProps {
  open: boolean;
  initialSection: SyncModalSection;
  onClose: () => void;
  /** Called after a successful real sync (refresh stats + results). Never called for a dry-run preview. */
  onSynced: (result: SyncResponse) => void;
  /** Called after tokens are saved (re-run token-protected requests). */
  onTokensSaved: () => void;
}

const SCOPES: Array<{ value: SyncScope; label: string }> = [
  { value: 'all', label: '전체' },
  { value: 'news', label: '뉴스' },
  { value: 'twitter', label: '𝕏 트위터' },
  { value: 'telegram', label: '✈️ 텔레그램' },
];

function Toggle({
  checked,
  onChange,
  label,
  description,
  icon,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  description: string;
  icon?: ReactNode;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`flex w-full items-start gap-3 rounded-xl border p-3 text-left transition ${
        checked ? 'border-indigo-200 bg-indigo-50/70' : 'border-slate-200 bg-white hover:bg-slate-50'
      }`}
    >
      <span className={`relative mt-0.5 h-5 w-9 shrink-0 rounded-full transition ${checked ? 'bg-indigo-600' : 'bg-slate-300'}`} aria-hidden>
        <span className={`absolute top-0.5 size-4 rounded-full bg-white shadow transition-all ${checked ? 'left-[1.125rem]' : 'left-0.5'}`} />
      </span>
      <span className="min-w-0">
        <span className="flex items-center gap-1.5 text-sm font-semibold text-slate-800">
          {icon}
          {label}
        </span>
        <span className="mt-0.5 block text-xs leading-5 text-slate-500">{description}</span>
      </span>
    </button>
  );
}

function TokenInput({ label, hint, value, onChange }: { label: string; hint: string; value: string; onChange: (v: string) => void }) {
  const [visible, setVisible] = useState(false);
  const id = useId();
  return (
    <div>
      <label htmlFor={id} className="text-xs font-semibold text-slate-600">
        {label}
      </label>
      <div className="relative mt-1">
        <input
          id={id}
          type={visible ? 'text' : 'password'}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          autoComplete="off"
          spellCheck={false}
          placeholder="미설정"
          className="h-9 w-full rounded-lg border border-slate-200 bg-white pl-3 pr-9 font-mono text-sm outline-none focus:border-indigo-300 focus:ring-2 focus:ring-indigo-100"
        />
        <button
          type="button"
          onClick={() => setVisible((v) => !v)}
          className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-slate-400 hover:text-slate-600"
          aria-label={visible ? '토큰 숨기기' : '토큰 보기'}
        >
          {visible ? <EyeOff className="size-4" aria-hidden /> : <Eye className="size-4" aria-hidden />}
        </button>
      </div>
      <p className="mt-1 text-[11px] text-slate-400">{hint}</p>
    </div>
  );
}

function ResultGrid({ result }: { result: SyncResponse }) {
  const cells: Array<[string, number]> = [
    ['스캔 파일', result.scanned_files],
    ['처리 파일', result.processed_files],
    ['스킵 파일', result.skipped_files],
    ['신규', result.inserted_count],
    ['갱신', result.updated_count],
    ['변경 없음', result.unchanged_count],
    ['제외 레코드', result.skipped_records],
    ['임베딩', result.embedded_count],
  ];
  const byType = Object.entries(result.by_source_type);
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-4 gap-2">
        {cells.map(([label, value]) => (
          <div key={label} className="rounded-lg bg-white p-2 text-center ring-1 ring-emerald-100">
            <p className="text-[11px] text-slate-500">{label}</p>
            <p className="text-sm font-bold tabular-nums text-slate-800">{formatNumber(value)}</p>
          </div>
        ))}
      </div>
      <p className="text-xs text-slate-600">
        원천 <b>{result.sync_source.toUpperCase()}</b> · 범위 <b>{result.content_scope}</b> · 기간 <b>{result.date_range}</b> ·{' '}
        {(result.elapsed_ms / 1000).toFixed(1)}초
        {result.snapshot_action ? ` · 스냅샷 ${result.snapshot_action}` : ''}
      </p>
      {byType.length > 0 && (
        <p className="text-xs text-slate-600">
          유형별 반영: {byType.map(([type, count]) => `${type} ${formatNumber(count)}`).join(' · ')}
        </p>
      )}
      {result.errors.length > 0 && (
        <ul className="max-h-28 space-y-1 overflow-y-auto rounded-lg bg-amber-50 p-2 text-xs text-amber-800">
          {result.errors.map((err, i) => (
            <li key={i}>⚠ {err}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** Preview warning threshold: above this many files a single request risks the 60s hosting proxy limit. */
export const LARGE_PENDING_FILES = 100;

type RunMode = 'sync' | 'preview';

interface PreviewState {
  /** Condition key (source/scope/period/force) the preview was requested with. */
  key: string;
  data: SyncResponse;
  /** Set once the conditions change after the preview, so it is never shown again as current. */
  stale: boolean;
}

function PreviewCard({ result }: { result: SyncResponse }) {
  const pending = result.pending_files ?? 0;
  const breakdown = [
    `신규 ${formatNumber(result.new_files ?? 0)}`,
    `변경 ${formatNumber(result.changed_files ?? 0)}`,
    ...((result.forced_files ?? 0) > 0 ? [`강제 ${formatNumber(result.forced_files ?? 0)}`] : []),
  ].join(' · ');
  const cells: Array<{ label: string; value: number; sub?: string; strong?: boolean }> = [
    { label: '스캔 파일', value: result.scanned_files },
    { label: '건너뜀(변경 없음)', value: result.skipped_files },
    { label: '처리 예정 파일', value: pending, sub: breakdown, strong: true },
    { label: '미임베딩 대기 문서', value: result.pending_embeds ?? 0 },
  ];
  const byType = SOURCE_TYPES.map((type) => `${type} ${formatNumber(result.pending_by_source_type?.[type] ?? 0)}`).join(' · ');

  return (
    <section aria-label="사전 점검 결과" className="rounded-xl border border-indigo-200 bg-indigo-50/60 p-3">
      <p className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-indigo-700">
        <ScanSearch className="size-4" aria-hidden />
        사전 점검 결과 (미리보기 · DB 변경 없음)
      </p>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {cells.map((cell) => (
          <div
            key={cell.label}
            className={`rounded-lg p-2 text-center ring-1 ${cell.strong ? 'bg-indigo-600 text-white ring-indigo-600' : 'bg-white ring-slate-200'}`}
          >
            <p className={`text-[11px] ${cell.strong ? 'text-indigo-100' : 'text-slate-500'}`}>{cell.label}</p>
            <p className={`text-sm font-bold tabular-nums ${cell.strong ? 'text-white' : 'text-slate-800'}`}>{formatNumber(cell.value)}</p>
            {cell.sub && <p className="text-[10px] text-indigo-100">{cell.sub}</p>}
          </div>
        ))}
      </div>
      <p className="mt-3 text-xs text-slate-600">출처별 예정 파일: {byType}</p>
      <p className="mt-1 text-xs text-slate-500">
        원천 <b>{result.sync_source.toUpperCase()}</b> · 범위 <b>{result.content_scope}</b> · 기간 <b>{result.date_range}</b> ·{' '}
        {(result.elapsed_ms / 1000).toFixed(1)}초 · 실행 시점에 다시 스캔하므로 그 사이 도착한 파일은 함께 처리됩니다.
      </p>
      {pending === 0 && <p className="mt-2 text-xs font-medium text-slate-600">처리할 신규·변경 파일이 없습니다.</p>}
      {pending >= LARGE_PENDING_FILES && (
        <p role="alert" className="mt-2 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-2 text-xs text-amber-800">
          <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          <span>
            처리 예정 파일이 많습니다({formatNumber(pending)}개). 배포 환경은 60초 프록시 제한이 있으므로 기간·범위를 좁히거나 터미널{' '}
            <code>scripts/sync_prod.sh</code> / <code>scripts/sync_data.sh</code> 사용을 권장합니다.
          </span>
        </p>
      )}
      {result.snapshot_action === 'reload_pending' && (
        <p className="mt-2 text-xs text-slate-600">
          실제 실행 시 더 최신 GCS 스냅샷({result.snapshot_reload ?? '?'})을 먼저 내려받습니다. 위 수치는 현재 DB 기준입니다.
        </p>
      )}
      {result.errors.length > 0 && (
        <ul className="mt-2 max-h-28 space-y-1 overflow-y-auto rounded-lg bg-amber-50 p-2 text-xs text-amber-800">
          {result.errors.map((err, i) => (
            <li key={i}>⚠ {err}</li>
          ))}
        </ul>
      )}
    </section>
  );
}

/**
 * `[데이터 동기화]` modal: local (summary_mcp + telegram) / GCS incremental sync with scope, period,
 * force, embedding, snapshot options and optional X-Access-Token / X-Sync-Token settings.
 * Stays mounted while closed so an in-flight sync keeps its result.
 */
export function SyncModal({ open, initialSection, onClose, onSynced, onTokensSaved }: SyncModalProps) {
  const [source, setSource] = useState<SyncSource>('local');
  const [scope, setScope] = useState<SyncScope>('all');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [force, setForce] = useState(false);
  const [embed, setEmbed] = useState(false);
  const [uploadSnapshot, setUploadSnapshot] = useState(true);
  const [maxEmbed, setMaxEmbed] = useState('');

  const [tokensOpen, setTokensOpen] = useState(initialSection === 'tokens');
  const [accessToken, setAccessToken] = useState(() => getStoredToken('access'));
  const [syncToken, setSyncToken] = useState(() => getStoredToken('sync'));
  const [tokensSaved, setTokensSaved] = useState(false);

  const [running, setRunning] = useState<RunMode | null>(null);
  const [result, setResult] = useState<SyncResponse | null>(null);
  const [preview, setPreview] = useState<PreviewState | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const titleId = useId();
  const busy = running !== null;

  // Only these inputs change the preview numbers (embed / max_embed / snapshot upload do not).
  const conditionKey = JSON.stringify([source, scope, dateFrom, dateTo, force]);
  useEffect(() => {
    setPreview((prev) => (prev && !prev.stale && prev.key !== conditionKey ? { ...prev, stale: true } : prev));
  }, [conditionKey]);
  const previewIsCurrent = preview !== null && !preview.stale && preview.key === conditionKey;

  useEffect(() => {
    if (!open) return;
    if (initialSection === 'tokens') setTokensOpen(true);
    setAccessToken(getStoredToken('access'));
    setSyncToken(getStoredToken('sync'));
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    const timer = window.setTimeout(() => dialogRef.current?.focus(), 0);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.clearTimeout(timer);
    };
  }, [open, initialSection, onClose]);

  if (!open) return null;

  const saveTokens = () => {
    setStoredToken('access', accessToken);
    setStoredToken('sync', syncToken);
    setTokensSaved(true);
    window.setTimeout(() => setTokensSaved(false), 1600);
    onTokensSaved();
  };

  const validationError = (() => {
    if (dateFrom && !isValidIsoDate(dateFrom)) return '시작일 형식이 올바르지 않습니다.';
    if (dateTo && !isValidIsoDate(dateTo)) return '종료일 형식이 올바르지 않습니다.';
    if (dateFrom && dateTo && dateFrom > dateTo) return '시작일은 종료일보다 이후일 수 없습니다.';
    if (embed && maxEmbed) {
      const n = Number(maxEmbed);
      if (!Number.isInteger(n) || n < 1 || n > 20000) return '최대 임베딩 건수는 1 ~ 20,000 사이 정수여야 합니다.';
    }
    return null;
  })();

  const run = async (mode: RunMode) => {
    if (busy || validationError) return;
    // Persist tokens typed in the form so the request uses them.
    setStoredToken('access', accessToken);
    setStoredToken('sync', syncToken);
    const payload: SyncRequest = {
      source,
      scope,
      date_from: dateFrom || null,
      date_to: dateTo || null,
      force,
      upload_snapshot: uploadSnapshot,
      embed,
      max_embed: embed && maxEmbed ? Number(maxEmbed) : null,
      dry_run: mode === 'preview',
    };
    const requestKey = conditionKey;
    setRunning(mode);
    setError(null);
    setNotice(null);
    setResult(null);
    // A real run makes any earlier preview obsolete.
    if (mode === 'sync') setPreview(null);
    try {
      const response = await triggerSync(payload);
      if (mode === 'preview' && response.dry_run === true) {
        // Nothing changed in the DB: no onSynced (stats/search refresh).
        setPreview({ key: requestKey, data: response, stale: false });
      } else {
        if (mode === 'preview') {
          // An older backend ignores dry_run and really syncs; report it as the real sync it was.
          setPreview(null);
          setNotice('백엔드가 미리보기(dry_run)를 지원하지 않아 실제 동기화가 실행되었습니다. 백엔드를 최신 버전으로 배포하세요.');
        }
        setResult(response);
        onSynced(response);
      }
    } catch (err) {
      const apiError = err instanceof ApiError ? err : null;
      setError(apiError?.detail ?? (err instanceof Error ? err.message : String(err)));
      if (apiError?.isAuthError) setTokensOpen(true);
    } finally {
      setRunning(null);
    }
  };

  const inputClass =
    'h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-sm text-slate-700 outline-none focus:border-indigo-300 focus:ring-2 focus:ring-indigo-100';

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center sm:items-center sm:p-4" role="presentation">
      <div className="animate-fade-in absolute inset-0 bg-slate-900/45 backdrop-blur-[2px]" onClick={onClose} aria-hidden />
      <div
        ref={dialogRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="animate-pop-in relative flex max-h-[92vh] w-full max-w-xl flex-col overflow-hidden rounded-t-2xl bg-white shadow-2xl outline-none sm:rounded-2xl"
      >
        <div className="flex items-center gap-3 border-b border-slate-100 px-5 py-4">
          <div className="flex size-9 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
            <RefreshCw className={`size-5 ${busy ? 'animate-spin' : ''}`} aria-hidden />
          </div>
          <div className="min-w-0 flex-1">
            <h2 id={titleId} className="text-base font-bold text-slate-900">
              데이터 동기화
            </h2>
            <p className="text-xs text-slate-500">신규·변경 파일만 지문(etag/md5/mtime) 기준으로 증분 색인합니다. [미리보기]로 처리 규모를 먼저 확인하세요.</p>
          </div>
          <button type="button" onClick={onClose} className="rounded-lg p-2 text-slate-500 hover:bg-slate-100" aria-label="닫기">
            <X className="size-5" aria-hidden />
          </button>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto px-5 py-5">
          <fieldset>
            <legend className="mb-2 text-xs font-semibold text-slate-600">동기화 원천</legend>
            <div className="grid gap-2 sm:grid-cols-2">
              {(
                [
                  {
                    value: 'local' as const,
                    icon: <HardDrive className="size-5" aria-hidden />,
                    title: '로컬 디렉토리',
                    desc: 'tech_news_summary_mcp/data + tech_news_telegram/data',
                  },
                  {
                    value: 'gcs' as const,
                    icon: <Cloud className="size-5" aria-hidden />,
                    title: 'GCS 버킷',
                    desc: 'news_data/{YYYYMMDD}/ — 수동 업로드한 텔레그램 포함',
                  },
                ]
              ).map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setSource(opt.value)}
                  aria-pressed={source === opt.value}
                  className={`flex items-start gap-3 rounded-xl border p-3 text-left transition ${
                    source === opt.value ? 'border-indigo-300 bg-indigo-50 ring-2 ring-indigo-100' : 'border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  <span className={source === opt.value ? 'text-indigo-600' : 'text-slate-400'}>{opt.icon}</span>
                  <span>
                    <span className="block text-sm font-semibold text-slate-800">{opt.title}</span>
                    <span className="mt-0.5 block text-[11px] leading-4 text-slate-500">{opt.desc}</span>
                  </span>
                </button>
              ))}
            </div>
          </fieldset>

          <fieldset>
            <legend className="mb-2 text-xs font-semibold text-slate-600">동기화 범위</legend>
            <div className="inline-flex rounded-xl bg-slate-100 p-1">
              {SCOPES.map((s) => (
                <button
                  key={s.value}
                  type="button"
                  onClick={() => setScope(s.value)}
                  aria-pressed={scope === s.value}
                  className={`rounded-lg px-3 py-1.5 text-[13px] font-semibold transition ${
                    scope === s.value ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  {s.label}
                </button>
              ))}
            </div>
          </fieldset>

          <fieldset>
            <legend className="mb-2 text-xs font-semibold text-slate-600">기간 (선택 · 비우면 전체 기간 증분 감지)</legend>
            <div className="grid grid-cols-2 gap-2">
              <input type="date" aria-label="동기화 시작일" value={dateFrom} onChange={(e) => setDateFrom(e.target.value)} className={inputClass} />
              <input type="date" aria-label="동기화 종료일" value={dateTo} onChange={(e) => setDateTo(e.target.value)} className={inputClass} />
            </div>
          </fieldset>

          <div className="space-y-2">
            <Toggle
              checked={force}
              onChange={setForce}
              label="강제 재적재 (force)"
              description="파일 지문을 무시하고 기간 내 모든 파일을 다시 색인합니다."
              icon={<RefreshCw className="size-3.5" aria-hidden />}
            />
            <Toggle
              checked={embed}
              onChange={setEmbed}
              label="임베딩 생성 (embed)"
              description="신규·변경 문서의 768차원 임베딩을 생성해 AI 분석 질의(RAG)에 반영합니다. Gemini API 호출이 발생합니다."
              icon={<Brain className="size-3.5" aria-hidden />}
            />
            {embed && (
              <div className="ml-12 flex items-center gap-2">
                <label htmlFor={`${titleId}-max`} className="text-xs font-medium text-slate-600">
                  최대 임베딩 건수
                </label>
                <input
                  id={`${titleId}-max`}
                  type="number"
                  min={1}
                  max={20000}
                  inputMode="numeric"
                  value={maxEmbed}
                  onChange={(e) => setMaxEmbed(e.target.value)}
                  placeholder="제한 없음"
                  className={`${inputClass} w-32`}
                />
              </div>
            )}
            <Toggle
              checked={uploadSnapshot}
              onChange={setUploadSnapshot}
              label="DB 스냅샷 업로드"
              description="Cloud Run 스냅샷 모드에서 동기화 후 압축 DB 스냅샷을 GCS에 업로드합니다 (로컬 모드는 영향 없음)."
              icon={<Cloud className="size-3.5" aria-hidden />}
            />
          </div>

          <section className="rounded-xl border border-slate-200">
            <button
              type="button"
              onClick={() => setTokensOpen((v) => !v)}
              aria-expanded={tokensOpen}
              className="flex w-full items-center gap-2 px-3 py-2.5 text-left text-sm font-semibold text-slate-700"
            >
              <KeyRound className="size-4 text-slate-500" aria-hidden />
              접근 토큰 설정 (선택)
              <span className="ml-auto text-xs font-normal text-slate-400">
                {getStoredToken('access') || getStoredToken('sync') ? '설정됨' : '미설정'} · {tokensOpen ? '접기' : '펼치기'}
              </span>
            </button>
            {tokensOpen && (
              <div className="space-y-3 border-t border-slate-100 p-3">
                <TokenInput
                  label="X-Access-Token"
                  hint="백엔드 APP_ACCESS_TOKEN 설정 시 검색·상세·통계·RAG·동기화 API에 필요합니다."
                  value={accessToken}
                  onChange={setAccessToken}
                />
                <TokenInput
                  label="X-Sync-Token"
                  hint="백엔드 SYNC_API_TOKEN 설정 시 POST /api/v1/sync 에 필요합니다."
                  value={syncToken}
                  onChange={setSyncToken}
                />
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={saveTokens}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-slate-900 px-3 text-[13px] font-semibold text-white hover:bg-slate-800"
                  >
                    <ShieldCheck className="size-3.5" aria-hidden />
                    토큰 저장
                  </button>
                  {tokensSaved && <span className="text-xs font-medium text-emerald-600">저장되었습니다</span>}
                  <span className="ml-auto text-[11px] text-slate-400">이 브라우저의 localStorage에만 저장됩니다.</span>
                </div>
              </div>
            )}
          </section>

          {error && (
            <p className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700">
              <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
              {error}
            </p>
          )}
          {notice && (
            <p className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800">
              <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
              {notice}
            </p>
          )}
          {preview && previewIsCurrent && <PreviewCard result={preview.data} />}
          {preview && !previewIsCurrent && (
            <p className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
              조건이 변경되어 이전 미리보기 결과를 초기화했습니다. 다시 [미리보기]를 실행하세요.
            </p>
          )}
          {result && (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3">
              <p className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-emerald-700">
                <CircleCheck className="size-4" aria-hidden />
                동기화 완료 · 반영 {formatNumber(result.upserted_count)}건
              </p>
              <ResultGrid result={result} />
            </div>
          )}
        </div>

        <div className="flex items-center gap-2 border-t border-slate-100 bg-slate-50/70 px-5 py-3">
          {validationError ? (
            <p className="text-xs text-red-600">{validationError}</p>
          ) : running === 'sync' ? (
            <p className="text-xs text-slate-500">대량 파일·임베딩은 수 분이 걸릴 수 있습니다. 창을 닫아도 계속 진행됩니다.</p>
          ) : running === 'preview' ? (
            <p className="text-xs text-slate-500">파일 목록만 확인합니다 (내용 다운로드·DB 변경 없음).</p>
          ) : null}
          <div className="ml-auto flex gap-2">
            <button type="button" onClick={onClose} className="h-9 rounded-lg px-3 text-sm font-medium text-slate-600 hover:bg-slate-100">
              닫기
            </button>
            <button
              type="button"
              onClick={() => void run('preview')}
              disabled={busy || validationError !== null}
              title="파일 목록만 비교해 처리 예정 규모를 확인합니다 (DB 변경 없음)"
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-indigo-200 bg-white px-3 text-sm font-semibold text-indigo-700 hover:bg-indigo-50 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {running === 'preview' ? <LoaderCircle className="size-4 animate-spin" aria-hidden /> : <ScanSearch className="size-4" aria-hidden />}
              {running === 'preview' ? '점검 중…' : '미리보기'}
            </button>
            <button
              type="button"
              onClick={() => void run('sync')}
              disabled={busy || validationError !== null}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-indigo-600 px-4 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {running === 'sync' ? <LoaderCircle className="size-4 animate-spin" aria-hidden /> : <RefreshCw className="size-4" aria-hidden />}
              {running === 'sync' ? '동기화 중…' : '동기화 실행'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

export default SyncModal;
