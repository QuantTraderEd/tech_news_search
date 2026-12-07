import {
  BookOpen,
  Check,
  CircleStop,
  Copy,
  ExternalLink,
  Eye,
  KeyRound,
  Link2,
  LoaderCircle,
  Quote,
  RefreshCw,
  Repeat2,
  Sparkles,
  TriangleAlert,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import type { RagSession } from '../hooks/useRagStream';
import { readTelegramMetadata, type RagReference } from '../types/search';
import { formatDateTime, formatNumber } from '../utils/format';
import { termsFromQuery } from '../utils/highlight';
import { describeIncompleteAnswer, mergeCitedOrder, orderReferences } from '../utils/rag';
import { RAG_QUICK_CHIPS } from '../utils/sources';
import { displayUrl, safeExternalUrl } from '../utils/url';
import { HighlightText } from './HighlightText';
import { MarkdownLite } from './MarkdownLite';
import { SourceBadge } from './SourceBadge';

export interface RagAnswerPanelProps {
  /** Session to display (may belong to a previous question/filter set → `stale`). */
  session: RagSession | null;
  stale: boolean;
  /** Current question in the URL / search bar. */
  question: string;
  onRun: () => void;
  onStop: () => void;
  onAsk: (question: string) => void;
  onOpenDetail: (id: number, terms: string[]) => void;
  onAuthHelp: () => void;
}

function StatusPill({ session }: { session: RagSession }) {
  switch (session.status) {
    case 'retrieving':
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-2.5 py-1 text-xs font-semibold text-indigo-700">
          <LoaderCircle className="size-3.5 animate-spin" aria-hidden />
          근거 문서 검색 중
        </span>
      );
    case 'streaming':
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-violet-50 px-2.5 py-1 text-xs font-semibold text-violet-700">
          <span className="relative flex size-2">
            <span className="absolute inline-flex size-full animate-ping rounded-full bg-violet-400 opacity-75" />
            <span className="relative inline-flex size-2 rounded-full bg-violet-500" />
          </span>
          실시간 분석 생성 중
        </span>
      );
    case 'done':
      if (session.incomplete) {
        return (
          <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-700">
            <TriangleAlert className="size-3.5" aria-hidden />
            답변 미완결
            {session.elapsedMs !== null && <span className="font-normal opacity-80">· {(session.elapsedMs / 1000).toFixed(1)}초</span>}
          </span>
        );
      }
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1 text-xs font-semibold text-emerald-700">
          <Check className="size-3.5" aria-hidden />
          분석 완료
          {session.elapsedMs !== null && <span className="font-normal opacity-80">· {(session.elapsedMs / 1000).toFixed(1)}초</span>}
        </span>
      );
    case 'error':
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-red-50 px-2.5 py-1 text-xs font-semibold text-red-700">
          <TriangleAlert className="size-3.5" aria-hidden />
          오류
        </span>
      );
    case 'aborted':
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-600">
          <CircleStop className="size-3.5" aria-hidden />
          중지됨
        </span>
      );
  }
}

function ReferenceCard({
  reference,
  cited,
  highlighted,
  terms,
  onOpenDetail,
}: {
  reference: RagReference;
  cited: boolean;
  highlighted: boolean;
  terms: string[];
  onOpenDetail: (id: number, terms: string[]) => void;
}) {
  const url = safeExternalUrl(reference.url);
  const telegram = reference.source_type === 'telegram' ? readTelegramMetadata(reference.metadata) : null;
  return (
    <li
      id={`rag-ref-${reference.ref_index}`}
      className={`scroll-mt-28 rounded-xl border p-4 transition-all duration-500 ${
        highlighted
          ? 'border-amber-300 bg-amber-50 ring-4 ring-amber-200/70'
          : cited
            ? 'border-indigo-200 bg-white shadow-sm'
            : 'border-slate-200 bg-slate-50/60'
      }`}
    >
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 text-xs text-slate-500">
        <span
          className={`inline-flex h-6 min-w-6 items-center justify-center rounded-md px-1.5 text-xs font-bold tabular-nums ${
            cited ? 'bg-indigo-600 text-white' : 'bg-slate-200 text-slate-600'
          }`}
        >
          {reference.ref_index}
        </span>
        <SourceBadge sourceType={reference.source_type} source={reference.source} label={reference.source_label} />
        {reference.source_type === 'news' &&
          reference.categories.map((c) => (
            <span key={c} className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">
              #{c}
            </span>
          ))}
        {telegram?.views !== null && telegram?.views !== undefined && (
          <span className="inline-flex items-center gap-1" title="조회수">
            <Eye className="size-3.5" aria-hidden />
            {formatNumber(telegram.views)}
          </span>
        )}
        {telegram?.forwards !== null && telegram?.forwards !== undefined && (
          <span className="inline-flex items-center gap-1" title="공유수">
            <Repeat2 className="size-3.5" aria-hidden />
            {formatNumber(telegram.forwards)}
          </span>
        )}
        {cited && <span className="rounded-full bg-indigo-50 px-2 py-0.5 font-semibold text-indigo-700">인용됨</span>}
        <time className="ml-auto tabular-nums text-slate-400">{formatDateTime(reference.published_at || reference.published_date)}</time>
      </div>

      <h4 className="mt-2 text-[15px] font-semibold leading-snug text-slate-900">
        <HighlightText text={reference.title} terms={terms} />
      </h4>

      {reference.relevant_text && (
        <blockquote className="mt-2 flex gap-2 rounded-lg bg-white/80 p-2.5 text-sm leading-6 text-slate-600 ring-1 ring-slate-100">
          <Quote className="mt-1 size-3.5 shrink-0 text-slate-300" aria-hidden />
          <span className="line-clamp-5 whitespace-pre-line">
            <HighlightText text={reference.relevant_text} terms={terms} />
          </span>
        </blockquote>
      )}

      <div className="mt-2.5 flex flex-wrap items-center gap-2">
        {url ? (
          <a
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-w-0 max-w-full items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-800 hover:underline"
            title={url}
          >
            <Link2 className="size-3.5 shrink-0" aria-hidden />
            <span className="truncate">{displayUrl(url)}</span>
          </a>
        ) : (
          <span className="text-xs text-slate-400">원문 URL 없음</span>
        )}
        <div className="ml-auto flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => onOpenDetail(reference.id, terms)}
            className="inline-flex h-8 items-center gap-1 rounded-lg px-2.5 text-[13px] font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900"
          >
            <BookOpen className="size-3.5" aria-hidden />앱 내 전문 보기
          </button>
          {url && (
            <a
              href={url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex h-8 items-center gap-1 rounded-lg px-2.5 text-[13px] font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            >
              원문 이동
              <ExternalLink className="size-3.5" aria-hidden />
            </a>
          )}
        </div>
      </div>
    </li>
  );
}

/** ✨ AI analysis view: live streaming report with [n] citation badges + grounded reference cards. */
export function RagAnswerPanel({ session, stale, question, onRun, onStop, onAsk, onOpenDetail, onAuthHelp }: RagAnswerPanelProps) {
  const [highlighted, setHighlighted] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | undefined>(undefined);

  useEffect(() => () => window.clearTimeout(timerRef.current), []);

  const references = session?.references ?? [];
  const citedOrder = useMemo(
    () => (session ? mergeCitedOrder(session.answer, session.citedIndices, references.length) : []),
    [session, references.length],
  );
  const { cited, others } = useMemo(() => orderReferences(references, citedOrder), [references, citedOrder]);
  const terms = useMemo(
    () => (session ? [...session.expandedKeywords, ...termsFromQuery(session.question)] : []),
    [session],
  );
  const titleByIndex = useMemo(() => new Map(references.map((r) => [r.ref_index, `[${r.ref_index}] ${r.source_label} · ${r.title}`])), [references]);

  const scrollToRef = useCallback((index: number) => {
    const el = document.getElementById(`rag-ref-${index}`);
    if (!el) return;
    el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    setHighlighted(index);
    window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => setHighlighted(null), 2200);
  }, []);
  const citeTitle = useCallback((n: number) => titleByIndex.get(n), [titleByIndex]);

  const copyAnswer = async () => {
    if (!session?.answer) return;
    try {
      await navigator.clipboard.writeText(session.answer);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable (non-secure context) */
    }
  };

  // ---- Empty / ready states --------------------------------------------------------------------
  if (!session) {
    return (
      <section className="rounded-2xl border border-dashed border-indigo-200 bg-gradient-to-br from-indigo-50/70 via-white to-sky-50/70 p-6 text-center sm:p-10">
        <div className="mx-auto flex size-12 items-center justify-center rounded-2xl bg-indigo-600 text-white shadow-lg shadow-indigo-600/30">
          <Sparkles className="size-6" aria-hidden />
        </div>
        {question ? (
          <>
            <h2 className="mt-4 text-lg font-bold text-slate-900">이 질문으로 AI 분석을 실행할까요?</h2>
            <p className="mx-auto mt-2 max-w-xl text-[15px] font-medium text-slate-700">“{question}”</p>
            <p className="mx-auto mt-1.5 max-w-xl text-sm text-slate-500">
              현재 선택한 출처·기간 필터 안에서 의미 벡터 + 키워드(RRF) 하이브리드 검색으로 근거 문서를 찾고, 인용 번호가 달린 분석 리포트를 생성합니다.
            </p>
            <button
              type="button"
              onClick={onRun}
              className="mt-5 inline-flex h-11 items-center gap-2 rounded-xl bg-indigo-600 px-5 text-sm font-semibold text-white shadow-md shadow-indigo-600/25 transition hover:bg-indigo-700"
            >
              <Sparkles className="size-4" aria-hidden />
              AI 분석 실행
            </button>
          </>
        ) : (
          <>
            <h2 className="mt-4 text-lg font-bold text-slate-900">뉴스 · X · 텔레그램을 근거로 한 AI 분석 질의</h2>
            <p className="mx-auto mt-2 max-w-xl text-sm leading-6 text-slate-500">
              자연어로 질문하면 관련 문서를 찾아 종합 분석 리포트를 실시간으로 작성합니다. 본문의 <span className="cite-badge pointer-events-none">1</span>{' '}
              인용 배지를 누르면 해당 근거 텍스트와 실제 원문 링크로 이동합니다.
            </p>
            <div className="mt-5 flex flex-wrap justify-center gap-2">
              {RAG_QUICK_CHIPS.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  onClick={() => onAsk(chip)}
                  className="rounded-full bg-white px-3.5 py-1.5 text-sm font-medium text-indigo-700 shadow-sm ring-1 ring-indigo-100 transition hover:ring-indigo-300"
                >
                  ✨ {chip}
                </button>
              ))}
            </div>
          </>
        )}
      </section>
    );
  }

  const running = session.status === 'retrieving' || session.status === 'streaming';

  return (
    <div className="space-y-5">
      {stale && !running && (
        <div className="flex flex-col gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800 sm:flex-row sm:items-center sm:justify-between">
          <span>질문 또는 필터 조건이 변경되었습니다. 아래는 이전 조건의 분석 결과입니다.</span>
          <button
            type="button"
            onClick={onRun}
            disabled={!question}
            className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg bg-amber-600 px-3 text-[13px] font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
          >
            <RefreshCw className="size-3.5" aria-hidden />
            현재 조건으로 다시 분석
          </button>
        </div>
      )}

      {/* ---- AI report card ---- */}
      <section className="overflow-hidden rounded-2xl border border-indigo-100 bg-white shadow-sm">
        <div className="flex flex-wrap items-center gap-2 border-b border-indigo-50 bg-gradient-to-r from-indigo-50 via-violet-50 to-sky-50 px-4 py-3 sm:px-6">
          <h2 className="flex items-center gap-2 text-base font-bold text-slate-900">
            <Sparkles className="size-5 text-indigo-600" aria-hidden />
            AI 종합 분석 리포트
          </h2>
          <StatusPill session={session} />
          <div className="ml-auto flex items-center gap-1.5">
            {running ? (
              <button
                type="button"
                onClick={onStop}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-semibold text-slate-700 ring-1 ring-slate-200 hover:bg-slate-50"
              >
                <CircleStop className="size-3.5" aria-hidden />
                중지
              </button>
            ) : (
              <>
                {session.answer && (
                  <button
                    type="button"
                    onClick={copyAnswer}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-medium text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
                  >
                    {copied ? <Check className="size-3.5 text-emerald-600" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
                    {copied ? '복사됨' : '복사'}
                  </button>
                )}
                {!stale && (
                  <button
                    type="button"
                    onClick={onRun}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-medium text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
                  >
                    <RefreshCw className="size-3.5" aria-hidden />
                    다시 분석
                  </button>
                )}
              </>
            )}
          </div>
        </div>

        <div className="px-4 py-4 sm:px-6 sm:py-5">
          <p className="text-sm font-semibold text-indigo-700">Q. {session.question}</p>
          {(session.retrievedCount > 0 || session.expandedKeywords.length > 0) && (
            <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs text-slate-500">
              <span>
                근거 문서 <b className="text-slate-700">{session.retrievedCount}</b>건 · 인용 <b className="text-slate-700">{cited.length}</b>건
              </span>
              {session.expandedKeywords.length > 0 && <span className="text-slate-300">|</span>}
              {session.expandedKeywords.slice(0, 10).map((kw) => (
                <span key={kw} className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">
                  {kw}
                </span>
              ))}
              {session.model && <span className="ml-auto text-slate-400">model: {session.model}</span>}
            </div>
          )}

          <div className="mt-4">
            {session.answer ? (
              <MarkdownLite
                text={session.answer}
                refCount={references.length}
                onCite={scrollToRef}
                citeTitle={citeTitle}
                streaming={session.status === 'streaming'}
              />
            ) : running ? (
              <div className="space-y-3" aria-live="polite">
                <p className="flex items-center gap-2 text-sm text-slate-500">
                  <LoaderCircle className="size-4 animate-spin text-indigo-500" aria-hidden />
                  {session.status === 'retrieving'
                    ? '의미 벡터 + 키워드 하이브리드 검색으로 근거 문서를 찾는 중…'
                    : `근거 문서 ${session.retrievedCount}건 확보 · 분석 리포트 생성 중…`}
                </p>
                <div className="skeleton h-4 w-11/12" />
                <div className="skeleton h-4 w-9/12" />
                <div className="skeleton h-4 w-10/12" />
              </div>
            ) : null}

            {session.status === 'error' && session.error && (
              <div className="mt-3 flex flex-col gap-2 rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700 sm:flex-row sm:items-center sm:justify-between">
                <span className="flex items-start gap-2">
                  <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
                  {session.error}
                </span>
                {session.authError && (
                  <button
                    type="button"
                    onClick={onAuthHelp}
                    className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-semibold text-red-700 ring-1 ring-red-200 hover:bg-red-100"
                  >
                    <KeyRound className="size-3.5" aria-hidden />
                    토큰 설정
                  </button>
                )}
              </div>
            )}
            {session.status === 'done' && session.incomplete && (
              <div
                role="status"
                className="mt-4 flex flex-col gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800 sm:flex-row sm:items-center sm:justify-between"
              >
                <span className="flex items-start gap-2">
                  <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
                  {describeIncompleteAnswer(session.incomplete, session.finishReason)}
                </span>
                {!stale && (
                  <button
                    type="button"
                    onClick={onRun}
                    className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg bg-amber-600 px-3 text-[13px] font-semibold text-white hover:bg-amber-700"
                  >
                    <RefreshCw className="size-3.5" aria-hidden />
                    다시 분석
                  </button>
                )}
              </div>
            )}
            {session.status === 'aborted' && (
              <p className="mt-3 text-sm text-slate-500">사용자가 분석 생성을 중지했습니다. 지금까지 생성된 내용만 표시됩니다.</p>
            )}
          </div>
        </div>
      </section>

      {/* ---- Grounded references ---- */}
      {references.length > 0 && (
        <section aria-labelledby="rag-refs-heading" className="space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-2">
            <h2 id="rag-refs-heading" className="flex items-center gap-2 text-base font-bold text-slate-900">
              <BookOpen className="size-5 text-slate-500" aria-hidden />
              근거 텍스트 및 원문 링크
            </h2>
            <p className="text-xs text-slate-500">URL·제목·발췌문은 백엔드 DB 레코드에서 직접 매핑된 실제 값입니다.</p>
          </div>

          {cited.length > 0 && (
            <div>
              <h3 className="mb-2 text-sm font-semibold text-indigo-700">인용된 출처 ({cited.length})</h3>
              <ul className="space-y-3">
                {cited.map((ref) => (
                  <ReferenceCard
                    key={ref.ref_index}
                    reference={ref}
                    cited
                    highlighted={highlighted === ref.ref_index}
                    terms={terms}
                    onOpenDetail={onOpenDetail}
                  />
                ))}
              </ul>
            </div>
          )}

          {others.length > 0 && (
            <div>
              <h3 className="mb-2 text-sm font-semibold text-slate-500">
                {cited.length > 0 ? '추가 검색 문서' : running ? '검색된 근거 문서' : '검색 문서'} ({others.length})
              </h3>
              <ul className="space-y-3">
                {others.map((ref) => (
                  <ReferenceCard
                    key={ref.ref_index}
                    reference={ref}
                    cited={false}
                    highlighted={highlighted === ref.ref_index}
                    terms={terms}
                    onOpenDetail={onOpenDetail}
                  />
                ))}
              </ul>
            </div>
          )}
        </section>
      )}
    </div>
  );
}

export default RagAnswerPanel;
