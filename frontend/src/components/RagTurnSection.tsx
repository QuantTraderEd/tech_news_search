import {
  BookOpen,
  Check,
  ChevronRight,
  CircleStop,
  Copy,
  CornerDownRight,
  ExternalLink,
  Eye,
  KeyRound,
  Link2,
  LoaderCircle,
  Quote,
  RefreshCw,
  Repeat2,
  RotateCcw,
  Sparkles,
  TriangleAlert,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import type { RagSession, RagTurn } from '../hooks/useRagStream';
import { readTelegramMetadata, type RagReference } from '../types/search';
import { formatDateTime, formatNumber } from '../utils/format';
import { termsFromQuery } from '../utils/highlight';
import {
  comparisonGroupByRef,
  comparisonGroupLabel,
  describeIncompleteAnswer,
  mergeCitedOrder,
  orderReferences,
  turnCitationScope,
} from '../utils/rag';
import { buildTurnMarkdown, canExportTurn, turnExportFilename } from '../utils/ragExport';
import { displayUrl, safeExternalUrl } from '../utils/url';
import { HighlightText } from './HighlightText';
import { MarkdownLite } from './MarkdownLite';
import { RagCompareBanner } from './RagCompareBanner';
import { RagExportActions } from './RagExportActions';
import { SourceBadge } from './SourceBadge';

/** DOM id of a reference card: unique per turn because the same number can appear in several turns. */
export const ragRefCardId = (turnNumber: number, refIndex: number) => `rag-ref-t${turnNumber}-${refIndex}`;
/** DOM id of a turn's card (scroll target when a follow-up starts). */
export const ragTurnCardId = (turnNumber: number) => `rag-turn-t${turnNumber}`;

function StatusPill({ turn }: { turn: RagTurn }) {
  switch (turn.status) {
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
      if (turn.incomplete) {
        return (
          <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-700">
            <TriangleAlert className="size-3.5" aria-hidden />
            답변 미완결
            {turn.elapsedMs !== null && <span className="font-normal opacity-80">· {(turn.elapsedMs / 1000).toFixed(1)}초</span>}
          </span>
        );
      }
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1 text-xs font-semibold text-emerald-700">
          <Check className="size-3.5" aria-hidden />
          분석 완료
          {turn.elapsedMs !== null && <span className="font-normal opacity-80">· {(turn.elapsedMs / 1000).toFixed(1)}초</span>}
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

/** How the backend answered a follow-up turn (actual mode, new / removed documents). */
function ModeBadges({ turn }: { turn: RagTurn }) {
  if (!turn.mode) return null;
  return (
    <>
      <span className="inline-flex items-center rounded-full bg-white px-2.5 py-1 text-xs font-semibold text-slate-600 ring-1 ring-slate-200">
        {turn.mode === 'reanalyze' ? '근거 안에서 다시 분석' : `추가 검색 · 새 문서 ${turn.newRefIndices.length}건`}
      </span>
      {turn.missingRefIndices.length > 0 && (
        <span className="inline-flex items-center rounded-full bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-700">
          삭제된 문서 {turn.missingRefIndices.length}건 제외
        </span>
      )}
    </>
  );
}

function ReferenceCard({
  reference,
  cardId,
  cited,
  isNew,
  groupLabel,
  highlighted,
  terms,
  onOpenDetail,
}: {
  reference: RagReference;
  cardId: string;
  cited: boolean;
  isNew: boolean;
  /** F1-2: comparison group the document was found for. */
  groupLabel?: string;
  highlighted: boolean;
  terms: string[];
  onOpenDetail: (id: number, terms: string[]) => void;
}) {
  const url = safeExternalUrl(reference.url);
  const telegram = reference.source_type === 'telegram' ? readTelegramMetadata(reference.metadata) : null;
  return (
    <li
      id={cardId}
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
        {groupLabel && (
          <span
            aria-label={`비교 묶음 ${groupLabel}`}
            className="inline-flex h-6 min-w-6 items-center justify-center rounded-md bg-indigo-50 px-1.5 font-bold text-indigo-700 ring-1 ring-inset ring-indigo-200"
          >
            {groupLabel}
          </span>
        )}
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
        {isNew && <span className="rounded-full bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-700">새 문서</span>}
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

const retryButtonClass =
  'inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-semibold ring-1 hover:bg-slate-50';

export interface RagTurnSectionProps {
  /** Conversation the turn belongs to (F1-4 export: filters, reference table, earlier turns). */
  session: RagSession;
  turn: RagTurn;
  /** 0-based position on screen (0 = the first question); card ids use it, so they stay unique. */
  index: number;
  /** Turn number of the conversation (done turns before this one + 1) = the backend echo's `turn`. */
  conversationTurn: number;
  isLast: boolean;
  turnCount: number;
  /** Some turn of the conversation is running. */
  conversationRunning: boolean;
  stale: boolean;
  /** This (last follow-up) turn can be re-run with the same question and mode. */
  canRetry: boolean;
  onRun: () => void;
  onStop: () => void;
  onRetry: (turnId: string) => void;
  /** F1-2: ask the first question again without the comparison (used by the first turn only). */
  onDisableCompare?: () => void;
  onOpenDetail: (id: number, terms: string[]) => void;
  onAuthHelp: () => void;
}

/** One turn of an AI analysis conversation: report card with [n] badges + that turn's grounded reference cards. */
export function RagTurnSection({
  session,
  turn,
  index,
  conversationTurn,
  isLast,
  turnCount,
  conversationRunning,
  stale,
  canRetry,
  onRun,
  onStop,
  onRetry,
  onDisableCompare,
  onOpenDetail,
  onAuthHelp,
}: RagTurnSectionProps) {
  const turnNumber = index + 1;
  const isFirst = index === 0;
  const [highlighted, setHighlighted] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const [refsOpen, setRefsOpen] = useState(isLast);
  const [wasLast, setWasLast] = useState(isLast);
  const [pendingScroll, setPendingScroll] = useState<number | null>(null);
  const timerRef = useRef<number | undefined>(undefined);

  // Only the last turn's references stay expanded; earlier ones fold away when a follow-up starts. Adjusted during
  // render (not in an effect) so the folded <details> is inserted closed: a <details> inserted with `open` makes the
  // browser fire `toggle`, whose handler would put the list back open.
  if (wasLast !== isLast) {
    setWasLast(isLast);
    setRefsOpen(isLast);
  }

  useEffect(() => () => window.clearTimeout(timerRef.current), []);

  const references = turn.references;
  const refIndices = turn.refIndices;
  const { refCount, citable } = useMemo(() => turnCitationScope({ references, refIndices }, isFirst), [references, refIndices, isFirst]);
  const citedOrder = useMemo(
    () => mergeCitedOrder(turn.answer, turn.citedIndices, refCount, citable),
    [turn.answer, turn.citedIndices, refCount, citable],
  );
  const { cited, others } = useMemo(() => orderReferences(references, citedOrder), [references, citedOrder]);
  const newSet = useMemo(() => new Set(isFirst ? [] : turn.newRefIndices), [isFirst, turn.newRefIndices]);
  // Comparison applies to the first question only; follow-up cards carry no group even when they reuse its numbers.
  const comparison = isFirst ? turn.comparison : null;
  const groupLabelByRef = useMemo(
    () => new Map([...comparisonGroupByRef(comparison)].map(([n, group]) => [n, comparisonGroupLabel(group)])),
    [comparison],
  );
  const terms = useMemo(() => [...turn.expandedKeywords, ...termsFromQuery(turn.question)], [turn.expandedKeywords, turn.question]);
  const titleByIndex = useMemo(
    () => new Map(references.map((r) => [r.ref_index, `[${r.ref_index}] ${r.source_label} · ${r.title}`])),
    [references],
  );

  useEffect(() => {
    if (pendingScroll === null || !refsOpen) return;
    const el = document.getElementById(ragRefCardId(turnNumber, pendingScroll));
    setPendingScroll(null);
    if (!el) return;
    el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    setHighlighted(pendingScroll);
    window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => setHighlighted(null), 2200);
  }, [pendingScroll, refsOpen, turnNumber]);

  const scrollToRef = useCallback((n: number) => {
    setRefsOpen(true);
    setPendingScroll(n);
  }, []);
  const citeTitle = useCallback((n: number) => titleByIndex.get(n), [titleByIndex]);

  const copyAnswer = async () => {
    if (!turn.answer) return;
    try {
      await navigator.clipboard.writeText(turn.answer);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable (non-secure context) */
    }
  };

  const running = turn.status === 'retrieving' || turn.status === 'streaming';
  const retryButton = (tone: 'red' | 'amber' | 'slate') =>
    canRetry && (
      <button
        type="button"
        onClick={() => onRetry(turn.id)}
        className={`${retryButtonClass} ${
          tone === 'red'
            ? 'text-red-700 ring-red-200 hover:bg-red-100'
            : tone === 'amber'
              ? 'text-amber-800 ring-amber-200 hover:bg-amber-100'
              : 'text-slate-700 ring-slate-200'
        }`}
      >
        <RotateCcw className="size-3.5" aria-hidden />
        다시 시도
      </button>
    );

  const refsHeading = isFirst ? '근거 텍스트 및 원문 링크' : '이 답변의 근거';
  const refsCounts = `${references.length}건 · 인용 ${cited.length}건${isFirst ? '' : ` · 새 문서 ${turn.newRefIndices.length}건`}`;
  const headingId = `rag-refs-heading-t${turnNumber}`;
  const referenceLists: ReactNode = (
    <>
      {cited.length > 0 && (
        <div>
          <h3 className="mb-2 text-sm font-semibold text-indigo-700">인용된 출처 ({cited.length})</h3>
          <ul className="space-y-3">
            {cited.map((ref) => (
              <ReferenceCard
                key={ref.ref_index}
                reference={ref}
                cardId={ragRefCardId(turnNumber, ref.ref_index)}
                cited
                isNew={newSet.has(ref.ref_index)}
                groupLabel={groupLabelByRef.get(ref.ref_index)}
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
                cardId={ragRefCardId(turnNumber, ref.ref_index)}
                cited={false}
                isNew={newSet.has(ref.ref_index)}
                groupLabel={groupLabelByRef.get(ref.ref_index)}
                highlighted={highlighted === ref.ref_index}
                terms={terms}
                onOpenDetail={onOpenDetail}
              />
            ))}
          </ul>
        </div>
      )}
    </>
  );

  return (
    <div className="space-y-5">
      {/* ---- AI report card ---- */}
      <section
        id={ragTurnCardId(turnNumber)}
        className="scroll-mt-24 overflow-hidden rounded-2xl border border-indigo-100 bg-white shadow-sm"
      >
        <div className="flex flex-wrap items-center gap-2 border-b border-indigo-50 bg-gradient-to-r from-indigo-50 via-violet-50 to-sky-50 px-4 py-3 sm:px-6">
          {isFirst ? (
            <h2 className="flex items-center gap-2 text-base font-bold text-slate-900">
              <Sparkles className="size-5 text-indigo-600" aria-hidden />
              AI 종합 분석 리포트
            </h2>
          ) : (
            <h3 className="flex items-center gap-2 text-base font-bold text-slate-900">
              <CornerDownRight className="size-5 text-indigo-600" aria-hidden />
              후속 질문 {conversationTurn}
            </h3>
          )}
          {!isFirst && <ModeBadges turn={turn} />}
          <StatusPill turn={turn} />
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
                {turn.answer && (
                  <button
                    type="button"
                    onClick={copyAnswer}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-medium text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
                  >
                    {copied ? <Check className="size-3.5 text-emerald-600" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
                    {copied ? '복사됨' : '복사'}
                  </button>
                )}
                {isFirst && !stale && !conversationRunning && (
                  <button
                    type="button"
                    onClick={onRun}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-medium text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50"
                  >
                    <RefreshCw className="size-3.5" aria-hidden />
                    {turnCount > 1 ? '처음부터 다시 분석' : '다시 분석'}
                  </button>
                )}
              </>
            )}
          </div>
        </div>

        <div className="px-4 py-4 sm:px-6 sm:py-5">
          <p className="text-sm font-semibold text-indigo-700">Q. {turn.question}</p>
          <RagCompareBanner comparison={comparison} onDisable={stale ? undefined : onDisableCompare} />
          {(turn.retrievedCount > 0 || turn.expandedKeywords.length > 0) && (
            <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs text-slate-500">
              <span>
                근거 문서 <b className="text-slate-700">{turn.retrievedCount}</b>건 · 인용 <b className="text-slate-700">{cited.length}</b>건
              </span>
              {turn.expandedKeywords.length > 0 && <span className="text-slate-300">|</span>}
              {turn.expandedKeywords.slice(0, 10).map((kw) => (
                <span key={kw} className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">
                  {kw}
                </span>
              ))}
              {turn.model && <span className="ml-auto text-slate-400">model: {turn.model}</span>}
            </div>
          )}

          <div className="mt-4">
            {turn.answer ? (
              <MarkdownLite
                text={turn.answer}
                refCount={refCount}
                citable={citable}
                onCite={scrollToRef}
                citeTitle={citeTitle}
                streaming={turn.status === 'streaming'}
              />
            ) : running ? (
              <div className="space-y-3" aria-live="polite">
                <p className="flex items-center gap-2 text-sm text-slate-500">
                  <LoaderCircle className="size-4 animate-spin text-indigo-500" aria-hidden />
                  {turn.status === 'retrieving'
                    ? isFirst
                      ? '의미 벡터 + 키워드 하이브리드 검색으로 근거 문서를 찾는 중…'
                      : '이전 근거 문서를 불러오고 필요하면 추가 검색하는 중…'
                    : `근거 문서 ${turn.retrievedCount}건 확보 · 분석 리포트 생성 중…`}
                </p>
                <div className="skeleton h-4 w-11/12" />
                <div className="skeleton h-4 w-9/12" />
                <div className="skeleton h-4 w-10/12" />
              </div>
            ) : null}

            {turn.status === 'error' && turn.error && (
              <div className="mt-3 flex flex-col gap-2 rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700 sm:flex-row sm:items-center sm:justify-between">
                <span className="flex items-start gap-2">
                  <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
                  {turn.error}
                </span>
                <div className="flex shrink-0 items-center gap-1.5">
                  {turn.authError && (
                    <button
                      type="button"
                      onClick={onAuthHelp}
                      className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-semibold text-red-700 ring-1 ring-red-200 hover:bg-red-100"
                    >
                      <KeyRound className="size-3.5" aria-hidden />
                      토큰 설정
                    </button>
                  )}
                  {retryButton('red')}
                </div>
              </div>
            )}
            {turn.status === 'done' && turn.incomplete && (
              <div
                role="status"
                className="mt-4 flex flex-col gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800 sm:flex-row sm:items-center sm:justify-between"
              >
                <span className="flex items-start gap-2">
                  <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
                  {describeIncompleteAnswer(turn.incomplete, turn.finishReason)}
                </span>
                {isFirst
                  ? !stale &&
                    !conversationRunning && (
                      <button
                        type="button"
                        onClick={onRun}
                        className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg bg-amber-600 px-3 text-[13px] font-semibold text-white hover:bg-amber-700"
                      >
                        <RefreshCw className="size-3.5" aria-hidden />
                        다시 분석
                      </button>
                    )
                  : retryButton('amber')}
              </div>
            )}
            {turn.status === 'aborted' && (
              <div className="mt-3 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                <p className="text-sm text-slate-500">사용자가 분석 생성을 중지했습니다. 지금까지 생성된 내용만 표시됩니다.</p>
                {retryButton('slate')}
              </div>
            )}
          </div>
        </div>

        {canExportTurn(turn) && (
          <RagExportActions
            scope="이 답변"
            label="참고 출처 포함 내보내기"
            getMarkdown={() => buildTurnMarkdown(session, index)}
            getFilename={() => turnExportFilename(session, index)}
            className="border-t border-indigo-50 bg-slate-50/60 px-4 py-2.5 sm:px-6"
          />
        )}
      </section>

      {/* ---- Grounded references of this turn (last turn expanded, earlier turns folded) ---- */}
      {references.length > 0 &&
        (isLast ? (
          <section aria-labelledby={headingId} className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-2">
              <h2 id={headingId} className="flex items-center gap-2 text-base font-bold text-slate-900">
                <BookOpen className="size-5 text-slate-500" aria-hidden />
                {refsHeading}
                {!isFirst && <span className="text-sm font-medium text-slate-500">({refsCounts})</span>}
              </h2>
              <p className="text-xs text-slate-500">URL·제목·발췌문은 백엔드 DB 레코드에서 직접 매핑된 실제 값입니다.</p>
            </div>
            {referenceLists}
          </section>
        ) : (
          <details
            open={refsOpen}
            onToggle={(event) => setRefsOpen(event.currentTarget.open)}
            className="group rounded-xl border border-slate-200 bg-white/70"
          >
            <summary className="flex cursor-pointer list-none items-center gap-2 px-4 py-3 text-sm font-semibold text-slate-700 hover:bg-slate-50 [&::-webkit-details-marker]:hidden">
              <ChevronRight className="size-4 text-slate-400 transition-transform group-open:rotate-90" aria-hidden />
              <BookOpen className="size-4 text-slate-500" aria-hidden />
              {refsHeading}
              <span className="font-medium text-slate-500">({refsCounts})</span>
            </summary>
            {refsOpen && <div className="space-y-4 border-t border-slate-100 p-4">{referenceLists}</div>}
          </details>
        ))}
    </div>
  );
}

export default RagTurnSection;
