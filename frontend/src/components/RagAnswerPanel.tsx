import { RefreshCw, Sparkles } from 'lucide-react';
import { useEffect, useRef } from 'react';

import type { RagSession } from '../hooks/useRagStream';
import type { RagFollowupMode } from '../types/search';
import { doneTurns, followupLimitReached, isTurnRunning, lastTurn } from '../utils/rag';
import { buildConversationMarkdown, canExportConversation, conversationExportFilename } from '../utils/ragExport';
import { RAG_QUICK_CHIPS } from '../utils/sources';
import { RagExportActions } from './RagExportActions';
import { RagFollowupComposer } from './RagFollowupComposer';
import { RagTurnSection, ragTurnCardId } from './RagTurnSection';

export interface RagAnswerPanelProps {
  /** Conversation to display (may belong to a previous question/filter set → `stale`). */
  session: RagSession | null;
  stale: boolean;
  /** Current question in the URL / search bar. */
  question: string;
  onRun: () => void;
  onStop: () => void;
  onAsk: (question: string) => void;
  /** F1-1: ask a follow-up question after the last turn. */
  onFollowup: (question: string, mode: RagFollowupMode) => void;
  /** F1-1: re-run a failed / aborted / cut-off last follow-up turn. */
  onRetryTurn: (turnId: string) => void;
  /** F1-2: ask the current question again without the comparison. */
  onDisableCompare?: () => void;
  onOpenDetail: (id: number, terms: string[]) => void;
  onAuthHelp: () => void;
}

/** ✨ AI analysis view: a conversation of report cards with [n] citation badges, grounded reference cards per turn,
 * and (when the backend supports it) suggested follow-up chips + a follow-up question box under the last answer. */
export function RagAnswerPanel({
  session,
  stale,
  question,
  onRun,
  onStop,
  onAsk,
  onFollowup,
  onRetryTurn,
  onDisableCompare,
  onOpenDetail,
  onAuthHelp,
}: RagAnswerPanelProps) {
  const turnCount = session?.turns.length ?? 0;
  const previousCount = useRef(turnCount);
  const last = lastTurn(session);
  const running = isTurnRunning(last);

  // Bring a newly started follow-up turn into view (focus stays in the input).
  useEffect(() => {
    const grew = turnCount === previousCount.current + 1;
    previousCount.current = turnCount;
    if (!grew || turnCount < 2 || !running) return;
    document.getElementById(ragTurnCardId(turnCount))?.scrollIntoView?.({ behavior: 'smooth', block: 'start' });
  }, [turnCount, running]);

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
              인용 배지를 누르면 해당 근거 텍스트와 실제 원문 링크로 이동합니다. A vs B처럼 물으면 양쪽 근거를 고르게 찾아 비교합니다.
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

  const turns = session.turns;
  const finished = doneTurns(session).length;
  const showComposer = session.followupSupported === true && !stale && finished > 0;
  const limitReached = followupLimitReached(session);

  return (
    <div className="space-y-5">
      {stale && !running && (
        <div className="flex flex-col gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800 sm:flex-row sm:items-center sm:justify-between">
          <span>
            {turns.length > 1
              ? '질문 또는 필터 조건이 변경되었습니다. 아래는 이전 조건의 대화입니다.'
              : '질문 또는 필터 조건이 변경되었습니다. 아래는 이전 조건의 분석 결과입니다.'}
          </span>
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

      {turns.map((turn, index) => (
        <RagTurnSection
          key={turn.id}
          session={session}
          turn={turn}
          index={index}
          conversationTurn={turns.slice(0, index).filter((t) => t.status === 'done').length + 1}
          isLast={index === turns.length - 1}
          turnCount={turns.length}
          conversationRunning={running}
          stale={stale}
          canRetry={
            index > 0 &&
            index === turns.length - 1 &&
            !stale &&
            session.followupSupported === true &&
            (turn.status === 'error' || turn.status === 'aborted' || (turn.status === 'done' && turn.incomplete !== null))
          }
          onRun={onRun}
          onStop={onStop}
          onRetry={onRetryTurn}
          onDisableCompare={onDisableCompare}
          onOpenDetail={onOpenDetail}
          onAuthHelp={onAuthHelp}
        />
      ))}

      {canExportConversation(session) && (
        <RagExportActions
          scope="대화 전체"
          label={`대화 전체 내보내기 · 질문 ${turns.length}개와 참고 출처`}
          getMarkdown={() => buildConversationMarkdown(session)}
          getFilename={() => conversationExportFilename(session)}
          className="rounded-xl border border-slate-200 bg-white px-4 py-2.5"
        />
      )}

      {showComposer && (
        <RagFollowupComposer
          key={session.key}
          suggestions={last?.status === 'done' ? (last.suggestions ?? []) : []}
          suggestionsPending={last?.suggestionsPending ?? false}
          disabled={running}
          limitReached={limitReached}
          maxTurns={session.maxTurns}
          remaining={Math.max(0, session.maxTurns - finished)}
          onSubmit={onFollowup}
        />
      )}
    </div>
  );
}

export default RagAnswerPanel;
