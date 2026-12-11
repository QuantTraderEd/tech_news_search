import { MessageSquarePlus, Send, Sparkles } from 'lucide-react';
import { useId, useState, type FormEvent, type KeyboardEvent } from 'react';

import type { RagFollowupMode } from '../types/search';

export const FOLLOWUP_MODE_OPTIONS: ReadonlyArray<{ value: RagFollowupMode; label: string; description: string }> = [
  { value: 'auto', label: '자동', description: '질문을 보고 근거 안에서 다시 분석할지 추가 검색할지 고릅니다' },
  { value: 'reanalyze', label: '근거 안에서', description: '검색하지 않고 앞 답변의 근거 문서로만 답합니다' },
  { value: 'search', label: '추가 검색', description: '후속 질문으로 다시 검색해 새 문서를 더합니다' },
];

const QUESTION_MAX_LENGTH = 500;

export interface RagFollowupComposerProps {
  /** Suggested follow-up questions of the last turn (max 3). */
  suggestions: readonly string[];
  /** Suggestions may still arrive (skeleton chips). */
  suggestionsPending: boolean;
  /** A turn is running: chips, input and toggle are disabled. */
  disabled: boolean;
  /** The conversation reached its turn limit: show the notice instead of the input. */
  limitReached: boolean;
  maxTurns: number;
  /** Follow-up questions still allowed in this conversation. */
  remaining: number;
  onSubmit: (question: string, mode: RagFollowupMode) => void;
}

/** True while an IME (Korean, Japanese, ...) is composing: Enter then confirms the syllable, not the form. */
function isComposing(event: KeyboardEvent<HTMLInputElement>): boolean {
  return event.nativeEvent.isComposing || event.keyCode === 229;
}

/** Follow-up input under the last answer: suggested question chips, one-line question box and the mode toggle. */
export function RagFollowupComposer({
  suggestions,
  suggestionsPending,
  disabled,
  limitReached,
  maxTurns,
  remaining,
  onSubmit,
}: RagFollowupComposerProps) {
  const [text, setText] = useState('');
  const [mode, setMode] = useState<RagFollowupMode>('auto');
  const inputId = useId();
  const hintId = useId();
  const radioName = useId();

  if (limitReached) {
    return (
      <p
        id={hintId}
        role="status"
        className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-600"
      >
        후속 질문은 첫 질문을 포함해 최대 {maxTurns}턴까지입니다. 새 분석을 시작해 주세요.
      </p>
    );
  }

  const question = text.trim();
  const submit = () => {
    if (disabled || !question) return;
    onSubmit(question, mode);
    setText('');
  };
  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    submit();
  };
  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== 'Enter') return;
    event.preventDefault(); // no implicit form submission: decided here
    if (!isComposing(event)) submit();
  };

  return (
    <section aria-label="후속 질문" className="rounded-2xl border border-indigo-100 bg-indigo-50/40 p-4 sm:p-5">
      {(suggestionsPending || suggestions.length > 0) && (
        <div className="mb-3 flex flex-wrap items-center gap-2" aria-busy={suggestionsPending || undefined}>
          <span className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-700">
            <Sparkles className="size-3.5" aria-hidden />
            추천 질문
          </span>
          {suggestionsPending
            ? [0, 1, 2].map((i) => <span key={i} className="skeleton h-7 w-36 rounded-full" data-testid="suggestion-skeleton" />)
            : suggestions.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  disabled={disabled}
                  onClick={() => onSubmit(chip, 'auto')}
                  className="rounded-full bg-white px-3 py-1.5 text-left text-sm font-medium text-indigo-700 shadow-sm ring-1 ring-indigo-100 transition hover:ring-indigo-300 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {chip}
                </button>
              ))}
        </div>
      )}

      <form onSubmit={handleSubmit} className="flex flex-col gap-2 sm:flex-row sm:items-center">
        <label htmlFor={inputId} className="sr-only">
          후속 질문
        </label>
        <div className="relative w-full sm:flex-1">
          <MessageSquarePlus className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-slate-400" aria-hidden />
          <input
            id={inputId}
            type="text"
            value={text}
            maxLength={QUESTION_MAX_LENGTH}
            disabled={disabled}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="예: 위 근거 중 마이크론만 표로 정리해 줘"
            aria-describedby={hintId}
            className="h-11 w-full rounded-xl border border-slate-200 bg-white pr-3 pl-9 text-[15px] text-slate-900 shadow-sm outline-none placeholder:text-slate-400 focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100 disabled:bg-slate-50 disabled:text-slate-400"
          />
        </div>
        <div className="flex items-center gap-2">
          <fieldset className="flex shrink-0 items-center rounded-xl bg-white p-1 shadow-sm ring-1 ring-slate-200" disabled={disabled}>
            <legend className="sr-only">검색 방식</legend>
            <div role="radiogroup" aria-label="검색 방식" className="flex items-center">
              {FOLLOWUP_MODE_OPTIONS.map((option) => (
                <label
                  key={option.value}
                  title={option.description}
                  className={`relative cursor-pointer rounded-lg px-2.5 py-1.5 text-[13px] font-semibold whitespace-nowrap transition has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-indigo-300 ${
                    mode === option.value ? 'bg-indigo-600 text-white' : 'text-slate-600 hover:bg-slate-100'
                  }`}
                >
                  <input
                    type="radio"
                    name={radioName}
                    value={option.value}
                    checked={mode === option.value}
                    onChange={() => setMode(option.value)}
                    className="sr-only"
                  />
                  {option.label}
                </label>
              ))}
            </div>
          </fieldset>
          <button
            type="submit"
            disabled={disabled || !question}
            className="inline-flex h-11 shrink-0 items-center gap-1.5 rounded-xl bg-indigo-600 px-4 text-sm font-semibold text-white shadow-md shadow-indigo-600/25 transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Send className="size-4" aria-hidden />
            질문하기
          </button>
        </div>
      </form>
      <p id={hintId} className="mt-2 text-xs text-slate-500">
        같은 근거 번호를 이어 쓰는 후속 질문입니다. 첫 질문 포함 최대 {maxTurns}턴 · 남은 후속 질문 {remaining}회
      </p>
    </section>
  );
}

export default RagFollowupComposer;
