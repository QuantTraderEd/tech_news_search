import { CircleStop, CornerDownLeft, Languages, Search, Sparkles, X } from 'lucide-react';
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';

import { MAX_QUERY_LENGTH, type AppMode } from '../hooks/useSearchState';
import { KEYWORD_QUICK_CHIPS, RAG_QUICK_CHIPS } from '../utils/sources';

export interface SearchBarProps {
  mode: AppMode;
  /** Committed query from the URL state. */
  query: string;
  expandSynonyms: boolean;
  ragRunning: boolean;
  onModeChange: (mode: AppMode) => void;
  /** Commit (and for RAG, run) the given query. */
  onSubmit: (query: string) => void;
  onClear: () => void;
  onToggleSynonyms: (value: boolean) => void;
  onStop: () => void;
}

const MODES: Array<{ value: AppMode; label: string; hint: string }> = [
  { value: 'search', label: '🔍 키워드 검색', hint: '즉시 응답' },
  { value: 'rag', label: '✨ AI 분석 질의 (RAG)', hint: '근거 기반 리포트' },
];

/** Keyword search ↔ AI analysis (RAG) mode switcher, query input, quick chips, and synonym toggle. */
export function SearchBar({
  mode,
  query,
  expandSynonyms,
  ragRunning,
  onModeChange,
  onSubmit,
  onClear,
  onToggleSynonyms,
  onStop,
}: SearchBarProps) {
  const [draft, setDraft] = useState(query);
  const inputRef = useRef<HTMLInputElement>(null);
  const isRag = mode === 'rag';

  // Keep the draft in sync with URL-driven changes (Back / Forward, chips, resets). A mode switch
  // also resets it, so text typed but not yet submitted never carries over to the other tab.
  useEffect(() => setDraft(query), [query, mode]);

  const submit = (value: string) => {
    const trimmed = value.trim();
    setDraft(trimmed);
    onSubmit(trimmed);
  };

  const onFormSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (isRag && ragRunning) return;
    if (isRag && !draft.trim()) {
      inputRef.current?.focus();
      return;
    }
    submit(draft);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    // Korean IME: ignore the Enter that only commits the composition (prevents double / truncated submits).
    if (event.key === 'Enter' && (event.nativeEvent.isComposing || event.keyCode === 229)) {
      event.preventDefault();
    }
    if (event.key === 'Escape' && draft) {
      event.preventDefault();
      setDraft('');
    }
  };

  const clear = () => {
    setDraft('');
    onClear();
    inputRef.current?.focus();
  };

  const chips = isRag ? RAG_QUICK_CHIPS : KEYWORD_QUICK_CHIPS;

  return (
    <section
      className={`rounded-2xl border p-4 shadow-sm transition-colors sm:p-5 ${
        isRag ? 'border-indigo-200 bg-gradient-to-br from-white via-indigo-50/40 to-violet-50/60' : 'border-slate-200 bg-white'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-xl bg-slate-100 p-1" role="tablist" aria-label="검색 모드">
          {MODES.map((m) => {
            const active = mode === m.value;
            return (
              <button
                key={m.value}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => onModeChange(m.value)}
                className={`rounded-lg px-3 py-1.5 text-[13px] font-semibold transition sm:px-4 sm:text-sm ${
                  active
                    ? m.value === 'rag'
                      ? 'bg-gradient-to-r from-indigo-600 to-violet-600 text-white shadow-sm'
                      : 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                {m.label}
                <span className={`ml-1.5 hidden text-[11px] font-medium sm:inline ${active ? 'opacity-75' : 'opacity-60'}`}>{m.hint}</span>
              </button>
            );
          })}
        </div>

        {!isRag && (
          <label className="inline-flex cursor-pointer select-none items-center gap-2 text-[13px] font-medium text-slate-600">
            <input
              type="checkbox"
              checked={expandSynonyms}
              onChange={(e) => onToggleSynonyms(e.target.checked)}
              className="size-4 rounded border-slate-300 accent-indigo-600"
            />
            <Languages className="size-4 text-slate-400" aria-hidden />
            한/영 동의어 함께 검색
          </label>
        )}
      </div>

      <form onSubmit={onFormSubmit} className="mt-3 flex gap-2" role="search">
        <div className="relative min-w-0 flex-1">
          <span className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400">
            {isRag ? <Sparkles className="size-5 text-indigo-500" aria-hidden /> : <Search className="size-5" aria-hidden />}
          </span>
          <input
            ref={inputRef}
            type="search"
            value={draft}
            maxLength={MAX_QUERY_LENGTH}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={onKeyDown}
            enterKeyHint={isRag ? 'send' : 'search'}
            aria-label={isRag ? 'AI 분석 질문' : '검색어'}
            placeholder={
              isRag
                ? '분석하고 싶은 질문을 입력하세요 (예: 최근 DRAM 가격 추이와 원인은?)'
                : '키워드를 입력하세요 (예: 엔비디아 HBM, SK하이닉스, CoWoS)'
            }
            className={`h-12 w-full rounded-xl border bg-white pl-11 pr-10 text-[15px] text-slate-900 shadow-inner shadow-slate-100 outline-none transition placeholder:text-slate-400 focus:ring-4 ${
              isRag ? 'border-indigo-200 focus:border-indigo-400 focus:ring-indigo-100' : 'border-slate-200 focus:border-indigo-300 focus:ring-indigo-50'
            } [&::-webkit-search-cancel-button]:hidden`}
          />
          {draft && (
            <button
              type="button"
              onClick={clear}
              className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md p-1 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
              aria-label="입력 지우기"
            >
              <X className="size-4" aria-hidden />
            </button>
          )}
        </div>
        {isRag && ragRunning ? (
          <button
            type="button"
            onClick={onStop}
            className="inline-flex h-12 shrink-0 items-center gap-1.5 rounded-xl bg-slate-800 px-4 text-sm font-semibold text-white hover:bg-slate-700"
          >
            <CircleStop className="size-4" aria-hidden />
            <span className="hidden sm:inline">중지</span>
          </button>
        ) : (
          <button
            type="submit"
            className={`inline-flex h-12 shrink-0 items-center gap-1.5 rounded-xl px-4 text-sm font-semibold text-white shadow-sm transition sm:px-5 ${
              isRag
                ? 'bg-gradient-to-r from-indigo-600 to-violet-600 shadow-indigo-500/30 hover:from-indigo-700 hover:to-violet-700'
                : 'bg-indigo-600 hover:bg-indigo-700'
            }`}
          >
            {isRag ? <Sparkles className="size-4" aria-hidden /> : <CornerDownLeft className="size-4" aria-hidden />}
            <span className="hidden sm:inline">{isRag ? '분석 요청' : '검색'}</span>
          </button>
        )}
      </form>

      <div className="mt-3 flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-xs font-medium text-slate-400">{isRag ? '추천 질문' : '빠른 검색'}</span>
        {chips.map((chip) => {
          const active = query === chip;
          return (
            <button
              key={chip}
              type="button"
              disabled={isRag && ragRunning}
              onClick={() => submit(chip)}
              className={`rounded-full px-3 py-1 text-[13px] font-medium ring-1 ring-inset transition disabled:opacity-50 ${
                active
                  ? 'bg-indigo-600 text-white ring-indigo-600'
                  : isRag
                    ? 'bg-white text-indigo-700 ring-indigo-100 hover:ring-indigo-300'
                    : 'bg-slate-50 text-slate-600 ring-slate-200 hover:bg-white hover:text-slate-900'
              }`}
            >
              {isRag ? `✨ ${chip}` : chip}
            </button>
          );
        })}
      </div>
    </section>
  );
}

export default SearchBar;
