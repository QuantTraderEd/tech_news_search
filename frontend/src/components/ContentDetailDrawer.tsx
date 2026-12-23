import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Eye,
  ImageOff,
  Languages,
  LoaderCircle,
  Repeat2,
  Sparkles,
  TriangleAlert,
  UserRound,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react';

import { ApiError, fetchContentDetail, isAbortError } from '../api/client';
import { useFocusTrap } from '../hooks/useFocusTrap';
import { useSimilarContents } from '../hooks/useSimilarContents';
import { readTelegramMetadata, type ContentDetail, type SimilarContentItem } from '../types/search';
import { formatDateTime, formatNumber, hasKoreanText, joinInlineTags, splitParagraphs, splitSummaryLines } from '../utils/format';
import {
  TELEGRAM_SUMMARY_NOTE,
  originalLinkLabel,
  telegramHandle,
  telegramMediaLabel,
  twitterGroupLabel,
} from '../utils/sources';
import { safeExternalUrl } from '../utils/url';
import { HighlightText } from './HighlightText';
import { SimilarContentsSection } from './SimilarContentsSection';
import { SourceBadge } from './SourceBadge';

export interface DetailTarget {
  id: number;
  terms: string[];
}

export interface ContentDetailDrawerProps {
  target: DetailTarget | null;
  onClose: () => void;
}

interface DetailState {
  data: ContentDetail | null;
  loading: boolean;
  error: ApiError | null;
}

interface TrailEntry extends DetailTarget {
  scrollTop: number;
}

/**
 * In-drawer navigation through related posts (F2-1). `base` is the target the app opened: when the app opens another
 * post (or closes the drawer) the stored trail no longer matches and is ignored, so it never leaks across targets.
 */
interface DrawerTrail {
  base: DetailTarget;
  current: DetailTarget;
  back: TrailEntry[];
}

/** X posts without a Gemini translation (English only, or written in Korean) store the original as `clean_content`. */
function hasTranslation(detail: ContentDetail): boolean {
  const translated = detail.clean_content.trim();
  return translated.length > 0 && translated !== detail.original_text.trim();
}

function SectionTitle({ children }: { children: ReactNode }) {
  return <h3 className="mb-2 flex items-center gap-1.5 text-sm font-bold text-slate-800">{children}</h3>;
}

function SummaryBox({ summary, terms, sourceType }: { summary: string | null; terms: string[]; sourceType?: string }) {
  const lines = splitSummaryLines(summary);
  if (lines.length === 0) return null;
  return (
    <section className="rounded-xl border border-violet-100 bg-violet-50/60 p-4">
      <SectionTitle>
        <Sparkles className="size-4 text-violet-600" aria-hidden />
        AI 3줄 요약
      </SectionTitle>
      <ul className="space-y-1.5">
        {lines.map((line, i) => (
          <li key={i} className="flex gap-2 text-[15px] leading-7 text-slate-700">
            <span className="mt-3 size-1.5 shrink-0 rounded-full bg-violet-400" aria-hidden />
            <span>
              <HighlightText text={line} terms={terms} />
            </span>
          </li>
        ))}
      </ul>
      {sourceType === 'telegram' && <p className="mt-2 text-xs text-slate-500">{TELEGRAM_SUMMARY_NOTE}</p>}
    </section>
  );
}

function ImageGallery({ urls, onOpen, failed, onFail }: { urls: string[]; onOpen: (i: number) => void; failed: Set<number>; onFail: (i: number) => void }) {
  const visible = urls.map((url, i) => ({ url, i })).filter(({ i }) => !failed.has(i));
  return (
    <section>
      <SectionTitle>첨부 이미지 ({visible.length}/{urls.length})</SectionTitle>
      {visible.length === 0 ? (
        <p className="flex items-center gap-2 rounded-lg bg-slate-50 p-3 text-sm text-slate-500">
          <ImageOff className="size-4" aria-hidden />
          이미지를 불러올 수 없습니다. X 원문에서 확인해 주세요.
        </p>
      ) : (
        <div className="grid grid-cols-2 gap-2">
          {visible.map(({ url, i }) => (
            <button
              key={url}
              type="button"
              onClick={() => onOpen(i)}
              className="group relative aspect-video overflow-hidden rounded-lg bg-slate-100 ring-1 ring-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              aria-label={`이미지 ${i + 1} 크게 보기`}
            >
              <img
                src={url}
                alt={`첨부 이미지 ${i + 1}`}
                loading="lazy"
                referrerPolicy="no-referrer"
                onError={() => onFail(i)}
                className="size-full object-cover transition duration-300 group-hover:scale-105"
              />
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

/**
 * Slide-over detail modal: news (summary + cleaned article), X (summary + Korean translation +
 * Original Post + image viewer), Telegram (channel / views / forwards meta + paragraph-preserving
 * report text + t.me link). Search terms stay highlighted. Closes on ESC or backdrop click.
 */
export function ContentDetailDrawer({ target, onClose }: ContentDetailDrawerProps) {
  const [state, setState] = useState<DetailState>({ data: null, loading: false, error: null });
  const [retry, setRetry] = useState(0);
  const [lightbox, setLightbox] = useState<number | null>(null);
  const [failedImages, setFailedImages] = useState<Set<number>>(new Set());
  const [storedTrail, setTrail] = useState<DrawerTrail | null>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const lightboxRef = useRef<HTMLDivElement>(null);
  const lightboxCloseRef = useRef<HTMLButtonElement>(null);
  const lightboxOpenerRef = useRef<HTMLElement | null>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const titleRef = useRef<HTMLHeadingElement>(null);
  const pendingScrollRef = useRef<number | null>(null);
  const focusTitleRef = useRef(false);
  const titleId = useId();
  const open = target !== null;
  const trail = target !== null && storedTrail?.base === target ? storedTrail : null;
  const current = trail?.current ?? target;
  const targetId = current?.id ?? null;
  const terms = useMemo(() => current?.terms ?? [], [current]);
  const detailReady = state.data !== null && state.data.id === targetId;
  const similar = useSimilarContents(targetId, detailReady);

  // Fetch detail (cancel on change / close).
  useEffect(() => {
    if (targetId === null) {
      // Closed: drop the last detail so a reopen does not count as "detail ready" before its own fetch starts.
      setState({ data: null, loading: false, error: null });
      return;
    }
    const controller = new AbortController();
    setState({ data: null, loading: true, error: null });
    setLightbox(null);
    setFailedImages(new Set());
    fetchContentDetail(targetId, controller.signal)
      .then((data) => setState({ data, loading: false, error: null }))
      .catch((err: unknown) => {
        if (isAbortError(err)) return;
        const error = err instanceof ApiError ? err : new ApiError(0, err instanceof Error ? err.message : String(err));
        setState({ data: null, loading: false, error });
      });
    return () => controller.abort();
  }, [targetId, retry]);

  const imageUrls = useMemo(
    () => (state.data?.image_urls ?? []).map((u) => safeExternalUrl(u)).filter((u): u is string => u !== null),
    [state.data],
  );
  const visibleImageIndexes = useMemo(
    () => imageUrls.map((_, i) => i).filter((i) => !failedImages.has(i)),
    [imageUrls, failedImages],
  );

  const stepLightbox = useCallback(
    (delta: number) => {
      setLightbox((current) => {
        if (current === null || visibleImageIndexes.length === 0) return current;
        const pos = visibleImageIndexes.indexOf(current);
        const nextPos = (pos + delta + visibleImageIndexes.length) % visibleImageIndexes.length;
        return visibleImageIndexes[nextPos] ?? null;
      });
    },
    [visibleImageIndexes],
  );

  // The image viewer is a sibling of the drawer panel, so the trap follows whichever dialog is on top.
  const lightboxOpen = open && lightbox !== null && Boolean(imageUrls[lightbox]);
  useFocusTrap(lightboxOpen ? lightboxRef : panelRef, open);

  // Image viewer focus: move to its close button, then back to the thumbnail (or to the drawer's close button when a
  // broken image removed the thumbnail). Declared before the drawer effect below: cleanups run in declaration order,
  // so when the whole drawer closes, restoring focus to the element that opened it comes last.
  useEffect(() => {
    if (!lightboxOpen) return;
    lightboxOpenerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    lightboxCloseRef.current?.focus();
    return () => {
      const opener = lightboxOpenerRef.current;
      lightboxOpenerRef.current = null;
      if (opener?.isConnected) opener.focus();
      else closeRef.current?.focus();
    };
  }, [lightboxOpen]);

  // ESC / arrow keys, body scroll lock, and focus management.
  useEffect(() => {
    if (!open) return;
    restoreFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const focusTimer = window.setTimeout(() => closeRef.current?.focus(), 0);
    return () => {
      window.clearTimeout(focusTimer);
      document.body.style.overflow = previousOverflow;
      restoreFocusRef.current?.focus?.();
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        if (lightbox !== null) setLightbox(null);
        else onClose();
      } else if (lightbox !== null && event.key === 'ArrowRight') {
        stepLightbox(1);
      } else if (lightbox !== null && event.key === 'ArrowLeft') {
        stepLightbox(-1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, lightbox, onClose, stepLightbox]);

  const markFailed = useCallback((index: number) => {
    setFailedImages((prev) => (prev.has(index) ? prev : new Set(prev).add(index)));
    setLightbox((current) => (current === index ? null : current));
  }, []);

  // Related post: remember where we were, open it unhighlighted (its relation is not about the search terms).
  const openRelated = useCallback(
    (item: SimilarContentItem) => {
      if (target === null || current === null) return;
      const scrollTop = bodyRef.current?.scrollTop ?? 0;
      setTrail({
        base: target,
        current: { id: item.id, terms: [] },
        back: [...(trail?.back ?? []), { id: current.id, terms: current.terms, scrollTop }],
      });
      pendingScrollRef.current = null;
      focusTitleRef.current = true;
      if (bodyRef.current) bodyRef.current.scrollTop = 0;
    },
    [target, current, trail],
  );

  const goBack = useCallback(() => {
    const previous = trail?.back.at(-1);
    if (target === null || trail === null || previous === undefined) return;
    const back = trail.back.slice(0, -1);
    setTrail(back.length > 0 ? { base: target, current: { id: previous.id, terms: previous.terms }, back } : null);
    pendingScrollRef.current = previous.scrollTop;
    focusTitleRef.current = true;
    if (bodyRef.current) bodyRef.current.scrollTop = 0;
  }, [target, trail]);

  // After an in-drawer move: focus the new title once it is rendered, then restore the saved scroll position.
  // The related list below loads after the body, so a position the shorter page clamped is applied again once it
  // has settled.
  useEffect(() => {
    if (state.loading || (!detailReady && state.error === null)) return; // still showing the previous post
    if (focusTitleRef.current) {
      focusTitleRef.current = false;
      titleRef.current?.focus();
    }
    const body = bodyRef.current;
    const wanted = pendingScrollRef.current;
    if (wanted === null || body === null || !detailReady) return;
    body.scrollTop = wanted;
    const settled = similar.phase !== 'idle' && similar.phase !== 'pending' && similar.phase !== 'loading';
    if (body.scrollTop >= wanted || settled) pendingScrollRef.current = null;
  }, [state.loading, state.error, detailReady, similar.phase]);

  if (!open) return null;

  const data = state.data;
  const url = data ? safeExternalUrl(data.url) : null;
  // Written in Korean: the original is the body, so it is shown once, without the "English only" note.
  const writtenInKorean = data?.source_type === 'twitter' && !hasTranslation(data) && hasKoreanText(data.original_text);
  const telegram = data?.source_type === 'telegram' ? readTelegramMetadata(data.metadata) : null;

  return (
    <div className="fixed inset-0 z-50" role="presentation">
      <div className="animate-fade-in absolute inset-0 bg-slate-900/40 backdrop-blur-[2px]" onClick={onClose} aria-hidden />

      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="animate-slide-in-right absolute inset-y-0 right-0 flex w-full max-w-2xl flex-col bg-white shadow-2xl"
      >
        {/* Header */}
        <div className="flex items-start gap-3 border-b border-slate-100 px-4 py-3 sm:px-6 sm:py-4">
          <div className="min-w-0 flex-1">
            {data ? (
              <>
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                  <SourceBadge sourceType={data.source_type} source={data.source} label={data.source_label} size="md" />
                  {data.source_type === 'twitter' && twitterGroupLabel(data.source_group) && (
                    <span className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">{twitterGroupLabel(data.source_group)}</span>
                  )}
                  {data.categories.map((c) => (
                    <span key={c} className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">
                      #{c}
                    </span>
                  ))}
                  <time className="tabular-nums">{formatDateTime(data.published_at || data.published_date)}</time>
                </div>
                <h2 id={titleId} ref={titleRef} tabIndex={-1} className="mt-2 text-lg font-bold leading-snug text-slate-900 focus:outline-none sm:text-xl">
                  <HighlightText text={data.title} terms={terms} />
                </h2>
                {data.author && data.source_type === 'news' && (
                  <p className="mt-1 inline-flex items-center gap-1 text-sm text-slate-500">
                    <UserRound className="size-3.5" aria-hidden />
                    {data.author} 기자
                  </p>
                )}
              </>
            ) : (
              <h2 id={titleId} ref={titleRef} tabIndex={-1} className="text-lg font-bold text-slate-900 focus:outline-none">
                콘텐츠 상세
              </h2>
            )}
          </div>
          {trail !== null && trail.back.length > 0 && (
            <button
              type="button"
              onClick={goBack}
              aria-label="이전 글로"
              title="이전 글로"
              className="inline-flex shrink-0 items-center gap-1 rounded-lg p-2 text-sm font-semibold text-slate-600 transition hover:bg-slate-100 hover:text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 sm:px-2.5"
            >
              {/* Narrow screens: icon only, so the post title keeps its width. */}
              <ChevronLeft className="size-5 sm:size-4" aria-hidden />
              <span className="hidden sm:inline">이전 글로</span>
            </button>
          )}
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            className="rounded-lg p-2 text-slate-500 transition hover:bg-slate-100 hover:text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            aria-label="닫기 (ESC)"
          >
            <X className="size-5" aria-hidden />
          </button>
        </div>

        {/* Body */}
        <div ref={bodyRef} className="flex-1 space-y-5 overflow-y-auto px-4 py-5 sm:px-6">
          {state.loading && (
            <div className="space-y-3" aria-live="polite">
              <p className="flex items-center gap-2 text-sm text-slate-500">
                <LoaderCircle className="size-4 animate-spin" aria-hidden />
                전문을 불러오는 중…
              </p>
              <div className="skeleton h-20 w-full" />
              <div className="skeleton h-4 w-11/12" />
              <div className="skeleton h-4 w-10/12" />
              <div className="skeleton h-4 w-9/12" />
            </div>
          )}

          {state.error && (
            <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700">
              <p className="flex items-start gap-2">
                <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
                {state.error.detail}
              </p>
              <button
                type="button"
                onClick={() => setRetry((n) => n + 1)}
                className="mt-3 rounded-lg bg-white px-3 py-1.5 text-[13px] font-semibold text-red-700 ring-1 ring-red-200 hover:bg-red-100"
              >
                다시 시도
              </button>
            </div>
          )}

          {data && telegram && (
            <section className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <div className="col-span-2 rounded-xl bg-sky-50 p-3 ring-1 ring-sky-100">
                <p className="text-[11px] font-semibold text-sky-600">채널</p>
                <p className="mt-0.5 truncate text-sm font-semibold text-slate-800" title={data.source_label}>
                  {data.source_label}
                </p>
                <p className="text-xs text-slate-500">{telegramHandle(data.source_label, data.source)}</p>
              </div>
              <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-100">
                <p className="flex items-center gap-1 text-[11px] font-semibold text-slate-500">
                  <Eye className="size-3" aria-hidden />
                  조회수
                </p>
                <p className="mt-0.5 text-base font-bold tabular-nums text-slate-800">{telegram.views !== null ? formatNumber(telegram.views) : '–'}</p>
              </div>
              <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-100">
                <p className="flex items-center gap-1 text-[11px] font-semibold text-slate-500">
                  <Repeat2 className="size-3" aria-hidden />
                  공유수
                </p>
                <p className="mt-0.5 text-base font-bold tabular-nums text-slate-800">
                  {telegram.forwards !== null ? formatNumber(telegram.forwards) : '–'}
                </p>
              </div>
              {telegram.has_media && (
                <p className="col-span-2 rounded-lg bg-sky-50/60 px-3 py-2 text-xs text-sky-800 sm:col-span-4">
                  {telegramMediaLabel(telegram.media_type) ?? '📦 미디어'} 첨부 메시지입니다. 첨부 파일은 텔레그램 원문에서 확인할 수 있습니다.
                </p>
              )}
            </section>
          )}

          {data && <SummaryBox summary={data.summary} terms={terms} sourceType={data.source_type} />}

          {data?.source_type === 'news' && (
            <section>
              <SectionTitle>기사 전문</SectionTitle>
              <div className="space-y-3 text-[15px] leading-8 text-slate-700">
                {splitParagraphs(data.clean_content).map((para, i) => (
                  <p key={i} className="whitespace-pre-line">
                    <HighlightText text={para} terms={terms} />
                  </p>
                ))}
              </div>
            </section>
          )}

          {data?.source_type === 'twitter' && (
            <>
              {hasTranslation(data) ? (
                <section>
                  <SectionTitle>
                    <Languages className="size-4 text-slate-500" aria-hidden />
                    한국어 번역 전문
                  </SectionTitle>
                  <p className="whitespace-pre-line text-[15px] leading-8 text-slate-700">
                    <HighlightText text={data.clean_content} terms={terms} />
                  </p>
                </section>
              ) : writtenInKorean ? (
                <section>
                  <SectionTitle>게시글 전문</SectionTitle>
                  <p className="whitespace-pre-line text-[15px] leading-8 text-slate-700">
                    <HighlightText text={joinInlineTags(data.original_text)} terms={terms} />
                  </p>
                </section>
              ) : (
                <p className="flex items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-500 ring-1 ring-slate-100">
                  <Languages className="size-3.5" aria-hidden />
                  이 게시글은 한국어 번역문 없이 영문 원문만 수집되었습니다.
                </p>
              )}
              {!writtenInKorean && data.original_text.trim() && (
                <section className="rounded-xl bg-slate-900 p-4 text-slate-100">
                  <h3 className="mb-2 flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-400">
                    <span className="text-sm font-black text-white">𝕏</span> Original Post
                  </h3>
                  <p lang="en" className="whitespace-pre-line text-[15px] leading-7">
                    <HighlightText text={data.original_text} terms={terms} markClassName="search-hit-dark" />
                  </p>
                </section>
              )}
              {imageUrls.length > 0 && (
                <ImageGallery urls={imageUrls} onOpen={setLightbox} failed={failedImages} onFail={markFailed} />
              )}
            </>
          )}

          {data?.source_type === 'telegram' && (
            <section>
              <SectionTitle>메시지 전문</SectionTitle>
              <div className="whitespace-pre-wrap break-words rounded-xl bg-slate-50/70 p-4 text-[15px] leading-7 text-slate-700 ring-1 ring-slate-100">
                <HighlightText text={data.clean_content} terms={terms} />
              </div>
            </section>
          )}

          {data && (
            <p className="text-xs text-slate-400">
              수집일 {data.collected_ymd} · 콘텐츠 ID {data.id}
              {data.external_id ? ` · 원본 ID ${data.external_id}` : ''}
            </p>
          )}

          {detailReady && (
            <SimilarContentsSection phase={similar.phase} items={similar.items} onRetry={similar.retry} onSelect={openRelated} />
          )}
        </div>

        {/* Footer */}
        {data && url && (
          <div className="border-t border-slate-100 px-4 py-3 sm:px-6">
            <a
              href={url}
              target="_blank"
              rel="noopener noreferrer"
              className={`flex h-11 w-full items-center justify-center gap-2 rounded-xl text-sm font-semibold text-white shadow-sm transition ${
                data.source_type === 'telegram'
                  ? 'bg-sky-600 hover:bg-sky-700'
                  : data.source_type === 'twitter'
                    ? 'bg-slate-900 hover:bg-slate-800'
                    : 'bg-indigo-600 hover:bg-indigo-700'
              }`}
            >
              {originalLinkLabel(data.source_type)}
              <ExternalLink className="size-4" aria-hidden />
            </a>
          </div>
        )}
      </div>

      {/* Image viewer */}
      {lightbox !== null && imageUrls[lightbox] && (
        <div
          ref={lightboxRef}
          className="animate-fade-in fixed inset-0 z-[60] flex items-center justify-center bg-black/85 p-4"
          onClick={() => setLightbox(null)}
          role="dialog"
          aria-modal="true"
          aria-label="이미지 뷰어"
        >
          <img
            src={imageUrls[lightbox]}
            alt={`첨부 이미지 ${lightbox + 1}`}
            referrerPolicy="no-referrer"
            onError={() => markFailed(lightbox)}
            onClick={(e) => e.stopPropagation()}
            className="max-h-[88vh] max-w-full rounded-lg object-contain shadow-2xl"
          />
          <button
            ref={lightboxCloseRef}
            type="button"
            onClick={() => setLightbox(null)}
            className="absolute right-4 top-4 rounded-full bg-white/10 p-2 text-white hover:bg-white/20"
            aria-label="이미지 닫기"
          >
            <X className="size-5" aria-hidden />
          </button>
          {visibleImageIndexes.length > 1 && (
            <>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  stepLightbox(-1);
                }}
                className="absolute left-3 top-1/2 -translate-y-1/2 rounded-full bg-white/10 p-2 text-white hover:bg-white/20"
                aria-label="이전 이미지"
              >
                <ChevronLeft className="size-6" aria-hidden />
              </button>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  stepLightbox(1);
                }}
                className="absolute right-3 top-1/2 -translate-y-1/2 rounded-full bg-white/10 p-2 text-white hover:bg-white/20"
                aria-label="다음 이미지"
              >
                <ChevronRight className="size-6" aria-hidden />
              </button>
              <p className="absolute bottom-4 left-1/2 -translate-x-1/2 rounded-full bg-white/10 px-3 py-1 text-xs text-white">
                {visibleImageIndexes.indexOf(lightbox) + 1} / {visibleImageIndexes.length}
              </p>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export default ContentDetailDrawer;
