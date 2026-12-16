import { Check, ClipboardCopy, Download, TriangleAlert } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

/** Start a browser download of `text` as a UTF-8 Markdown file. */
export function downloadMarkdownFile(filename: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.rel = 'noopener';
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  link.remove();
  // Revoke later: some browsers read the blob asynchronously after click().
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

type Feedback = 'copied' | 'copy_failed' | 'downloaded' | 'download_failed' | null;

const FEEDBACK_TEXT: Record<Exclude<Feedback, null>, string> = {
  copied: '참고 출처를 포함한 Markdown을 복사했습니다.',
  copy_failed: '클립보드에 접근할 수 없어 복사하지 못했습니다. .md 내려받기를 이용해 주세요.',
  downloaded: '.md 파일 내려받기를 시작했습니다.',
  download_failed: '.md 파일을 만들지 못했습니다.',
};

export interface RagExportActionsProps {
  /** Accessible scope of the buttons ("이 답변", "대화 전체"). */
  scope: string;
  /** Visible lead text of the row. */
  label: string;
  /** Built on click (pure, cheap), so the export always matches the current answer. */
  getMarkdown: () => string;
  getFilename: () => string;
  className?: string;
}

/** F1-4: "[Markdown 복사] [.md 내려받기]" row with visible success / failure feedback. */
export function RagExportActions({ scope, label, getMarkdown, getFilename, className = '' }: RagExportActionsProps) {
  const [feedback, setFeedback] = useState<Feedback>(null);
  const timerRef = useRef<number | undefined>(undefined);

  useEffect(() => () => window.clearTimeout(timerRef.current), []);

  const show = (next: Exclude<Feedback, null>) => {
    setFeedback(next);
    window.clearTimeout(timerRef.current);
    // Failures stay longer so they can be read.
    timerRef.current = window.setTimeout(() => setFeedback(null), next.endsWith('failed') ? 6000 : 2000);
  };

  const copy = async () => {
    try {
      // navigator.clipboard is undefined outside secure contexts (http on a LAN address): that is a failure too.
      await navigator.clipboard.writeText(getMarkdown());
      show('copied');
    } catch {
      show('copy_failed');
    }
  };

  const download = () => {
    try {
      downloadMarkdownFile(getFilename(), getMarkdown());
      show('downloaded');
    } catch {
      show('download_failed');
    }
  };

  const failed = feedback === 'copy_failed' || feedback === 'download_failed';
  const buttonClass =
    'inline-flex h-8 items-center gap-1.5 rounded-lg bg-white px-3 text-[13px] font-medium ring-1 hover:bg-slate-50';

  return (
    <div className={`flex flex-wrap items-center gap-x-2 gap-y-1.5 ${className}`}>
      {/* Mobile: the label takes its own line so both buttons stay side by side; sm+: label left, buttons right. */}
      <span className="w-full text-xs font-medium text-slate-500 sm:mr-auto sm:w-auto">{label}</span>
      <button
        type="button"
        onClick={copy}
        aria-label={`${scope} Markdown 복사 (참고 출처 포함)`}
        className={`${buttonClass} ${
          feedback === 'copy_failed' ? 'text-red-700 ring-red-200' : 'text-slate-600 ring-slate-200'
        }`}
      >
        {feedback === 'copied' ? (
          <Check className="size-3.5 text-emerald-600" aria-hidden />
        ) : feedback === 'copy_failed' ? (
          <TriangleAlert className="size-3.5" aria-hidden />
        ) : (
          <ClipboardCopy className="size-3.5" aria-hidden />
        )}
        {feedback === 'copied' ? '복사됨' : feedback === 'copy_failed' ? '복사 실패' : 'Markdown 복사'}
      </button>
      <button
        type="button"
        onClick={download}
        aria-label={`${scope} .md 파일 내려받기 (참고 출처 포함)`}
        className={`${buttonClass} ${
          feedback === 'download_failed' ? 'text-red-700 ring-red-200' : 'text-slate-600 ring-slate-200'
        }`}
      >
        <Download className="size-3.5" aria-hidden />
        .md 내려받기
      </button>
      {/* Kept mounted (empty + sr-only when idle) so screen readers announce changes. `sr-only` must not be combined
          with `w-full`: the absolutely positioned box would then span its containing block and overflow the page. */}
      <p role="status" aria-live="polite" className={feedback ? `w-full text-xs ${failed ? 'text-red-700' : 'text-emerald-700'}` : 'sr-only'}>
        {feedback ? FEEDBACK_TEXT[feedback] : ''}
      </p>
    </div>
  );
}

export default RagExportActions;
