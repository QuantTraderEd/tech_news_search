import { describe, expect, it } from 'vitest';

import type { RagSession, RagTurn } from '../hooks/useRagStream';
import type { RagComparisonEcho, RagReference } from '../types/search';
import { mergeLedger } from './rag';
import {
  buildConversationMarkdown,
  buildTurnMarkdown,
  canExportConversation,
  canExportTurn,
  closeOpenFences,
  conversationExportFilename,
  describeRagFilters,
  escapeMarkdownInline,
  formatReferenceLine,
  ragExportFilename,
  shiftHeadings,
  turnExportFilename,
} from './ragExport';

// 2026-12-11 06:55:15Z = 15:55 KST
const T0 = Date.UTC(2026, 11, 11, 6, 55, 15);

function ref(n: number, id: number, patch: Partial<RagReference> = {}): RagReference {
  return {
    ref_index: n,
    id,
    cited: false,
    source_type: 'telegram',
    source: 'bumgore',
    source_label: '시장이야기 by 제이슨 (@bumgore)',
    published_date: '2026-12-05',
    published_at: '2026-12-04T23:30:00+00:00',
    title: `문서 ${id}`,
    relevant_text: `발췌 ${id}`,
    url: `https://t.me/bumgore/${id}`,
    categories: [],
    metadata: {},
    vector_score: null,
    rrf_score: 0.1,
    ...patch,
  };
}

function turn(id: string, question: string, refs: RagReference[], patch: Partial<RagTurn> = {}): RagTurn {
  return {
    id,
    question,
    requestedMode: 'auto',
    status: 'done',
    answer: `${question} 답변`,
    references: refs,
    refIndices: refs.map((r) => r.ref_index).sort((a, b) => a - b),
    newRefIndices: [],
    missingRefIndices: [],
    mode: 'search',
    modeReason: 'first_turn',
    expandedKeywords: [],
    retrievedCount: refs.length,
    citedIndices: [],
    model: 'gemini-3.8-flash',
    elapsedMs: 1500,
    finishReason: 'STOP',
    incomplete: null,
    error: null,
    authError: false,
    suggestions: [],
    suggestionsPending: false,
    startedAt: T0,
    ...patch,
  };
}

function session(turns: RagTurn[], patch: Partial<RagSession> = {}): RagSession {
  let references: Record<number, RagReference> = {};
  for (const t of turns) references = mergeLedger(references, t.references);
  return {
    key: 'k',
    baseRequest: { question: turns[0]!.question, source_type: 'all', media: 'all', date_from: null, date_to: null },
    turns,
    references,
    followupSupported: true,
    maxTurns: 5,
    ...patch,
  };
}

/** Lines of the `## 참고 출처` section (up to the next heading / end). */
function sourcesSection(md: string): string[] {
  const start = md.indexOf('\n## 참고 출처\n');
  expect(start).toBeGreaterThanOrEqual(0);
  return md
    .slice(start + '\n## 참고 출처\n'.length)
    .split('\n')
    .filter((l) => l.trim() !== '');
}

describe('escapeMarkdownInline', () => {
  it('escapes inline markdown specials so a title stays literal text', () => {
    expect(escapeMarkdownInline('[속보] *HBM* _4_ #삼성 a|b <tag> `x` ~y~ $MU \\')).toBe(
      '\\[속보\\] \\*HBM\\* \\_4\\_ \\#삼성 a\\|b \\<tag\\> \\`x\\` \\~y\\~ \\$MU \\\\',
    );
  });

  it('leaves an intraword underscore alone (it cannot start emphasis) but escapes one at a word edge', () => {
    expect(escapeMarkdownInline('@The_AI_Investor 260209_Global 한글_밑줄 _시작 끝_ a _ b')).toBe(
      '@The_AI_Investor 260209_Global 한글_밑줄 \\_시작 끝\\_ a \\_ b',
    );
  });

  it('folds line breaks and runs of whitespace into one space', () => {
    expect(escapeMarkdownInline('  첫 줄\r\n\n둘째\t줄  ')).toBe('첫 줄 둘째 줄');
  });

  it('keeps emoji and Korean intact and only escapes & before an entity-like word', () => {
    expect(escapeMarkdownInline('⚡️🚀 AT&T 실적 &amp; 전망')).toBe('⚡️🚀 AT&T 실적 \\&amp; 전망');
  });
});

describe('closeOpenFences', () => {
  it('closes a backtick fence left open by a cut-off answer', () => {
    const r = closeOpenFences('본문\n\n```python\nprint(1)');
    expect(r.closed).toBe(true);
    expect(r.text).toBe('본문\n\n```python\nprint(1)\n```');
  });

  it('closes with the opener’s character, length and indentation', () => {
    expect(closeOpenFences('1. 항목\n   ~~~~\n   코드').text).toBe('1. 항목\n   ~~~~\n   코드\n   ~~~~');
  });

  it('leaves balanced fences alone and ignores shorter / other-character closers', () => {
    const balanced = '```\na\n```\n\n~~~\nb\n~~~';
    expect(closeOpenFences(balanced)).toEqual({ text: balanced, closed: false });
    // ``` cannot close a ```` fence, and ~~~ cannot close a ``` fence.
    expect(closeOpenFences('````\n```\n~~~').text).toBe('````\n```\n~~~\n````');
  });

  it('does not treat an inline ``` (backtick in info string) as a fence', () => {
    expect(closeOpenFences('``` a ` b\n텍스트').closed).toBe(false);
  });
});

describe('shiftHeadings', () => {
  it('pushes headings below the document title only as much as needed', () => {
    expect(shiftHeadings('# 큰 제목\n본문\n### 작은 제목', 2)).toBe('## 큰 제목\n본문\n#### 작은 제목');
    // Model answers usually start at ### → unchanged.
    expect(shiftHeadings('### 1. 가격\n#### 세부', 2)).toBe('### 1. 가격\n#### 세부');
  });

  it('caps at h6 and leaves fenced code untouched', () => {
    expect(shiftHeadings('# a\n###### b\n```\n# 주석\n```', 3)).toBe('### a\n###### b\n```\n# 주석\n```');
  });
});

describe('formatReferenceLine', () => {
  it('uses the roadmap format: [n] [short source] title (KST date) - <url>', () => {
    expect(formatReferenceLine(ref(1, 101920, { title: 'HBM 가격 폭등 전망' }))).toBe(
      '- [1] [시장이야기 by 제이슨] HBM 가격 폭등 전망 (2026-12-05) - <https://t.me/bumgore/101920>',
    );
  });

  it('takes the date in KST from published_at (a UTC evening is the next day in Korea)', () => {
    expect(formatReferenceLine(ref(2, 1, { published_at: '2026-12-01T16:00:00+00:00', published_date: '2026-12-01' }))).toContain(
      '(2026-12-02)',
    );
    expect(formatReferenceLine(ref(2, 1, { published_at: '', published_date: '' }))).not.toContain('(');
  });

  it('keeps parentheses / underscores / Korean URLs whole inside an autolink', () => {
    const line = formatReferenceLine(ref(3, 1, { url: 'https://ko.wikipedia.org/wiki/HBM_(메모리)?q=가_나' }));
    expect(line).toMatch(/ - <https:\/\/ko\.wikipedia\.org\/wiki\/HBM_\(%EB%A9%94%EB%AA%A8%EB%A6%AC\)\?q=%EA%B0%80_%EB%82%98>$/);
    expect(line.slice(line.indexOf('<') + 1, -1)).not.toMatch(/[\s<>]/);
  });

  it('writes 원문 URL 없음 for a missing or non-http(s) URL', () => {
    expect(formatReferenceLine(ref(4, 1, { url: '' }))).toMatch(/ - 원문 URL 없음$/);
    expect(formatReferenceLine(ref(4, 1, { url: 'javascript:alert(1)' }))).toMatch(/ - 원문 URL 없음$/);
    expect(formatReferenceLine(ref(4, 1, { url: 'ftp://x/y' }))).not.toContain('ftp');
  });

  it('escapes a title with line breaks, brackets, pipes, stars, underscores, #, < and emoji on one line', () => {
    const line = formatReferenceLine(ref(5, 1, { title: '⚡️[단독] SK|하이닉스\n*HBM4* 양산_확정 #반도체 <속보>' }));
    expect(line.split('\n')).toHaveLength(1);
    expect(line).toContain('⚡️\\[단독\\] SK\\|하이닉스 \\*HBM4\\* 양산_확정 \\#반도체 \\<속보\\>');
  });

  it('falls back for an empty title / label and shortens long titles', () => {
    const line = formatReferenceLine(ref(6, 1, { title: '  ', source_label: '', source: 'zdnet', source_type: 'news' }));
    expect(line).toContain('[zdnet] (제목 없음)');
    const long = formatReferenceLine(ref(7, 1, { title: '가'.repeat(400) }));
    expect(long).toContain(`${'가'.repeat(199)}…`);
  });
});

describe('describeRagFilters', () => {
  it('describes no filters briefly', () => {
    expect(describeRagFilters({ question: 'q', source_type: 'all', media: 'all', date_from: null, date_to: null })).toBe(
      '출처 전체 · 기간 전체',
    );
    expect(describeRagFilters({ question: 'q' })).toBe('출처 전체 · 기간 전체');
  });

  it('lists the source, media labels, accounts, channels, categories, period and summary filter', () => {
    expect(
      describeRagFilters({
        question: 'q',
        source_type: 'news',
        media: 'thelec,etnews',
        category: '반도체',
        date_from: '2026-11-01',
        date_to: '2026-12-11',
        has_summary: true,
      }),
    ).toBe('출처 뉴스 · 매체 디일렉, 전자신문 · 분류 반도체 · 기간 2026-11-01 ~ 2026-12-11 · AI 요약 있는 글만');
    expect(describeRagFilters({ question: 'q', source_type: 'twitter', twitter_user: '_dr_', date_from: '2026-12-01' })).toBe(
      '출처 X · X 계정 @\\_dr\\_ · 기간 2026-12-01 ~',
    );
    expect(describeRagFilters({ question: 'q', source_type: 'telegram', telegram_channel: 'bumgore', date_to: '2026-12-01' })).toBe(
      '출처 텔레그램 · 텔레그램 채널 bumgore · 기간 ~ 2026-12-01',
    );
  });
});

describe('describeRagFilters with several source types (F2-6)', () => {
  it('names every type of the scope', () => {
    expect(describeRagFilters({ question: 'q', source_type: 'twitter,telegram', telegram_channel: 'bumgore' })).toBe(
      '출처 X + 텔레그램 · 텔레그램 채널 bumgore · 기간 전체',
    );
    expect(describeRagFilters({ question: 'q', source_type: 'telegram,news' })).toBe('출처 뉴스 + 텔레그램 · 기간 전체');
    expect(describeRagFilters({ question: 'q', source_type: 'news,twitter,telegram', media: 'zdnet' })).toBe(
      '출처 뉴스 + X + 텔레그램 · 매체 ZDNet Korea · 기간 전체',
    );
    expect(describeRagFilters({ question: 'q', source_type: 'bogus' })).toBe('출처 전체 · 기간 전체');
  });
});

describe('buildTurnMarkdown', () => {
  const refs = [ref(1, 101), ref(2, 102, { source_type: 'news', source: 'thelec', source_label: '디일렉' }), ref(3, 103)];

  it('writes title, short header, the answer and a sources section of cited documents only, ascending', () => {
    const t = turn('t1', '최근 HBM 가격 전망', refs, {
      answer: '### 1. 가격\n\n- 상승 [3]\n- 공급 부족 [1, 3]',
      citedIndices: [3, 1],
    });
    const md = buildTurnMarkdown(session([t]), 0);
    expect(md).toBe(
      [
        '# 최근 HBM 가격 전망',
        '',
        '- 분석 시각: 2026-12-11 15:55 (KST)',
        '- 조건: 출처 전체 · 기간 전체',
        '- 모델: gemini-3.8-flash',
        '- 인용: 근거 문서 3건 중 2건',
        '',
        '### 1. 가격',
        '',
        '- 상승 [3]',
        '- 공급 부족 [1, 3]',
        '',
        '## 참고 출처',
        '',
        '- [1] [시장이야기 by 제이슨] 문서 101 (2026-12-05) - <https://t.me/bumgore/101>',
        '- [3] [시장이야기 by 제이슨] 문서 103 (2026-12-05) - <https://t.me/bumgore/103>',
        '',
      ].join('\n'),
    );
  });

  it('ignores numbers that are not citable ([999], or outside a follow-up turn’s documents)', () => {
    const t = turn('t1', 'q', refs, { answer: '근거 [2] 그리고 [999] [0]', citedIndices: [2] });
    expect(sourcesSection(buildTurnMarkdown(session([t]), 0))).toEqual([expect.stringMatching(/^- \[2\] \[디일렉\] 문서 102/)]);

    const t1 = turn('t1', 'q', refs, { answer: '[1]', citedIndices: [1] });
    // Follow-up turn shows only [1] and [13]; [2] belongs to the first turn only → not a valid citation here.
    const t2 = turn('t2', '후속', [ref(1, 101), ref(13, 200)], { answer: '[13] [2] [1]', citedIndices: [13, 1] });
    expect(sourcesSection(buildTurnMarkdown(session([t1, t2]), 1)).map((l) => l.slice(0, 7))).toEqual(['- [1] [', '- [13] ']);
  });

  it('says so when the answer cites nothing (no retrieved-but-uncited documents listed)', () => {
    const md = buildTurnMarkdown(session([turn('t1', 'q', refs, { answer: '근거가 부족합니다.' })]), 0);
    expect(md).toContain('- 인용: 근거 문서 3건 중 0건');
    expect(sourcesSection(md)).toEqual(['이 답변이 인용한 출처가 없습니다.']);
    expect(md).not.toContain('문서 101');
  });

  it('closes a code block left open so the sources section is not swallowed', () => {
    const t = turn('t1', 'q', refs, {
      answer: '표:\n\n```\n| a | b |',
      citedIndices: [1],
      status: 'done',
      incomplete: 'max_tokens',
      finishReason: 'MAX_TOKENS',
    });
    const md = buildTurnMarkdown(session([t]), 0);
    expect(md).toContain('```\n| a | b |\n```\n\n## 참고 출처\n');
    expect(closeOpenFences(md).closed).toBe(false);
  });

  it('marks incomplete, aborted and failed answers in the document', () => {
    const cut = buildTurnMarkdown(session([turn('t1', 'q', refs, { incomplete: 'max_tokens', finishReason: 'MAX_TOKENS' })]), 0);
    expect(cut).toContain('> ⚠️ 미완결 답변: 출력 길이 제한에 도달해 답변이 중간에 끊겼습니다.');
    const stopped = buildTurnMarkdown(session([turn('t1', 'q', refs, { status: 'aborted', model: null })]), 0);
    expect(stopped).toContain('> ⚠️ 미완결 답변: 사용자가 생성을 중지했습니다. 중지 전까지 생성된 내용만 담겨 있습니다.');
    expect(stopped).not.toContain('- 모델:');
    const failed = buildTurnMarkdown(session([turn('t1', 'q', refs, { status: 'error', error: '서버 오류\n(500)' })]), 0);
    expect(failed).toContain('> ⚠️ 미완결 답변: 오류로 중단되었습니다 (서버 오류 (500)).');
    const ok = buildTurnMarkdown(session([turn('t1', 'q', refs)]), 0);
    expect(ok).not.toContain('⚠️');
  });

  it('keeps answer headings below the title and the sources section at h2', () => {
    const md = buildTurnMarkdown(session([turn('t1', 'q', refs, { answer: '# 요약\n## 세부 [1]', citedIndices: [1] })]), 0);
    expect(md).toContain('\n## 요약\n### 세부 [1]\n');
    expect(md.match(/^# /gm)).toHaveLength(1);
  });

  it('escapes the question in the title and writes the conversation context for a follow-up turn', () => {
    const t1 = turn('t1', '*HBM* 수급', refs);
    const t2 = turn('t2', '그중 #마이크론만\n표로', [ref(1, 101)], { mode: 'reanalyze' });
    const md = buildTurnMarkdown(session([t1, t2]), 1);
    expect(md.startsWith('# 그중 \\#마이크론만 표로\n')).toBe(true);
    expect(md).toContain('- 대화: \\*HBM\\* 수급 → 후속 질문 2');
  });

  it('writes the filters the conversation actually used (baseRequest), not the current screen', () => {
    const s = session([turn('t1', 'q', refs)], {
      baseRequest: { question: 'q', source_type: 'telegram', telegram_channel: 'bumgore', date_from: '2026-12-01', date_to: '2026-12-10' },
    });
    expect(buildTurnMarkdown(s, 0)).toContain('- 조건: 출처 텔레그램 · 텔레그램 채널 bumgore · 기간 2026-12-01 ~ 2026-12-10\n');
  });

  it('normalizes CRLF line endings and ends with one newline', () => {
    const md = buildTurnMarkdown(session([turn('t1', 'q', refs, { answer: 'a\r\nb\r\n\r\n' })]), 0);
    expect(md).not.toContain('\r');
    expect(md.endsWith('\n')).toBe(true);
    expect(md.endsWith('\n\n')).toBe(false);
  });
});

describe('buildConversationMarkdown', () => {
  const t1 = turn('t1', 'HBM 수급', [ref(1, 101), ref(2, 102), ref(3, 103)], { answer: '# 개요\n공급 [3] [1]', citedIndices: [3, 1] });
  const t2 = turn('t2', '그중 마이크론만', [ref(1, 101), ref(13, 200)], {
    answer: '마이크론 [13] 그리고 [1]',
    citedIndices: [13, 1],
    mode: 'search',
    startedAt: T0 + 60_000,
  });

  it('writes the questions and answers in order and merges the sources once, ascending, without renumbering', () => {
    const md = buildConversationMarkdown(session([t1, t2]));
    expect(md.startsWith('# AI 분석 대화: HBM 수급\n')).toBe(true);
    expect(md).toContain('- 질문: 2개 (첫 질문 + 후속 질문 1개)');
    const q1 = md.indexOf('\n## 질문: HBM 수급\n');
    const q2 = md.indexOf('\n## 후속 질문 2: 그중 마이크론만\n');
    const src = md.indexOf('\n## 참고 출처\n');
    expect(q1).toBeGreaterThan(0);
    expect(q2).toBeGreaterThan(q1);
    expect(src).toBeGreaterThan(q2);
    // Answer headings sit below the turn headings.
    expect(md).toContain('\n### 개요\n');
    expect(md.match(/^## 참고 출처$/gm)).toHaveLength(1);
    expect(sourcesSection(md).map((l) => l.slice(0, 7))).toEqual(['- [1] [', '- [3] [', '- [13] ']);
  });

  it('notes an unfinished turn under its heading and closes its open fence before the next turn', () => {
    const t3 = turn('t3', '코드로', [ref(1, 101)], { status: 'aborted', answer: '```js\nconst a = [1]', citedIndices: [] });
    const md = buildConversationMarkdown(session([t1, t2, t3]));
    expect(md).toContain('## 후속 질문 3: 코드로\n\n> ⚠️ 미완결 답변: 사용자가 생성을 중지했습니다.');
    expect(md).toContain('const a = [1]\n```\n\n## 참고 출처');
  });

  it('writes a placeholder for a turn that failed before any text', () => {
    const t3 = turn('t3', '실패', [], { status: 'error', error: '네트워크 오류', answer: '' });
    expect(buildConversationMarkdown(session([t1, t2, t3]))).toContain('## 후속 질문 3: 실패\n\n> ⚠️ 미완결 답변: 오류로 중단되었습니다 (네트워크 오류).\n\n(답변 없음)\n');
  });

  it('numbers follow-up headings like the screen: an aborted turn does not count', () => {
    const aborted = turn('ta', '중지된 질문', [ref(1, 101)], { status: 'aborted', answer: '중간' });
    const md = buildConversationMarkdown(session([t1, aborted, t2]));
    expect(md).toContain('## 후속 질문 2: 중지된 질문');
    expect(md).toContain('## 후속 질문 2: 그중 마이크론만');
  });

  it('lists distinct models', () => {
    const md = buildConversationMarkdown(session([t1, { ...t2, model: 'gemini-x' }]));
    expect(md).toContain('- 모델: gemini-3.8-flash, gemini-x');
  });
});

describe('comparison line (F1-2)', () => {
  const comparison: RagComparisonEcho = {
    applied: true,
    kind: 'subject',
    reason: 'vs_connector',
    groups: [
      { key: 'A', name: '엔비디아 블랙웰', query: '엔비디아 블랙웰 성능', ref_indices: [1], found: 12 },
      { key: 'B', name: '구글 TPU', query: '구글 TPU 성능', ref_indices: [2], found: 12 },
      { key: 'joint', name: '공통', query: '엔비디아 블랙웰 vs 구글 TPU 성능 비교', ref_indices: [3], found: 12 },
    ],
  };
  const refs = [ref(1, 101), ref(2, 102), ref(3, 103)];
  const first = (echo?: RagComparisonEcho | null) => turn('t1', '엔비디아 블랙웰 vs 구글 TPU 성능 비교', refs, { comparison: echo });
  const followup = turn('t2', '그중 전력만', [ref(1, 101)]);
  const lineAfterFilters = (md: string) => {
    const lines = md.split('\n');
    return lines[lines.findIndex((l) => l.startsWith('- 조건: ')) + 1];
  };

  it('adds the comparison line', () => {
    const line = '- 비교: A 엔비디아 블랙웰 · B 구글 TPU';
    const compared = session([first(comparison), followup]);
    expect(lineAfterFilters(buildTurnMarkdown(compared, 0))).toBe(line);
    expect(lineAfterFilters(buildConversationMarkdown(compared))).toBe(line);
    expect(buildTurnMarkdown(compared, 1)).not.toContain('- 비교:');

    // Without an applied comparison both documents are what they were, and the line is the only difference.
    const plain = session([first(), followup]);
    const skipped = session([first({ applied: false, kind: null, reason: 'no_cue', groups: [] }), followup]);
    for (const build of [(s: RagSession) => buildTurnMarkdown(s, 0), buildConversationMarkdown]) {
      expect(build(plain)).not.toContain('- 비교:');
      expect(build(skipped)).toBe(build(plain));
      expect(build(compared).replace(`${line}\n`, '')).toBe(build(plain));
    }
  });

  it('escapes the compared names', () => {
    const [a, b, joint] = comparison.groups;
    const named = { ...comparison, groups: [{ ...a!, name: '*HBM4*' }, { ...b!, name: '_CXL' }, joint!] };
    expect(lineAfterFilters(buildTurnMarkdown(session([first(named)]), 0))).toBe('- 비교: A \\*HBM4\\* · B \\_CXL');
  });
});

describe('canExportTurn / canExportConversation', () => {
  it('blocks running turns and empty answers', () => {
    expect(canExportTurn(turn('t', 'q', [], { status: 'streaming' }))).toBe(false);
    expect(canExportTurn(turn('t', 'q', [], { status: 'retrieving', answer: '' }))).toBe(false);
    expect(canExportTurn(turn('t', 'q', [], { status: 'error', answer: '' }))).toBe(false);
    expect(canExportTurn(turn('t', 'q', [], { status: 'aborted', answer: '일부' }))).toBe(true);
    expect(canExportTurn(turn('t', 'q', []))).toBe(true);
  });

  it('needs two or more turns and nothing running', () => {
    const a = turn('a', 'q', []);
    expect(canExportConversation(session([a]))).toBe(false);
    expect(canExportConversation(session([a, turn('b', 'q2', [])]))).toBe(true);
    expect(canExportConversation(session([a, turn('b', 'q2', [], { status: 'streaming' })]))).toBe(false);
    expect(canExportConversation(session([a, turn('b', 'q2', [], { status: 'error', answer: '' })]))).toBe(true);
  });
});

describe('ragExportFilename', () => {
  it('is AI분석_<KST date>_<question>.md', () => {
    expect(ragExportFilename('최근 HBM 가격 및 수급 전망', T0)).toBe('AI분석_2026-12-11_최근_HBM_가격_및_수급_전망.md');
    expect(ragExportFilename('HBM 수급', T0, '대화')).toBe('AI분석_2026-12-11_HBM_수급_대화.md');
    // 23:30 UTC is the next day in Korea.
    expect(ragExportFilename('q', Date.UTC(2026, 11, 11, 23, 30))).toBe('AI분석_2026-12-12_q.md');
  });

  it('drops characters Windows / macOS reject, control characters and emoji', () => {
    const name = ragExportFilename('a/b\\c:d*e?f"g<h>i|j\u0000k\n⚡️$MU. ', T0);
    expect(name).toBe('AI분석_2026-12-11_a_b_c_d_e_f_g_h_i_j_k_MU.md');
    expect(name).not.toMatch(/[\\/:*?"<>|\u0000-\u001f]/);
    expect(ragExportFilename('⚡️⚡️ ???', T0)).toBe('AI분석_2026-12-11_질문.md');
  });

  it('names a follow-up turn after the first question + 후속N (screen number), and the conversation + 대화', () => {
    const s = session([
      turn('a', 'HBM 수급 전망', []),
      turn('b', '중지됨', [], { status: 'aborted' }),
      turn('c', '표로 정리해줘', [], { startedAt: Date.UTC(2026, 11, 11, 15, 30) }),
    ]);
    expect(turnExportFilename(s, 0)).toBe('AI분석_2026-12-11_HBM_수급_전망.md');
    expect(turnExportFilename(s, 1)).toBe('AI분석_2026-12-11_HBM_수급_전망_후속2.md');
    // The turn's own analysis date (15:30 UTC = next day in KST).
    expect(turnExportFilename(s, 2)).toBe('AI분석_2026-12-12_HBM_수급_전망_후속2.md');
    expect(conversationExportFilename(s)).toBe('AI분석_2026-12-11_HBM_수급_전망_대화.md');
  });

  it('limits the question part to 90 UTF-8 bytes on a character boundary', () => {
    const name = ragExportFilename('가'.repeat(100), T0);
    const part = name.slice('AI분석_2026-12-11_'.length, -'.md'.length);
    expect(part).toBe('가'.repeat(30));
    expect(new TextEncoder().encode(name).length).toBeLessThanOrEqual(255);
  });
});
