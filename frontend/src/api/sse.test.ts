import { describe, expect, it } from 'vitest';

import { SseParser, parseRagStreamEvent, readSseStream, type SseMessage } from './sse';

function collect(chunks: string[], flush = true): SseMessage[] {
  const out: SseMessage[] = [];
  const parser = new SseParser((m) => out.push(m));
  for (const chunk of chunks) parser.push(chunk);
  if (flush) parser.flush();
  return out;
}

/** Build a ReadableStream that emits `bytes` in fixed-size slices (splitting UTF-8 sequences). */
function byteStream(bytes: Uint8Array, sliceSize: number): ReadableStream<Uint8Array> {
  let offset = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (offset >= bytes.length) {
        controller.close();
        return;
      }
      controller.enqueue(bytes.slice(offset, offset + sliceSize));
      offset += sliceSize;
    },
  });
}

const sample = [
  'event: references',
  'data: {"question":"DRAM 가격","expanded_keywords":["DRAM","디램"],"retrieved_count":1,"references":[{"ref_index":1,"id":512,"cited":false,"source_type":"telegram","source":"bumgore","source_label":"시장이야기 by 제이슨 (@bumgore)","published_date":"2026-10-01","published_at":"2026-10-01T23:15:18+00:00","title":"메모리 마켓 업데이트","relevant_text":"DRAM/NAND 계약가격 강세 지속","url":"https://t.me/bumgore/55036","categories":[],"metadata":{"views":4360,"forwards":54,"media_type":null},"vector_score":0.81,"rrf_score":0.032}]}',
  '',
  'event: delta',
  'data: {"text":"### 핵심 추이\\n- DRAM 계약가 상승 [1]"}',
  '',
  ': keep-alive comment',
  '',
  'event: delta',
  'data: {"text":" 지속 전망입니다."}',
  '',
  'event: done',
  'data: {"cited_indices":[1],"cited_count":1,"model":"gemini-3.8-flash","elapsed_ms":1234.5}',
  '',
  '',
].join('\n');

describe('SseParser', () => {
  it('parses named events with LF line endings', () => {
    const events = collect([sample]);
    expect(events.map((e) => e.event)).toEqual(['references', 'delta', 'delta', 'done']);
    expect(JSON.parse(events[1]!.data)).toEqual({ text: '### 핵심 추이\n- DRAM 계약가 상승 [1]' });
  });

  it('produces identical events regardless of chunk boundaries', () => {
    const whole = collect([sample]);
    for (const size of [1, 2, 3, 7, 16, 64]) {
      const chunks: string[] = [];
      for (let i = 0; i < sample.length; i += size) chunks.push(sample.slice(i, i + size));
      expect(collect(chunks)).toEqual(whole);
    }
  });

  it('supports CRLF and bare CR line endings, including a CR/LF pair split across chunks', () => {
    expect(collect(['event: delta\r\ndata: {"text":"a"}\r\n\r\n'])).toEqual([{ event: 'delta', data: '{"text":"a"}', id: null }]);
    expect(collect(['event: delta\rdata: {"text":"b"}\r\r'])).toEqual([{ event: 'delta', data: '{"text":"b"}', id: null }]);
    // "\r" at the end of one chunk and "\n" at the start of the next must not create an extra blank line.
    expect(collect(['event: delta\r', '\ndata: x\r', '\n\r', '\n'])).toEqual([{ event: 'delta', data: 'x', id: null }]);
  });

  it('joins multiple data lines and strips exactly one leading space', () => {
    expect(collect(['data:  two spaces\ndata:line2\n\n'])).toEqual([{ event: 'message', data: ' two spaces\nline2', id: null }]);
  });

  it('ignores comments, unknown fields, and events without data', () => {
    expect(collect([': ping\n\nretry: 3000\nfoo: bar\n\nevent: delta\n\n'])).toEqual([]);
  });

  it('tracks the last event id', () => {
    expect(collect(['id: 7\nevent: delta\ndata: x\n\n'])).toEqual([{ event: 'delta', data: 'x', id: '7' }]);
  });

  it('flush() dispatches a trailing event without a final blank line; no flush keeps it pending', () => {
    expect(collect(['event: done\ndata: {"cited_indices":[]}'])).toHaveLength(1);
    expect(collect(['event: done\ndata: {"cited_indices":[]}'], false)).toHaveLength(0);
  });
});

describe('readSseStream', () => {
  it('decodes UTF-8 split mid-character across network chunks', async () => {
    const bytes = new TextEncoder().encode(sample);
    const whole = collect([sample]);
    for (const size of [1, 2, 5, 13]) {
      const events: SseMessage[] = [];
      await readSseStream(byteStream(bytes, size), (m) => events.push(m));
      expect(events).toEqual(whole);
    }
  });

  it('propagates stream errors', async () => {
    // error() discards queued chunks, so fail on the pull *after* the first chunk was delivered.
    let pulls = 0;
    const failing = new ReadableStream<Uint8Array>({
      pull(controller) {
        pulls += 1;
        if (pulls === 1) controller.enqueue(new TextEncoder().encode('event: delta\ndata: {"text":"부분"}\n\n'));
        else controller.error(new Error('connection reset'));
      },
    });
    const events: SseMessage[] = [];
    await expect(readSseStream(failing, (m) => events.push(m))).rejects.toThrow('connection reset');
    expect(events).toHaveLength(1);
  });
});

describe('parseRagStreamEvent', () => {
  it('decodes references / delta / done events into typed payloads', () => {
    const parsed = collect([sample]).map(parseRagStreamEvent);
    const [refs, delta, , done] = parsed;
    expect(refs?.event).toBe('references');
    if (refs?.event === 'references') {
      expect(refs.data.retrieved_count).toBe(1);
      expect(refs.data.expanded_keywords).toEqual(['DRAM', '디램']);
      expect(refs.data.references[0]).toMatchObject({
        ref_index: 1,
        id: 512,
        source_type: 'telegram',
        url: 'https://t.me/bumgore/55036',
        metadata: { views: 4360, forwards: 54, media_type: null },
        vector_score: 0.81,
      });
    }
    expect(delta).toEqual({ event: 'delta', data: { text: '### 핵심 추이\n- DRAM 계약가 상승 [1]' } });
    // No finish_reason / truncated in the payload (older backend) → treated as a normal finish.
    expect(done).toEqual({
      event: 'done',
      data: { cited_indices: [1], cited_count: 1, model: 'gemini-3.8-flash', elapsed_ms: 1234.5, finish_reason: null, truncated: false },
    });
  });

  it('decodes finish_reason / truncated from done events', () => {
    const truncated = parseRagStreamEvent({
      event: 'done',
      data: '{"cited_indices":[2],"cited_count":1,"model":"m","elapsed_ms":10,"finish_reason":"MAX_TOKENS","truncated":true}',
      id: null,
    });
    expect(truncated).toEqual({
      event: 'done',
      data: { cited_indices: [2], cited_count: 1, model: 'm', elapsed_ms: 10, finish_reason: 'MAX_TOKENS', truncated: true },
    });
    const normal = parseRagStreamEvent({ event: 'done', data: '{"finish_reason":"STOP","truncated":false}', id: null });
    expect(normal?.event === 'done' && normal.data).toMatchObject({ finish_reason: 'STOP', truncated: false });
    // Non-boolean truncated values are never treated as truncation.
    const odd = parseRagStreamEvent({ event: 'done', data: '{"finish_reason":"","truncated":"yes"}', id: null });
    expect(odd?.event === 'done' && odd.data).toMatchObject({ finish_reason: null, truncated: false });
  });

  it('decodes error events with a fallback message', () => {
    expect(parseRagStreamEvent({ event: 'error', data: '{"detail":"GEMINI_API_KEY 미설정"}', id: null })).toEqual({
      event: 'error',
      data: { detail: 'GEMINI_API_KEY 미설정' },
    });
    expect(parseRagStreamEvent({ event: 'error', data: '{}', id: null })?.event).toBe('error');
  });

  it('returns null for malformed JSON, unknown events, and invalid shapes', () => {
    expect(parseRagStreamEvent({ event: 'delta', data: '{not json', id: null })).toBeNull();
    expect(parseRagStreamEvent({ event: 'ping', data: '{}', id: null })).toBeNull();
    expect(parseRagStreamEvent({ event: 'delta', data: '{"text":42}', id: null })).toBeNull();
    expect(parseRagStreamEvent({ event: 'delta', data: '[1,2]', id: null })).toBeNull();
  });

  it('drops malformed references but keeps valid ones', () => {
    const data = JSON.stringify({
      question: 'q',
      expanded_keywords: ['a', 1],
      retrieved_count: 2,
      references: [{ ref_index: 1 }, { ref_index: 2, id: 9, url: 'https://x.com/a/status/1', title: 't', source_type: 'twitter' }],
    });
    const event = parseRagStreamEvent({ event: 'references', data, id: null });
    expect(event?.event).toBe('references');
    if (event?.event === 'references') {
      expect(event.data.expanded_keywords).toEqual(['a']);
      expect(event.data.references.map((r) => r.ref_index)).toEqual([2]);
      expect(event.data.references[0]).toMatchObject({ categories: [], metadata: {}, cited: false, vector_score: null, rrf_score: 0 });
    }
  });
});

describe('parseRagStreamEvent — F1-1 follow-up fields', () => {
  const echo = {
    turn: 2,
    mode: 'search',
    mode_reason: 'new_keywords',
    requested_mode: 'auto',
    ref_indices: [1, 3, 5, 13],
    new_ref_indices: [13],
    missing_ref_indices: [7],
    dropped_ref_indices: [2],
    max_turns: 5,
    suggest: true,
  };
  const refs = (conversation: unknown) =>
    parseRagStreamEvent({
      event: 'references',
      data: JSON.stringify({ question: 'q', expanded_keywords: [], retrieved_count: 0, references: [], conversation }),
      id: null,
    });

  it('keeps a valid conversation echo on the references event', () => {
    const event = refs(echo);
    expect(event?.event === 'references' && event.data.conversation).toEqual(echo);
  });

  it('drops a malformed echo (the screen then behaves like an old backend)', () => {
    for (const bad of [
      [echo],
      'turn 2',
      { ...echo, ref_indices: ['1', '3'] },
      { ...echo, new_ref_indices: 13 },
      { ...echo, turn: 1.5 },
      { ...echo, max_turns: '5' },
      { ...echo, mode: 'auto' },
    ]) {
      const event = refs(bad);
      expect(event?.event).toBe('references');
      expect(event?.event === 'references' && 'conversation' in event.data).toBe(false);
    }
    const old = parseRagStreamEvent({
      event: 'references',
      data: '{"question":"q","expanded_keywords":[],"retrieved_count":0,"references":[]}',
      id: null,
    });
    expect(old?.event === 'references' && old.data.conversation).toBeUndefined();
  });

  it('decodes suggestions events (max 3, trimmed, empty dropped) and rejects invalid shapes', () => {
    expect(
      parseRagStreamEvent({ event: 'suggestions', data: '{"questions":[" 칩 1 ","","칩 2","칩 3","칩 4"]}', id: null }),
    ).toEqual({ event: 'suggestions', data: { questions: ['칩 1', '칩 2', '칩 3'] } });
    expect(parseRagStreamEvent({ event: 'suggestions', data: '{"questions":"칩"}', id: null })).toBeNull();
    expect(parseRagStreamEvent({ event: 'suggestions', data: '{"questions":[1,2]}', id: null })).toBeNull();
    expect(parseRagStreamEvent({ event: 'summary', data: '{"questions":[]}', id: null })).toBeNull();
  });
});
