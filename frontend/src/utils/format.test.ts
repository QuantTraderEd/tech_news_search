import { describe, expect, it } from 'vitest';

import { hasKoreanText, joinInlineTags } from './format';

describe('joinInlineTags (X originals with every ticker on its own line)', () => {
  it.each([
    ['메타( \n$META\n ) 대변인 앤디 스톤:', '메타( $META ) 대변인 앤디 스톤:'],
    ['베어드(Baird), 마이크론( \n$MU\n), 투자의견', '베어드(Baird), 마이크론( $MU), 투자의견'],
    ['$SKHY\n, Samsung, \n$MU\n, \n$SNDK\n"재고 10일 미만"', '$SKHY, Samsung, $MU, $SNDK\n"재고 10일 미만"'],
    ['we can trade \n@sama\n , ok', 'we can trade @sama , ok'],
  ])('joins inline tags: %j', (input, expected) => {
    expect(joinInlineTags(input)).toBe(expected);
  });

  it.each([
    '일론 머스크\n$ANT\n앞으로 정말 엄청난 일들이 벌어질 겁니다!', // the author's own lines
    'Q&A 중 $NVDA\n \n\n질문: 하이퍼스케일러', // blank line after the ticker
    '첫 줄\n둘째 줄\n\n- 항목 1\n- 항목 2',
  ])('keeps real line breaks: %j', (input) => {
    expect(joinInlineTags(input)).toBe(input);
  });
});

it('hasKoreanText needs two Hangul syllables', () => {
  expect(hasKoreanText('미국 CPI 3.0%')).toBe(true);
  expect(hasKoreanText('Samsung expands HBM4 supply')).toBe(false);
  expect(hasKoreanText('')).toBe(false);
});
