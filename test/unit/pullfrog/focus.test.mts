import { expect, it } from 'vitest'

import { selectReviewFocus } from '../../../scripts/pullfrog/review/focus.mts'

it('selects one focused instruction from changed code and caller evidence', () => {
  expect(
    selectReviewFocus('-if (isArray(path)) {', 'Read the exact path.'),
  ).toBe('argument-shape')
  expect(
    selectReviewFocus(
      '-if (high === 0) return 0',
      'Do not invoke the callback.',
    ),
  ).toBe('side-effect')
  expect(
    selectReviewFocus(
      '-if (size === 0) return 0',
      'Return zero for empty input.',
    ),
  ).toBe('boundary')
  expect(
    selectReviewFocus(
      ' if (isArray(path)) {\n+  note = text',
      'Return zero for empty input.',
    ),
  ).toBeUndefined()
})
