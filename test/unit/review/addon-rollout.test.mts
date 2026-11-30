import { expect, it } from 'vitest'

import { checkReviewAddonRollout } from '../../../scripts/check/review-addon-rollout.mts'

type Review = Parameters<typeof checkReviewAddonRollout>[0][number]

export function pairedReview(index = 0): Review {
  return {
    pullRequest: `owner/repo#${42 + index}`,
    base: String(42 + index)
      .repeat(40)
      .slice(0, 40),
    head: String(52 + index)
      .repeat(40)
      .slice(0, 40),
    baselineMs: 1200,
    addonMs: 1000,
    cases: [
      {
        id: 'regression',
        expected: 'regression',
        baseline: { verdict: 'unknown', verified: false },
        addon: { verdict: 'regression', verified: true },
      },
      {
        id: 'control',
        expected: 'clean',
        baseline: { verdict: 'clean', verified: true },
        addon: { verdict: 'clean', verified: true },
      },
    ],
  }
}

it('requires a verified accuracy gain and at least baseline end-to-end speed', () => {
  const review = pairedReview()
  const reviews = [review, pairedReview(1), pairedReview(2)]
  expect(checkReviewAddonRollout(reviews)).toMatchObject({
    addonFindings: 3,
    baselineFindings: 0,
    passed: true,
  })
  for (const paired of reviews) {
    paired.addonMs = paired.baselineMs
  }
  expect(checkReviewAddonRollout(reviews).passed).toBe(true)
  reviews[0]!.addonMs++
  expect(checkReviewAddonRollout(reviews).passed).toBe(false)
  reviews[0]!.addonMs--
  review.addonMs--
  review.cases[0]!.addon.verified = false
  expect(checkReviewAddonRollout(reviews).passed).toBe(false)
})

it('counts a false alarm even when the publishing verifier blocks it', () => {
  const review = pairedReview()
  review.cases[1]!.addon = { verdict: 'regression', verified: false }
  expect(
    checkReviewAddonRollout([review, pairedReview(1), pairedReview(2)]),
  ).toMatchObject({
    falseAlarms: 1,
    unmatchedEmissions: 1,
    passed: false,
  })
})

it('rejects a swapped finding, missing control, and duplicate pull request', () => {
  const review = pairedReview()
  review.cases.push({
    id: 'baseline-only',
    expected: 'regression',
    baseline: { verdict: 'regression', verified: true },
    addon: { verdict: 'unknown', verified: false },
  })
  expect(checkReviewAddonRollout([review])).toMatchObject({
    lostFindings: 1,
    passed: false,
  })
  review.cases = review.cases.slice(0, 1)
  expect(checkReviewAddonRollout([review]).passed).toBe(false)
  expect(() => checkReviewAddonRollout([review, review])).toThrow(
    'distinct pull requests',
  )
  expect(() =>
    checkReviewAddonRollout([
      review,
      { ...review, pullRequest: 'owner/fork#1' },
    ]),
  ).toThrow('distinct pinned pull request ranges')
})

it('attributes missed positives to the recorded first-failure stage', () => {
  const review = pairedReview()
  review.cases[0]!.addon = { verdict: 'unknown', verified: false }
  review.cases[0]!.firstFailureStage = 'ranking'
  expect(checkReviewAddonRollout([review])).toMatchObject({
    lostFindings: 0,
    firstFailureStages: {
      candidate: 0,
      ranking: 1,
      verification: 0,
      publishing: 0,
    },
  })
})

it('reports an unattributed miss without making it an independent gate', () => {
  const review = pairedReview()
  review.cases.push({
    id: 'missed-regression',
    expected: 'regression',
    baseline: { verdict: 'unknown', verified: false },
    addon: { verdict: 'unknown', verified: false },
  })
  expect(checkReviewAddonRollout([review])).toMatchObject({
    addonFindings: 1,
    baselineFindings: 0,
    unattributedMisses: 1,
    passed: true,
  })
})

it('blocks an emitted claim that the verifier could not confirm', () => {
  const review = pairedReview()
  review.cases[0]!.addon = { verdict: 'regression', verified: false }
  expect(checkReviewAddonRollout([review])).toMatchObject({
    unmatchedEmissions: 1,
    unattributedMisses: 1,
    passed: false,
  })
})

it('blocks rollout when an emitted claim cannot be matched to a labeled case', () => {
  const review = pairedReview()
  review.unmatchedAddonClaims = ['src/extra.mts:12']
  expect(checkReviewAddonRollout([review])).toMatchObject({
    unmatchedClaims: 1,
    passed: false,
  })
  review.unmatchedAddonClaims = ['regression']
  expect(() => checkReviewAddonRollout([review])).toThrow(
    'disjoint from unmatched claim IDs',
  )
})
