import { expect, it } from 'vitest'

import {
  qualifiedTransition,
  scoreNativeAddonSelections,
  unresolvedSelectionClaims,
  validateSelection,
} from '../../../scripts/check/native-rollout.mts'

const base = 'a'.repeat(40)
const head = 'b'.repeat(40)
const image = 'sha256:' + '1'.repeat(64)

function replay(
  id: string,
  path: string,
  name: string,
  after: 'pass' | 'regression',
  digit: string,
) {
  const transition = after === 'regression' ? 'regression' : 'unchanged'
  return {
    id,
    report: {
      advisory: true,
      image,
      probeSha256: digit.repeat(64),
      nodeTest: { name, path },
      unchangedTest: {
        path,
        baseBlob: 'c'.repeat(40),
        headBlob: 'c'.repeat(40),
      },
      before: { sha: base, outcome: 'pass', status: 0 },
      after: {
        sha: head,
        outcome: after,
        status: after === 'pass' ? 0 : 10,
      },
      transition,
      reproduced: after === 'regression',
    },
  }
}

function input() {
  return {
    reviews: [
      {
        pullRequest: 'owner/repo#17',
        base,
        head,
        baselineMs: 1200,
        addonMs: 1000,
        baselineSelection: ['clean'],
        addonSelection: ['positive', 'clean', 'unreplayed'],
        replays: [
          replay(
            'positive',
            'test/regression.test.mjs',
            'positive',
            'regression',
            '2',
          ),
          replay(
            'clean',
            'test/control.test.mjs',
            'clean control',
            'pass',
            '3',
          ),
        ],
      },
    ],
  }
}

it('scores exact named-test selections as advisory evidence', () => {
  const result = scoreNativeAddonSelections(input())
  expect(result).toMatchObject({
    advisory: true,
    positiveCases: 1,
    cleanControls: 1,
    baselineVerifiedRegressionSelections: 0,
    addonVerifiedRegressionSelections: 1,
    baselinePositiveRecall: 0,
    addonPositiveRecall: 1,
    baselineCleanControlSelections: 1,
    addonCleanControlSelections: 1,
    unresolvedAddonSelectionCount: 1,
    fullReviewTimingsMs: { baseline: 1200, addon: 1000 },
    reviews: [
      {
        unresolvedAddonSelections: ['unreplayed'],
        cases: [
          {
            id: 'positive',
            expected: 'regression',
            baselineSelected: false,
            addonSelected: true,
          },
          {
            id: 'clean',
            expected: 'clean',
            baselineSelected: true,
            addonSelected: true,
          },
        ],
      },
    ],
  })
  expect(result).not.toHaveProperty('passed')
})

it('rejects opaque, inconclusive, mismatched, and duplicate replay identities', () => {
  const opaque = input()
  delete (opaque.reviews[0]!.replays[0]!.report as { nodeTest?: unknown })
    .nodeTest
  expect(() => scoreNativeAddonSelections(opaque)).toThrow(
    'named Node test report with pinned image and probe identity',
  )

  const inconclusive = input()
  const report = inconclusive.reviews[0]!.replays[0]!.report
  report.after.outcome = 'inconclusive'
  report.after.status = 11
  expect(() => scoreNativeAddonSelections(inconclusive)).toThrow(
    'Cannot score an inconclusive native replay',
  )

  const mismatched = input()
  mismatched.reviews[0]!.replays[0]!.report.after.sha = 'd'.repeat(40)
  expect(() => scoreNativeAddonSelections(mismatched)).toThrow(
    'Native replay commits do not match the paired review range',
  )

  const duplicate = input()
  duplicate.reviews[0]!.replays.push({
    ...duplicate.reviews[0]!.replays[0]!,
    id: 'duplicate-positive',
  })
  expect(() => scoreNativeAddonSelections(duplicate)).toThrow(
    'Duplicate named test in one PR range',
  )

  const differentImage = input()
  differentImage.reviews[0]!.replays[1]!.report.image =
    'sha256:' + '9'.repeat(64)
  expect(() => scoreNativeAddonSelections(differentImage)).toThrow(
    'Expected one pinned image per PR range',
  )
})

it('distinguishes qualifying transitions from unresolved selection IDs', () => {
  const positive = replay('positive', 'test/one.mjs', 'zero', 'regression', '2')
  const clean = replay('clean', 'test/one.mjs', 'text', 'pass', '3')
  expect(qualifiedTransition(positive.report)).toBe('regression')
  expect(qualifiedTransition(clean.report)).toBe('unchanged')
  expect(() => validateSelection(['zero', 'zero'], 'baseline')).toThrow()
  expect(unresolvedSelectionClaims(['unknown'], new Set(['positive']))).toEqual(
    ['unreplayed:unknown'],
  )
})
