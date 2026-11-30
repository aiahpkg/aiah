import { expect, it } from 'vitest'

import {
  bridgePrecisionRollout,
  laneObservation,
  scoreShadowRollout,
  unmatchedBaselineRegressions,
  unmatchedClaims,
} from '../../../scripts/check/precision-rollout.mts'
import { assertionKey } from '../../../scripts/pullfrog/check/precision.mts'

const regression = {
  path: 'src/change.mts',
  test: 'test/change.test.mts',
  line: 7,
}
const clean = { path: 'src/change.mts', test: 'test/change.test.mts', line: 8 }
const id = assertionKey

function report() {
  return {
    ranges: [
      {
        base: 'a'.repeat(40),
        head: 'b'.repeat(40),
        labels: [
          { ...regression, label: 'regression' },
          { ...clean, label: 'clean' },
        ],
        labelOutcomes: [
          { id: id(regression), expected: 'regression', replay: 'regression' },
          { id: id(clean), expected: 'clean', replay: 'clean' },
        ],
        comparison: {
          traces: {
            unmodified: [],
            adapter: [
              {
                index: 0,
                id: id(regression),
                proposal: regression,
                verification: {
                  kind: 'regression',
                  finding: regression,
                },
              },
              {
                index: 1,
                id: id({ ...clean, line: 99 }),
                proposal: { ...clean, line: 99 },
                verification: { kind: 'unsupported' },
              },
            ],
          },
          unlocatedClaims: { unmodified: [], adapter: [] },
        },
      },
    ],
  }
}

const timings = [
  {
    pullRequest: 'owner/repo#1',
    base: 'a'.repeat(40),
    head: 'b'.repeat(40),
    baselineMs: 1200,
    addonMs: 1000,
  },
]

function measuredReport() {
  const corpus = report()
  const range = corpus.ranges[0]!
  range.comparison.traces.adapter.length = 1
  return {
    ...corpus,
    timingEvidence: {
      scope: 'local-whole-pr-shadow',
      production: false,
      protocol: 'serial-abba',
      ranges: [
        {
          base: range.base,
          head: range.head,
          runs: [
            { lane: 'unmodified', elapsedMs: 1200, identity: 'a'.repeat(64) },
            { lane: 'adapter', elapsedMs: 1000, identity: 'b'.repeat(64) },
            { lane: 'adapter', elapsedMs: 1100, identity: 'b'.repeat(64) },
            { lane: 'unmodified', elapsedMs: 1300, identity: 'a'.repeat(64) },
          ],
        },
      ],
    },
  }
}

it('accepts parity and rejects slowdown in either measured serial order', () => {
  expect(scoreShadowRollout(measuredReport())).toMatchObject({
    passed: true,
    baselineMs: 1250,
    addonMs: 1050,
    abSavingsMs: 200,
    baSavingsMs: 200,
    timingScope: 'local-whole-pr-shadow',
  })
  const slowerInReverse = measuredReport()
  slowerInReverse.timingEvidence.ranges[0]!.runs[2]!.elapsedMs = 1350
  expect(scoreShadowRollout(slowerInReverse)).toMatchObject({
    passed: false,
    baSavingsMs: -50,
  })
  const parity = measuredReport()
  parity.timingEvidence.ranges[0]!.runs[1]!.elapsedMs = 1200
  parity.timingEvidence.ranges[0]!.runs[2]!.elapsedMs = 1300
  expect(scoreShadowRollout(parity)).toMatchObject({
    passed: true,
    abSavingsMs: 0,
    baSavingsMs: 0,
  })
  const slowerInForward = measuredReport()
  slowerInForward.timingEvidence.ranges[0]!.runs[1]!.elapsedMs = 1250
  expect(scoreShadowRollout(slowerInForward)).toMatchObject({
    passed: false,
    abSavingsMs: -50,
  })
})

it('rejects unstable, misordered, or mismatched timing evidence', () => {
  const corpus = measuredReport()
  const range = corpus.timingEvidence.ranges[0]!
  range.runs[2]!.identity = 'c'.repeat(64)
  expect(scoreShadowRollout(corpus)).toMatchObject({
    passed: false,
    unstableRanges: [`${range.base}:${range.head}`],
  })
  range.head = 'd'.repeat(40)
  expect(() => scoreShadowRollout(corpus)).toThrow('Missing timing metadata')
  range.runs.reverse()
  range.runs[1]!.lane = 'unmodified'
  expect(() => scoreShadowRollout(corpus)).toThrow('ABBA order')
})

it('maps only replay-qualified labels and preserves no-emission unknowns', () => {
  const result = bridgePrecisionRollout(report(), timings)
  expect(result).toMatchObject({
    baselineUnknown: 2,
    addonFindings: 1,
    addonUnknown: 1,
    unmatchedClaims: 1,
    excludedLabels: [],
    passed: false,
  })
})

it('excludes labels whose truth did not replay as labeled', () => {
  const corpus = report()
  corpus.ranges[0]!.labelOutcomes[1]!.replay = 'unsupported'
  const result = bridgePrecisionRollout(corpus, timings)
  expect(result.excludedLabels).toEqual([
    { pullRequest: 'owner/repo#1', id: id(clean) },
  ])
  expect(result.passed).toBe(false)
})

it('rejects unused timing metadata and an empty qualified cohort', () => {
  expect(() =>
    bridgePrecisionRollout(report(), [
      ...timings,
      {
        pullRequest: 'owner/repo#2',
        base: 'c'.repeat(40),
        head: 'd'.repeat(40),
        baselineMs: 1200,
        addonMs: 1000,
      },
    ]),
  ).toThrow('ranges absent from the precision report')

  const corpus = report()
  corpus.ranges[0]!.labelOutcomes = corpus.ranges[0]!.labelOutcomes.map(
    row => ({
      ...row,
      replay: 'unsupported',
    }),
  )
  const result = bridgePrecisionRollout(corpus, timings)
  expect(result).toMatchObject({
    regressions: 0,
    excludedLabels: [
      { pullRequest: 'owner/repo#1', id: id(regression) },
      { pullRequest: 'owner/repo#1', id: id(clean) },
    ],
    excludedRanges: ['owner/repo#1'],
    passed: false,
  })
})

it('keeps an absent model proposal unknown and separates unmatched emissions', () => {
  expect(laneObservation('unseen', [])).toEqual({
    verdict: 'unknown',
    verified: false,
  })
  expect(unmatchedClaims([], new Set(['known']))).toEqual([])
})

it('blocks promotion on verified baseline regressions outside qualified labels', () => {
  const corpus = report()
  const known = id(regression)
  corpus.ranges[0]!.comparison!.traces.unmodified = [
    {
      index: 0,
      id: id({ ...regression, line: 90 }),
      proposal: { ...regression, line: 90 },
      verification: { kind: 'regression' },
    },
    {
      index: 1,
      id: id({ ...regression, line: 91 }),
      proposal: { ...regression, line: 91 },
      verification: { kind: 'unsupported' },
    },
  ]
  const result = bridgePrecisionRollout(corpus, timings)
  expect(result.excludedBaselineRegressions).toEqual([
    {
      pullRequest: 'owner/repo#1',
      id: `${id({ ...regression, line: 90 })}#0`,
    },
  ])
  expect(result.passed).toBe(false)

  expect(
    unmatchedBaselineRegressions(
      [
        {
          index: 0,
          id: known,
          proposal: regression,
          verification: { kind: 'regression' },
        },
      ],
      new Set([known]),
    ),
  ).toEqual([])
})

it('surfaces verified baseline regressions even when every label is excluded', () => {
  const corpus = report()
  corpus.ranges[0]!.labelOutcomes = corpus.ranges[0]!.labelOutcomes.map(
    row => ({ ...row, replay: 'unsupported' }),
  )
  corpus.ranges[0]!.comparison!.traces.unmodified = [
    {
      index: 2,
      id: id({ ...clean, line: 100 }),
      proposal: { ...clean, line: 100 },
      verification: { kind: 'regression' },
    },
  ]
  const result = bridgePrecisionRollout(corpus, timings)
  expect(result.excludedBaselineRegressions).toEqual([
    {
      pullRequest: 'owner/repo#1',
      id: `${id({ ...clean, line: 100 })}#2`,
    },
  ])
  expect(result.passed).toBe(false)
})

it('blocks default rollout on unlocated adapter regression claims', () => {
  const corpus = report()
  corpus.ranges[0]!.comparison!.unlocatedClaims = {
    unmodified: [],
    adapter: [{ index: 0, reason: 'missing-or-invalid-assertion-locator' }],
  }
  const result = bridgePrecisionRollout(corpus, timings)
  expect(result.excludedUnlocatedAddonClaims).toEqual([
    {
      pullRequest: 'owner/repo#1',
      id: 'unlocated#0:missing-or-invalid-assertion-locator',
    },
  ])
  expect(result.passed).toBe(false)

  corpus.ranges[0]!.labelOutcomes = corpus.ranges[0]!.labelOutcomes.map(
    row => ({ ...row, replay: 'unsupported' }),
  )
  const excluded = bridgePrecisionRollout(corpus, timings)
  expect(excluded.excludedUnlocatedAddonClaims).toEqual(
    result.excludedUnlocatedAddonClaims,
  )
  expect(excluded.passed).toBe(false)
})

it('parses legacy reports and blocks promotion without the unlocated-claim ledger', () => {
  const corpus = report()
  delete (corpus.ranges[0]!.comparison as { unlocatedClaims?: unknown })
    .unlocatedClaims
  const result = bridgePrecisionRollout(corpus, timings)
  expect(result.missingUnlocatedClaimLedgers).toEqual(['owner/repo#1'])
  expect(result.passed).toBe(false)
})

it('counts shared deterministic findings in both model lanes', () => {
  const corpus = report()
  corpus.ranges[0]!.verifiedFindings = [regression]
  const result = bridgePrecisionRollout(corpus, timings)
  expect(result).toMatchObject({
    regressions: 1,
    baselineFindings: 1,
    addonFindings: 1,
    baselineUnknown: 1,
    addonUnknown: 1,
    passed: false,
  })
})

it('blocks rollout when a deterministic verified finding is outside qualified labels', () => {
  const corpus = report()
  const outside = { ...regression, line: 77 }
  corpus.ranges[0]!.verifiedFindings = [outside]
  const result = bridgePrecisionRollout(corpus, timings)
  expect(result.excludedDeterministicFindings).toEqual([
    { pullRequest: 'owner/repo#1', id: id(outside) },
  ])
  expect(result.passed).toBe(false)

  corpus.ranges[0]!.labelOutcomes = corpus.ranges[0]!.labelOutcomes.map(
    row => ({ ...row, replay: 'unsupported' }),
  )
  const excluded = bridgePrecisionRollout(corpus, timings)
  expect(excluded.excludedDeterministicFindings).toEqual([
    { pullRequest: 'owner/repo#1', id: id(outside) },
  ])
  expect(excluded.passed).toBe(false)
})

it('reports only exact replayed novel anchors and marks repeated timing stability', () => {
  const corpus = measuredReport()
  const range = corpus.ranges[0]!
  const baselineOnly = { ...regression, line: 30 }
  const shared = { ...regression, line: 31 }
  const sharedViaOtherPath = { ...shared, path: 'src/other-cause.mts' }
  const frozenViaOtherPath = {
    ...regression,
    path: 'src/other-frozen-cause.mts',
  }
  const addonOnly = { ...regression, line: 32 }
  const trace = (finding: typeof regression, index: number) => ({
    index,
    id: id(finding),
    proposal: finding,
    verification: { kind: 'regression' as const, finding },
  })
  range.comparison.traces.unmodified = [
    trace(baselineOnly, 0),
    trace(shared, 1),
    trace(shared, 2), // duplicate claim for the same committed assertion
    trace(frozenViaOtherPath, 3),
    { ...trace({ ...addonOnly, line: 99 }, 4), id: id(addonOnly) }, // mismatch
  ]
  range.comparison.traces.adapter = [
    trace(sharedViaOtherPath, 0),
    trace(addonOnly, 1),
    {
      ...trace({ ...addonOnly, line: 99 }, 2),
      verification: { kind: 'unsupported' },
    },
    trace(frozenViaOtherPath, 3),
  ]

  expect(
    bridgePrecisionRollout(corpus, timings).novelVerifiedRegressions,
  ).toEqual([
    {
      pullRequest: 'owner/repo#1',
      base: 'a'.repeat(40),
      head: 'b'.repeat(40),
      status: 'unconfirmed',
      baseline: [id(baselineOnly)],
      shared: [id(shared)],
      addon: [id(addonOnly)],
    },
  ])
  expect(scoreShadowRollout(corpus).novelVerifiedRegressions[0]!.status).toBe(
    'stable',
  )

  corpus.timingEvidence.ranges[0]!.runs[2]!.identity = 'c'.repeat(64)
  expect(scoreShadowRollout(corpus).novelVerifiedRegressions[0]!.status).toBe(
    'unconfirmed',
  )
})
