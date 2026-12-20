import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Score paired review add-on rollout evidence for regressions, false alarms, and latency.',
  help: 'Usage: node scripts/check/review-addon-rollout.mts <paired-reviews.json>',
  category: 'check',
  tags: ['check', 'review', 'addon', 'rollout', 'precision'],
  mutates: false,
}

type Verdict = 'regression' | 'clean' | 'unknown'
type Observation = { verdict: Verdict; verified: boolean }
type Review = {
  pullRequest: string
  base: string
  head: string
  baselineMs: number
  addonMs: number
  unmatchedAddonClaims?: string[]
  cases: Array<{
    id: string
    expected: 'regression' | 'clean'
    baseline: Observation
    addon: Observation
    firstFailureStage?:
      | 'candidate'
      | 'ranking'
      | 'verdict'
      | 'verification'
      | 'publishing'
  }>
}
export function validateCase(value: Review['cases'][number], ids: Set<string>) {
  const { id, expected, baseline, addon, firstFailureStage } = value
  assert(
    typeof id === 'string' && id.trim() && !ids.has(id),
    'Expected unique case IDs disjoint from unmatched claim IDs',
  )
  ids.add(id)
  assert(
    firstFailureStage === undefined ||
      [
        'candidate',
        'ranking',
        'verdict',
        'verification',
        'publishing',
      ].includes(firstFailureStage),
    'Expected a recognized first-failure stage',
  )
  assert(
    expected === 'regression' || expected === 'clean',
    'Expected a replay-qualified outcome',
  )
  for (const observation of [baseline, addon]) {
    assert(
      ['regression', 'clean', 'unknown'].includes(observation.verdict) &&
        typeof observation.verified === 'boolean',
      'Expected a review verdict and independent verification status',
    )
  }
}

export function validateReview(review: Review, seen: Set<string>) {
  assert(
    typeof review.pullRequest === 'string' &&
      review.pullRequest.trim() &&
      !seen.has(review.pullRequest) &&
      /^[a-f0-9]{40}$/.test(review.base) &&
      /^[a-f0-9]{40}$/.test(review.head) &&
      review.base !== review.head,
    'Expected distinct pull requests with pinned base and head commits',
  )
  seen.add(review.pullRequest)
  assert(
    [review.baselineMs, review.addonMs].every(
      ms => Number.isFinite(ms) && ms > 0,
    ),
    'Expected paired end-to-end review timings',
  )
  const ids = new Set<string>()
  assert(
    review.unmatchedAddonClaims === undefined ||
      Array.isArray(review.unmatchedAddonClaims),
    'Expected unmatched add-on claims to be an array',
  )
  for (const claim of review.unmatchedAddonClaims ?? []) {
    assert(
      typeof claim === 'string' && claim.trim() && !ids.has(claim),
      'Expected unmatched add-on claim IDs to be unique and disjoint from cases',
    )
    ids.add(claim)
  }
  assert(review.cases.length > 0, 'Expected independently qualified cases')
  for (const row of review.cases) {
    validateCase(row, ids)
  }
}

export function validateRolloutReviews(reviews: Review[]): void {
  const seen = new Set<string>()
  const ranges = new Set<string>()
  for (const review of reviews) {
    validateReview(review, seen)
    const range = `${review.base}:${review.head}`
    assert(!ranges.has(range), 'Expected distinct pinned pull request ranges')
    ranges.add(range)
  }
}

export function checkReviewAddonRollout(reviews: Review[]) {
  validateRolloutReviews(reviews)
  const totals = emptyTotals()
  for (const review of reviews) {
    totals.baselineMs += review.baselineMs
    totals.addonMs += review.addonMs
    totals.unmatchedClaims += review.unmatchedAddonClaims?.length ?? 0
    for (const row of review.cases) {
      addCaseTotals(totals, row)
    }
  }
  return {
    ...totals,
    passed:
      totals.clean > 0 &&
      totals.regressions > 0 &&
      totals.falseAlarms === 0 &&
      totals.unmatchedEmissions === 0 &&
      totals.lostFindings === 0 &&
      totals.unmatchedClaims === 0 &&
      totals.addonFindings > totals.baselineFindings &&
      totals.addonMs <= totals.baselineMs,
  }
}

export function addCaseTotals(
  totals: ReturnType<typeof emptyTotals>,
  row: Review['cases'][number],
) {
  const { expected, baseline, addon, firstFailureStage } = row
  const baselineFound = baseline.verdict === 'regression' && baseline.verified
  const addonFound = addon.verdict === 'regression' && addon.verified
  totals.addonUnknown += Number(addon.verdict === 'unknown')
  totals.baselineUnknown += Number(baseline.verdict === 'unknown')
  totals.unmatchedEmissions += Number(
    addon.verdict === 'regression' && !addon.verified,
  )
  if (expected === 'regression') {
    totals.regressions++
    totals.baselineFindings += Number(baselineFound)
    totals.addonFindings += Number(addonFound)
    totals.lostFindings += Number(baselineFound && !addonFound)
    if (!addonFound) {
      if (firstFailureStage) {
        totals.firstFailureStages[firstFailureStage]++
      } else {
        totals.unattributedMisses++
      }
    }
  } else {
    totals.clean++
    totals.falseAlarms += Number(addon.verdict === 'regression')
  }
}

export function emptyTotals() {
  return {
    regressions: 0,
    clean: 0,
    baselineFindings: 0,
    addonFindings: 0,
    falseAlarms: 0,
    unmatchedEmissions: 0,
    unmatchedClaims: 0,
    lostFindings: 0,
    unattributedMisses: 0,
    addonUnknown: 0,
    baselineUnknown: 0,
    firstFailureStages: {
      candidate: 0,
      ranking: 0,
      verdict: 0,
      verification: 0,
      publishing: 0,
    },
    baselineMs: 0,
    addonMs: 0,
  }
}

if (isMainModule(import.meta.url)) {
  await runMain(() => {
    const [file] = process.argv.slice(2)
    assert(
      file,
      'Usage: node scripts/check/review-addon-rollout.mts <paired-reviews.json>',
    )
    const result = checkReviewAddonRollout(
      JSON.parse(readFileSync(file, 'utf8')),
    )
    console.log(JSON.stringify(result, null, 2))
    if (!result.passed) {
      process.exitCode = 1
    }
  }, SCRIPT_META)
}
