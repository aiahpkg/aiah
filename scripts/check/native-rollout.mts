import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import { checkReviewAddonRollout } from './review-addon-rollout.mts'

type NativeOutcome = 'pass' | 'regression' | 'inconclusive'
type NativeReplay = {
  advisory: true
  image: string
  probeSha256: string
  nodeTest: { name: string; path: string }
  unchangedTest: { path: string; baseBlob: string; headBlob: string }
  before: { sha: string; outcome: NativeOutcome; status: number | null }
  after: { sha: string; outcome: NativeOutcome; status: number | null }
  transition: string
  reproduced: boolean
}
type Replay = { id: string; report: NativeReplay }
type NativeReview = {
  pullRequest: string
  base: string
  head: string
  baselineMs: number
  addonMs: number
  baselineSelection: string[]
  addonSelection: string[]
  replays: Replay[]
}
const commitId = /^(?:[a-f0-9]{40}|[a-f0-9]{64})$/i
const blobId = /^(?:[a-f0-9]{40}|[a-f0-9]{64})$/i
const imageId = /^sha256:[a-f0-9]{64}$/

export function validateSelection(selection: unknown, name: string) {
  assert(Array.isArray(selection), `Expected ${name} to be an array`)
  const seen = new Set<string>()
  for (const id of selection) {
    assert(
      typeof id === 'string' && id.trim() && !seen.has(id),
      `Expected unique non-empty IDs in ${name}`,
    )
    seen.add(id)
  }
  return seen
}

export function validateNativeReview(
  review: NativeReview,
  seenPullRequests: Set<string>,
  seenRanges: Set<string>,
) {
  validateReviewRange(review, seenPullRequests, seenRanges)
  validateReviewTimings(review)
  const baseline = validateSelection(
    review.baselineSelection,
    'baselineSelection',
  )
  const addon = validateSelection(review.addonSelection, 'addonSelection')
  const ids = validateReplayList(review)
  return { baseline, addon, ids }
}

export function validateReviewRange(
  review: NativeReview,
  seenPullRequests: Set<string>,
  seenRanges: Set<string>,
) {
  assert(
    typeof review.pullRequest === 'string' &&
      review.pullRequest.trim() &&
      !seenPullRequests.has(review.pullRequest) &&
      commitId.test(review.base) &&
      commitId.test(review.head) &&
      review.base.toLowerCase() !== review.head.toLowerCase(),
    'Expected distinct PR ranges with pinned base and head commits',
  )
  seenPullRequests.add(review.pullRequest)
  const range = `${review.base.toLowerCase()}:${review.head.toLowerCase()}`
  assert(
    !seenRanges.has(range),
    'Expected one native record per pinned PR range',
  )
  seenRanges.add(range)
}

export function validateReviewTimings(review: NativeReview) {
  assert(
    [review.baselineMs, review.addonMs].every(
      value => Number.isFinite(value) && value > 0,
    ),
    'Expected paired full-review timings',
  )
}

export function validateReplayList(review: NativeReview) {
  assert(Array.isArray(review.replays) && review.replays.length > 0)
  const ids = new Set<string>()
  const replayIdentities = new Set<string>()
  const testIdentities = new Set<string>()
  let pinnedImage: string | undefined
  for (const replay of review.replays) {
    assert(
      replay &&
        typeof replay.id === 'string' &&
        replay.id.trim() &&
        !ids.has(replay.id),
      'Expected unique replay case IDs per PR',
    )
    ids.add(replay.id)
    const testIdentity = JSON.stringify([
      replay.report?.nodeTest?.path,
      replay.report?.nodeTest?.name,
    ])
    assert(
      !testIdentities.has(testIdentity),
      'Duplicate named test in one PR range',
    )
    testIdentities.add(testIdentity)
    if (pinnedImage === undefined) {
      pinnedImage = replay.report?.image
    } else {
      assert(
        replay.report?.image === pinnedImage,
        'Expected one pinned image per PR range',
      )
    }
    const identity = validateReplayReport(replay.report, review)
    assert(!replayIdentities.has(identity), 'Duplicate native replay identity')
    replayIdentities.add(identity)
  }
  return ids
}

export function validateReplayReport(
  report: NativeReplay,
  review: NativeReview,
) {
  validateReplayIdentity(report, review)
  const transition = qualifiedTransition(report)
  assert(
    report.transition === transition &&
      report.reproduced === (transition === 'regression'),
    'Native replay summary does not match its snapshot outcomes',
  )
  return JSON.stringify([
    review.base.toLowerCase(),
    review.head.toLowerCase(),
    report.image,
    report.probeSha256,
    report.nodeTest.path,
    report.nodeTest.name,
    report.unchangedTest.baseBlob,
  ])
}

export function validateReplayIdentity(
  report: NativeReplay,
  review: NativeReview,
) {
  validateReportEnvelope(report)
  validateTestBlobProvenance(report)
  validateReportRange(report, review)
}

export function validateReportEnvelope(report: NativeReplay) {
  assert(
    report?.advisory === true &&
      imageId.test(report.image) &&
      /^[a-f0-9]{64}$/i.test(report.probeSha256) &&
      typeof report.nodeTest?.name === 'string' &&
      report.nodeTest.name.trim() &&
      typeof report.nodeTest.path === 'string',
    'Expected a named Node test report with pinned image and probe identity',
  )
}

export function validateTestBlobProvenance(report: NativeReplay) {
  assert(
    report.nodeTest.path === report.unchangedTest?.path &&
      blobId.test(report.unchangedTest.baseBlob) &&
      report.unchangedTest.baseBlob === report.unchangedTest.headBlob,
    'Expected the named test path to have one regular unchanged blob ID',
  )
}

export function validateReportRange(
  report: NativeReplay,
  review: NativeReview,
) {
  assert(
    typeof report.before?.sha === 'string' &&
      report.before.sha.toLowerCase() === review.base.toLowerCase() &&
      typeof report.after?.sha === 'string' &&
      report.after.sha.toLowerCase() === review.head.toLowerCase(),
    'Native replay commits do not match the paired review range',
  )
}

export function qualifiedTransition(report: NativeReplay) {
  assert(
    report.before.outcome !== 'inconclusive' &&
      report.after.outcome !== 'inconclusive' &&
      report.before.status === statusFor(report.before.outcome) &&
      report.after.status === statusFor(report.after.outcome),
    'Cannot score an inconclusive native replay',
  )
  const transition =
    report.before.outcome === 'pass' && report.after.outcome === 'regression'
      ? 'regression'
      : report.before.outcome === 'pass' && report.after.outcome === 'pass'
        ? 'unchanged'
        : undefined
  assert(transition, 'Expected a regression or clean-control replay transition')
  return transition
}

export function statusFor(outcome: NativeOutcome) {
  return outcome === 'pass' ? 0 : outcome === 'regression' ? 10 : undefined
}

export function scoreNativeAddonSelections(value: unknown) {
  assert(
    value &&
      typeof value === 'object' &&
      Array.isArray((value as { reviews?: unknown }).reviews),
    'Expected native review records',
  )
  const reviews = (value as { reviews: NativeReview[] }).reviews
  const seenPullRequests = new Set<string>()
  const seenRanges = new Set<string>()
  const scoredReviews = []
  const perReview = []
  assert(reviews.length > 0, 'Expected at least one native review record')
  for (const review of reviews) {
    const { baseline, addon, ids } = validateNativeReview(
      review,
      seenPullRequests,
      seenRanges,
    )
    const unresolvedBaseline = [...baseline].filter(id => !ids.has(id))
    const unresolvedAddon = [...addon].filter(id => !ids.has(id))
    const cases = review.replays.map(({ id, report }) => {
      const expected: 'regression' | 'clean' =
        report.after.outcome === 'regression' ? 'regression' : 'clean'
      const selectedObservation = (selected: boolean) =>
        selected
          ? { verdict: expected, verified: true }
          : { verdict: 'unknown' as const, verified: false }
      return {
        id,
        expected,
        baseline: selectedObservation(baseline.has(id)),
        addon: selectedObservation(addon.has(id)),
      }
    })
    scoredReviews.push({
      pullRequest: review.pullRequest,
      base: review.base,
      head: review.head,
      baselineMs: review.baselineMs,
      addonMs: review.addonMs,
      unmatchedAddonClaims: unresolvedSelectionClaims(unresolvedAddon, ids),
      cases,
    })
    perReview.push({
      pullRequest: review.pullRequest,
      cases: cases.map(row => ({
        id: row.id,
        expected: row.expected,
        baselineSelected: baseline.has(row.id),
        addonSelected: addon.has(row.id),
      })),
      unresolvedBaselineSelections: unresolvedBaseline,
      unresolvedAddonSelections: unresolvedAddon,
    })
  }
  const metrics = checkReviewAddonRollout(scoredReviews)
  return {
    advisory: true,
    scope: 'named Node test selection evidence only',
    positiveCases: metrics.regressions,
    cleanControls: metrics.clean,
    baselineVerifiedRegressionSelections: metrics.baselineFindings,
    addonVerifiedRegressionSelections: metrics.addonFindings,
    baselinePositiveRecall:
      metrics.regressions > 0
        ? metrics.baselineFindings / metrics.regressions
        : null,
    addonPositiveRecall:
      metrics.regressions > 0
        ? metrics.addonFindings / metrics.regressions
        : null,
    baselineCleanControlSelections: scoredReviews.reduce(
      (count, review) =>
        count +
        review.cases.filter(
          row => row.expected === 'clean' && row.baseline.verified,
        ).length,
      0,
    ),
    addonCleanControlSelections: scoredReviews.reduce(
      (count, review) =>
        count +
        review.cases.filter(
          row => row.expected === 'clean' && row.addon.verified,
        ).length,
      0,
    ),
    unresolvedAddonSelectionCount: metrics.unmatchedClaims,
    fullReviewTimingsMs: {
      baseline: metrics.baselineMs,
      addon: metrics.addonMs,
    },
    reviews: perReview,
  }
}

export function unresolvedSelectionClaims(
  selection: string[],
  caseIds: Set<string>,
) {
  const used = new Set(caseIds)
  return selection.map(id => {
    let claim = `unreplayed:${id}`
    while (used.has(claim)) {
      claim = `unreplayed:${claim}`
    }
    used.add(claim)
    return claim
  })
}

export async function main(args: readonly string[]) {
  const { positionals } = parseArgs({ args: [...args], allowPositionals: true })
  const [file] = positionals
  assert(
    positionals.length === 1 && file,
    'Usage: node scripts/check/native-rollout.mts <native-review.json>',
  )
  const result = scoreNativeAddonSelections(
    JSON.parse(await readFile(file, 'utf8')),
  )
  console.log(JSON.stringify(result, null, 2))
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(process.argv.slice(2)), {
    describe: 'Score advisory native named-test selection evidence.',
    help: 'Usage: node scripts/check/native-rollout.mts <native-review.json>',
    mutates: false,
  })
}
