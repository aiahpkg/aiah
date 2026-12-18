import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import {
  assertionKey,
  parseAssertionLocation,
} from '../pullfrog/check/precision.mts'
import { checkReviewAddonRollout } from './review-addon-rollout.mts'
import { readShadowTimings } from './shadow-timings.mts'

type Location = { path: string; test: string; line: number }
type Trace = {
  index: number
  id: string
  proposal: Location
  verification: {
    kind: 'regression' | 'clean' | 'unsupported'
    finding?: Location
  }
}
type LabelOutcome = {
  id: string
  expected: 'regression' | 'clean'
  replay: 'regression' | 'clean' | 'unsupported'
}
type PrecisionRange = {
  base: string
  head: string
  labels: Array<Location & { label: 'regression' | 'clean' }>
  labelOutcomes: LabelOutcome[]
  verifiedFindings?: Location[]
  comparison?: {
    traces: { unmodified: Trace[]; adapter: Trace[] }
    unlocatedClaims?: {
      unmodified?: Array<{ index: number; reason: string }>
      adapter?: Array<{ index: number; reason: string }>
    }
  }
}
type Timing = {
  pullRequest: string
  base: string
  head: string
  baselineMs: number
  addonMs: number
}

export function laneObservation(
  id: string,
  traces: Trace[],
  deterministicIds: Set<string> = new Set(),
) {
  const emitted = traces.filter(trace => trace.id === id)
  const verified =
    deterministicIds.has(id) ||
    emitted.some(trace => trace.verification.kind === 'regression')
  if (!emitted.length && !verified) {
    return { verdict: 'unknown' as const, verified: false }
  }
  return {
    verdict: 'regression' as const,
    verified,
  }
}

export function unmatchedClaims(traces: Trace[], qualifiedIds: Set<string>) {
  return traces.flatMap(trace =>
    qualifiedIds.has(trace.id) ? [] : [`${trace.id}#${trace.index}`],
  )
}

export function unmatchedBaselineRegressions(
  traces: Trace[],
  qualifiedIds: Set<string>,
) {
  return traces.flatMap(trace =>
    qualifiedIds.has(trace.id) || trace.verification.kind !== 'regression'
      ? []
      : [`${trace.id}#${trace.index}`],
  )
}

export function unmatchedDeterministicFindings(
  findings: Location[],
  qualifiedIds: Set<string>,
) {
  return findings.flatMap(finding => {
    const id = assertionKey(finding)
    return qualifiedIds.has(id) ? [] : [id]
  })
}

export function unlocatedAddonClaims(
  claims: Array<{ index: number; reason: string }>,
  pullRequest: string,
) {
  return claims.map(claim => ({
    pullRequest,
    id: `unlocated#${claim.index}:${claim.reason}`,
  }))
}

export function assertionAnchor(location: Location) {
  const parsed = parseAssertionLocation(location)
  return JSON.stringify([parsed.test, parsed.line])
}

// This diagnostic ledger accepts only replayed claims whose proposal and
// finding agree exactly. Keys group the same test line across causal paths.
export function exactVerifiedIds(traces: Trace[]) {
  return new Map(
    traces.flatMap(trace => {
      if (trace.verification.kind !== 'regression') {
        return []
      }
      try {
        const proposal = parseAssertionLocation(trace.proposal)
        const finding = trace.verification.finding
        if (
          !finding ||
          assertionKey(proposal) !== trace.id ||
          assertionKey(parseAssertionLocation(finding)) !== trace.id
        ) {
          return []
        }
        return [[assertionAnchor(proposal), trace.id] as const]
      } catch {
        return []
      }
    }),
  )
}

export function novelRegressionEvidence(
  range: PrecisionRange,
  traces: { unmodified: Trace[]; adapter: Trace[] },
) {
  const frozen = new Set(
    [...range.labels, ...(range.verifiedFindings ?? [])].flatMap(finding => {
      try {
        return [assertionAnchor(finding)]
      } catch {
        return []
      }
    }),
  )
  const baseline = exactVerifiedIds(traces.unmodified)
  const addon = exactVerifiedIds(traces.adapter)
  const anchors = [...new Set([...baseline.keys(), ...addon.keys()])].filter(
    anchor => !frozen.has(anchor),
  )
  const idFor = (anchor: string) => baseline.get(anchor) ?? addon.get(anchor)!
  return {
    baseline: anchors
      .filter(anchor => baseline.has(anchor) && !addon.has(anchor))
      .map(idFor),
    shared: anchors
      .filter(anchor => baseline.has(anchor) && addon.has(anchor))
      .map(idFor),
    addon: anchors
      .filter(anchor => addon.has(anchor) && !baseline.has(anchor))
      .map(idFor),
  }
}

export function hasUnlocatedClaimLedger(range: PrecisionRange) {
  const ledger = range.comparison?.unlocatedClaims
  return (
    ledger !== undefined &&
    Array.isArray(ledger.unmodified) &&
    Array.isArray(ledger.adapter)
  )
}

export function parseTimings(value: unknown) {
  assert(Array.isArray(value), 'Expected paired timing metadata')
  const records = new Map<string, Timing>()
  const pullRequests = new Set<string>()
  for (const timing of value as Timing[]) {
    assert(
      timing &&
        typeof timing.pullRequest === 'string' &&
        timing.pullRequest.trim() &&
        /^[a-f0-9]{40}$/i.test(timing.base) &&
        /^[a-f0-9]{40}$/i.test(timing.head) &&
        timing.base.toLowerCase() !== timing.head.toLowerCase() &&
        [timing.baselineMs, timing.addonMs].every(
          duration => Number.isFinite(duration) && duration > 0,
        ),
      'Expected a PR name, pinned commits, and positive paired timings',
    )
    assert(
      !pullRequests.has(timing.pullRequest),
      'Expected one timing record per pull request',
    )
    pullRequests.add(timing.pullRequest)
    const key = `${timing.base.toLowerCase()}:${timing.head.toLowerCase()}`
    assert(!records.has(key), 'Duplicate timing metadata for a PR range')
    records.set(key, timing)
  }
  return records
}

export function bridgeRange(range: PrecisionRange, timing: Timing) {
  assert(
    /^[a-f0-9]{40}$/i.test(range.base) && /^[a-f0-9]{40}$/i.test(range.head),
    'Expected pinned precision report ranges',
  )
  assert(
    Array.isArray(range.labels) && Array.isArray(range.labelOutcomes),
    'Expected precision labels and per-label replay outcomes',
  )
  const outcomes = new Map(range.labelOutcomes.map(row => [row.id, row]))
  const labels = range.labels.map(label => {
    const id = assertionKey(label)
    const outcome = outcomes.get(id)
    assert(
      outcome && outcome.expected === label.label,
      'Expected replay outcome for each precision label',
    )
    return { id, expected: label.label, replay: outcome.replay }
  })
  assert(
    outcomes.size === labels.length,
    'Expected exactly one replay outcome per precision label',
  )
  const traces = range.comparison?.traces
  const deterministicIds = new Set(
    (range.verifiedFindings ?? []).map(assertionKey),
  )
  const claimLedgerPresent = hasUnlocatedClaimLedger(range)
  assert(
    traces && Array.isArray(traces.unmodified) && Array.isArray(traces.adapter),
    'Expected traced unmodified and adapter proposal lanes',
  )
  const qualified = labels.filter(row => row.expected === row.replay)
  const excludedLabels = labels
    .filter(row => row.expected !== row.replay)
    .map(row => ({ pullRequest: timing.pullRequest, id: row.id }))
  if (!qualified.length) {
    return excludedRangeEvidence(
      range,
      timing,
      traces,
      excludedLabels,
      claimLedgerPresent,
    )
  }
  const qualifiedIds = new Set(qualified.map(row => row.id))
  return {
    excludedLabels,
    novelVerifiedRegressions: {
      pullRequest: timing.pullRequest,
      base: range.base.toLowerCase(),
      head: range.head.toLowerCase(),
      status: 'unconfirmed' as const,
      ...novelRegressionEvidence(range, traces),
    },
    review: {
      pullRequest: timing.pullRequest,
      base: range.base.toLowerCase(),
      head: range.head.toLowerCase(),
      baselineMs: timing.baselineMs,
      addonMs: timing.addonMs,
      unmatchedAddonClaims: unmatchedClaims(traces.adapter, qualifiedIds),
      unlocatedAddonClaims: unlocatedAddonClaims(
        range.comparison?.unlocatedClaims?.adapter ?? [],
        timing.pullRequest,
      ),
      missingUnlocatedClaimLedger: !claimLedgerPresent,
      unmatchedBaselineRegressions: unmatchedBaselineRegressions(
        traces.unmodified,
        qualifiedIds,
      ),
      unmatchedDeterministicFindings: unmatchedDeterministicFindings(
        range.verifiedFindings ?? [],
        qualifiedIds,
      ),
      cases: qualified.map(row => ({
        id: row.id,
        expected: row.expected,
        baseline: laneObservation(row.id, traces.unmodified, deterministicIds),
        addon: laneObservation(row.id, traces.adapter, deterministicIds),
      })),
    },
  }
}

export function excludedRangeEvidence(
  range: PrecisionRange,
  timing: Timing,
  traces: { unmodified: Trace[]; adapter: Trace[] },
  excludedLabels: Array<{ pullRequest: string; id: string }>,
  claimLedgerPresent: boolean,
) {
  const noQualifiedIds = new Set<string>()
  return {
    excludedLabels,
    novelVerifiedRegressions: {
      pullRequest: timing.pullRequest,
      base: range.base.toLowerCase(),
      head: range.head.toLowerCase(),
      status: 'unconfirmed' as const,
      ...novelRegressionEvidence(range, traces),
    },
    excludedRange: timing.pullRequest,
    excludedClaims: traces.adapter.map(trace => ({
      pullRequest: timing.pullRequest,
      id: `${trace.id}#${trace.index}`,
    })),
    excludedBaselineRegressions: unmatchedBaselineRegressions(
      traces.unmodified,
      noQualifiedIds,
    ).map(id => ({ pullRequest: timing.pullRequest, id })),
    excludedDeterministicFindings: unmatchedDeterministicFindings(
      range.verifiedFindings ?? [],
      noQualifiedIds,
    ).map(id => ({ pullRequest: timing.pullRequest, id })),
    excludedUnlocatedAddonClaims: unlocatedAddonClaims(
      range.comparison?.unlocatedClaims?.adapter ?? [],
      timing.pullRequest,
    ),
    missingUnlocatedClaimLedger: !claimLedgerPresent,
  }
}

export function bridgePrecisionRollout(
  reportValue: unknown,
  timingValue: unknown,
) {
  const report = reportValue as { ranges?: PrecisionRange[] } | null
  assert(Array.isArray(report?.ranges), 'Expected precision report ranges')
  const timingByRange = parseTimings(timingValue)
  const usedTimings = new Set<string>()
  const accumulated = emptyBridgeResult()
  const seenRanges = new Set<string>()
  for (const range of report.ranges) {
    const key = `${range.base.toLowerCase()}:${range.head.toLowerCase()}`
    assert(!seenRanges.has(key), 'Duplicate precision report range')
    seenRanges.add(key)
    const timing = timingByRange.get(key)
    assert(timing, `Missing timing metadata for ${range.base}:${range.head}`)
    usedTimings.add(key)
    const converted = bridgeRange(range, timing)
    accumulateBridgeRange(accumulated, converted, timing.pullRequest)
  }
  assert(
    usedTimings.size === timingByRange.size,
    'Timing metadata contains ranges absent from the precision report',
  )
  const result = checkReviewAddonRollout(accumulated.reviews)
  return {
    ...result,
    ...accumulated,
    passed: result.passed && noExcludedEvidence(accumulated),
  }
}

export function emptyBridgeResult() {
  return {
    reviews: [] as Parameters<typeof checkReviewAddonRollout>[0],
    excludedLabels: [] as Array<{ pullRequest: string; id: string }>,
    novelVerifiedRegressions: [] as Array<{
      pullRequest: string
      base: string
      head: string
      status: 'stable' | 'unconfirmed'
      baseline: string[]
      shared: string[]
      addon: string[]
    }>,
    excludedRanges: [] as string[],
    excludedClaims: [] as Array<{ pullRequest: string; id: string }>,
    excludedBaselineRegressions: [] as Array<{
      pullRequest: string
      id: string
    }>,
    excludedDeterministicFindings: [] as Array<{
      pullRequest: string
      id: string
    }>,
    excludedUnlocatedAddonClaims: [] as Array<{
      pullRequest: string
      id: string
    }>,
    missingUnlocatedClaimLedgers: [] as string[],
  }
}

export function accumulateBridgeRange(
  accumulated: ReturnType<typeof emptyBridgeResult>,
  converted: ReturnType<typeof bridgeRange>,
  pullRequest: string,
) {
  accumulated.excludedLabels.push(...converted.excludedLabels)
  accumulated.novelVerifiedRegressions.push(converted.novelVerifiedRegressions)
  if ('review' in converted) {
    accumulated.reviews.push(converted.review)
    accumulated.excludedUnlocatedAddonClaims.push(
      ...converted.review.unlocatedAddonClaims,
    )
    accumulated.excludedBaselineRegressions.push(
      ...converted.review.unmatchedBaselineRegressions.map(id => ({
        pullRequest,
        id,
      })),
    )
    accumulated.excludedDeterministicFindings.push(
      ...converted.review.unmatchedDeterministicFindings.map(id => ({
        pullRequest,
        id,
      })),
    )
    if (converted.review.missingUnlocatedClaimLedger) {
      accumulated.missingUnlocatedClaimLedgers.push(pullRequest)
    }
  }
  if ('excludedRange' in converted) {
    accumulated.excludedRanges.push(pullRequest)
  }
  if ('excludedClaims' in converted) {
    accumulated.excludedClaims.push(...converted.excludedClaims)
  }
  if ('excludedBaselineRegressions' in converted) {
    accumulated.excludedBaselineRegressions.push(
      ...converted.excludedBaselineRegressions,
    )
  }
  if ('excludedDeterministicFindings' in converted) {
    accumulated.excludedDeterministicFindings.push(
      ...converted.excludedDeterministicFindings,
    )
  }
  if ('excludedUnlocatedAddonClaims' in converted) {
    accumulated.excludedUnlocatedAddonClaims.push(
      ...converted.excludedUnlocatedAddonClaims,
    )
  }
  if (
    'missingUnlocatedClaimLedger' in converted &&
    converted.missingUnlocatedClaimLedger
  ) {
    accumulated.missingUnlocatedClaimLedgers.push(pullRequest)
  }
}

export function noExcludedEvidence(
  accumulated: ReturnType<typeof emptyBridgeResult>,
) {
  return (
    accumulated.excludedLabels.length === 0 &&
    accumulated.excludedRanges.length === 0 &&
    accumulated.excludedClaims.length === 0 &&
    accumulated.excludedBaselineRegressions.length === 0 &&
    accumulated.excludedDeterministicFindings.length === 0 &&
    accumulated.excludedUnlocatedAddonClaims.length === 0 &&
    accumulated.missingUnlocatedClaimLedgers.length === 0
  )
}

export function scoreShadowRollout(report: unknown) {
  const evidence = (report as { timingEvidence?: unknown } | null)
    ?.timingEvidence
  const { timings, unstableRanges, abSavingsMs, baSavingsMs } =
    readShadowTimings(evidence)
  const result = bridgePrecisionRollout(report, timings)
  const stableRanges = new Set(
    timings
      .map(({ base, head }) => `${base.toLowerCase()}:${head.toLowerCase()}`)
      .filter(key => !unstableRanges.includes(key)),
  )
  for (const novelRegression of result.novelVerifiedRegressions) {
    if (stableRanges.has(`${novelRegression.base}:${novelRegression.head}`)) {
      novelRegression.status = 'stable'
    }
  }
  return {
    ...result,
    timingScope: 'local-whole-pr-shadow',
    unstableRanges,
    abSavingsMs,
    baSavingsMs,
    passed:
      result.passed &&
      unstableRanges.length === 0 &&
      abSavingsMs >= 0 &&
      baSavingsMs >= 0,
  }
}

export async function main(args: readonly string[]) {
  const { positionals } = parseArgs({ args: [...args], allowPositionals: true })
  const [reportPath, timingPath] = positionals
  assert(
    (positionals.length === 1 || positionals.length === 2) && reportPath,
    'Usage: node scripts/check/precision-rollout.mts PRECISION.json [TIMINGS.json]',
  )
  const report = JSON.parse(await readFile(reportPath, 'utf8'))
  const result = timingPath
    ? {
        ...bridgePrecisionRollout(
          report,
          JSON.parse(await readFile(timingPath, 'utf8')),
        ),
        timingScope: 'external-unattested',
      }
    : scoreShadowRollout(report)
  console.log(JSON.stringify(result, null, 2))
  return result.passed ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(process.argv.slice(2)), {
    describe:
      'Join verified precision traces with paired PR timings for rollout checks.',
    help: 'Usage: node scripts/check/precision-rollout.mts PRECISION.json [TIMINGS.json]',
    mutates: false,
  })
}
