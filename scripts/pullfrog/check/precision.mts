import { readFile } from 'node:fs/promises'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../../_shared/cli.mts'
import { collectVerifiedFindings, readChanges } from '../review.mts'
import { testPath } from '../review/evidence.mts'
import { checkCommittedAssertion, regularBlobId } from '../review/finding.mts'

interface AssertionLocation {
  path: string
  test: string
  line: number
}

interface ReviewLabel extends AssertionLocation {
  label: 'regression' | 'clean'
}

interface ReviewRange {
  base: string
  head: string
  labels: ReviewLabel[]
  proposals?: {
    unmodified: AssertionLocation[]
    adapter: AssertionLocation[]
  }
  unlocatedClaims?: {
    unmodified: Array<{ index: number; reason: string }>
    adapter: Array<{ index: number; reason: string }>
  }
}

export function isAssertionPath(path: unknown): path is string {
  return (
    typeof path === 'string' &&
    path.length > 0 &&
    !path.includes('\0') &&
    Buffer.byteLength(path) <= 4096
  )
}

export function assertionKey({ path, test, line }: AssertionLocation): string {
  return JSON.stringify([path, test, line])
}

export function parseAssertionLocation(value: unknown): AssertionLocation {
  const row = value as Partial<AssertionLocation> | null
  if (
    !isAssertionPath(row?.path) ||
    !isAssertionPath(row.test) ||
    typeof row.line !== 'number' ||
    !Number.isSafeInteger(row.line) ||
    row.line < 1
  ) {
    throw new TypeError(
      'Each assertion needs a changed path, test path, and positive assertion line',
    )
  }
  return { path: row.path, test: row.test, line: row.line }
}

export function parseReviewLabel(value: unknown): ReviewLabel {
  const location = parseAssertionLocation(value)
  const { label } = value as Partial<ReviewLabel>
  if (label !== 'regression' && label !== 'clean') {
    throw new TypeError('Each label must be regression or clean')
  }
  return { ...location, label }
}

export function parseProposals(value: unknown): AssertionLocation[] {
  if (!Array.isArray(value) || value.length > 10) {
    throw new TypeError('Supply at most ten assertion proposals per lane')
  }
  return value.map(parseAssertionLocation)
}

export function parseReviewRanges(value: unknown): ReviewRange[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new TypeError('Supply at least one labeled PR range')
  }
  const ranges = new Set<string>()
  return value.map((raw: unknown) => {
    const range = raw as Partial<ReviewRange> | null
    if (
      typeof range?.base !== 'string' ||
      typeof range.head !== 'string' ||
      !Array.isArray(range.labels)
    ) {
      throw new TypeError(
        'Each PR range needs base and head commit SHAs and a labels array',
      )
    }
    const base = range.base.toLowerCase(),
      head = range.head.toLowerCase()
    const key = `${base}:${head}`
    if (ranges.has(key)) {
      throw new TypeError('Duplicate PR range')
    }
    ranges.add(key)
    const labels = range.labels.map(parseReviewLabel)
    if (new Set(labels.map(assertionKey)).size !== labels.length) {
      throw new TypeError('Duplicate assertion label in PR range')
    }
    const proposals =
      range.proposals === undefined
        ? undefined
        : {
            unmodified: parseProposals(range.proposals?.unmodified),
            adapter: parseProposals(range.proposals?.adapter),
          }
    const unlocatedClaims =
      range.unlocatedClaims === undefined
        ? undefined
        : {
            unmodified: parseUnlocatedClaims(range.unlocatedClaims?.unmodified),
            adapter: parseUnlocatedClaims(range.unlocatedClaims?.adapter),
          }
    return { base, head, labels, proposals, unlocatedClaims }
  })
}

export function parseUnlocatedClaims(value: unknown) {
  if (!Array.isArray(value)) {
    throw new TypeError('Supply unlocated regression claims per lane')
  }
  return value.map(raw => {
    const row = raw as { index?: unknown; reason?: unknown }
    if (
      !Number.isSafeInteger(row?.index) ||
      typeof row?.reason !== 'string' ||
      !row.reason
    ) {
      throw new TypeError('Each unlocated claim needs an index and reason')
    }
    return { index: row.index as number, reason: row.reason }
  })
}

export function scoreAssertions(
  labels: ReviewLabel[],
  findings: AssertionLocation[],
) {
  const reviewed = new Map(labels.map(row => [assertionKey(row), row.label]))
  const reported = new Map(
    findings.map(row => [
      assertionKey(row),
      { path: row.path, test: row.test, line: row.line },
    ]),
  )
  const knownRegressions = labels.filter(row => row.label === 'regression')
  return {
    confirmed: knownRegressions.filter(row => reported.has(assertionKey(row)))
      .length,
    falseAlarms: [...reported]
      .filter(([key]) => reviewed.get(key) === 'clean')
      .map(([, row]) => row),
    missed: knownRegressions.filter(row => !reported.has(assertionKey(row))),
    unreviewed: [...reported]
      .filter(([key]) => !reviewed.has(key))
      .map(([, row]) => row),
  }
}

export function describeMissedAssertions(
  cwd: string,
  missed: ReviewLabel[],
  changes: Awaited<ReturnType<typeof readChanges>>,
  unverified: ReturnType<typeof collectVerifiedFindings>['unverified'],
) {
  return missed.map(label => {
    const before = regularBlobId(cwd, changes.base, label.test, changes.read)
    const after = regularBlobId(cwd, changes.head, label.test, changes.read)
    const testSource =
      before === undefined || after === undefined
        ? 'unavailable'
        : before === after
          ? 'unchanged'
          : 'changed'
    const sourceHunks = changes.verificationUnits.filter(
      unit => unit.path === label.path,
    ).length
    const unsupported = unverified.filter(hunk => hunk.path === label.path)
    return {
      ...label,
      testSource,
      sourceHunks,
      replayedHunks: sourceHunks - unsupported.length,
      replayable:
        testSource === 'unchanged' &&
        sourceHunks > 0 &&
        replayLocatedAssertion(cwd, changes, label).kind === 'regression',
      sourceAbstentionReasons: [
        ...new Set(unsupported.flatMap(hunk => hunk.reasons)),
      ].toSorted(),
    }
  })
}

export function replayedCleanAssertions(
  cwd: string,
  labels: ReviewLabel[],
  changes: Awaited<ReturnType<typeof readChanges>>,
): number {
  return replayCleanAssertionOutcomes(cwd, labels, changes).filter(
    row => row.replay === 'clean',
  ).length
}

export function replayCleanAssertionOutcomes(
  cwd: string,
  labels: ReviewLabel[],
  changes: Awaited<ReturnType<typeof readChanges>>,
) {
  return labels
    .filter(label => label.label === 'clean')
    .map(label => ({
      id: assertionKey(label),
      replay: replayLocatedAssertion(cwd, changes, label, true).kind,
    }))
}

export function traceLabeledOutcomes(
  labels: ReviewLabel[],
  findings: ReturnType<typeof collectVerifiedFindings>['findings'],
  missed: ReturnType<typeof describeMissedAssertions>,
  cleanOutcomes: ReturnType<typeof replayCleanAssertionOutcomes>,
) {
  const verified = new Set(findings.map(assertionKey))
  const replayableMisses = new Set(
    missed.filter(row => row.replayable).map(assertionKey),
  )
  const cleanReplay = new Map(cleanOutcomes.map(row => [row.id, row.replay]))
  return labels.map(label => {
    const id = assertionKey(label)
    const replay =
      label.label === 'clean'
        ? (cleanReplay.get(id) ?? 'unsupported')
        : verified.has(id) || replayableMisses.has(id)
          ? 'regression'
          : 'unsupported'
    return { id, expected: label.label, replay }
  })
}

export function canReplayLocatedTest(
  cwd: string,
  changes: Awaited<ReturnType<typeof readChanges>>,
  proposal: AssertionLocation,
  allowAvaCleanAssertion = false,
) {
  const before = regularBlobId(cwd, changes.base, proposal.test, changes.read)
  const after = regularBlobId(cwd, changes.head, proposal.test, changes.read)
  // AVA replay can separately pair an unchanged assertion in test.js even
  // when another assertion changed. Model-nominated proof needs the same file.
  const avaCleanAssertion =
    allowAvaCleanAssertion &&
    proposal.path === 'index.js' &&
    proposal.test === 'test.js'
  return (
    testPath(proposal.test) &&
    before !== undefined &&
    after !== undefined &&
    (before === after || avaCleanAssertion)
  )
}

export function replayLocatedAssertion(
  cwd: string,
  changes: Awaited<ReturnType<typeof readChanges>>,
  proposal: AssertionLocation,
  allowAvaCleanAssertion = false,
) {
  if (!canReplayLocatedTest(cwd, changes, proposal, allowAvaCleanAssertion)) {
    return { kind: 'unsupported' } as const
  }
  let clean = false
  const assertion = { path: proposal.test, line: proposal.line }
  for (const unit of changes.verificationUnits) {
    if (unit.path !== proposal.path) {
      continue
    }
    const discovered = checkCommittedAssertion(
      cwd,
      changes.base,
      changes.head,
      unit,
      changes.read,
      assertion,
    )
    const result = discovered.supported
      ? discovered
      : checkCommittedAssertion(
          cwd,
          changes.base,
          changes.head,
          {
            ...unit,
            witnesses: [],
            evidence: {
              path: proposal.test,
              line: proposal.line,
              kind: 'test',
              text: '',
            },
          },
          changes.read,
          assertion,
        )
    if (result.finding) {
      return {
        kind: 'regression',
        finding: {
          path: unit.path,
          test: result.finding.test,
          line: result.finding.line,
        },
      } as const
    }
    clean ||= 'clean' in result && result.clean
  }
  return { kind: clean ? 'clean' : 'unsupported' } as const
}

export function replayProposedAssertions(
  cwd: string,
  changes: Awaited<ReturnType<typeof readChanges>>,
  proposals: readonly AssertionLocation[],
): AssertionLocation[] {
  return proposals.flatMap(proposal => {
    const replay = replayLocatedAssertion(cwd, changes, proposal)
    return replay.kind === 'regression' ? [replay.finding] : []
  })
}

export function traceProposedAssertions(
  cwd: string,
  changes: Awaited<ReturnType<typeof readChanges>>,
  labels: ReviewLabel[],
  proposals: readonly AssertionLocation[],
) {
  const reviewed = new Map(labels.map(label => [assertionKey(label), label]))
  return proposals.map((proposal, index) => {
    const replay = replayLocatedAssertion(cwd, changes, proposal)
    return {
      index,
      id: assertionKey(proposal),
      proposal,
      ...(reviewed.has(assertionKey(proposal))
        ? { expected: reviewed.get(assertionKey(proposal))!.label }
        : {}),
      verification: replay,
    }
  })
}

export function preservesProvenFindings(comparison: {
  unmodified: ReturnType<typeof scoreAssertions>
  adapter: ReturnType<typeof scoreAssertions>
  unlocatedClaims?: { adapter: unknown[] }
  traces?: {
    adapter: Array<{
      expected?: 'regression' | 'clean'
      verification: { kind: 'regression' | 'clean' | 'unsupported' }
    }>
  }
}): boolean {
  const baselineMisses = new Set(comparison.unmodified.missed.map(assertionKey))
  return (
    comparison.adapter.falseAlarms.length === 0 &&
    comparison.adapter.unreviewed.length === 0 &&
    (comparison.unlocatedClaims?.adapter.length ?? 0) === 0 &&
    (comparison.traces?.adapter.every(
      trace =>
        trace.expected === 'regression' &&
        trace.verification.kind === 'regression',
    ) ??
      true) &&
    comparison.adapter.missed.every(row =>
      baselineMisses.has(assertionKey(row)),
    )
  )
}

export function compareProposals(
  cwd: string,
  changes: Awaited<ReturnType<typeof readChanges>>,
  labels: ReviewLabel[],
  baseline: AssertionLocation[],
  proposals: NonNullable<ReviewRange['proposals']>,
  unlocatedClaims?: ReviewRange['unlocatedClaims'],
) {
  const traces = {
    unmodified: traceProposedAssertions(
      cwd,
      changes,
      labels,
      proposals.unmodified,
    ),
    adapter: traceProposedAssertions(cwd, changes, labels, proposals.adapter),
  }
  const score = (proposalTraces: ReturnType<typeof traceProposedAssertions>) =>
    scoreAssertions(labels, [
      ...baseline,
      ...proposalTraces.flatMap(trace =>
        trace.verification.kind === 'regression'
          ? [trace.verification.finding]
          : [],
      ),
    ])
  return {
    unmodified: score(traces.unmodified),
    adapter: score(traces.adapter),
    traces,
    ...(unlocatedClaims && { unlocatedClaims }),
  }
}

export async function measurePrecision(cwd: string, corpus: unknown) {
  const results = []
  let confirmed = 0,
    falseAlarms = 0,
    missed = 0,
    unreviewed = 0,
    cleanLabels = 0,
    replayedCleanLabels = 0
  const ranges = parseReviewRanges(corpus)
  const compareAdapter = ranges.some(range => range.proposals !== undefined)
  if (compareAdapter && ranges.some(range => range.proposals === undefined)) {
    throw new TypeError('Supply both proposal lanes for every compared PR')
  }
  let adapterGain = 0
  let adapterSafe = true
  for (const { base, head, labels, proposals, unlocatedClaims } of ranges) {
    const changes = await readChanges(cwd, { base, head, verifyOnly: true })
    const review = collectVerifiedFindings(cwd, changes)
    const result = scoreAssertions(labels, review.findings)
    confirmed += result.confirmed
    falseAlarms += result.falseAlarms.length
    missed += result.missed.length
    unreviewed += result.unreviewed.length
    cleanLabels += labels.filter(row => row.label === 'clean').length
    const cleanOutcomes = replayCleanAssertionOutcomes(cwd, labels, changes)
    const replayedClean = cleanOutcomes.filter(
      row => row.replay === 'clean',
    ).length
    replayedCleanLabels += replayedClean
    let comparison: ReturnType<typeof compareProposals> | undefined
    if (proposals) {
      comparison = compareProposals(
        cwd,
        changes,
        labels,
        review.findings,
        proposals,
        unlocatedClaims,
      )
      adapterGain +=
        comparison.adapter.confirmed - comparison.unmodified.confirmed
      adapterSafe &&= preservesProvenFindings(comparison)
    }
    const missedAssertions = describeMissedAssertions(
      cwd,
      result.missed,
      changes,
      review.unverified,
    )
    results.push({
      base: changes.base,
      head,
      labels,
      labelOutcomes: traceLabeledOutcomes(
        labels,
        review.findings,
        missedAssertions,
        cleanOutcomes,
      ),
      verifiedFindings: review.findings,
      ...result,
      replayedCleanLabels: replayedClean,
      missed: missedAssertions,
      unsupportedHunks: review.unverified.length,
      gaps: changes.gaps,
      comparison,
    })
  }
  return {
    confirmed,
    falseAlarms,
    missed,
    unreviewed,
    cleanLabels,
    replayedCleanLabels,
    precision:
      confirmed + falseAlarms ? confirmed / (confirmed + falseAlarms) : null,
    recall: confirmed + missed ? confirmed / (confirmed + missed) : null,
    gatePassed:
      confirmed > 0 &&
      replayedCleanLabels > 0 &&
      falseAlarms === 0 &&
      unreviewed === 0,
    ...(compareAdapter && {
      adapterGate: {
        gain: adapterGain,
        passed: adapterSafe && adapterGain > 0 && replayedCleanLabels > 0,
      },
    }),
    replayableBaselineMisses: results.reduce(
      (sum, range) =>
        sum + range.missed.filter(label => label.replayable).length,
      0,
    ),
    ranges: results,
  }
}

export async function main(args: readonly string[]): Promise<number> {
  const { positionals, values } = parseArgs({
    args: [...args],
    allowPositionals: true,
    options: { repo: { type: 'string' } },
  })
  const [path] = positionals
  if (positionals.length !== 1 || !path) {
    throw new TypeError('Provide the path to a reviewed PR corpus')
  }
  const report = await measurePrecision(
    values.repo ?? process.cwd(),
    JSON.parse(await readFile(path, 'utf8')),
  )
  console.log(JSON.stringify(report))
  return (report.adapterGate?.passed ?? report.gatePassed) ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(process.argv.slice(2)), {
    describe:
      'Measure the precision of publishable Aiah findings against reviewed PRs.',
    help: 'Usage: node scripts/pullfrog/check/precision.mts CORPUS.json [--repo DIR]',
    mutates: false,
  })
}
