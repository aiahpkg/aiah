import { readFile } from 'node:fs/promises'
import process from 'node:process'
import { createHash } from 'node:crypto'
import { performance } from 'node:perf_hooks'
import { parseArgs } from 'node:util'

import { extractJsonFence } from '../../../src/json/index.mts'
import { isMainModule, runMain } from '../../_shared/cli.mts'
import { FOCUSED_REVIEW_TARGET_MS } from '../../smolmaxxing/context.mts'
import { focusedContextTokens, REVIEW_OUTPUT_TOKENS } from '../context.mts'
import {
  completionUrl,
  collectVerifiedFindings,
  readChanges,
  orderModelHunks,
  requestReviewCompletion,
  reviewMessages,
  prepareShadowHunks,
  shadowInspectionHunks,
} from '../review.mts'
import { MAX_MODEL_REQUEST_HUNKS } from '../review/priority.mts'
import { countPromptTokens } from '../review/tokenizer.mts'
import {
  measurePrecision,
  parseAssertionLocation,
  parseReviewRanges,
  traceProposedAssertions,
} from './precision.mts'

const locatorInstruction =
  'For a suspected regression, also include "assertion":{"test":"repository-relative committed test path","line":1} when you can identify the unchanged assertion that proves the regression. Use its exact line number. Omit the field when unsure.'

/**
 * Run four isolated lane measurements in serial AB/BA order.
 */
export async function runSerialABBA<T>(
  runLane: (lane: 'unmodified' | 'adapter') => Promise<T>,
  now: () => number = () => performance.now(),
) {
  const runs = []
  for (const lane of [
    'unmodified',
    'adapter',
    'adapter',
    'unmodified',
  ] as const) {
    const start = now()
    const result = await runLane(lane)
    const elapsedMs = now() - start
    const identity = createHash('sha256')
      .update(JSON.stringify(identityResult(result)))
      .digest('hex')
    runs.push({ lane, elapsedMs, identity, result })
  }
  return runs
}

export function identityResult(result: unknown) {
  if (
    !result ||
    typeof result !== 'object' ||
    Array.isArray(result) ||
    !Array.isArray((result as { responseLedger?: unknown }).responseLedger)
  ) {
    return result
  }
  const row = result as {
    responseLedger: Array<Record<string, unknown>>
    [key: string]: unknown
  }
  return {
    ...row,
    responseLedger: row.responseLedger.map(
      ({ rawResponse: _raw, ...entry }) => entry,
    ),
  }
}

export async function inspectLane(
  endpoint: URL,
  prompts: Array<{
    path: string
    line?: number
    side?: 'base' | 'head'
    messages: ReturnType<typeof reviewMessages>
  }>,
  window: number,
  signal = AbortSignal.timeout(FOCUSED_REVIEW_TARGET_MS),
  lane?: 'unmodified' | 'adapter',
) {
  const proposals = []
  const unlocatedClaims = []
  const responseLedger = []
  const url = new URL('/v1', endpoint).href
  for (const { path, line, side, messages } of prompts) {
    const tokens = await countPromptTokens(url, messages, signal)
    if (tokens + REVIEW_OUTPUT_TOKENS > window) {
      throw new Error(
        `The assertion prompt exceeds the shared context limit for ${path}`,
      )
    }
    const answer = await requestReviewCompletion(messages, endpoint, signal)
    if (lane && line !== undefined && side !== undefined) {
      responseLedger.push(
        parseTimedResponseLedger(path, line, side, lane, answer),
      )
    }
    const parsed = parseAssertionResponse(path, answer)
    if (parsed.proposal) {
      proposals.push(parsed.proposal)
    }
    if (parsed.unlocatedClaim) {
      unlocatedClaims.push({
        index: unlocatedClaims.length,
        reason: parsed.unlocatedClaim,
      })
    }
  }
  return {
    proposals,
    unlocatedClaims,
    ...(lane && { responseLedger }),
  }
}

function decodeReviewResponse(rawResponse: string) {
  try {
    const value = JSON.parse(extractJsonFence(rawResponse) ?? rawResponse)
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      return value as Record<string, unknown>
    }
  } catch {
    // Preserve malformed model text while marking its verdict unknown.
  }
  return undefined
}

function parseLedgerLocator(
  path: string,
  decoded: Record<string, unknown> | undefined,
) {
  if (decoded?.verdict !== 'regression') {
    return undefined
  }
  try {
    return parseAssertionLocation({
      path,
      test: (decoded.assertion as { test?: unknown } | undefined)?.test,
      line: (decoded.assertion as { line?: unknown } | undefined)?.line,
    })
  } catch {
    return undefined
  }
}

export function parseTimedResponseLedger(
  path: string,
  line: number,
  side: 'base' | 'head',
  lane: 'unmodified' | 'adapter',
  rawResponse: string,
) {
  const decoded = decodeReviewResponse(rawResponse)
  const reported = decoded?.verdict
  const verdict =
    reported === 'regression' ||
    reported === 'clean' ||
    reported === 'no finding'
      ? reported
      : 'unknown'
  const locator = parseLedgerLocator(path, decoded)
  return {
    lane,
    sourceUnit: { path, line, side },
    rawResponse,
    parsed: {
      verdict,
      ...(locator && { locator }),
      ...(verdict === 'regression' &&
        !locator && {
          locatorStatus: 'missing-or-invalid' as const,
        }),
    },
  }
}

export function parseAssertionProposal(path: string, answer: string) {
  return parseAssertionResponse(path, answer).proposal
}

export function parseAssertionResponse(path: string, answer: string) {
  try {
    const result = JSON.parse(extractJsonFence(answer) ?? answer)
    if (result?.verdict === 'regression') {
      try {
        return {
          proposal: parseAssertionLocation({
            path,
            test: result.assertion?.test,
            line: result.assertion?.line,
          }),
        }
      } catch {
        return { unlocatedClaim: 'missing-or-invalid-assertion-locator' }
      }
    }
  } catch {
    // Malformed responses cannot establish an explicit verdict.
  }
  return {}
}

export async function compareModels(
  cwd: string,
  corpus: unknown,
  unmodifiedUrl: string,
  adapterUrl: string,
  onlyLane?: 'unmodified' | 'adapter',
) {
  const unmodified = completionUrl(unmodifiedUrl)
  const adapter = completionUrl(adapterUrl)
  if (unmodified.href === adapter.href) {
    throw new Error('Supply separate unmodified and adapter endpoints')
  }
  const window = focusedContextTokens()
  const reviewed = []
  const shadow = []
  for (const { base, head, labels } of parseReviewRanges(corpus)) {
    const changes = await readChanges(cwd, { base, head, verifyOnly: true })
    const { original, excerpts, gaps } = await prepareShadowHunks(
      changes.verificationUnits,
      window,
      unmodifiedUrl,
      AbortSignal.timeout(FOCUSED_REVIEW_TARGET_MS),
    )
    const units = shadowInspectionHunks(original, excerpts)
    shadow.push({
      base: changes.base,
      head,
      eligibleOriginal: original.length,
      eligibleExcerpts: excerpts.length,
      reviewed: units.map(({ path, line, side, excerpt }) => ({
        path,
        line,
        side,
        excerpt,
      })),
      gaps: [...changes.gaps, ...gaps],
    })
    const prompts = units.map(unit => {
      const messages = reviewMessages(unit, '')
      messages[0]!.content += '\n' + locatorInstruction
      return { path: unit.path, messages }
    })
    const endpoints = onlyLane
      ? [onlyLane === 'unmodified' ? unmodified : adapter]
      : [unmodified, adapter]
    const completed = await Promise.all(
      endpoints.map(endpoint => inspectLane(endpoint, prompts, window)),
    )
    const lanes = onlyLane
      ? onlyLane === 'unmodified'
        ? [completed[0]!, { proposals: [], unlocatedClaims: [] }]
        : [{ proposals: [], unlocatedClaims: [] }, completed[0]!]
      : completed
    const unmodifiedLane = lanes[0]!
    const adapterLane = lanes[1]!
    reviewed.push({
      base,
      head,
      labels,
      proposals: {
        unmodified: unmodifiedLane.proposals,
        adapter: adapterLane.proposals,
      },
      unlocatedClaims: {
        unmodified: unmodifiedLane.unlocatedClaims,
        adapter: adapterLane.unlocatedClaims,
      },
    })
  }
  return { ...(await measurePrecision(cwd, reviewed)), shadow }
}

// eslint-disable-next-line complexity
export async function main(args: readonly string[]) {
  const { positionals, values } = parseArgs({
    args: [...args],
    allowPositionals: true,
    options: {
      repo: { type: 'string' },
      'unmodified-url': { type: 'string' },
      'adapter-url': { type: 'string' },
      'timed-shadow': { type: 'boolean', default: false },
    },
  })
  const [corpus] = positionals
  const { repo, 'unmodified-url': unmodified, 'adapter-url': adapter } = values
  const timedShadow = values['timed-shadow']
  if (
    positionals.length !== 1 ||
    !corpus ||
    !unmodified ||
    (!timedShadow && !adapter) ||
    (timedShadow && !adapter)
  ) {
    throw new Error(
      'Provide a corpus, the baseline model URL, and the required comparison URL',
    )
  }
  const cwd = repo ?? process.cwd()
  const input = JSON.parse(await readFile(corpus, 'utf8'))
  let report
  let timingStable = true
  if (values['timed-shadow']) {
    const unmodifiedEndpoint = completionUrl(unmodified)
    const adapterEndpoint = adapter
      ? completionUrl(adapter)
      : unmodifiedEndpoint
    if (adapter && unmodifiedEndpoint.href === adapterEndpoint.href) {
      throw new Error('Supply separate unmodified and adapter endpoints')
    }
    const ranges = []
    const measuredRanges = []
    const shadowRows = []
    for (const range of parseReviewRanges(input)) {
      const runs = await runSerialABBA(async lane => {
        const signal = AbortSignal.timeout(FOCUSED_REVIEW_TARGET_MS)
        const laneUrl =
          lane === 'unmodified' ? unmodifiedEndpoint : adapterEndpoint
        const changes = await readChanges(cwd, {
          base: range.base,
          head: range.head,
          verifyOnly: true,
          tokenizerBase: new URL('/v1', unmodifiedEndpoint).href,
          signal,
        })
        const orderedUnits = orderModelHunks(changes.verificationUnits)
        const { original, excerpts, gaps } = await prepareShadowHunks(
          orderedUnits.slice(0, MAX_MODEL_REQUEST_HUNKS),
          focusedContextTokens(),
          new URL('/v1', laneUrl).href,
          signal,
        )
        const shadow = shadowInspectionHunks(original, excerpts)
        const prompts = shadow.map(unit => {
          const messages = reviewMessages(unit, '')
          messages[0]!.content += '\n' + locatorInstruction
          return { path: unit.path, line: unit.line, side: unit.side, messages }
        })
        const reviewed = await inspectLane(
          laneUrl,
          prompts,
          focusedContextTokens(),
          signal,
          lane,
        )
        const baseline = collectVerifiedFindings(cwd, changes)
        const traces = traceProposedAssertions(
          cwd,
          changes,
          [],
          reviewed.proposals,
        )
        return {
          base: changes.base,
          head: range.head,
          proposals: reviewed.proposals,
          unlocatedClaims: reviewed.unlocatedClaims,
          traces,
          responseLedger: reviewed.responseLedger ?? [],
          baseline: baseline.findings,
          eligibleOriginal: original.length,
          eligibleExcerpts: excerpts.length,
          shadow,
          gaps: [...changes.gaps, ...gaps],
        }
      })
      const first = runs.find(row => row.lane === 'unmodified')!.result
      const second = runs.find(row => row.lane === 'adapter')!.result
      shadowRows.push({
        base: first.base,
        head: range.head,
        eligibleOriginal: first.eligibleOriginal,
        eligibleExcerpts: first.eligibleExcerpts,
        reviewed: first.shadow.map(({ path, line, side, excerpt }) => ({
          path,
          line,
          side,
          excerpt,
        })),
        gaps: first.gaps,
      })
      measuredRanges.push({
        base: first.base,
        head: range.head,
        labels: range.labels,
        proposals: { unmodified: first.proposals, adapter: second.proposals },
        unlocatedClaims: {
          unmodified: first.unlocatedClaims,
          adapter: second.unlocatedClaims,
        },
      })
      ranges.push({
        base: first.base,
        head: range.head,
        runs: runs.map(({ lane, elapsedMs, identity, result }) => ({
          lane,
          elapsedMs,
          identity,
          responseLedger: result.responseLedger,
        })),
      })
      for (const lane of ['unmodified', 'adapter'] as const) {
        const identities = runs
          .filter(row => row.lane === lane)
          .map(row => row.identity)
        timingStable &&= identities.every(
          identity => identity === identities[0],
        )
      }
    }
    report = {
      ...(await measurePrecision(cwd, measuredRanges)),
      shadow: shadowRows,
      timingEvidence: {
        scope: 'local-whole-pr-shadow',
        production: false,
        protocol: 'serial-abba',
        ranges,
      },
    }
  } else {
    report = await compareModels(cwd, input, unmodified, adapter!)
  }
  console.log(JSON.stringify(report))
  return report.adapterGate?.passed && timingStable ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(process.argv.slice(2)), {
    describe: 'Compare independently verified local model variants.',
    help: 'Usage: node scripts/pullfrog/check/adapter.mts CORPUS.json --unmodified-url URL --adapter-url URL [--repo DIR] [--timed-shadow]',
    mutates: false,
  })
}
