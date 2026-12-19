import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'
import { checkPinCoupling } from '../../check/codify.mts'
import { REPO_ROOT } from '../../paths/root.mts'

/**
 * Ceiling from agents/benchmarking.md: fail any > 3% regression.
 */
export const DEFAULT_MAX_REGRESSION_PCT = 3

const GUEST_PIN_6_FIELD_RE =
  /ghcr\.io\/[a-z0-9._/-]+@sha256:[0-9a-f]{64}(?:\s+[0-9a-f]{64}){5}/

export interface MetalCiDeps {
  readonly runCmd?: (
    cmd: string,
    args: readonly string[],
    cwd: string,
  ) => string
}

export interface MetalPublishResult {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly workflow: string
  readonly ref: string
  readonly runId?: number | undefined
  readonly guestPin?: string | undefined
  readonly pinCouplingOk?: boolean | undefined
  readonly errors: readonly string[]
}

export interface MetalBenchMetrics {
  readonly runId: string
  readonly isa: string
  readonly cloud?: string | undefined
  readonly quantProfile?: string | undefined
  readonly prefillTokS?: number | undefined
  readonly decodeTokS?: number | undefined
  readonly overallTokS?: number | undefined
  readonly ttftMs?: number | undefined
  readonly bootMs?: number | undefined
  readonly totalMs?: number | undefined
}

export interface MetalAbDelta {
  readonly metric: string
  readonly base: number
  readonly head: number
  readonly deltaPct: number
  readonly regressed: boolean
}

export const DEFAULT_METAL_AB_LEDGER_PATH = '.cache/aiah/metal-ab-ledger.json'

export interface MetalAbLedgerEntry {
  readonly sha: string
  readonly treeSha: string
  readonly runId: string
  readonly isa: string
  readonly quantProfile?: string | undefined
  readonly metrics: MetalBenchMetrics
  readonly ok: boolean
  readonly recordedAt: string
}

export interface MetalAbLedger {
  readonly schemaVersion: 1
  readonly entries: readonly MetalAbLedgerEntry[]
}

export interface MetalAbResult {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly maxRegressionPct: number
  readonly samples?: number | undefined
  readonly ledgerPath?: string | undefined
  readonly ledgerHit?: boolean | undefined
  readonly skippedRetest?: boolean | undefined
  readonly headSamples?: readonly MetalBenchMetrics[] | undefined
  readonly base: MetalBenchMetrics
  readonly head: MetalBenchMetrics
  readonly deltas: readonly MetalAbDelta[]
  readonly errors: readonly string[]
}

const WATCH_CMD_TIMEOUT_MS = 35 * 60 * 1000
const SHORT_CMD_TIMEOUT_MS = 180_000

function defaultRunCmd(
  cmd: string,
  args: readonly string[],
  cwd: string,
): string {
  const isWatch = cmd === 'gh' && args[0] === 'run' && args[1] === 'watch'
  return execFileSync(cmd, [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: isWatch ? WATCH_CMD_TIMEOUT_MS : SHORT_CMD_TIMEOUT_MS,
  }).trim()
}

export function extractGuestPinFromLogs(logText: string): string | undefined {
  const matches = logText.match(new RegExp(GUEST_PIN_6_FIELD_RE.source, 'g'))
  return matches && matches.length > 0
    ? matches[matches.length - 1]!.trim()
    : undefined
}

interface RawMetalGenLine {
  isa?: unknown
  decode_tok_s?: unknown
  first_token_ms?: unknown
  total_ms?: unknown
  output_tokens?: unknown
  input_tokens?: unknown
}

function positiveNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
    ? value
    : undefined
}

function round2(value: number): number {
  return Math.round(value * 100) / 100
}

function parseSingleMetalGenLine(rawLine: string): RawMetalGenLine | undefined {
  const markerIdx = rawLine.indexOf('metal-generation ')
  if (markerIdx < 0) {
    return undefined
  }
  try {
    return JSON.parse(
      rawLine.slice(markerIdx + 'metal-generation '.length).trim(),
    ) as RawMetalGenLine
  } catch {
    return undefined
  }
}

function parseMetalGenerationRecords(logText: string): {
  isa?: string
  decodeTokS?: number
  overallTokS?: number
  ttftMs?: number
  totalMs?: number
} {
  let isa: string | undefined
  let decodeSum = 0
  let decodeCount = 0
  let totalOutputTokens = 0
  let totalMsSum = 0
  let ttftSum = 0
  let ttftCount = 0

  for (const rawLine of logText.split(/\r?\n/)) {
    const rec = parseSingleMetalGenLine(rawLine)
    if (!rec) {
      continue
    }
    if (typeof rec.isa === 'string' && rec.isa.trim()) {
      isa = rec.isa.trim()
    }
    const dec = positiveNumber(rec.decode_tok_s)
    if (dec !== undefined) {
      decodeSum += dec
      decodeCount += 1
    }
    const ms = positiveNumber(rec.total_ms)
    if (ms !== undefined) {
      totalMsSum += ms
      totalOutputTokens += positiveNumber(rec.output_tokens) ?? 0
    }
    const ttft = positiveNumber(rec.first_token_ms)
    if (ttft !== undefined) {
      ttftSum += ttft
      ttftCount += 1
    }
  }

  return {
    ...(isa ? { isa } : {}),
    ...(decodeCount > 0 ? { decodeTokS: round2(decodeSum / decodeCount) } : {}),
    ...(totalMsSum > 0 && totalOutputTokens > 0
      ? { overallTokS: round2((totalOutputTokens * 1000) / totalMsSum) }
      : {}),
    ...(ttftCount > 0 ? { ttftMs: round2(ttftSum / ttftCount) } : {}),
    ...(totalMsSum > 0 ? { totalMs: round2(totalMsSum) } : {}),
  }
}

export function parseMetalRunMetrics(
  runId: string,
  logText: string,
): MetalBenchMetrics {
  const gen = parseMetalGenerationRecords(logText)
  const isaMatch =
    /\bISA:\s*([A-Za-z0-9_+-]+)/i.exec(logText) ??
    /"isa"\s*:\s*"([^"]+)"/.exec(logText)
  const cloudMatch = /\bCloud:\s*([A-Za-z0-9_-]+)/i.exec(logText)
  const quantMatch = /\bAIAH_METAL_QUANT_PROFILE:\s*([A-Za-z0-9_-]+)/i.exec(
    logText,
  )
  const numField = (re: RegExp): number | undefined => {
    const m = re.exec(logText)
    if (!m?.[1]) {
      return undefined
    }
    const v = Number.parseFloat(m[1])
    return Number.isFinite(v) ? v : undefined
  }
  return {
    runId,
    isa: (gen.isa ?? isaMatch?.[1] ?? 'unknown').toLowerCase(),
    ...(cloudMatch?.[1] ? { cloud: cloudMatch[1].toLowerCase() } : {}),
    ...(quantMatch?.[1] ? { quantProfile: quantMatch[1].toLowerCase() } : {}),
    prefillTokS: numField(/"prefillTokS"\s*:\s*([0-9.]+)/),
    decodeTokS: gen.decodeTokS ?? numField(/"decodeTokS"\s*:\s*([0-9.]+)/),
    overallTokS: gen.overallTokS ?? numField(/"overallTokS"\s*:\s*([0-9.]+)/),
    ttftMs: gen.ttftMs ?? numField(/"ttftMs"\s*:\s*([0-9.]+)/),
    bootMs: numField(/"bootMs"\s*:\s*([0-9.]+)/),
    totalMs: gen.totalMs ?? numField(/"totalMs"\s*:\s*([0-9.]+)/),
  }
}

function compareDirectionalMetrics(
  pairs: ReadonlyArray<
    readonly [string, number | undefined, number | undefined]
  >,
  higherIsBetter: boolean,
  maxRegressionPct: number,
  deltas: MetalAbDelta[],
  errors: string[],
): void {
  for (const [metric, bVal, hVal] of pairs) {
    if (bVal === undefined || hVal === undefined || bVal <= 0) {
      continue
    }
    const deltaPct = ((hVal - bVal) / bVal) * 100
    const regressed = higherIsBetter
      ? deltaPct < -maxRegressionPct
      : deltaPct > maxRegressionPct
    deltas.push({
      metric,
      base: bVal,
      head: hVal,
      deltaPct: Math.round(deltaPct * 100) / 100,
      regressed,
    })
    if (regressed) {
      const verb = higherIsBetter ? 'regressed by' : 'regressed (increased) by'
      errors.push(
        `${metric} ${verb} ${Math.abs(deltaPct).toFixed(2)}% (exceeds >${maxRegressionPct}% ceiling): base=${bVal}, head=${hVal}.`,
      )
    }
  }
}

export function compareSameIsaMetrics(
  base: MetalBenchMetrics,
  head: MetalBenchMetrics,
  maxRegressionPct = DEFAULT_MAX_REGRESSION_PCT,
): { ok: boolean; deltas: MetalAbDelta[]; errors: string[] } {
  const errors: string[] = []
  const deltas: MetalAbDelta[] = []

  if (base.runId === head.runId) {
    errors.push(
      `Refusing self-comparison: base and head resolved to the same run "${base.runId}" (pass --base <runId> or --dispatch to compare distinct runs).`,
    )
  }
  if (base.isa === 'unknown' || head.isa === 'unknown') {
    errors.push(
      `Unable to verify same-ISA parity: base.isa="${base.isa}", head.isa="${head.isa}".`,
    )
  } else if (base.isa !== head.isa) {
    errors.push(
      `Refusing cross-ISA comparison: base ran on "${base.isa}" while head ran on "${head.isa}" (agents/benchmarking.md).`,
    )
  }
  if (base.cloud && head.cloud && base.cloud !== head.cloud) {
    errors.push(
      `Refusing cross-cloud comparison: base ran on "${base.cloud}" while head ran on "${head.cloud}" (GitHub Actions Azure vs AWS runners differ in host DRAM bandwidth even on identical ISA).`,
    )
  }
  if (
    base.quantProfile &&
    head.quantProfile &&
    base.quantProfile !== head.quantProfile
  ) {
    errors.push(
      `Refusing cross-quant comparison: base ran "${base.quantProfile}" while head ran "${head.quantProfile}".`,
    )
  }

  compareDirectionalMetrics(
    [
      ['prefillTokS', base.prefillTokS, head.prefillTokS],
      ['decodeTokS', base.decodeTokS, head.decodeTokS],
      ['overallTokS', base.overallTokS, head.overallTokS],
    ],
    true,
    maxRegressionPct,
    deltas,
    errors,
  )
  compareDirectionalMetrics(
    [
      ['ttftMs', base.ttftMs, head.ttftMs],
      ['bootMs', base.bootMs, head.bootMs],
      ['totalMs', base.totalMs, head.totalMs],
    ],
    false,
    maxRegressionPct,
    deltas,
    errors,
  )

  if (deltas.length === 0) {
    errors.push(
      'No comparable throughput or latency metrics were found in both base and head runs.',
    )
  }

  return { ok: errors.length === 0, deltas, errors }
}

function snapshotExistingRunIds(
  workflow: string,
  extraArgs: readonly string[],
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): Set<number> {
  try {
    const out = runCmd(
      'gh',
      [
        'run',
        'list',
        '--workflow',
        workflow,
        ...extraArgs,
        '--limit',
        '10',
        '--json',
        'databaseId',
      ],
      root,
    )
    const runs = JSON.parse(out || '[]') as Array<{ databaseId?: number }>
    return new Set(
      runs
        .map(r => r.databaseId)
        .filter((id): id is number => typeof id === 'number'),
    )
  } catch {
    return new Set()
  }
}

function dispatchAndFetchPin(
  workflow: string,
  ref: string,
  watch: boolean,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): { runId: number; guestPin: string } {
  const priorIds = snapshotExistingRunIds(workflow, [], runCmd, root)
  runCmd(
    'gh',
    ['workflow', 'run', workflow, '--ref', ref, '-f', 'sweep=publish-metal'],
    root,
  )
  let runId: number | undefined
  for (let attempt = 0; attempt < 8; attempt += 1) {
    const listOut = runCmd(
      'gh',
      [
        'run',
        'list',
        '--workflow',
        workflow,
        '--limit',
        '5',
        '--json',
        'databaseId',
      ],
      root,
    )
    const runs = JSON.parse(listOut || '[]') as Array<{ databaseId?: number }>
    const fresh = runs.find(
      r => typeof r.databaseId === 'number' && !priorIds.has(r.databaseId),
    )
    if (fresh?.databaseId) {
      runId = fresh.databaseId
      break
    }
    if (attempt < 7) {
      sleepMs(2000)
    }
  }
  if (!runId) {
    throw new Error(`Could not locate dispatched ${workflow} run.`)
  }
  if (watch) {
    runCmd('gh', ['run', 'watch', String(runId), '--exit-status'], root)
  }
  const logs = runCmd('gh', ['run', 'view', String(runId), '--log'], root)
  const guestPin = extractGuestPinFromLogs(logs)
  if (!guestPin) {
    throw new Error(`No 6-field guest.pin line found in run ${runId} logs.`)
  }
  return { runId, guestPin }
}

export function runMetalPublish(
  options: {
    readonly root?: string | undefined
    readonly ref?: string | undefined
    readonly workflow?: string | undefined
    readonly dryRun?: boolean | undefined
    readonly watch?: boolean | undefined
  } = {},
  deps: MetalCiDeps = {},
): MetalPublishResult {
  const root = options.root ?? REPO_ROOT
  const workflow = options.workflow ?? 'gemma-boot.yml'
  const ref = options.ref ?? 'main'
  const runCmd = deps.runCmd ?? defaultRunCmd

  if (options.dryRun) {
    return { ok: true, dryRun: true, workflow, ref, errors: [] }
  }

  const errors: string[] = []
  try {
    const { runId, guestPin } = dispatchAndFetchPin(
      workflow,
      ref,
      options.watch !== false,
      runCmd,
      root,
    )
    writeFileSync(
      path.join(root, 'scripts/boot/metal/guest.pin'),
      `${guestPin}\n`,
      'utf8',
    )
    const coupling = checkPinCoupling(root)
    if (!coupling.ok) {
      errors.push(...coupling.errors)
    }
    return {
      ok: errors.length === 0,
      dryRun: false,
      workflow,
      ref,
      runId,
      guestPin,
      pinCouplingOk: coupling.ok,
      errors,
    }
  } catch (error) {
    errors.push(error instanceof Error ? error.message : String(error))
    return { ok: false, dryRun: false, workflow, ref, errors }
  }
}

function sleepMs(ms: number): void {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)
}

function runExecutedReviewJob(
  runId: number,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): boolean | undefined {
  try {
    const raw = runCmd(
      'gh',
      ['run', 'view', String(runId), '--json', 'jobs'],
      root,
    )
    const parsed = JSON.parse(raw) as {
      jobs?: Array<{ name?: string; conclusion?: string }>
    }
    if (!Array.isArray(parsed.jobs)) {
      return undefined
    }
    return parsed.jobs.some(
      job =>
        job.name?.toLowerCase() === 'review' && job.conclusion === 'success',
    )
  } catch {
    return undefined
  }
}

const DEFAULT_QUANT_PROFILE = 'q6_k'

function extractTitleQuantProfile(title: string): string | undefined {
  const match = /\breview\s*\/\s*([A-Za-z0-9_-]+)/i.exec(title)
  return match?.[1]?.toLowerCase()
}

function titleMatchesReviewQuant(
  title: string,
  expectedQuant: string,
): boolean {
  const titleQuant = extractTitleQuantProfile(title)
  return titleQuant !== undefined && titleQuant === expectedQuant
}

function runLogMatchesQuantProfile(
  runId: number,
  expectedQuant: string,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): boolean {
  try {
    const log = runCmd('gh', ['run', 'view', String(runId), '--log'], root)
    const match = /\bAIAH_METAL_QUANT_PROFILE:\s*([A-Za-z0-9_-]+)/i.exec(log)
    return !match?.[1] || match[1].toLowerCase() === expectedQuant
  } catch {
    return true
  }
}

function evaluateReviewCandidate(
  run: { databaseId?: number; displayTitle?: string },
  expectedQuant: string,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): 'match' | 'rejected' | 'unknown' {
  if (typeof run.databaseId !== 'number') {
    return 'unknown'
  }
  const titleQuant = extractTitleQuantProfile(run.displayTitle ?? '')
  if (titleQuant && titleQuant !== expectedQuant) {
    return 'rejected'
  }
  const hasReview = runExecutedReviewJob(run.databaseId, runCmd, root)
  if (hasReview === undefined) {
    return 'unknown'
  }
  if (!hasReview) {
    return 'rejected'
  }
  return runLogMatchesQuantProfile(run.databaseId, expectedQuant, runCmd, root)
    ? 'match'
    : 'rejected'
}

function pickReviewRunId(
  successful: ReadonlyArray<{
    databaseId?: number
    displayTitle?: string
  }>,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
  options: {
    readonly expectedQuant?: string | undefined
    readonly excludeRunIds?: ReadonlySet<string> | undefined
  } = {},
): string | undefined {
  const expectedQuant = (
    options.expectedQuant ?? DEFAULT_QUANT_PROFILE
  ).toLowerCase()
  const excluded = options.excludeRunIds
  const candidates =
    excluded && excluded.size > 0
      ? successful.filter(r => !excluded.has(String(r.databaseId)))
      : successful
  const byTitle = candidates.find(r =>
    titleMatchesReviewQuant(r.displayTitle ?? '', expectedQuant),
  )
  if (byTitle?.databaseId) {
    return String(byTitle.databaseId)
  }
  let sawFilteredMetadata = false
  for (const run of candidates) {
    const verdict = evaluateReviewCandidate(run, expectedQuant, runCmd, root)
    if (verdict === 'match' && run.databaseId !== undefined) {
      return String(run.databaseId)
    }
    if (verdict === 'rejected') {
      sawFilteredMetadata = true
    }
  }
  if (sawFilteredMetadata) {
    return undefined
  }
  return candidates[0]?.databaseId
    ? String(candidates[0].databaseId)
    : undefined
}

function resolveDefaultAbBase(
  workflow: string,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
  excludeRunId?: string,
): string {
  try {
    const out = runCmd(
      'gh',
      [
        'run',
        'list',
        '--workflow',
        workflow,
        '--branch',
        'main',
        '--status',
        'completed',
        '--limit',
        '20',
        '--json',
        'databaseId,conclusion,displayTitle,headSha',
      ],
      root,
    )
    const runs = JSON.parse(out || '[]') as Array<{
      databaseId?: number
      conclusion?: string
      displayTitle?: string
    }>
    const successful = runs.filter(
      r => r.conclusion === 'success' && typeof r.databaseId === 'number',
    )
    const chosenId = pickReviewRunId(successful, runCmd, root, {
      excludeRunIds: excludeRunId ? new Set([excludeRunId]) : undefined,
    })
    if (chosenId) {
      return chosenId
    }
  } catch {
    // Fall back to guest.pin commit or origin/main SHA below.
  }
  try {
    const pinSha = runCmd(
      'git',
      ['log', '-n', '1', '--format=%H', '--', 'scripts/boot/metal/guest.pin'],
      root,
    )
    if (/^[0-9a-f]{40}$/i.test(pinSha)) {
      return pinSha
    }
  } catch {
    // Ignore
  }
  try {
    const mainSha = runCmd('git', ['rev-parse', 'origin/main'], root)
    if (mainSha) {
      return mainSha
    }
  } catch {
    // Ignore
  }
  return 'main'
}

function resolveDefaultAbHead(
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): string {
  try {
    const headSha = runCmd('git', ['rev-parse', 'HEAD'], root)
    if (headSha) {
      return headSha
    }
  } catch {
    // Ignore
  }
  return 'HEAD'
}

function resolveWorkflowDispatchRef(
  refOrId: string,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): string {
  if (!/^[0-9a-f]{40}$/i.test(refOrId) && refOrId !== 'HEAD') {
    return refOrId
  }
  try {
    const branch = runCmd('git', ['rev-parse', '--abbrev-ref', 'HEAD'], root)
    if (branch && branch !== 'HEAD') {
      return branch
    }
  } catch {
    // Ignore
  }
  return 'main'
}

function findCompletedReviewRunId(
  refOrId: string,
  workflow: string,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
  excludeRunIds?: ReadonlySet<string>,
): string | undefined {
  const refFlag = /^[0-9a-f]{40}$/i.test(refOrId) ? '--commit' : '--branch'
  const out = runCmd(
    'gh',
    [
      'run',
      'list',
      '--workflow',
      workflow,
      refFlag,
      refOrId,
      '--status',
      'completed',
      '--limit',
      '10',
      '--json',
      'databaseId,conclusion,displayTitle',
    ],
    root,
  )
  const runs = JSON.parse(out || '[]') as Array<{
    databaseId?: number
    conclusion?: string
    displayTitle?: string
  }>
  const successful = runs.filter(
    r => r.conclusion === 'success' && typeof r.databaseId === 'number',
  )
  return pickReviewRunId(successful, runCmd, root, { excludeRunIds })
}

function pollDispatchedRunId(
  refOrId: string,
  workflow: string,
  priorIds: ReadonlySet<number>,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): number | undefined {
  const refFlag = /^[0-9a-f]{40}$/i.test(refOrId) ? '--commit' : '--branch'
  for (let attempt = 0; attempt < 8; attempt += 1) {
    const out = runCmd(
      'gh',
      [
        'run',
        'list',
        '--workflow',
        workflow,
        refFlag,
        refOrId,
        '--limit',
        '5',
        '--json',
        'databaseId',
      ],
      root,
    )
    const runs = JSON.parse(out || '[]') as Array<{ databaseId?: number }>
    const fresh = runs.find(
      r => typeof r.databaseId === 'number' && !priorIds.has(r.databaseId),
    )
    if (fresh?.databaseId) {
      return fresh.databaseId
    }
    if (attempt < 7) {
      sleepMs(2000)
    }
  }
  return undefined
}

function resolveRunId(
  refOrId: string,
  workflow: string,
  dispatch: boolean,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
  excludeRunIds?: ReadonlySet<string>,
): { runId: string; dispatched: boolean } {
  if (/^\d+$/.test(refOrId)) {
    return { runId: refOrId, dispatched: false }
  }
  const existing = findCompletedReviewRunId(
    refOrId,
    workflow,
    runCmd,
    root,
    dispatch ? excludeRunIds : undefined,
  )
  if (existing) {
    return { runId: existing, dispatched: false }
  }
  if (!dispatch) {
    throw new Error(
      `No completed ${workflow} run found for commit/ref "${refOrId}" (pass --dispatch to trigger one).`,
    )
  }
  const refFlag = /^[0-9a-f]{40}$/i.test(refOrId) ? '--commit' : '--branch'
  const priorIds = snapshotExistingRunIds(
    workflow,
    [refFlag, refOrId],
    runCmd,
    root,
  )
  const dispatchRef = resolveWorkflowDispatchRef(refOrId, runCmd, root)
  runCmd(
    'gh',
    ['workflow', 'run', workflow, '--ref', dispatchRef, '-f', 'sweep=review'],
    root,
  )
  const id = pollDispatchedRunId(refOrId, workflow, priorIds, runCmd, root)
  if (!id) {
    throw new Error(
      `No ${workflow} run found after dispatching "${dispatchRef}" for "${refOrId}".`,
    )
  }
  return { runId: String(id), dispatched: true }
}

function resolveAbRunPair(params: {
  readonly base?: string | undefined
  readonly head?: string | undefined
  readonly workflow: string
  readonly dispatch: boolean
  readonly runCmd: (cmd: string, args: readonly string[], cwd: string) => string
  readonly root: string
}): {
  readonly base: { runId: string; dispatched: boolean }
  readonly head: { runId: string; dispatched: boolean }
} {
  const { workflow, dispatch, runCmd, root } = params
  const baseTarget = params.base ?? resolveDefaultAbBase(workflow, runCmd, root)
  const headTarget = params.head ?? resolveDefaultAbHead(runCmd, root)
  let baseResolved = resolveRunId(
    baseTarget,
    workflow,
    Boolean(dispatch && params.base),
    runCmd,
    root,
  )
  const headResolved = resolveRunId(
    headTarget,
    workflow,
    dispatch,
    runCmd,
    root,
    new Set([baseResolved.runId]),
  )
  if (!params.base && !dispatch && baseResolved.runId === headResolved.runId) {
    const priorBase = resolveDefaultAbBase(
      workflow,
      runCmd,
      root,
      headResolved.runId,
    )
    if (/^\d+$/.test(priorBase) && priorBase !== headResolved.runId) {
      baseResolved = { runId: priorBase, dispatched: false }
    }
  }
  return { base: baseResolved, head: headResolved }
}

function medianOf(values: readonly number[]): number | undefined {
  if (values.length === 0) {
    return undefined
  }
  const sorted = [...values].toSorted((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  const raw =
    sorted.length % 2 === 1
      ? sorted[mid]!
      : (sorted[mid - 1]! + sorted[mid]!) / 2
  return round2(raw)
}

function summarizeDimension(
  values: ReadonlyArray<string | undefined>,
): string | undefined {
  const unique = [
    ...new Set(
      values.filter((v): v is string => typeof v === 'string' && v.length > 0),
    ),
  ].toSorted()
  if (unique.length === 0) {
    return undefined
  }
  if (unique.length === 1) {
    return unique[0]
  }
  return `mixed(${unique.join('+')})`
}

function hasMixedDimension(metrics: MetalBenchMetrics): boolean {
  return (
    metrics.isa.startsWith('mixed(') ||
    Boolean(metrics.cloud?.startsWith('mixed(')) ||
    Boolean(metrics.quantProfile?.startsWith('mixed('))
  )
}

export function selectComparableHeadSamples(
  base: MetalBenchMetrics,
  samples: readonly MetalBenchMetrics[],
): readonly MetalBenchMetrics[] {
  if (samples.length <= 1) {
    return samples
  }
  const matched = samples.filter(sample => {
    if (
      base.isa !== 'unknown' &&
      sample.isa !== 'unknown' &&
      sample.isa !== base.isa
    ) {
      return false
    }
    if (base.cloud && sample.cloud && sample.cloud !== base.cloud) {
      return false
    }
    if (
      base.quantProfile &&
      sample.quantProfile &&
      sample.quantProfile !== base.quantProfile
    ) {
      return false
    }
    return true
  })
  return matched.length > 0 ? matched : samples
}

export function aggregateMedianMetrics(
  samples: readonly MetalBenchMetrics[],
): MetalBenchMetrics {
  if (samples.length === 0) {
    throw new Error('Cannot aggregate empty MetalBenchMetrics samples.')
  }
  if (samples.length === 1) {
    return samples[0]!
  }
  const first = samples[0]!
  const isa = summarizeDimension(samples.map(s => s.isa)) ?? first.isa
  const cloud = summarizeDimension(samples.map(s => s.cloud))
  const quantProfile = summarizeDimension(samples.map(s => s.quantProfile))
  const pickNums = (
    getter: (m: MetalBenchMetrics) => number | undefined,
  ): number[] =>
    samples
      .map(getter)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  return {
    runId: samples.map(s => s.runId).join(','),
    isa,
    ...(cloud !== undefined ? { cloud } : {}),
    ...(quantProfile !== undefined ? { quantProfile } : {}),
    ...(medianOf(pickNums(m => m.prefillTokS)) !== undefined
      ? { prefillTokS: medianOf(pickNums(m => m.prefillTokS)) }
      : {}),
    ...(medianOf(pickNums(m => m.decodeTokS)) !== undefined
      ? { decodeTokS: medianOf(pickNums(m => m.decodeTokS)) }
      : {}),
    ...(medianOf(pickNums(m => m.overallTokS)) !== undefined
      ? { overallTokS: medianOf(pickNums(m => m.overallTokS)) }
      : {}),
    ...(medianOf(pickNums(m => m.ttftMs)) !== undefined
      ? { ttftMs: medianOf(pickNums(m => m.ttftMs)) }
      : {}),
    ...(medianOf(pickNums(m => m.bootMs)) !== undefined
      ? { bootMs: medianOf(pickNums(m => m.bootMs)) }
      : {}),
    ...(medianOf(pickNums(m => m.totalMs)) !== undefined
      ? { totalMs: medianOf(pickNums(m => m.totalMs)) }
      : {}),
  }
}

export function readMetalAbLedger(ledgerPath: string): MetalAbLedger {
  if (!existsSync(ledgerPath)) {
    return { schemaVersion: 1, entries: [] }
  }
  try {
    const parsed = JSON.parse(readFileSync(ledgerPath, 'utf8')) as {
      schemaVersion?: unknown
      entries?: unknown
    }
    if (parsed.schemaVersion === 1 && Array.isArray(parsed.entries)) {
      return {
        schemaVersion: 1,
        entries: parsed.entries as MetalAbLedgerEntry[],
      }
    }
  } catch {
    // Ignore malformed ledger and reinitialize cleanly.
  }
  return { schemaVersion: 1, entries: [] }
}

export function writeMetalAbLedger(
  ledgerPath: string,
  entry: MetalAbLedgerEntry,
): MetalAbLedger {
  const current = readMetalAbLedger(ledgerPath)
  const filtered = current.entries.filter(
    e =>
      !(
        e.treeSha === entry.treeSha &&
        e.isa === entry.isa &&
        e.quantProfile === entry.quantProfile &&
        e.metrics.cloud === entry.metrics.cloud
      ),
  )
  const next: MetalAbLedger = {
    schemaVersion: 1,
    entries: [...filtered, entry].slice(-200),
  }
  mkdirSync(path.dirname(ledgerPath), { recursive: true })
  writeFileSync(ledgerPath, `${JSON.stringify(next, null, 2)}\n`, 'utf8')
  return next
}

export function findLedgerMatch(
  ledger: MetalAbLedger,
  treeSha: string | undefined,
  isa?: string,
  cloud?: string,
): MetalAbLedgerEntry | undefined {
  if (!treeSha) {
    return undefined
  }
  return ledger.entries
    .toReversed()
    .find(
      e =>
        e.treeSha === treeSha &&
        !hasMixedDimension(e.metrics) &&
        (!isa || e.isa === isa) &&
        (!cloud || !e.metrics.cloud || e.metrics.cloud === cloud),
    )
}

function tryResolveGitShas(
  refOrId: string,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): { sha?: string; treeSha?: string } {
  if (/^\d+$/.test(refOrId)) {
    return {}
  }
  try {
    const sha = runCmd('git', ['rev-parse', `${refOrId}^{commit}`], root)
    const treeSha = runCmd('git', ['rev-parse', `${refOrId}^{tree}`], root)
    if (/^[0-9a-f]{40}$/i.test(sha) && /^[0-9a-f]{40}$/i.test(treeSha)) {
      return { sha, treeSha }
    }
  } catch {
    // Non-local ref or run ID; skip git tree lookup.
  }
  return {}
}

function collectHeadSampleMetrics(params: {
  readonly headTarget: string
  readonly baseRunId: string
  readonly firstHead: { runId: string; dispatched: boolean }
  readonly firstMetrics: MetalBenchMetrics
  readonly samples: number
  readonly workflow: string
  readonly dispatch: boolean
  readonly runCmd: (cmd: string, args: readonly string[], cwd: string) => string
  readonly root: string
}): MetalBenchMetrics[] {
  const {
    headTarget,
    baseRunId,
    firstHead,
    firstMetrics,
    samples,
    workflow,
    dispatch,
    runCmd,
    root,
  } = params
  const collected: MetalBenchMetrics[] = [firstMetrics]
  const seenIds = new Set<string>([firstHead.runId])
  const excludedIds = new Set<string>([baseRunId, firstHead.runId])
  for (let i = 1; i < samples; i += 1) {
    let nextRunId: string | undefined
    if (dispatch) {
      const resolved = resolveRunId(
        headTarget,
        workflow,
        true,
        runCmd,
        root,
        excludedIds,
      )
      if (resolved.dispatched) {
        runCmd('gh', ['run', 'watch', resolved.runId, '--exit-status'], root)
      }
      nextRunId = resolved.runId
    } else if (!/^\d+$/.test(headTarget)) {
      nextRunId = findCompletedReviewRunId(
        headTarget,
        workflow,
        runCmd,
        root,
        excludedIds,
      )
    }
    if (!nextRunId || seenIds.has(nextRunId)) {
      break
    }
    seenIds.add(nextRunId)
    excludedIds.add(nextRunId)
    const log = runCmd('gh', ['run', 'view', nextRunId, '--log'], root)
    collected.push(parseMetalRunMetrics(nextRunId, log))
  }
  return collected
}

function compareCachedLedgerHead(params: {
  readonly base?: string | undefined
  readonly workflow: string
  readonly maxRegressionPct: number
  readonly samples: number
  readonly ledgerPath: string | undefined
  readonly treeSha: string
  readonly fallbackEntry: MetalAbLedgerEntry
  readonly runCmd: (cmd: string, args: readonly string[], cwd: string) => string
  readonly root: string
}): MetalAbResult | undefined {
  const {
    base,
    workflow,
    maxRegressionPct,
    samples,
    ledgerPath,
    treeSha,
    fallbackEntry,
    runCmd,
    root,
  } = params
  const baseTarget = base ?? resolveDefaultAbBase(workflow, runCmd, root)
  const baseResolved = resolveRunId(baseTarget, workflow, false, runCmd, root)
  const baseLog = runCmd(
    'gh',
    ['run', 'view', baseResolved.runId, '--log'],
    root,
  )
  const baseMetrics = parseMetalRunMetrics(baseResolved.runId, baseLog)
  const matchedEntry =
    ledgerPath && baseMetrics.isa !== 'unknown'
      ? findLedgerMatch(
          readMetalAbLedger(ledgerPath),
          treeSha,
          baseMetrics.isa,
          baseMetrics.cloud,
        )
      : undefined
  const fallbackCompatible =
    (baseMetrics.isa === 'unknown' || fallbackEntry.isa === baseMetrics.isa) &&
    (!baseMetrics.cloud ||
      !fallbackEntry.metrics.cloud ||
      fallbackEntry.metrics.cloud === baseMetrics.cloud)
  const cachedHead =
    matchedEntry ?? (fallbackCompatible ? fallbackEntry : undefined)
  if (!cachedHead) {
    return undefined
  }
  const comparison = compareSameIsaMetrics(
    baseMetrics,
    cachedHead.metrics,
    maxRegressionPct,
  )
  return {
    ok: comparison.ok,
    dryRun: false,
    maxRegressionPct,
    samples,
    ...(ledgerPath ? { ledgerPath } : {}),
    ledgerHit: true,
    skippedRetest: true,
    base: baseMetrics,
    head: cachedHead.metrics,
    deltas: comparison.deltas,
    errors: comparison.errors,
  }
}

function recordLedgerEntryIfPresent(
  ledgerPath: string | undefined,
  headGit: { sha?: string; treeSha?: string },
  headMetrics: MetalBenchMetrics,
  ok: boolean,
): void {
  if (
    !ledgerPath ||
    !headGit.sha ||
    !headGit.treeSha ||
    hasMixedDimension(headMetrics)
  ) {
    return
  }
  writeMetalAbLedger(ledgerPath, {
    sha: headGit.sha,
    treeSha: headGit.treeSha,
    runId: headMetrics.runId,
    isa: headMetrics.isa,
    ...(headMetrics.quantProfile
      ? { quantProfile: headMetrics.quantProfile }
      : {}),
    metrics: headMetrics,
    ok,
    recordedAt: new Date().toISOString(),
  })
}

function executeFreshMetalAb(params: {
  readonly base?: string | undefined
  readonly head?: string | undefined
  readonly headRefForLedger: string
  readonly headGit: { sha?: string; treeSha?: string }
  readonly workflow: string
  readonly dispatch: boolean
  readonly maxRegressionPct: number
  readonly samples: number
  readonly ledgerPath: string | undefined
  readonly runCmd: (cmd: string, args: readonly string[], cwd: string) => string
  readonly root: string
}): MetalAbResult {
  const {
    base,
    head,
    headRefForLedger,
    headGit,
    workflow,
    dispatch,
    maxRegressionPct,
    samples,
    ledgerPath,
    runCmd,
    root,
  } = params
  const { base: baseResolved, head: headResolved } = resolveAbRunPair({
    base,
    head,
    workflow,
    dispatch,
    runCmd,
    root,
  })
  if (baseResolved.dispatched) {
    runCmd('gh', ['run', 'watch', baseResolved.runId, '--exit-status'], root)
  }
  if (headResolved.dispatched) {
    runCmd('gh', ['run', 'watch', headResolved.runId, '--exit-status'], root)
  }
  const baseMetrics = parseMetalRunMetrics(
    baseResolved.runId,
    runCmd('gh', ['run', 'view', baseResolved.runId, '--log'], root),
  )
  const firstHeadMetrics = parseMetalRunMetrics(
    headResolved.runId,
    runCmd('gh', ['run', 'view', headResolved.runId, '--log'], root),
  )
  const headSamples =
    samples > 1
      ? collectHeadSampleMetrics({
          headTarget: headRefForLedger,
          baseRunId: baseResolved.runId,
          firstHead: headResolved,
          firstMetrics: firstHeadMetrics,
          samples,
          workflow,
          dispatch,
          runCmd,
          root,
        })
      : [firstHeadMetrics]
  const comparableHeadSamples = selectComparableHeadSamples(
    baseMetrics,
    headSamples,
  )
  const headMetrics = aggregateMedianMetrics(comparableHeadSamples)
  const comparison = compareSameIsaMetrics(
    baseMetrics,
    headMetrics,
    maxRegressionPct,
  )
  recordLedgerEntryIfPresent(ledgerPath, headGit, headMetrics, comparison.ok)
  return {
    ok: comparison.ok,
    dryRun: false,
    maxRegressionPct,
    samples,
    ...(ledgerPath ? { ledgerPath } : {}),
    ledgerHit: false,
    skippedRetest: false,
    ...(headSamples.length > 1 ? { headSamples } : {}),
    base: baseMetrics,
    head: headMetrics,
    deltas: comparison.deltas,
    errors: comparison.errors,
  }
}

function lookupCachedLedgerHead(
  ledgerPath: string | undefined,
  treeSha: string | undefined,
  dispatch: boolean,
  samples: number,
): MetalAbLedgerEntry | undefined {
  if (!ledgerPath || !treeSha || dispatch || samples !== 1) {
    return undefined
  }
  return findLedgerMatch(readMetalAbLedger(ledgerPath), treeSha)
}

function normalizeAbOptions(options: {
  readonly base?: string | undefined
  readonly head?: string | undefined
  readonly root?: string | undefined
  readonly workflow?: string | undefined
  readonly dispatch?: boolean | undefined
  readonly maxRegressionPct?: number | undefined
  readonly samples?: number | undefined
  readonly ledgerPath?: string | undefined
  readonly noLedger?: boolean | undefined
  readonly dryRun?: boolean | undefined
}) {
  const root = options.root ?? REPO_ROOT
  const workflow = options.workflow ?? 'gemma-boot.yml'
  const maxRegressionPct =
    options.maxRegressionPct ?? DEFAULT_MAX_REGRESSION_PCT
  const samples = options.samples ?? 1
  if (!Number.isInteger(samples) || samples < 1 || samples > 10) {
    throw new Error('--samples must be an integer between 1 and 10.')
  }
  const ledgerPath = options.noLedger
    ? undefined
    : path.resolve(root, options.ledgerPath ?? DEFAULT_METAL_AB_LEDGER_PATH)
  return { root, workflow, maxRegressionPct, samples, ledgerPath }
}

export function runMetalAb(
  options: {
    readonly base?: string | undefined
    readonly head?: string | undefined
    readonly root?: string | undefined
    readonly workflow?: string | undefined
    readonly dispatch?: boolean | undefined
    readonly maxRegressionPct?: number | undefined
    readonly samples?: number | undefined
    readonly ledgerPath?: string | undefined
    readonly noLedger?: boolean | undefined
    readonly dryRun?: boolean | undefined
  } = {},
  deps: MetalCiDeps = {},
): MetalAbResult {
  const { root, workflow, maxRegressionPct, samples, ledgerPath } =
    normalizeAbOptions(options)
  const runCmd = deps.runCmd ?? defaultRunCmd

  if (options.dryRun) {
    return {
      ok: true,
      dryRun: true,
      maxRegressionPct,
      samples,
      ...(ledgerPath ? { ledgerPath } : {}),
      base: { runId: options.base ?? 'origin/main', isa: 'dry-run' },
      head: { runId: options.head ?? 'HEAD', isa: 'dry-run' },
      deltas: [],
      errors: [],
    }
  }

  const headRefForLedger = options.head ?? resolveDefaultAbHead(runCmd, root)
  const headGit = tryResolveGitShas(headRefForLedger, runCmd, root)
  const cachedHead = lookupCachedLedgerHead(
    ledgerPath,
    headGit.treeSha,
    Boolean(options.dispatch),
    samples,
  )
  if (cachedHead && headGit.treeSha) {
    const cachedResult = compareCachedLedgerHead({
      base: options.base,
      workflow,
      maxRegressionPct,
      samples,
      ledgerPath,
      treeSha: headGit.treeSha,
      fallbackEntry: cachedHead,
      runCmd,
      root,
    })
    if (cachedResult) {
      return cachedResult
    }
  }
  return executeFreshMetalAb({
    base: options.base,
    head: options.head,
    headRefForLedger,
    headGit,
    workflow,
    dispatch: Boolean(options.dispatch),
    maxRegressionPct,
    samples,
    ledgerPath,
    runCmd,
    root,
  })
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Dispatch bare-metal publish-metal workflow + update 6-field guest.pin (`publish`), or compare same-ISA review runs enforcing the >3% regression ceiling (`ab`).',
  help: [
    'Usage:',
    '  pnpm run metal:publish [--dry-run] [--json]',
    '  pnpm run metal:ab [--base <sha|runId>] [--head <sha|runId>] [--samples <1-10>] [--ledger <path>] [--no-ledger] [--dispatch] [--dry-run] [--json]',
    '',
    'Defaults:',
    '  metal:publish  Dispatches gemma-boot.yml (sweep=publish-metal) on main and watches to completion.',
    '  metal:ab       Defaults --base to latest successful review run on main, --head to HEAD, --samples 1, SHA tree ledger at .cache/aiah/metal-ab-ledger.json, hard 3% ceiling.',
  ].join('\n'),
  category: 'metal',
  tags: ['metal', 'publish', 'ab', 'benchmark', 'regression', 'pin', 'ci'],
  examples: [
    'pnpm run metal:publish --dry-run --json',
    'pnpm run metal:ab --dry-run --json',
    'pnpm run metal:ab -- --base 123456 --head 123457 --json',
  ],
  npmScript: 'metal:publish',
  json: 'native',
  mutates: true,
}

function printPublishResult(result: MetalPublishResult, json: boolean): number {
  if (json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return result.ok ? 0 : 1
  }
  process.stdout.write(
    `metal:publish ${result.ok ? 'passed' : 'failed'} (workflow=${result.workflow}, ref=${result.ref}, dryRun=${result.dryRun})\n`,
  )
  for (const err of result.errors) {
    process.stderr.write(`  - ${err}\n`)
  }
  return result.ok ? 0 : 1
}

function printAbResult(result: MetalAbResult, json: boolean): number {
  if (json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return result.ok ? 0 : 1
  }
  process.stdout.write(
    `metal:ab ${result.ok ? 'passed' : 'failed'} (base=${result.base.runId} [${result.base.isa}] vs head=${result.head.runId} [${result.head.isa}], ceiling=${result.maxRegressionPct}%)\n`,
  )
  for (const d of result.deltas) {
    process.stdout.write(
      `  ${d.regressed ? '✗' : '✓'} ${d.metric}: base=${d.base} head=${d.head} (${d.deltaPct >= 0 ? '+' : ''}${d.deltaPct}%)\n`,
    )
  }
  for (const err of result.errors) {
    process.stderr.write(`  - ${err}\n`)
  }
  return result.ok ? 0 : 1
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs.filter(
    (arg, index) => !(arg === '--' && (index === 0 || index === 1)),
  )
  const { positionals, values } = parseArgs({
    args,
    options: {
      base: { type: 'string' },
      head: { type: 'string' },
      workflow: { type: 'string', default: 'gemma-boot.yml' },
      samples: { type: 'string' },
      ledger: { type: 'string' },
      'no-ledger': { type: 'boolean', default: false },
      dispatch: { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: true,
  })
  const subcommand = positionals[0]
  if (subcommand === 'publish') {
    const result = runMetalPublish({
      ref: 'main',
      workflow: values.workflow,
      watch: true,
      dryRun: values['dry-run'],
    })
    return printPublishResult(result, values.json)
  }
  if (subcommand === 'ab') {
    let samples: number | undefined
    if (values.samples !== undefined) {
      if (!/^\d+$/.test(values.samples)) {
        throw new Error('--samples must be an integer between 1 and 10.')
      }
      samples = Number.parseInt(values.samples, 10)
    }
    const result = runMetalAb({
      base: values.base,
      head: values.head,
      workflow: values.workflow,
      samples,
      ledgerPath: values.ledger,
      noLedger: values['no-ledger'],
      dispatch: values.dispatch,
      maxRegressionPct: DEFAULT_MAX_REGRESSION_PCT,
      dryRun: values['dry-run'],
    })
    return printAbResult(result, values.json)
  }
  throw new Error(
    `Unknown subcommand "${subcommand ?? ''}". Expected "publish" or "ab".`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
