import { execFileSync } from 'node:child_process'
import { writeFileSync } from 'node:fs'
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

export interface MetalAbResult {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly maxRegressionPct: number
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
    readonly excludeRunId?: string | undefined
  } = {},
): string | undefined {
  const expectedQuant = (
    options.expectedQuant ?? DEFAULT_QUANT_PROFILE
  ).toLowerCase()
  const candidates = options.excludeRunId
    ? successful.filter(r => String(r.databaseId) !== options.excludeRunId)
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
      excludeRunId,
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
  excludeRunId?: string,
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
  return pickReviewRunId(successful, runCmd, root, { excludeRunId })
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
  excludeRunId?: string,
): { runId: string; dispatched: boolean } {
  if (/^\d+$/.test(refOrId)) {
    return { runId: refOrId, dispatched: false }
  }
  const existing = findCompletedReviewRunId(
    refOrId,
    workflow,
    runCmd,
    root,
    dispatch ? excludeRunId : undefined,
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
    baseResolved.runId,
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

export function runMetalAb(
  options: {
    readonly base?: string | undefined
    readonly head?: string | undefined
    readonly root?: string | undefined
    readonly workflow?: string | undefined
    readonly dispatch?: boolean | undefined
    readonly maxRegressionPct?: number | undefined
    readonly dryRun?: boolean | undefined
  } = {},
  deps: MetalCiDeps = {},
): MetalAbResult {
  const root = options.root ?? REPO_ROOT
  const workflow = options.workflow ?? 'gemma-boot.yml'
  const maxRegressionPct =
    options.maxRegressionPct ?? DEFAULT_MAX_REGRESSION_PCT
  const runCmd = deps.runCmd ?? defaultRunCmd

  if (options.dryRun) {
    const baseRef = options.base ?? 'origin/main'
    const headRef = options.head ?? 'HEAD'
    return {
      ok: true,
      dryRun: true,
      maxRegressionPct,
      base: { runId: baseRef, isa: 'dry-run' },
      head: { runId: headRef, isa: 'dry-run' },
      deltas: [],
      errors: [],
    }
  }

  const { base: baseResolved, head: headResolved } = resolveAbRunPair({
    base: options.base,
    head: options.head,
    workflow,
    dispatch: Boolean(options.dispatch),
    runCmd,
    root,
  })
  if (baseResolved.dispatched) {
    runCmd('gh', ['run', 'watch', baseResolved.runId, '--exit-status'], root)
  }
  if (headResolved.dispatched) {
    runCmd('gh', ['run', 'watch', headResolved.runId, '--exit-status'], root)
  }
  const baseLog = runCmd(
    'gh',
    ['run', 'view', baseResolved.runId, '--log'],
    root,
  )
  const headLog = runCmd(
    'gh',
    ['run', 'view', headResolved.runId, '--log'],
    root,
  )
  const baseMetrics = parseMetalRunMetrics(baseResolved.runId, baseLog)
  const headMetrics = parseMetalRunMetrics(headResolved.runId, headLog)
  const comparison = compareSameIsaMetrics(
    baseMetrics,
    headMetrics,
    maxRegressionPct,
  )
  return {
    ok: comparison.ok,
    dryRun: false,
    maxRegressionPct,
    base: baseMetrics,
    head: headMetrics,
    deltas: comparison.deltas,
    errors: comparison.errors,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Dispatch bare-metal publish-metal workflow + update 6-field guest.pin (`publish`), or compare same-ISA review runs enforcing the >3% regression ceiling (`ab`).',
  help: [
    'Usage:',
    '  pnpm run metal:publish [--dry-run] [--json]',
    '  pnpm run metal:ab [--base <sha|runId>] [--head <sha|runId>] [--dispatch] [--dry-run] [--json]',
    '',
    'Defaults:',
    '  metal:publish  Dispatches gemma-boot.yml (sweep=publish-metal) on main and watches to completion.',
    '  metal:ab       Defaults --base to latest successful review run on main, --head to HEAD, with hard 3% ceiling.',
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
    const result = runMetalAb({
      base: values.base,
      head: values.head,
      workflow: values.workflow,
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
