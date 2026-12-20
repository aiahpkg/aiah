import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { execFileSync } from 'node:child_process'
import process from 'node:process'
import { isDeepStrictEqual } from 'node:util'
import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Validate differential Pullfrog review evidence and verify findings align to changed lines.',
  help: 'Usage: node scripts/pullfrog/check/differential.mts <report.json>',
  category: 'pullfrog',
  tags: ['pullfrog', 'differential', 'check', 'review'],
  mutates: false,
}

export interface DifferentialCase {
  id: string
  group: string
  path: string
  line: number
  input: unknown
  expected: unknown
  base: unknown[]
  head: unknown[]
}

export interface DifferentialReport {
  schemaVersion: 1
  base: string
  head: string
  runner: string
  oracle: DifferentialOracle
  cases: DifferentialCase[]
  controls: DifferentialCase[]
}

export interface DifferentialOracle {
  kind: 'assertion' | 'round-trip' | 'contract'
  source: string
}

export interface DifferentialFinding {
  group: string
  path: string
  line: number
  input: unknown
  expected: unknown
  actual: unknown
  oracle: DifferentialOracle
  evidenceIds: string[]
  cleanControlIds: string[]
}

const sha = /^[a-f0-9]{40}$/i
const MAX_REPORT_BYTES = 1024 * 1024
const MAX_ROWS = 100
const MAX_RUNS = 5
const MAX_VALUE_BYTES = 16 * 1024

function boundedJson(value: unknown): boolean {
  try {
    const serialized = JSON.stringify(value)
    return (
      serialized !== undefined &&
      Buffer.byteLength(serialized) <= MAX_VALUE_BYTES
    )
  } catch {
    return false
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

function validLabel(value: unknown, maxLength: number): value is string {
  return (
    typeof value === 'string' &&
    value.trim().length > 0 &&
    value.length <= maxLength
  )
}

function validRelativePath(value: unknown): value is string {
  if (
    typeof value !== 'string' ||
    value.length === 0 ||
    value.length > 4096 ||
    value.startsWith('/') ||
    value.includes('\\')
  ) {
    return false
  }
  return value
    .split('/')
    .every(part => part.length > 0 && part !== '..' && part !== '.')
}

function validRuns(value: unknown): value is unknown[] {
  return (
    Array.isArray(value) &&
    value.length >= 2 &&
    value.length <= MAX_RUNS &&
    value.every(boundedJson)
  )
}

function validCase(value: unknown): value is DifferentialCase {
  if (!isRecord(value)) {
    return false
  }
  const row = value as Partial<DifferentialCase>
  return (
    validLabel(row.id, 128) &&
    validLabel(row.group, 128) &&
    validRelativePath(row.path) &&
    Number.isSafeInteger(row.line) &&
    row.line! > 0 &&
    Object.hasOwn(row, 'input') &&
    boundedJson(row.input) &&
    Object.hasOwn(row, 'expected') &&
    boundedJson(row.expected) &&
    validRuns(row.base) &&
    validRuns(row.head)
  )
}

export function stableValues(values: unknown[]): boolean {
  return (
    values.length >= 2 &&
    values.every(value => isDeepStrictEqual(value, values[0]))
  )
}

export function isCleanControl(row: DifferentialCase): boolean {
  return (
    stableValues(row.base) &&
    stableValues(row.head) &&
    isDeepStrictEqual(row.base[0], row.expected) &&
    isDeepStrictEqual(row.head[0], row.expected)
  )
}

export function isDifferentialRegression(row: DifferentialCase): boolean {
  return (
    stableValues(row.base) &&
    stableValues(row.head) &&
    isDeepStrictEqual(row.base[0], row.expected) &&
    !isDeepStrictEqual(row.head[0], row.expected) &&
    !isDeepStrictEqual(row.base[0], row.head[0])
  )
}

function validateRevisionPair(report: Partial<DifferentialReport>): void {
  assert(
    report.schemaVersion === 1,
    'Unsupported differential evidence version',
  )
  assert(
    typeof report.base === 'string' && sha.test(report.base),
    'Expected a pinned base commit SHA',
  )
  assert(
    typeof report.head === 'string' && sha.test(report.head),
    'Expected a pinned head commit SHA',
  )
  assert(
    report.base.toLowerCase() !== report.head.toLowerCase(),
    'Base and head commits must differ',
  )
}

function validateReportMetadata(report: Partial<DifferentialReport>): void {
  assert(
    typeof report.runner === 'string' &&
      report.runner.trim() &&
      report.runner.length <= 256 &&
      !/[\r\n\0]/.test(report.runner),
    'Expected the differential runner name',
  )
  assert(
    report.oracle &&
      ['assertion', 'round-trip', 'contract'].includes(report.oracle.kind) &&
      typeof report.oracle.source === 'string' &&
      report.oracle.source.trim().length > 0 &&
      report.oracle.source.length <= 2048 &&
      !/[\r\n\0]/.test(report.oracle.source),
    'Expected an independent assertion, round-trip, or contract oracle',
  )
}

function validateReportRows(report: Partial<DifferentialReport>): void {
  assert(
    Array.isArray(report.cases) &&
      report.cases.length > 0 &&
      report.cases.length <= MAX_ROWS &&
      report.cases.every(validCase),
    'Expected differential cases with two or more base and head runs',
  )
  assert(
    Array.isArray(report.controls) &&
      report.controls.length > 0 &&
      report.controls.length <= MAX_ROWS &&
      report.controls.every(validCase),
    'Expected matched clean controls',
  )
}

export function validateDifferentialReport(value: unknown): DifferentialReport {
  assert(isRecord(value), 'Expected a differential evidence object')
  const report = value as Partial<DifferentialReport>
  validateRevisionPair(report)
  validateReportMetadata(report)
  validateReportRows(report)
  const ids = new Set<string>()
  for (const row of [...(report.cases ?? []), ...(report.controls ?? [])]) {
    assert(!ids.has(row.id), 'Differential case IDs must be unique')
    ids.add(row.id)
  }
  return report as DifferentialReport
}

export async function readDifferentialReport(
  file: string,
): Promise<DifferentialReport> {
  const source = await readFile(file)
  assert(
    source.byteLength <= MAX_REPORT_BYTES,
    'Differential evidence exceeds the 1 MiB limit',
  )
  return validateDifferentialReport(JSON.parse(source.toString('utf8')))
}

export function verifiedDifferentialFindings(
  report: DifferentialReport,
): DifferentialFinding[] {
  const findings: DifferentialFinding[] = []
  const locations = new Set(
    report.cases.map(row => JSON.stringify([row.group, row.path, row.line])),
  )
  for (const key of locations) {
    const [group, path, line] = JSON.parse(key) as [string, string, number]
    const candidates = report.cases.filter(
      row =>
        row.group === group &&
        row.path === path &&
        row.line === line &&
        isDifferentialRegression(row),
    )
    if (!candidates.length) {
      continue
    }
    const candidateInputs = candidates.map(row => JSON.stringify(row.input))
    const seenControls = new Set<string>()
    const controls = report.controls.filter(row => {
      const input = JSON.stringify(row.input)
      if (
        row.group !== group ||
        row.path !== path ||
        row.line !== line ||
        candidateInputs.includes(input) ||
        seenControls.has(input) ||
        !isCleanControl(row)
      ) {
        return false
      }
      seenControls.add(input)
      return true
    })
    if (controls.length < 2) {
      continue
    }
    const first = candidates[0]!
    findings.push({
      group,
      path,
      line,
      input: first.input,
      expected: first.expected,
      actual: first.head[0],
      oracle: report.oracle,
      evidenceIds: candidates.map(candidate => candidate.id),
      cleanControlIds: controls.map(control => control.id),
    })
  }
  return findings
}

export function changedHeadLines(diff: string): Map<string, Set<number>> {
  const result = new Map<string, Set<number>>()
  let path: string | undefined
  let line = 0
  for (const row of diff.split('\n')) {
    if (row.startsWith('+++ b/')) {
      path = row.slice('+++ b/'.length)
      continue
    }
    const hunk = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(row)
    if (hunk) {
      line = Number(hunk[1])
      continue
    }
    if (!path || !row || row.startsWith('\\')) {
      continue
    }
    if (row.startsWith('+') && !row.startsWith('+++')) {
      const lines = result.get(path) ?? new Set<number>()
      lines.add(line)
      result.set(path, lines)
      line++
    } else if (row.startsWith(' ')) {
      line++
    }
  }
  return result
}

export function assertFindingsOnChangedLines(
  findings: DifferentialFinding[],
  lines: Map<string, Set<number>>,
): void {
  for (const finding of findings) {
    assert(
      lines.get(finding.path)?.has(finding.line),
      `Differential evidence location is not an added or changed line: ${finding.path}:${finding.line}`,
    )
  }
}

export function formatDifferentialFinding(
  finding: DifferentialFinding,
): string {
  return (
    `${finding.path}:${finding.line} — input ${JSON.stringify(finding.input)} ` +
    `returned ${JSON.stringify(finding.expected)} on base and ${JSON.stringify(finding.actual)} on head ` +
    `(reproduced by ${finding.evidenceIds.length} cases; ${finding.cleanControlIds.length} clean controls; ` +
    `${finding.oracle.kind} oracle: ${JSON.stringify(finding.oracle.source)}).`
  )
}

export async function main(args = process.argv.slice(2), cwd = process.cwd()) {
  const [file] = args
  assert(
    args.length === 1 && file,
    'Usage: node scripts/pullfrog/check/differential.mts <evidence.json>',
  )
  const report = await readDifferentialReport(file)
  const diff = execFileSync(
    'git',
    [
      '--no-replace-objects',
      'diff',
      '--no-ext-diff',
      '--no-color',
      '--unified=0',
      report.base,
      report.head,
      '--',
    ],
    { cwd, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 },
  )
  const findings = verifiedDifferentialFindings(report)
  assertFindingsOnChangedLines(findings, changedHeadLines(diff))
  console.log(
    JSON.stringify(
      {
        base: report.base,
        head: report.head,
        runner: report.runner,
        findings,
        suppressed: report.cases.length - findings.length,
      },
      null,
      2,
    ),
  )
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(), SCRIPT_META)
}
