import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, expect, it, vi } from 'vitest'

import {
  assertFindingsOnChangedLines,
  changedHeadLines,
  formatDifferentialFinding,
  isCleanControl,
  isDifferentialRegression,
  main,
  stableValues,
  validateDifferentialReport,
  verifiedDifferentialFindings,
} from '../../../scripts/pullfrog/check/differential.mts'

const base = 'a'.repeat(40)
const head = 'b'.repeat(40)
const positive = {
  id: 'space-at-boundary',
  group: 'unicode-folding',
  path: 'Lib/email/_header_value_parser.py',
  line: 2967,
  input: 'A'.repeat(69) + ' é',
  expected: 'A'.repeat(69) + ' é',
  base: ['A'.repeat(69) + ' é', 'A'.repeat(69) + ' é'],
  head: ['A'.repeat(69) + '  é', 'A'.repeat(69) + '  é'],
}
const control = {
  id: 'three-spaces-control',
  group: positive.group,
  path: positive.path,
  line: positive.line,
  input: 'A'.repeat(69) + '   é',
  expected: 'A'.repeat(69) + '   é',
  base: ['A'.repeat(69) + '   é', 'A'.repeat(69) + '   é'],
  head: ['A'.repeat(69) + '   é', 'A'.repeat(69) + '   é'],
}
const control2 = {
  ...control,
  id: 'two-spaces-control',
  input: 'A'.repeat(69) + '  é',
  expected: 'A'.repeat(69) + '  é',
  base: ['A'.repeat(69) + '  é', 'A'.repeat(69) + '  é'],
  head: ['A'.repeat(69) + '  é', 'A'.repeat(69) + '  é'],
}
const report = {
  schemaVersion: 1 as const,
  base,
  head,
  runner: 'python-email-header-probe',
  oracle: {
    kind: 'round-trip' as const,
    source: 'Subject parser preserves the original value',
  },
  cases: [positive],
  controls: [control, control2],
}

const temporary: string[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const path of temporary.splice(0)) {
    rmSync(path, { recursive: true, force: true })
  }
})

it('accepts only stable repeated observations', () => {
  expect(stableValues(['same', 'same'])).toBe(true)
  expect(stableValues(['same', 'different'])).toBe(false)
  expect(stableValues(['single'])).toBe(false)
  expect(isDifferentialRegression(positive)).toBe(true)
  expect(isCleanControl(control)).toBe(true)
  expect(isCleanControl(positive)).toBe(false)
})

it('validates pinned revisions and unique, replayable case records', () => {
  expect(validateDifferentialReport(report)).toEqual(report)
  expect(() => validateDifferentialReport({ ...report, head: base })).toThrow(
    'Base and head commits must differ',
  )
  expect(() =>
    validateDifferentialReport({
      ...report,
      cases: [{ ...positive, base: ['one'] }],
    }),
  ).toThrow('two or more base and head runs')
  expect(() => validateDifferentialReport({ ...report, controls: [] })).toThrow(
    'matched clean controls',
  )
  expect(() =>
    validateDifferentialReport({ ...report, oracle: undefined }),
  ).toThrow('independent assertion')
  expect(() =>
    validateDifferentialReport({
      ...report,
      cases: [positive, { ...positive }],
    }),
  ).toThrow('IDs must be unique')
  expect(() =>
    validateDifferentialReport({
      ...report,
      cases: [{ ...positive, path: '../outside.py' }],
    }),
  ).toThrow('two or more base and head runs')
})

it('requires a same-group clean control and emits one finding per changed location', () => {
  expect(verifiedDifferentialFindings(report)).toEqual([
    {
      group: positive.group,
      path: positive.path,
      line: positive.line,
      input: positive.input,
      expected: positive.expected,
      actual: positive.head[0],
      oracle: report.oracle,
      evidenceIds: [positive.id],
      cleanControlIds: [control.id, control2.id],
    },
  ])
  expect(
    verifiedDifferentialFindings({ ...report, controls: [] } as never),
  ).toEqual([])
  expect(
    verifiedDifferentialFindings({ ...report, controls: [control, control] }),
  ).toEqual([])
  expect(
    verifiedDifferentialFindings({
      ...report,
      controls: [
        { ...control, path: 'other.py' },
        { ...control2, path: 'other.py' },
      ],
    }),
  ).toEqual([])
  expect(
    verifiedDifferentialFindings({
      ...report,
      cases: [{ ...positive, head: ['flaky', 'stable'] }],
    }),
  ).toEqual([])
})

it('maps added lines from zero-context Git diffs and checks finding locations', () => {
  const lines = changedHeadLines(
    [
      'diff --git a/src/review.py b/src/review.py',
      '--- a/src/review.py',
      '+++ b/src/review.py',
      '@@ -4,2 +4,3 @@',
      ' old line',
      '+new line',
      ' next line',
      '',
    ].join('\n'),
  )
  expect([...lines.get('src/review.py')!]).toEqual([5])
  const findings = verifiedDifferentialFindings(report)
  expect(() => assertFindingsOnChangedLines(findings, lines)).toThrow(
    'not an added or changed line',
  )
  expect(() =>
    assertFindingsOnChangedLines(
      findings,
      new Map([[positive.path, new Set([positive.line])]]),
    ),
  ).not.toThrow()
  expect(formatDifferentialFinding(findings[0]!)).toContain(
    'returned "' + positive.expected + '" on base',
  )
  expect(formatDifferentialFinding(findings[0]!)).toContain('round-trip oracle')
})

it('runs the evidence CLI only when the cited line is changed in the pinned range', async () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-differential-'))
  temporary.push(cwd)
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, stdio: 'ignore' })
  git('init', '-q')
  git('config', 'user.name', 'Aiah Test')
  git('config', 'user.email', 'aiah-test@example.invalid')
  writeFileSync(join(cwd, 'review.py'), 'def value():\n    return 1\n')
  git('add', '.')
  git('commit', '-qm', 'base')
  const rangeBase = execFileSync('git', ['rev-parse', 'HEAD'], {
    cwd,
    encoding: 'utf8',
  }).trim()
  writeFileSync(join(cwd, 'review.py'), 'def value():\n    return 2\n')
  git('add', '.')
  git('commit', '-qm', 'head')
  const rangeHead = execFileSync('git', ['rev-parse', 'HEAD'], {
    cwd,
    encoding: 'utf8',
  }).trim()
  const evidencePath = join(cwd, 'evidence.json')
  writeFileSync(
    evidencePath,
    JSON.stringify({
      ...report,
      base: rangeBase,
      head: rangeHead,
      cases: [{ ...positive, path: 'review.py', line: 2 }],
      controls: [
        { ...control, path: 'review.py', line: 2 },
        { ...control2, path: 'review.py', line: 2 },
      ],
    }),
  )
  const log = vi.spyOn(console, 'log').mockImplementation(() => undefined)
  await main([evidencePath], cwd)
  expect(log).toHaveBeenCalledOnce()
  expect(log.mock.calls[0]![0]).toContain('space-at-boundary')
  writeFileSync(
    evidencePath,
    JSON.stringify({ ...report, base: rangeBase, head: rangeHead }),
  )
  await expect(main([evidencePath], cwd)).rejects.toThrow(
    'not an added or changed line',
  )
})
