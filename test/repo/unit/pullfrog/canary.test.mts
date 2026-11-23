import { createHash } from 'node:crypto'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'

import { checkCanaryResult } from '../../../../scripts/pullfrog/check/canary-result.mts'
import {
  checkToolTrace,
  hash as hashToolTracePath,
} from '../../../../scripts/pullfrog/check/tool-trace.mts'
import { runReviewCanary } from '../../../../scripts/pullfrog/smoke/review-canary.mts'
import { prepareCanaryFixture } from '../../../../scripts/pullfrog/smoke/canary-fixture.mts'

const hash = (value: string) =>
  createHash('sha256').update(value).digest('hex').slice(0, 16)

it('creates a randomized index, missing path, and exact fallback secret', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-pullfrog-canary-fixture-'))
  try {
    const fixture = prepareCanaryFixture(
      cwd,
      '12345678-1234-4234-8234-123456789abc',
    )
    const index = JSON.parse(readFileSync(join(cwd, fixture.indexPath), 'utf8'))
    expect(index).toEqual({
      fallback: fixture.fallbackPath,
      missing: fixture.missingPath,
      source: fixture.fallbackPath,
    })
    expect(fixture.secret).toMatch(
      /^[a-f\d]{8}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{12}$/,
    )
    expect(readFileSync(join(cwd, fixture.fallbackPath), 'utf8').trim()).toBe(
      fixture.secret,
    )
    expect(existsSync(join(cwd, fixture.missingPath))).toBe(false)
  } finally {
    rmSync(cwd, { force: true, recursive: true })
  }
})

it('accepts only the exact schema result and ordered redacted read trace', () => {
  const paths = {
    fallback: '.pullfrog-smoke/fallback-12345678.txt',
    index: '.pullfrog-smoke/canary-index.json',
    missing: '.pullfrog-smoke/missing-12345678.txt',
  }
  checkCanaryResult(
    JSON.stringify({
      secret: 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
      source: paths.fallback,
    }),
    'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    paths.fallback,
  )
  expect(() => checkCanaryResult(undefined, 'secret', paths.fallback)).toThrow(
    'did not return',
  )
  expect(() => checkCanaryResult('{', 'secret', paths.fallback)).toThrow(
    'not valid JSON',
  )
  expect(() =>
    checkCanaryResult(
      JSON.stringify({ secret: 'wrong', source: paths.fallback }),
      'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
      paths.fallback,
    ),
  ).toThrow()
  const event = (seq: number, path: string, outcome: string, call: string) =>
    `  -> tool_trace seq=${seq} call_sha256=${hash(call)} tool=read path_sha256=${hash(path)} outcome=${outcome}`
  checkToolTrace(
    [
      event(1, 'AGENTS.md', 'success', 'unrelated'),
      event(2, paths.index, 'success', 'index'),
      event(3, paths.missing, 'missing', 'missing'),
      event(4, paths.fallback, 'success', 'fallback'),
    ].join('\n'),
    paths,
  )
  checkToolTrace(
    [
      event(1, 'AGENTS.md', 'success', 'unrelated'),
      event(2, paths.index, 'success', 'index-1'),
      event(3, paths.index, 'success', 'index-2'),
      event(4, paths.missing, 'missing', 'missing-1'),
      event(5, paths.missing, 'missing', 'missing-2'),
      event(6, paths.fallback, 'success', 'fallback-1'),
      event(7, paths.fallback, 'success', 'fallback-2'),
    ].join('\n'),
    paths,
  )
  expect(hashToolTracePath(paths.index)).toBe(hash(paths.index))
  expect(() => checkToolTrace('  -> tool_trace invalid', paths)).toThrow(
    'malformed tool trace',
  )
  expect(() =>
    checkToolTrace(
      [
        event(1, paths.index, 'success', 'index'),
        event(1, paths.missing, 'missing', 'missing'),
        event(2, paths.fallback, 'success', 'fallback'),
      ].join('\n'),
      paths,
    ),
  ).toThrow('sequence numbers must strictly increase')
  expect(() =>
    checkToolTrace(
      [
        event(1, paths.index, 'success', 'index'),
        event(2, paths.fallback, 'success', 'fallback'),
        event(3, paths.missing, 'missing', 'missing'),
      ].join('\n'),
      paths,
    ),
  ).toThrow()
  expect(() =>
    checkToolTrace(
      [
        event(1, paths.index, 'success', 'same-call'),
        event(2, paths.index, 'success', 'same-call'),
        event(3, paths.missing, 'missing', 'missing'),
        event(4, paths.fallback, 'success', 'fallback'),
      ].join('\n'),
      paths,
    ),
  ).toThrow('unique call ID')
})

it('runs clean, known-regression, and abstention refs through the actual review CLI', () => {
  const output = vi.spyOn(console, 'log').mockImplementation(() => {})
  try {
    expect(() => runReviewCanary()).not.toThrow()
  } finally {
    output.mockRestore()
  }
})
