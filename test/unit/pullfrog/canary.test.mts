import { createHash } from 'node:crypto'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'

import { checkCanaryResult } from '../../../scripts/pullfrog/check/canary/result.mts'
import { checkCanaryLatency } from '../../../scripts/pullfrog/check/canary/latency.mts'
import {
  checkToolTrace,
  hash as hashToolTracePath,
} from '../../../scripts/pullfrog/check/tool-trace.mts'
import { runReviewCanary } from '../../../scripts/pullfrog/smoke/review-canary.mts'
import { prepareCanaryFixture } from '../../../scripts/pullfrog/smoke/canary-fixture.mts'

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
    `  -> tool_trace seq=${seq} call_sha256=${hash(call)} tool=read path_sha256=${hash(path)} outcome=${outcome} request_id=canary-${seq}`
  checkToolTrace(
    [
      event(1, 'AGENTS.md', 'success', 'unrelated'),
      event(2, paths.index, 'success', 'index'),
      event(3, paths.missing, 'missing', 'missing'),
      event(4, paths.fallback, 'success', 'fallback'),
    ].join('\n'),
    paths,
  )
  expect(() =>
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
    ),
  ).toThrow('exactly one read result')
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
  ).toThrow('exactly one read result')
})

it('checks native canary latency by request ID and enforces both budgets', () => {
  const paths = {
    index: '.pullfrog-smoke/canary-index.json',
    missing: '.pullfrog-smoke/missing-12345678.txt',
    fallback: '.pullfrog-smoke/fallback-12345678.txt',
  }
  const request = (
    id: string,
    seq: number,
    path: string,
    outcome: string,
    first: number,
    duration: number,
  ) =>
    [
      `POST /v1/chat/completions model=llama-server turns=5 tools=2 stream=true input~100tok transport=native request_id=${id}`,
      `  -> tool_trace seq=${seq} call_sha256=${hash('call-' + id)} tool=read path_sha256=${hash(path)} outcome=${outcome} request_id=${id}`,
      `  -> first_output_ms=${first} request_id=${id}`,
      `  -> stream_duration_ms=${duration} request_id=${id}`,
      `  -> finish_reason=tool_calls output~20tok transport=native tools=["read"] request_id=${id}`,
    ].join('\n')
  const log = [
    request('canary-request-1', 1, paths.index, 'success', 45_000, 90_000),
    request('canary-request-2', 2, paths.missing, 'missing', 50_000, 95_000),
    request('canary-request-3', 3, paths.fallback, 'success', 50_000, 95_000),
  ].join('\n')
  checkCanaryLatency(log, paths, {
    firstOutputMs: 60_000,
    streamDurationMs: 120_000,
  })
  expect(() =>
    checkCanaryLatency(log, paths, {
      firstOutputMs: 40_000,
      streamDurationMs: 120_000,
    }),
  ).toThrow('over 40000ms')
  expect(() =>
    checkCanaryLatency(
      log.replace('stream_duration_ms=95000', 'stream_duration_ms=190000'),
      paths,
      { firstOutputMs: 60_000, streamDurationMs: 120_000 },
    ),
  ).toThrow('over 120000ms')
  expect(() =>
    checkCanaryLatency(
      log.replace('first_output_ms=45000 request_id=canary-request-1', ''),
      paths,
    ),
  ).toThrow('first_output_ms is missing')
  expect(() =>
    checkCanaryLatency(log.replace('stream=true', 'stream=false'), paths),
  ).toThrow('was not a native stream')
  expect(() =>
    checkCanaryLatency(
      log.replace('outcome=missing', 'outcome=success'),
      paths,
    ),
  ).toThrow('expected missing path')
  expect(() =>
    checkCanaryLatency(
      log + '\n  -> first_output_ms=1 request_id=canary-request-1',
      paths,
    ),
  ).toThrow('Duplicate first_output_ms')
  expect(() =>
    checkCanaryLatency(
      log + '\n  -> stream_duration_ms=1 request_id=canary-request-2',
      paths,
    ),
  ).toThrow('Duplicate stream_duration_ms')
  expect(() =>
    checkCanaryLatency(
      log.replace('stream_duration_ms=90000', 'stream_duration_ms=1000'),
      paths,
    ),
  ).toThrow('first output followed stream completion')
})

it('runs clean, known-regression, and abstention refs through the actual review CLI', () => {
  const output = vi.spyOn(console, 'log').mockImplementation(() => {})
  try {
    expect(() => runReviewCanary()).not.toThrow()
  } finally {
    output.mockRestore()
  }
})
