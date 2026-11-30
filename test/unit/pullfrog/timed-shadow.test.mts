import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'

import {
  identityResult,
  main,
  parseTimedResponseLedger,
  runSerialABBA,
} from '../../../scripts/pullfrog/check/adapter.mts'

it('keeps verdict locators in identity while excluding raw response prose', async () => {
  const sourceUnit = { path: 'changed.mjs', line: 9, side: 'head' as const }
  const parsed = {
    lane: 'adapter' as const,
    sourceUnit,
    parsed: {
      verdict: 'regression' as const,
      locator: { path: sourceUnit.path, test: 'changed.test.mjs', line: 4 },
    },
  }
  expect(
    parseTimedResponseLedger(
      sourceUnit.path,
      sourceUnit.line,
      sourceUnit.side,
      'adapter',
      '{"verdict":"regression","assertion":{"test":"changed.test.mjs","line":4}}',
    ),
  ).toMatchObject(parsed)
  expect(
    parseTimedResponseLedger(
      sourceUnit.path,
      sourceUnit.line,
      sourceUnit.side,
      'adapter',
      '{"verdict":"regression"}',
    ).parsed,
  ).toEqual({ verdict: 'regression', locatorStatus: 'missing-or-invalid' })

  const ticks = [0, 1, 2, 3, 4, 5, 6, 7]
  let response = 0
  const runs = await runSerialABBA(
    async lane => ({
      stable: 'same parsed outcome',
      responseLedger: [
        { ...parsed, lane, rawResponse: `response ${response++}` },
      ],
    }),
    () => ticks.shift()!,
  )
  expect(identityResult(runs[0]!.result)).toEqual(
    identityResult(runs[3]!.result),
  )
  expect(runs[0]!.identity).toBe(runs[3]!.identity)
  expect(runs[0]!.result.responseLedger[0]!.rawResponse).not.toBe(
    runs[3]!.result.responseLedger[0]!.rawResponse,
  )
})

it('runs paired model timed shadows with the expected evidence envelope', async () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-timed-shadow-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const commit = () => {
    git('add', '.')
    git(
      '-c',
      'user.name=Test',
      '-c',
      'user.email=test@example.invalid',
      'commit',
      '-qm',
      'fixture',
    )
    return git('rev-parse', 'HEAD')
  }
  const output: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn<typeof fetch>(async input => {
      const url = new URL(String(input))
      return url.pathname.endsWith('/input_tokens')
        ? Response.json({ input_tokens: 100 })
        : Response.json({
            choices: [
              {
                finish_reason: 'stop',
                message: { content: '{"verdict":"no finding"}' },
              },
            ],
          })
    }),
  )
  vi.spyOn(console, 'log').mockImplementation(message =>
    output.push(String(message)),
  )
  vi.stubEnv('AIAH_CONTEXT', '12000')
  try {
    git('init', '-q')
    writeFileSync(join(cwd, 'changed.mjs'), 'export const value = 1\n')
    const base = commit()
    writeFileSync(join(cwd, 'changed.mjs'), 'export const value = 2\n')
    const head = commit()
    const corpus = join(cwd, 'corpus.json')
    writeFileSync(corpus, JSON.stringify([{ base, head, labels: [] }]))

    output.length = 0
    const code = await main([
      corpus,
      '--repo',
      cwd,
      '--unmodified-url',
      'http://127.0.0.1:8120/v1',
      '--adapter-url',
      'http://127.0.0.1:8121/v1',
      '--timed-shadow',
    ])
    expect(code).toBe(1)
    const report = JSON.parse(output.at(-1)!)
    expect(report.timingEvidence).toMatchObject({
      scope: 'local-whole-pr-shadow',
      production: false,
      protocol: 'serial-abba',
      ranges: [
        {
          base,
          head,
          runs: [
            { lane: 'unmodified' },
            { lane: 'adapter' },
            { lane: 'adapter' },
            { lane: 'unmodified' },
          ],
        },
      ],
    })
    const runs = report.timingEvidence.ranges[0].runs
    expect(runs).toHaveLength(4)
    for (const run of runs) {
      expect(run.responseLedger).toHaveLength(1)
      expect(run.responseLedger[0]).toMatchObject({
        lane: run.lane,
        sourceUnit: { path: 'changed.mjs', line: 1, side: 'head' },
        rawResponse: '{"verdict":"no finding"}',
        parsed: { verdict: 'no finding' },
      })
    }
  } finally {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    vi.unstubAllEnvs()
    rmSync(cwd, { recursive: true, force: true })
  }
})
