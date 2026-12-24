import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'

import {
  compareModels,
  parseAssertionProposal,
  parseAssertionResponse,
  runSerialABBA,
} from '../../../scripts/pullfrog/check/adapter.mts'
import {
  assertionKey,
  measurePrecision,
  parseReviewRanges,
} from '../../../scripts/pullfrog/check/precision.mts'

it('measures serial AB/BA lanes independently with stable identities', async () => {
  const ticks = [0, 5, 10, 17, 25, 30, 40, 46]
  const calls: string[] = []
  const runs = await runSerialABBA(
    async lane => {
      calls.push(lane)
      return { claim: `${lane}-same` }
    },
    () => ticks.shift()!,
  )
  expect(calls).toEqual(['unmodified', 'adapter', 'adapter', 'unmodified'])
  expect(runs.map(row => row.elapsedMs)).toEqual([5, 7, 5, 6])
  expect(runs[0]!.identity).toBe(runs[3]!.identity)
  expect(runs[1]!.identity).toBe(runs[2]!.identity)
})

describe('scores only independently labeled assertions using the publishable review path', () => {
  const path = 'scope.mjs'
  const test = 'scope.test.mjs'
  const regression = { path, test, line: 4, label: 'regression' as const }
  const clean = { path, test, line: 5, label: 'clean' as const }
  const unsupportedPath = 'utilities.ts'

  let cwd = ''
  let base = ''
  let head = ''
  let missedBase = ''
  let missedHead = ''
  let changedTestHead = ''
  let nextHead = ''

  beforeAll(() => {
    cwd = mkdtempSync(join(tmpdir(), 'aiah-precision-'))
    const git = (...args: string[]) =>
      execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
    const commit = () => {
      git('add', '.')
      git(
        '-c',
        'user.name=Test',
        '-c',
        'user.email=test@example.invalid',
        '-c',
        'commit.gpgsign=false',
        'commit',
        '-qm',
        'fixture',
      )
      return git('rev-parse', 'HEAD')
    }
    const write = (file: string, content: string) =>
      writeFileSync(join(cwd, file), content)

    git('init', '-q')
    write(
      path,
      'export function scope(path) {\n  return path.startsWith("/docs/")\n}\n',
    )
    write(
      test,
      [
        "import { test } from 'node:test'",
        "import assert from 'node:assert/strict'",
        "import { scope } from './scope.mjs'",
        "test('boundary', () => { assert.strictEqual(scope('/docs-old'), false) })",
        "test('inside', () => { assert.strictEqual(scope('/docs/a'), true) })",
        "test('already failing', () => { assert.strictEqual(scope('/other'), true) })",
        '',
      ].join('\n'),
    )
    base = commit()
    write(
      path,
      'export function scope(path) {\n  return path.startsWith("/docs")\n}\n',
    )
    head = commit()

    // These nearby test files mention the symbol without importing it. They
    // consume the default discovery slots but cannot provide a proof.
    for (let index = 0; index < 48; index++) {
      write(`a${index}-scope.test.mjs`, '// scope\n')
    }
    write(
      path,
      'export function scope(path) {\n  return path.startsWith("/docs/")\n}\n',
    )
    missedBase = commit()
    write(
      path,
      'export function scope(path) {\n  return path.startsWith("/doc")\n}\n',
    )
    missedHead = commit()
    write(
      test,
      [
        "import { test } from 'node:test'",
        "import assert from 'node:assert/strict'",
        "import { scope } from './scope.mjs'",
        "test('boundary', () => { assert.strictEqual(scope('/doc-old'), false) })",
        "test('inside', () => { assert.strictEqual(scope('/docs/a'), true) })",
        '',
      ].join('\n'),
    )
    changedTestHead = commit()

    write(unsupportedPath, 'export const mode = "new"\n')
    write(test, '// Oversized test blob\n' + ' '.repeat(256 * 1024))
    nextHead = commit()
  })

  afterAll(() => {
    if (cwd) {
      rmSync(cwd, { recursive: true, force: true })
    }
  })

  it('scores precision, recall, clean replays, and unreviewed assertions', async () => {
    expect(
      await measurePrecision(cwd, [
        { base, head, labels: [regression, { ...clean, line: 6 }] },
      ]),
    ).toMatchObject({
      confirmed: 1,
      replayedCleanLabels: 0,
      gatePassed: false,
    })
    expect(
      await measurePrecision(cwd, [
        { base, head, labels: [regression, clean] },
      ]),
    ).toMatchObject({
      confirmed: 1,
      falseAlarms: 0,
      unreviewed: 0,
      replayedCleanLabels: 1,
      precision: 1,
      recall: 1,
      gatePassed: true,
      ranges: [
        {
          labelOutcomes: [
            {
              id: assertionKey(regression),
              expected: 'regression',
              replay: 'regression',
            },
            {
              id: assertionKey(clean),
              expected: 'clean',
              replay: 'clean',
            },
          ],
        },
      ],
    })
    expect(
      await measurePrecision(cwd, [
        { base, head, labels: [regression, { ...clean, line: 9 }] },
      ]),
    ).toMatchObject({
      confirmed: 1,
      cleanLabels: 1,
      replayedCleanLabels: 0,
      gatePassed: false,
    })
    expect(
      await measurePrecision(cwd, [
        {
          base,
          head,
          labels: [
            { ...regression, label: 'clean' },
            { ...clean, label: 'regression' },
          ],
        },
      ]),
    ).toMatchObject({
      confirmed: 0,
      falseAlarms: 1,
      missed: 1,
      precision: 0,
      recall: 0,
      gatePassed: false,
      ranges: [
        {
          missed: [
            {
              ...clean,
              label: 'regression',
              testSource: 'unchanged',
              sourceHunks: 1,
              replayedHunks: 1,
              sourceAbstentionReasons: [],
            },
          ],
        },
      ],
    })
    expect(
      await measurePrecision(cwd, [{ base, head, labels: [] }]),
    ).toMatchObject({
      confirmed: 0,
      falseAlarms: 0,
      unreviewed: 1,
      precision: null,
      recall: null,
      gatePassed: false,
    })
  })

  it('compares unmodified and adapter model proposals and traces unlocated claims', async () => {
    const request = vi.fn<typeof fetch>(async (input, init) => {
      if (String(input).endsWith('/input_tokens')) {
        return Response.json({ input_tokens: 700 })
      }
      const { messages } = JSON.parse(String(init?.body))
      expect(messages[0].content).toContain('exact line number')
      expect(JSON.parse(messages[1].content)).not.toHaveProperty('labels')
      return Response.json({
        choices: [
          {
            finish_reason: 'stop',
            message: {
              content: JSON.stringify({
                verdict: 'regression',
                assertion: { test, line: 4 },
              }),
            },
          },
        ],
      })
    })
    vi.stubGlobal('fetch', request)
    try {
      expect(
        await compareModels(
          cwd,
          [{ base, head, labels: [regression, clean] }],
          'http://127.0.0.1:8001/v1',
          'http://127.0.0.1:8002/v1',
        ),
      ).toMatchObject({ adapterGate: { gain: 0, passed: false } })
    } finally {
      vi.unstubAllGlobals()
    }
    expect(
      await measurePrecision(cwd, [
        {
          base,
          head,
          labels: [regression, clean],
          proposals: {
            unmodified: [],
            adapter: [regression, regression, clean, { ...clean, line: 99 }],
          },
        },
      ]),
    ).toMatchObject({
      adapterGate: { gain: 0, passed: false },
      ranges: [
        {
          comparison: {
            unmodified: { confirmed: 1 },
            adapter: { confirmed: 1, falseAlarms: [], unreviewed: [] },
            traces: {
              unmodified: [],
              adapter: [
                {
                  index: 0,
                  expected: 'regression',
                  verification: { kind: 'regression' },
                },
                {
                  index: 1,
                  expected: 'regression',
                  verification: { kind: 'regression' },
                },
                {
                  index: 2,
                  expected: 'clean',
                  verification: { kind: 'clean' },
                },
                {
                  index: 3,
                  verification: { kind: 'unsupported' },
                },
              ],
            },
          },
          labels: [regression, clean],
          verifiedFindings: [{ path, test, line: 4 }],
        },
      ],
    })
    expect(
      await measurePrecision(cwd, [
        {
          base,
          head,
          labels: [regression, clean],
          proposals: { unmodified: [], adapter: [regression] },
          unlocatedClaims: {
            unmodified: [],
            adapter: [
              { index: 0, reason: 'missing-or-invalid-assertion-locator' },
            ],
          },
        },
      ]),
    ).toMatchObject({
      adapterGate: { passed: false },
      ranges: [
        {
          comparison: {
            unlocatedClaims: {
              adapter: [{ reason: 'missing-or-invalid-assertion-locator' }],
            },
          },
        },
      ],
    })
  })

  it('tracks replayable baseline misses across saturated discovery slots and mixed adapter claims', async () => {
    expect(
      await measurePrecision(cwd, [
        {
          base,
          head,
          labels: [regression, clean],
          proposals: { unmodified: [], adapter: [] },
        },
        {
          base: missedBase,
          head: missedHead,
          labels: [regression, clean],
          proposals: { unmodified: [], adapter: [regression] },
        },
        {
          base: missedBase,
          head: changedTestHead,
          labels: [regression],
          proposals: { unmodified: [], adapter: [regression] },
        },
      ]),
    ).toMatchObject({
      adapterGate: { gain: 1, passed: false },
      replayableBaselineMisses: 1,
      ranges: [
        { comparison: { unmodified: { confirmed: 1 } } },
        { replayedCleanLabels: 1, comparison: { adapter: { confirmed: 1 } } },
        { comparison: { adapter: { confirmed: 0 } } },
      ],
    })
    const mixedAdapterClaims = await measurePrecision(cwd, [
      {
        base: missedBase,
        head: missedHead,
        labels: [regression, clean],
        proposals: {
          unmodified: [],
          adapter: [regression, clean, { ...clean, line: 99 }],
        },
      },
    ])
    expect(mixedAdapterClaims).toMatchObject({
      adapterGate: { gain: 1, passed: false },
      ranges: [
        {
          comparison: {
            traces: {
              adapter: [
                {
                  expected: 'regression',
                  verification: { kind: 'regression' },
                },
                { expected: 'clean', verification: { kind: 'clean' } },
                { verification: { kind: 'unsupported' } },
              ],
            },
          },
        },
      ],
    })
  })

  it('records abstention reasons for unsupported module formats and unavailable tests', async () => {
    expect(
      await measurePrecision(cwd, [
        {
          base,
          head: nextHead,
          labels: [
            { ...regression, path: unsupportedPath },
            { ...regression, test: 'absent.test.mjs' },
          ],
        },
      ]),
    ).toMatchObject({
      missed: 2,
      ranges: [
        {
          missed: [
            {
              path: unsupportedPath,
              testSource: 'changed',
              sourceHunks: 1,
              replayedHunks: 0,
              sourceAbstentionReasons: ['moduleFormat'],
            },
            { test: 'absent.test.mjs', testSource: 'unavailable' },
          ],
        },
      ],
    })
  })
})

it('accepts only a regression with a concrete assertion location', () => {
  const assertion = { test: 'scope.test.mjs', line: 4 }
  expect(
    parseAssertionProposal(
      'scope.mjs',
      JSON.stringify({ verdict: 'regression', assertion, path: 'other.mjs' }),
    ),
  ).toEqual({ path: 'scope.mjs', ...assertion })
  expect(
    parseAssertionProposal(
      'scope.mjs',
      JSON.stringify({ verdict: 'unknown', assertion }),
    ),
  ).toBeUndefined()
  expect(parseAssertionProposal('scope.mjs', 'invalid')).toBeUndefined()
})

it('records explicit regression verdicts without valid assertion locators', () => {
  for (const assertion of [undefined, { test: 'scope.test.mjs', line: 0 }]) {
    const response = parseAssertionResponse(
      'scope.mjs',
      JSON.stringify({ verdict: 'regression', assertion }),
    )
    expect(response).toMatchObject({
      unlocatedClaim: 'missing-or-invalid-assertion-locator',
    })
    expect(response).not.toHaveProperty('proposal')
  }
})

it('rejects duplicate labels and missing verdicts', () => {
  const base = '1'.repeat(40),
    head = '2'.repeat(40)
  const label = {
    path: 'scope.mjs',
    test: 'scope.test.mjs',
    line: 4,
    label: 'clean',
  }
  expect(() =>
    parseReviewRanges([{ base, head, labels: [label, label] }]),
  ).toThrow('Duplicate assertion')
  expect(() =>
    parseReviewRanges([
      { base, head, labels: [{ ...label, label: undefined }] },
    ]),
  ).toThrow('regression or clean')
})
