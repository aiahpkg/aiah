import { execFile, execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { afterEach, expect, it, vi } from 'vitest'

import {
  addHunks,
  askReviewer,
  assess,
  completionUrl,
  fitReview,
  main,
  readChanges,
  reportVerifiedFindings,
  reportDiagnostics,
} from '../../../../scripts/pullfrog/review.mts'

import {
  breaksAssertion,
  checkCommittedAssertion,
  confirmedFinding,
  matchingCalls,
  pairCalls,
} from '../../../../scripts/pullfrog/review/finding.mts'
import {
  applySnapshotHunk,
  snapshotHunkLines,
} from '../../../../scripts/pullfrog/review/verify.mts'

const roots: string[] = []
afterEach(() => {
  vi.unstubAllEnvs()
  for (const root of roots.splice(0)) {
    rmSync(root, { force: true, recursive: true })
  }
})

function fixture() {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-review-'))
  roots.push(cwd)
  function git(...args: string[]) {
    return execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  }
  function write(path: string, body: string | Buffer) {
    writeFileSync(join(cwd, path), body)
  }
  function commit() {
    git('add', '--all')
    git(
      '-c',
      'user.name=Test',
      '-c',
      'user.email=test@example.org',
      '-c',
      'commit.gpgsign=false',
      'commit',
      '-qm',
      'fixture',
    )
    return git('rev-parse', 'HEAD')
  }
  git('init', '-q')
  const name = 'defaults.ts'
  const old =
    'function delay(value: number | undefined) {\n  return value ?? 30;\n}'
  write(name, old)
  return { cwd, write, commit, git, name, old }
}

const unit = {
  path: 'defaults.ts',
  line: 2,
  side: 'head' as const,
  patch:
    '@@ -1,3 +1,3 @@\n function delay(value: number | undefined) {\n-  return value ?? 30;\n+  return value || 30;\n }',
}
const candidate = {
  verdict: 'regression',
  contract: 'preserve a configured delay',
  explanation: 'zero is replaced',
  input: { value: 0 },
  expected: 0,
}

it('pairs unchanged witnesses and applies only a hunk that matches the base snapshot', () => {
  const before = {
    name: 'normalize',
    input: { value: 0 },
    expected: false,
    expression: 'value > 0',
    line: 4,
  }
  const after = { ...before, expression: 'value >= 0' }
  const other = { ...before, input: { value: 1 } }
  expect(pairCalls([before, other], [after])).toEqual([[before, after]])
  expect(pairCalls([before], [{ ...after, expected: true }])).toEqual([])
  const patch =
    '@@ -1,3 +1,3 @@\n export function x() {\n-  return 1\n+  return 2\n }'
  expect(applySnapshotHunk('export function x() {\n  return 1\n}', patch)).toBe(
    'export function x() {\n  return 2\n}',
  )
  expect(applySnapshotHunk('export function x() {\n  return 3\n}', patch)).toBe(
    undefined,
  )
  expect(applySnapshotHunk('first\nsecond\n', '@@ -1,0 +2 @@\n+middle')).toBe(
    'first\nmiddle\nsecond\n',
  )
  expect(applySnapshotHunk('first\n', '@@ -0,0 +1 @@\n+start')).toBe(
    'start\nfirst\n',
  )
  expect(
    applySnapshotHunk('first\n', '@@ -1,2 +1 @@\n-first\n+changed'),
  ).toBeUndefined()
  expect(
    applySnapshotHunk('first\n', '@@ -1 +1,2 @@\n-first\n+changed'),
  ).toBeUndefined()
  expect(
    applySnapshotHunk('first\n', '@@ -2,0 +3 @@\n+past end'),
  ).toBeUndefined()
  expect(
    snapshotHunkLines([
      ' first',
      '-old',
      '+new',
      '\\ No newline at end of file',
    ]),
  ).toEqual({
    before: ['first', 'old'],
    after: ['first', 'new'],
  })
  expect(snapshotHunkLines(['unprefixed'])).toBeUndefined()
})

it('computes both outputs and checks the old result against the caller expectation', () => {
  const result = assess(unit, JSON.stringify(candidate))
  expect(result.status).toBe('candidate')
  expect(JSON.parse(result.detail)).toEqual({
    input: { value: 0 },
    before: 0,
    after: 30,
    claimedContract: candidate.contract,
    suspectedImpact: candidate.explanation,
  })
})

it.each([
  [
    'new behavior fixes the requirement',
    { ...candidate, expected: 30 },
    'old behavior',
  ],
  ['wrong type', { ...candidate, expected: '0' }, 'old behavior'],
  ['absent expectation', { ...candidate, expected: undefined }, 'incomplete'],
  [
    'equal observed values',
    { ...candidate, input: { value: 10 } },
    'no difference',
  ],
  ['insufficient evidence', { ...candidate, contract: '' }, 'incomplete'],
  ['missing bindings', { ...candidate, input: [0] }, 'incomplete'],
  ['missing claim', { verdict: 'unknown' }, 'missing context'],
  [
    'unreplayable input',
    { ...candidate, input: { other: 0 } },
    'outside verifier',
  ],
])('abstains on %s', (_label, result, detail) => {
  expect(assess(unit, JSON.stringify(result))).toEqual({
    status: 'unknown',
    detail: expect.stringContaining(detail),
  })
})

it('distinguishes model-level no finding from gaps and handles fenced JSON', () => {
  expect(assess(unit, '```json\n{"verdict":"no finding"}\n```').status).toBe(
    'no finding',
  )
  expect(assess(unit, 'Approved!').status).toBe('unknown')
  expect(assess(unit, 'x'.repeat(32_769)).status).toBe('unknown')
})

it('isolates hunks, picks the change line and handles added, deleted and binary files', async () => {
  const { cwd, write, commit, name, old } = fixture()
  const padding = '\n// unchanged'.repeat(12)
  write(name, old + padding + '\nconst a = 1\n')
  write('removed.py', 'return list(names)\n')
  const base = commit()
  write(name, old.replace('??', '||') + padding + '\nconst a = 2\n')
  rmSync(join(cwd, 'removed.py'))
  write('file\twith spaces.ts', 'export const version = 1\n')
  write('image.bin', Buffer.from([0, 1, 2]))
  const head = commit()
  const { units, gaps } = await readChanges(cwd, { base, head })
  expect(units.map(x => [x.path, x.line, x.side])).toEqual([
    [name, 2, 'head'],
    [name, 16, 'head'],
    ['file\twith spaces.ts', 1, 'head'],
    ['removed.py', 1, 'base'],
  ])
  expect(units[0]!.patch).not.toContain('const a')
  expect(gaps).toEqual(['"image.bin" (binary change)'])
  expect(
    (await readChanges(cwd, { base, head, path: name })).units,
  ).toHaveLength(2)
})

it('treats special Git path characters as literal file names', async () => {
  const { cwd, write, commit } = fixture()
  const base = commit()
  const paths = ['-leading.ts', ':colon.ts', 'route[1].ts', 'route1.ts']
  for (const [index, path] of paths.entries()) {
    write(path, `export const line${index} = ${index}\n`)
  }
  const head = commit()
  const review = await readChanges(cwd, { base, head, verifyOnly: true })
  expect(review.verificationUnits.map(hunk => hunk.path).toSorted()).toEqual(
    paths.toSorted(),
  )
  for (const [index, path] of paths.entries()) {
    const scoped = await readChanges(cwd, {
      base,
      head,
      path,
      verifyOnly: true,
    })
    expect(scoped.verificationUnits).toEqual([
      review.verificationUnits.find(hunk => hunk.path === path),
    ])
    expect(
      scoped.verificationUnits[0]?.patch.match(/\+export const line\d+/g),
    ).toEqual([`+export const line${index}`])
  }
})

it('isolates the removed file from a directory replacing it', async () => {
  const { cwd, write, commit, name } = fixture()
  const base = commit()
  rmSync(join(cwd, name))
  mkdirSync(join(cwd, name))
  const child = name + '/child.ts'
  write(child, 'export const child = true\n')
  const head = commit()
  const range = { base, head, verifyOnly: true }
  const scoped = await readChanges(cwd, { ...range, path: name })
  expect(scoped.verificationUnits).toMatchObject([{ path: name, side: 'base' }])
  const review = await readChanges(cwd, range)
  expect(review.verificationUnits).toMatchObject([
    { path: name, side: 'base' },
    { path: child, side: 'head' },
  ])
})

it('uses merge-base for diverged branches without inspecting the working tree', async () => {
  const { cwd, write, commit, git, name, old } = fixture()
  const ancestor = commit()
  write('base.ts', 'export const x = true\n')
  const base = commit()
  git('checkout', '-q', '--detach', ancestor)
  write(name, old.replace('??', '||'))
  const head = commit()
  write(name, 'uncommitted text')
  const review = await readChanges(cwd, { base, head })
  expect(review.base).toBe(ancestor)
  expect(review.units.map(u => u.path)).toEqual([name])
  expect(review.units[0]!.patch).not.toContain('uncommitted')
  await expect(readChanges(cwd, { base: '--help', head })).rejects.toThrow(
    'full Git commit SHAs',
  )
})

it('keeps model request and bounded verification hunk budgets separate', async () => {
  const { cwd, write, commit } = fixture()
  const base = commit()
  vi.stubEnv('AIAH_CONTEXT', '4096')
  write('0-large.ts', 'x'.repeat(8001))
  for (let i = 0; i < 11; i++) {
    write('item' + i + '.ts', 'const x=1\n')
  }
  const head = commit()
  const { units, verificationUnits, gaps } = await readChanges(cwd, {
    base,
    head,
  })
  expect(units).toHaveLength(10)
  expect(verificationUnits).toHaveLength(12)
  expect(gaps.join('\n')).toContain('review context budget')
  expect(gaps.join('\n')).toContain('model request hunk limit')
  const expired = await readChanges(cwd, {
    base,
    head,
    signal: AbortSignal.abort(),
  })
  expect(expired.units).toHaveLength(0)
  expect(expired.verificationUnits).toEqual(verificationUnits)
  expect(expired.gaps).toContain(
    'Model diagnostics skipped "0-large.ts":1 (model diagnostics deadline reached)',
  )
})

it('still verifies a supported regression after the ten-hunk model request budget', async () => {
  const { cwd, write, commit } = fixture()
  const target = 'z-target.mjs'
  const testPath = 'z-target.test.mjs'
  const old = 'export function allowed(value) {\n  return value > 3;\n}\n'
  write(target, old)
  write(
    testPath,
    [
      "import { test } from 'node:test'",
      "import assert from 'node:assert/strict'",
      "import { allowed } from './z-target.mjs'",
      "test('rejects the boundary', () => { assert.equal(allowed(3), false) })",
      '',
    ].join('\n'),
  )
  const base = commit()
  for (let index = 0; index < 10; index++) {
    write(
      `item-${String(index).padStart(2, '0')}.mts`,
      'export const value = 1\n',
    )
  }
  write(target, old.replace('> 3', '>= 3'))
  const head = commit()
  vi.stubEnv('AIAH_CONTEXT', '8192')
  const changes = await readChanges(cwd, { base, head })
  expect(changes.units).toHaveLength(10)
  expect(changes.verificationUnits).toHaveLength(11)
  expect(changes.gaps.join('\n')).toContain('model request hunk limit')
  const targetUnit = changes.verificationUnits.find(
    change => change.path === target,
  )
  expect(targetUnit).toBeDefined()
  expect(confirmedFinding(cwd, base, head, targetUnit!)).toMatchObject({
    expected: false,
    actual: true,
  })
  expect(reportVerifiedFindings(cwd, changes, '')).toMatchObject({
    supported: 1,
    findings: 1,
  })
})

it('sizes the same hunk against the configured window, serialized bytes, and caller contract', async () => {
  const { cwd, write, commit } = fixture()
  const base = commit()
  write('change.ts', 'é'.repeat(1700))
  const head = commit()
  vi.stubEnv('AIAH_CONTEXT', '6144')
  expect((await readChanges(cwd, { base, head })).units).toHaveLength(1)
  expect(
    (await readChanges(cwd, { base, head, contract: 'x'.repeat(2200) })).units,
  ).toHaveLength(0)
  vi.stubEnv('AIAH_CONTEXT', '4096')
  expect((await readChanges(cwd, { base, head })).units).toHaveLength(0)
  vi.stubEnv('AIAH_CONTEXT', '64')
  await expect(readChanges(cwd, { base, head })).rejects.toThrow('too small')
})

it('consults Gemma only at the limit and preserves the response reserve', async () => {
  const { cwd, write, commit } = fixture()
  const base = commit()
  const source = 'é'.repeat(2300)
  write('large.ts', source)
  write('small.ts', 'export const x = 1')
  const head = commit()
  vi.stubEnv('AIAH_CONTEXT', '4096')
  const requests: string[] = []
  let count = 4096 - 512 - 256
  const server = createServer(async (req, res) => {
    const chunks = []
    for await (const chunk of req) {
      chunks.push(chunk)
    }
    const { messages } = JSON.parse(Buffer.concat(chunks).toString())
    requests.push(req.url ?? '')
    expect(JSON.parse(messages[1].content).patch).toContain(source)
    res.end(JSON.stringify({ input_tokens: count }))
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  try {
    const address = server.address()
    if (!address || typeof address === 'string') {
      throw new Error('Expected TCP')
    }
    const range = {
      base,
      head,
      tokenizerBase: `http://127.0.0.1:${address.port}/v1`,
    }
    const accepted = await readChanges(cwd, range)
    expect(accepted.units.map(hunk => hunk.path)).toEqual([
      'large.ts',
      'small.ts',
    ])
    expect(accepted.units[0]?.countedTokens).toBe(count)
    expect(requests).toEqual(['/v1/chat/completions/input_tokens'])
    count++
    const rejected = await readChanges(cwd, range)
    expect(rejected.units.map(hunk => hunk.path)).toEqual(['small.ts'])
    expect(rejected.gaps[0]).toContain('3329 tokens')
    expect(requests).toHaveLength(2)
  } finally {
    await new Promise<void>((resolve, reject) =>
      server.close(error => (error ? reject(error) : resolve())),
    )
  }
})

it('requires an explicit loopback address', () => {
  expect(completionUrl('http://[::1]:8911/v1/').pathname).toBe(
    '/v1/chat/completions',
  )
  for (const address of [
    'https://example.org/v1',
    'http://localhost.example.org/v1',
    'http://me@127.0.0.1/v1',
    'http://127.0.0.1/bad',
  ]) {
    expect(() => completionUrl(address)).toThrow('loopback')
  }
})

it('performs isolated HTTP completions and verifies them via the normal CLI', async () => {
  const { cwd, write, commit, name, old } = fixture()
  const base = commit()
  write(name, old.replace('??', '||'))
  write('keep.ts', 'export const value = true\n')
  const head = commit()
  const prompts: Array<{ path: string; contract: string; patch: string }> = []
  const server = createServer(async (req, res) => {
    const chunks = []
    for await (const chunk of req) {
      chunks.push(chunk)
    }
    const { messages } = JSON.parse(Buffer.concat(chunks).toString())
    expect(messages.map((m: { role: string }) => m.role)).toEqual([
      'system',
      'user',
    ])
    const prompt = JSON.parse(messages[1].content)
    prompts.push(prompt)
    res.end(
      JSON.stringify({
        choices: [
          {
            finish_reason: 'stop',
            message: {
              content: JSON.stringify(
                prompt.path === name ? candidate : { verdict: 'no finding' },
              ),
            },
          },
        ],
      }),
    )
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  try {
    const address = server.address()
    if (!address || typeof address === 'string') {
      throw new Error('Expected TCP')
    }
    vi.stubEnv('AIAH_REVIEW_BASE_URL', `http://127.0.0.1:${address.port}/v1`)
    const output = vi.spyOn(console, 'log').mockImplementation(() => {})
    const diagnostics = vi.spyOn(console, 'error').mockImplementation(() => {})
    await main(
      ['--base', base, '--head', head, '--contract', 'preserve zero'],
      cwd,
    )
    const stdout = output.mock.calls.flat().join('\n')
    const stderr = diagnostics.mock.calls.flat().join('\n')
    expect(prompts.map(p => p.path)).toEqual([name, 'keep.ts'])
    expect(prompts[0]!.contract).toBe('preserve zero')
    expect(stdout).toContain('Committed assertion verification skipped')
    expect(stdout).toContain('Model diagnostics attempted 2 of 2')
    expect(stderr).toContain('diagnostic: candidate')
  } finally {
    await new Promise<void>((resolve, reject) =>
      server.close(error => (error ? reject(error) : resolve())),
    )
  }
})

it('reports only a surviving assertion that actually breaks across the two commits', async () => {
  const { cwd, write, commit } = fixture()
  const name = 'quota.mjs'
  const test = 'quota.test.mjs'
  const old =
    'export function allowed(used, limit) {\n  return used <= limit;\n}\n'
  const suite = `import { test } from 'node:test'
import assert from 'node:assert/strict'
import { allowed } from './quota.mjs'
test('accepts exact quota', () => { assert.equal(allowed(3, 3), true) })
`
  write(name, old)
  write(test, suite)
  const base = commit()
  const changed = old.replace('<=', '<')
  write(name, changed)
  const head = commit()
  const inspect = async (revision: string) => {
    const changes = await readChanges(cwd, { base, head: revision, path: name })
    return confirmedFinding(cwd, base, revision, changes.verificationUnits[0]!)
  }
  expect(await inspect(head)).toMatchObject({
    test,
    line: 4,
    expected: true,
    actual: false,
  })
  const { verificationUnits } = await readChanges(cwd, {
    base,
    head,
    path: name,
    verifyOnly: true,
  })
  expect(
    confirmedFinding(cwd, base, head, {
      ...verificationUnits[0]!,
      patch: '-return false\n+return true',
    }),
  ).toBeUndefined()
  expect(
    matchingCalls(cwd, base, head, 'missing.mjs', test, suite),
  ).toBeUndefined()
  expect(breaksAssertion(true, 1, { before: true, after: 0 })).toBe(false)
  const script = fileURLToPath(
    new URL('../../../../scripts/pullfrog/review.mts', import.meta.url),
  )
  const oversizedEnv = { ...process.env, AIAH_CONTEXT: '513' }
  Reflect.deleteProperty(oversizedEnv, 'AIAH_REVIEW_BASE_URL')
  const oversized = await promisify(execFile)(
    process.execPath,
    [script, '--base', base, '--head', head, '--path', name],
    { cwd, env: oversizedEnv },
  )
  expect(oversized.stdout).toContain('now returns false')
  expect(oversized.stdout).toContain('Coverage gap: Model diagnostics skipped')
  const summary = vi.spyOn(console, 'log').mockImplementation(() => {})
  vi.spyOn(console, 'error').mockImplementation(() => {})
  vi.stubEnv('AIAH_CONTEXT', '513')
  vi.stubEnv('AIAH_REVIEW_BASE_URL', undefined)
  await main(['--base', base, '--head', head, '--path', name], cwd)
  expect(summary.mock.calls.flat().join('\n')).toContain('now returns false')
  await main(['--base', base, '--head', head, '--verify-only'], cwd)
  await expect(main([], cwd)).rejects.toThrow('Usage')
  await expect(
    main(['--base', base, '--head', head, '--contract', 'x'.repeat(3001)], cwd),
  ).rejects.toThrow('Contract exceeds')
  await expect(
    main(
      ['--base', base, '--head', head, '--contract', 'x', '--verify-only'],
      cwd,
    ),
  ).rejects.toThrow('requires model diagnostics')
  const { stdout, stderr } = await promisify(execFile)(
    process.execPath,
    [script, '--base', base, '--head', head, '--path', name, '--verify-only'],
    {
      cwd,
      env: {
        ...process.env,
        AIAH_CONTEXT: '512',
        AIAH_REVIEW_BASE_URL: 'https://invalid.example/v1',
      },
    },
  )
  expect(stdout).toContain('now returns false')
  expect(stdout).toContain('expects true')
  expect(stderr).toContain('used committed assertions only')
  write(test, suite.replace(', true)', ', false)'))
  expect(await inspect(commit())).toBeUndefined()
  write(test, suite)
  write(name, old.replace('used <= limit', 'limit >= used'))
  expect(await inspect(commit())).toBeUndefined()
  write(
    name,
    changed.replace('  return', '  if (used === limit) return true;\n  return'),
  )
  expect(await inspect(commit())).toBeUndefined()
  write(name, changed)
  write(test, suite.replace('./quota.mjs', './original.mjs'))
  write('original.mjs', old)
  expect(await inspect(commit())).toBeUndefined()
})

it('replays a Python assertion and abstains when pytest can change module resolution', async () => {
  const { cwd, write, commit } = fixture()
  const path = 'sample.py'
  write(path, 'def normalize(value):\n    return value + value\n')
  write(
    'test_sample.py',
    'from sample import normalize\ndef test_normalize():\n    assert normalize(4) == 8\n',
  )
  const base = commit()
  write(path, 'def normalize(value):\n    return value - value\n')
  const head = commit()
  const range = { base, head, path, verifyOnly: true }
  const { verificationUnits } = await readChanges(cwd, range)
  expect(
    confirmedFinding(cwd, base, head, verificationUnits[0]!),
  ).toMatchObject({
    expected: 8,
    actual: 0,
  })
  write('conftest.py', '# pytest collection hook location\n')
  expect(
    confirmedFinding(cwd, base, commit(), verificationUnits[0]!),
  ).toBeUndefined()
})

it('reports partial diagnostics when the shared deadline aborts the first model request', async () => {
  const signal = new AbortController()
  const fetchModel = vi
    .spyOn(globalThis, 'fetch')
    .mockImplementation(async () => {
      signal.abort()
      throw new Error('deadline')
    })
  const output = vi.spyOn(console, 'log').mockImplementation(() => {})
  const diagnostics = vi.spyOn(console, 'error').mockImplementation(() => {})
  const hunk = {
    path: 'review.mts',
    line: 1,
    side: 'head' as const,
    patch: '',
    countedTokens: 12,
  }
  const url = completionUrl('http://127.0.0.1:8402/v1')
  await expect(
    reportDiagnostics([hunk, hunk], '', url, signal.signal),
  ).rejects.toThrow('Model diagnostic errors on 1 hunk')
  expect(fetchModel).toHaveBeenCalledOnce()
  expect(output.mock.calls.flat().join('\n')).toContain('attempted 1 of 2')
  expect(output.mock.calls.flat().join('\n')).toContain('shared deadline')
  expect(diagnostics.mock.calls.flat().join('\n')).toContain(
    'Formatted prompt: 12 tokens',
  )
})

it.each([
  { phase: 'selecting hunks', units: [] },
  {
    phase: 'starting requests',
    units: [{ path: 'review.mts', line: 1, side: 'head' as const, patch: '' }],
  },
])(
  'fails diagnostics if the deadline expires before $phase',
  async ({ units }) => {
    const signal = AbortSignal.abort()
    const fetchModel = vi.spyOn(globalThis, 'fetch')
    const output = vi.spyOn(console, 'log').mockImplementation(() => {})
    vi.spyOn(console, 'error').mockImplementation(() => {})
    await expect(
      reportDiagnostics(
        units,
        '',
        completionUrl('http://127.0.0.1:8402/v1'),
        signal,
      ),
    ).rejects.toThrow('Model diagnostics exceeded the shared deadline')
    expect(fetchModel).not.toHaveBeenCalled()
    expect(output.mock.calls.flat().join('\n')).toContain(
      `attempted 0 of ${units.length}`,
    )
  },
)

it('distinguishes incomplete completions from HTTP errors', async () => {
  const fetchModel = vi.spyOn(globalThis, 'fetch')
  fetchModel.mockResolvedValueOnce(new Response('', { status: 500 }))
  fetchModel.mockResolvedValueOnce(
    Response.json({ choices: [{ finish_reason: 'length' }] }),
  )
  vi.spyOn(console, 'log').mockImplementation(() => {})
  const diagnostics = vi.spyOn(console, 'error').mockImplementation(() => {})
  const hunk = { path: 'review.mts', line: 1, side: 'head' as const, patch: '' }
  await expect(
    reportDiagnostics(
      [hunk, hunk],
      '',
      completionUrl('http://127.0.0.1:8402/v1'),
      new AbortController().signal,
    ),
  ).rejects.toThrow('Model diagnostic errors on 2 hunk(s)')
  expect(diagnostics.mock.calls.flat().join('\n')).toContain('HTTP 500')
  expect(diagnostics.mock.calls.flat().join('\n')).toContain(
    'Incomplete local model response',
  )
})

it.each([
  { choices: [{ finish_reason: 'stop', message: { content: '{}' } }, {}] },
  {
    choices: [{ index: 1, finish_reason: 'stop', message: { content: '{}' } }],
  },
  {
    choices: [{ finish_reason: 'stop', message: { content: '{}' } }],
    error: { message: 'generation failed' },
  },
])('rejects ambiguous diagnostic completions %#', async payload => {
  vi.spyOn(globalThis, 'fetch').mockResolvedValue(Response.json(payload))
  await expect(
    askReviewer(
      unit,
      '',
      completionUrl('http://127.0.0.1:8402/v1'),
      new AbortController().signal,
    ),
  ).rejects.toThrow('Incomplete local model response')
})

it('cancels an oversized diagnostic response before reading any more', async () => {
  const cancel = vi.fn()
  vi.spyOn(globalThis, 'fetch').mockResolvedValue(
    new Response(
      new ReadableStream({
        start(controller) {
          controller.enqueue(new Uint8Array(256 * 1024 + 1))
        },
        cancel,
      }),
    ),
  )
  await expect(
    askReviewer(
      unit,
      '',
      completionUrl('http://127.0.0.1:8402/v1'),
      new AbortController().signal,
    ),
  ).rejects.toThrow('Local model exceeded the response size limit')
  expect(cancel).toHaveBeenCalledOnce()
})

it('handles empty and malformed hunks and reports how many remain beyond the cap', async () => {
  const { cwd, commit } = fixture()
  const base = commit()
  const range = { base, head: base }
  const units: Parameters<typeof addHunks>[2] = []
  const verificationUnits: typeof units = []
  const gaps: string[] = []
  await addHunks(
    'file.mts',
    'mode changed',
    units,
    verificationUnits,
    gaps,
    cwd,
    base,
    range,
    undefined,
  )
  expect(gaps).toContain('"file.mts" (no text hunks)')
  await expect(
    addHunks(
      'file.mts',
      'header\n@@ -1 oops\n',
      units,
      verificationUnits,
      gaps,
      cwd,
      base,
      range,
      undefined,
    ),
  ).rejects.toThrow('Invalid diff hunk')
  const patch = Array.from(
    { length: 102 },
    () => '@@ -1 +1 @@\n-return 1\n+return 2',
  ).join('\n')
  await addHunks(
    'file.mts',
    'header\n' + patch,
    units,
    verificationUnits,
    gaps,
    cwd,
    base,
    range,
    undefined,
  )
  expect(verificationUnits).toHaveLength(100)
  expect(gaps).toContain('"file.mts" (2 remaining hunks exceed the limit)')
})

it('reports tokenizer failure and the deadline that interrupts token counting', async () => {
  const hunk = {
    path: 'file.mts',
    line: 1,
    side: 'head' as const,
    patch: 'large',
  }
  const address = 'http://127.0.0.1:8402/v1'
  const fetchModel = vi.spyOn(globalThis, 'fetch')
  fetchModel.mockRejectedValueOnce(new Error('offline'))
  await expect(fitReview(hunk, '', 513, address)).resolves.toBe(
    'tokenizer unavailable: offline',
  )
  const deadline = new AbortController()
  fetchModel.mockImplementationOnce(async () => {
    deadline.abort()
    throw new Error('request aborted')
  })
  await expect(
    fitReview(hunk, '', 513, address, deadline.signal),
  ).resolves.toBe('model diagnostics deadline reached')
})

it('reports file limits and oversized Git patches without dropping other assertions', async () => {
  const { cwd, write, commit } = fixture()
  const base = commit()
  write('000-large.mts', 'x'.repeat(270_000))
  for (let index = 0; index < 101; index++) {
    write(`item-${index}.mts`, 'export const value = 1\n')
  }
  const head = commit()
  const result = await readChanges(cwd, { base, head, verifyOnly: true })
  expect(result.verificationUnits).toHaveLength(99)
  expect(result.gaps).toContain('"000-large.mts" (file patch exceeds 256 KiB)')
  expect(result.gaps).toContain('2 additional files exceed the file limit')
})

it('reports failed Git reads without treating them as oversized patches', async () => {
  const { cwd, write, commit } = fixture()
  const base = commit()
  write('review.mts', 'export const value = 1\n')
  const head = commit()
  const signal = new AbortController()
  signal.abort()
  const invalid = 'a'.repeat(40)
  await expect(
    readChanges(cwd, { base, head: invalid, signal: signal.signal }),
  ).rejects.toThrow()
  expect(
    (await readChanges(cwd, { base, head, path: 'missing.mts' })).units,
  ).toHaveLength(0)
})

it('counts supported clean assertions and checks every literal test in a file', async () => {
  const { cwd, write, commit } = fixture()
  const path = 'normalize.mjs'
  const testPath = 'normalize.test.mjs'
  const baseSource =
    'export function normalize(value) {\n  return value > 3;\n}\n'
  const singleTest = [
    "import { test } from 'node:test'",
    "import assert from 'node:assert/strict'",
    "import { normalize } from './normalize.mjs'",
    "test('normalizes a high value', () => { assert.equal(normalize(4), true) })",
    '',
  ].join('\n')
  write(path, baseSource)
  write(testPath, singleTest)
  const base = commit()
  write(path, baseSource.replace('> 3', '> 2'))
  let head = commit()
  let changes = await readChanges(cwd, { base, head, path })
  console.log(
    'case',
    changes.verificationUnits[0],
    checkCommittedAssertion(cwd, base, head, changes.verificationUnits[0]!),
  )
  expect(
    checkCommittedAssertion(cwd, base, head, changes.verificationUnits[0]!),
  ).toMatchObject({ supported: true, finding: undefined })
  expect(reportVerifiedFindings(cwd, changes, '')).toEqual({
    supported: 1,
    unsupported: 0,
    findings: 0,
  })

  const multiTest =
    singleTest +
    "test('normalizes a middle value', () => { assert.equal(normalize(3), false) })\n"
  write(testPath, multiTest)
  write(path, baseSource)
  const multiBase = commit()
  // The first assertion remains clean; the second breaks and must still be
  // examined instead of stopping at the first supported witness.
  write(path, baseSource.replace('> 3', '> 2'))
  head = commit()
  changes = await readChanges(cwd, { base: multiBase, head, path })
  expect(
    checkCommittedAssertion(
      cwd,
      multiBase,
      head,
      changes.verificationUnits[0]!,
    ),
  ).toMatchObject({
    supported: true,
    finding: { expected: false, actual: true },
  })

  // For integer inputs 3 and 4, >3 and >=4 are equivalent.
  write(path, baseSource.replace('> 3', '>= 4'))
  head = commit()
  changes = await readChanges(cwd, { base: multiBase, head, path })
  expect(
    checkCommittedAssertion(
      cwd,
      multiBase,
      head,
      changes.verificationUnits[0]!,
    ),
  ).toMatchObject({ supported: true, finding: undefined })

  const callerEvidence = {
    ...changes.verificationUnits[0]!,
    evidence: {
      kind: 'caller' as const,
      path: 'consumer.mjs',
      line: 1,
      text: 'normalize(4)',
    },
  }
  expect(
    checkCommittedAssertion(cwd, multiBase, head, callerEvidence).supported,
  ).toBe(false)

  // Normalize a safe guard/return flow and replay it for the test input.
  write(testPath, singleTest)
  write(path, baseSource)
  const guardBase = commit()
  const guarded = `export function normalize(value) {
  if (value < 0) return false;
  return value > 3;
}
`
  write(path, guarded)
  head = commit()
  changes = await readChanges(cwd, { base: guardBase, head, path })
  expect(
    checkCommittedAssertion(
      cwd,
      guardBase,
      head,
      changes.verificationUnits[0]!,
    ),
  ).toMatchObject({ supported: true, finding: undefined })

  write(path, guarded.replace('value < 0', 'value === 4'))
  const brokenGuard = commit()
  changes = await readChanges(cwd, { base: guardBase, head: brokenGuard, path })
  expect(
    checkCommittedAssertion(
      cwd,
      guardBase,
      brokenGuard,
      changes.verificationUnits[0]!,
    ),
  ).toMatchObject({
    supported: true,
    finding: { expected: true, actual: false },
  })
})

it('replays an unchanged ANSI control-sequence assertion without broadening the verifier', async () => {
  const { cwd, write, commit } = fixture()
  const path = 'ansi.mjs'
  const testPath = 'ansi.test.mjs'
  const ansi = '\\u009b31mfoo\\u009b39m'
  const old = `export function stripAnsi(value) {\n  return value === '${ansi}' ? 'foo' : value;\n}\n`
  const suite = [
    "import { test } from 'node:test'",
    "import assert from 'node:assert/strict'",
    "import { stripAnsi } from './ansi.mjs'",
    `test('strips the CSI color sequence', () => { assert.equal(stripAnsi('${ansi}'), 'foo') })`,
    '',
  ].join('\n')
  write(path, old)
  write(testPath, suite)
  const base = commit()
  write(path, old.replace('39m', '38m'))
  const head = commit()
  const changes = await readChanges(cwd, { base, head, path })
  expect(
    confirmedFinding(cwd, base, head, changes.verificationUnits[0]!),
  ).toMatchObject({ expected: 'foo', actual: '\u009b31mfoo\u009b39m' })
})

it('uses a later unchanged test when an earlier matching test changed', async () => {
  const { cwd, write, commit } = fixture()
  const path = 'normalize.mjs'
  const source = 'export function normalize(value) {\n  return value > 3;\n}\n'
  const test = (value: number, expected: boolean) =>
    [
      "import { test } from 'node:test'",
      "import assert from 'node:assert/strict'",
      "import { normalize } from './normalize.mjs'",
      `test('case', () => { assert.equal(normalize(${value}), ${expected}) })`,
      '',
    ].join('\n')
  write(path, source)
  write('normalize-a.test.mjs', test(4, true))
  write('normalize-z.test.mjs', test(3, false))
  const base = commit()
  write(path, source.replace('> 3', '>= 3'))
  write('normalize-a.test.mjs', test(4, false))
  const head = commit()
  const changes = await readChanges(cwd, { base, head, path })
  expect(
    changes.verificationUnits[0]!.witnesses?.map(site => site.path),
  ).toEqual(['normalize-a.test.mjs', 'normalize-z.test.mjs'])
  expect(
    checkCommittedAssertion(cwd, base, head, changes.verificationUnits[0]!),
  ).toMatchObject({
    supported: true,
    finding: {
      test: 'normalize-z.test.mjs',
      expected: false,
      actual: true,
    },
  })
})

it('keeps assertion verification for a hunk skipped by the model context budget', async () => {
  const { cwd, write, commit } = fixture()
  const path = '0-large.mjs'
  const testPath = 'large.test.mjs'
  const padding = '// ' + 'x'.repeat(10_000) + '\n'
  const old = 'export function normalize(value) {\n  return value > 3\n}\n'
  const suite = [
    "import { test } from 'node:test'",
    "import assert from 'node:assert/strict'",
    "import { normalize } from './0-large.mjs'",
    "test('rejects the boundary', () => { assert.equal(normalize(3), false) })",
    '',
  ].join('\n')
  write(path, padding + old)
  write(testPath, suite)
  const base = commit()
  write(path, padding + old.replace('> 3', '>= 3'))
  const head = commit()
  vi.stubEnv('AIAH_CONTEXT', '4096')
  const changes = await readChanges(cwd, { base, head, path })
  expect(changes.units).toHaveLength(0)
  expect(changes.verificationUnits).toHaveLength(1)
  expect(changes.gaps.join('\n')).toContain('review context budget')
  expect(
    confirmedFinding(cwd, base, head, changes.verificationUnits[0]!),
  ).toMatchObject({ expected: false, actual: true })
  expect(reportVerifiedFindings(cwd, changes, '')).toEqual({
    supported: 1,
    unsupported: 0,
    findings: 1,
  })
})

it('reports an unchanged assertion once when two hunks independently break it', async () => {
  const { cwd, write, commit } = fixture()
  const path = 'allow.mjs'
  const old = [
    'export function allow(value) {',
    '  if (value < -1) return false;',
    ...Array.from({ length: 10 }, () => '  // Boundary checks'),
    '  if (value < -2) return false;',
    '  return value >= 0;',
    '}',
    '',
  ].join('\n')
  write(path, old)
  write(
    'allow.test.mjs',
    [
      "import { test } from 'node:test'",
      "import assert from 'node:assert/strict'",
      "import { allow } from './allow.mjs'",
      "test('allows zero', () => { assert.equal(allow(0), true) })",
      '',
    ].join('\n'),
  )
  const base = commit()
  write(
    path,
    old.replace('value < -1', 'value <= 0').replace('value < -2', 'value <= 0'),
  )
  const head = commit()
  const changes = await readChanges(cwd, { base, head, path, verifyOnly: true })
  expect(changes.verificationUnits).toHaveLength(2)
  expect(reportVerifiedFindings(cwd, changes, '')).toEqual({
    supported: 2,
    unsupported: 0,
    findings: 1,
  })
})

it('uses an unchanged direct passthrough caller and its stable tests as evidence', async () => {
  const { cwd, write, commit } = fixture()
  const target = 'value.mjs'
  const caller = 'api.mjs'
  const testPath = 'api.test.mjs'
  const old = 'export function allow(value) {\n  return value >= 0;\n}\n'
  const test = [
    "import { test } from 'node:test'",
    "import assert from 'node:assert/strict'",
    "import { canUse } from './api.mjs'",
    "test('allows zero', () => { assert.equal(canUse(0), true) })",
    '',
  ].join('\n')
  write(target, old)
  write(
    caller,
    "import { allow } from './value.mjs'\nexport function canUse(value) {\n  return allow(value)\n}\n",
  )
  write(testPath, test)
  const base = commit()
  write(target, old.replace('>= 0', '> 0'))
  const broken = commit()
  let changes = await readChanges(cwd, { base, head: broken, path: target })
  expect(changes.verificationUnits[0]!.evidence).toMatchObject({
    path: caller,
    kind: 'caller',
  })
  expect(
    checkCommittedAssertion(cwd, base, broken, changes.verificationUnits[0]!),
  ).toMatchObject({
    supported: true,
    finding: { test: testPath, expected: true, actual: false },
  })

  write(target, old.replace('>= 0', '>= -1'))
  const clean = commit()
  changes = await readChanges(cwd, { base, head: clean, path: target })
  expect(
    checkCommittedAssertion(cwd, base, clean, changes.verificationUnits[0]!),
  ).toMatchObject({ supported: true, finding: undefined })

  write(
    caller,
    "import { allow } from './value.mjs'\nexport function canUse(value) {\n  console.log(value)\n  return allow(value)\n}\n",
  )
  const changedCaller = commit()
  changes = await readChanges(cwd, { base, head: changedCaller, path: target })
  expect(
    checkCommittedAssertion(
      cwd,
      base,
      changedCaller,
      changes.verificationUnits[0]!,
    ),
  ).toMatchObject({ supported: false, finding: undefined })
})
