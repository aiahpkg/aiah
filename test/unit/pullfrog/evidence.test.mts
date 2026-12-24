import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'

import {
  collectEvidence,
  pythonRelatedLine,
  findEvidence,
  findEvidenceCandidates,
  readGitBlobs,
  reviewGit,
} from '../../../scripts/pullfrog/review/evidence.mts'

it('finds real tests after search hits that only mention the changed symbol', () => {
  const revision = 'a'.repeat(40)
  const noise = Array.from(
    { length: 48 },
    (_, index) => `noise-${index}.test.mts`,
  )
  const actual = 'delay.test.mts'
  const read = (args: string[]) =>
    args.at(-1) === revision + ':' + actual
      ? "import { delay } from './src/delay.mts'\nexpect(delay()).toBe(42)"
      : '// delay'
  expect(
    collectEvidence(
      read,
      revision,
      [...noise.slice(0, 24), actual],
      'src/delay',
      'delay',
    ),
  ).toMatchObject([{ path: actual, line: 2, kind: 'test' }])
  expect(
    collectEvidence(read, revision, [...noise, actual], 'src/delay', 'delay'),
  ).toEqual([])
  const tests = Array.from(
    { length: 30 },
    (_, index) => `check-${index}.test.mts`,
  )
  expect(
    collectEvidence(
      () => read([revision + ':' + actual]),
      revision,
      tests,
      'src/delay',
      'delay',
    ),
  ).toHaveLength(24)
})

it('quotes the related call from the frozen tree and skips same-name modules', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-evidence-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const write = (path: string, content: string) =>
    writeFileSync(join(cwd, path), content)
  try {
    git('init', '-q')
    mkdirSync(join(cwd, 'src'))
    write(
      'src/delay.ts',
      'export function delay() {\n  const value = 42\n  return value\n}',
    )
    write(
      'delay.spec.ts',
      "// import { delay } from './src/delay.js'\nimport { delay } from './other/delay.js'\ndelay()",
    )
    write(
      'src/delay-big.spec.ts',
      "import { delay } from './delay.js'\n" + ' '.repeat(140_000),
    )
    write(
      'timing.test.ts',
      "import { delay } from './src/delay.js'\nconst result = delay()\nexpect(result).toBe(42)",
    )
    write('delay.test.ts', "import { delay } from './src/delay.js'\n// delay()")
    write('consumer.ts', "import { delay } from './src/delay.js'\ndelay()")
    git('add', '.')
    const revision = git('write-tree')
    write('timing.test.ts', 'different working copy')
    const unit = {
      path: 'src/delay.ts',
      line: 2,
      patch: '@@ -2 +2 @@\n-  return 0\n+  return 42',
    }
    expect(findEvidence(cwd, revision, unit)).toEqual({
      path: 'timing.test.ts',
      line: 2,
      text: 'const result = delay()\nexpect(result).toBe(42)',
      kind: 'test',
    })
    expect(
      findEvidenceCandidates(cwd, revision, unit).map(site => [
        site.path,
        site.kind,
      ]),
    ).toEqual([
      ['timing.test.ts', 'test'],
      ['consumer.ts', 'caller'],
    ])
    git('rm', '-qf', 'timing.test.ts')
    expect(findEvidence(cwd, git('write-tree'), unit)).toMatchObject({
      path: 'consumer.ts',
      line: 2,
      kind: 'caller',
    })
    git('rm', '-qf', 'consumer.ts')
    expect(findEvidence(cwd, git('write-tree'), unit)).toBeUndefined()
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('rejects invalid revisions and unsupported paths before invoking Git', () => {
  const unit = { path: 'info.ts', line: 1, patch: '' }
  expect(findEvidence('/missing', 'main', unit)).toBeUndefined()
  expect(
    findEvidence('/missing', 'a'.repeat(40), { ...unit, path: 'info.md' }),
  ).toBeUndefined()
})

it('finds calls through multiline aliases and namespaces in a long changed function', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-evidence-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  try {
    git('init', '-q')
    mkdirSync(join(cwd, 'src'))
    writeFileSync(
      join(cwd, 'src/value.mts'),
      [
        'export function value(input: number) {',
        ...Array.from({ length: 100 }, () => '  // Existing code'),
        '  return input || 30',
        '}',
        'const topLevelSetting = false',
      ].join('\n'),
    )
    writeFileSync(
      join(cwd, 'alias.test.mts'),
      [
        'import {',
        '  value as check,',
        '} from',
        "  './src/value.mts'",
        'check',
        '  (0)',
      ].join('\n'),
    )
    writeFileSync(
      join(cwd, 'namespace.test.mts'),
      ["import * as api from './src/value.mts'", 'api', '  .value(0)'].join(
        '\n',
      ),
    )
    writeFileSync(
      join(cwd, 'comment.test.mts'),
      [
        "import { value } from './src/value.mts'",
        'const comment = "value(0)"',
      ].join('\n'),
    )
    git('add', '.')
    const revision = git('write-tree')
    const unit = { path: 'src/value.mts', line: 102, patch: '' }
    expect(
      findEvidenceCandidates(cwd, revision, unit).map(site => [
        site.path,
        site.line,
      ]),
    ).toEqual([
      ['alias.test.mts', 5],
      ['namespace.test.mts', 2],
    ])
    expect(
      findEvidenceCandidates(cwd, revision, { ...unit, line: 104 }),
    ).toEqual([])
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})

it.each([
  ['from pkg.mod import run as go', 'assert go() == 1', 1],
  ['from pkg.mod import other', 'assert run() == 1', -1],
  ['import pkg.mod as m', 'assert other.run() == 1', -1],
  ['import pkg.mod as m', 'assert m.run() == 1', 1],
] as const)(
  'resolves the caller of %s in %s',
  (statement, caller, expected) => {
    expect(
      pythonRelatedLine([statement, caller], 'test.py', 'pkg/mod', 'run'),
    ).toBe(expected)
  },
)

it('batches blob reads while skipping missing, oversized, and newline-injected specs', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-evidence-batch-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  try {
    git('init', '-q')
    writeFileSync(join(cwd, 'utf8.mjs'), 'export const café = "π"\n', 'utf8')
    writeFileSync(join(cwd, 'large.mjs'), 'x'.repeat(2048), 'utf8')
    git('add', '.')
    const rev = git('write-tree')
    const blobs = readGitBlobs(
      cwd,
      [
        `${rev}:utf8.mjs`,
        `${rev}:large.mjs`,
        `${rev}:missing.mjs`,
        `${rev}:bad\nspec`,
      ],
      1024,
    )
    expect(blobs?.get(`${rev}:utf8.mjs`)).toBe('export const café = "π"\n')
    expect(blobs?.get(`${rev}:large.mjs`)).toBeUndefined()
    expect(blobs?.get(`${rev}:missing.mjs`)).toBeUndefined()
    expect(blobs?.get(`${rev}:bad\nspec`)).toBeUndefined()

    const read = reviewGit(cwd)
    const primed = read.primeTrees?.(rev, ['utf8.mjs', 'missing.mjs'])
    expect(primed?.has('utf8.mjs')).toBe(true)
    expect(primed?.has('missing.mjs')).toBe(false)
    expect(
      read(
        ['--literal-pathspecs', 'ls-tree', '-z', rev, '--', 'missing.mjs'],
        256 * 1024,
        3000,
      ),
    ).toBe('')
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})
