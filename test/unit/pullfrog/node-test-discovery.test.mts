import { execFileSync } from 'node:child_process'
import {
  mkdirSync,
  mkdtempSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'

import {
  callCandidates,
  discoverNodeTestCandidates,
  prioritizeExactStemTestPaths,
  testBindings,
  validPath,
} from '../../../scripts/pullfrog/check/node-test-discovery.mts'
import { parse } from '../../../scripts/pullfrog/review/assertion.mts'

it('exports path and AST helpers with narrow, literal matching', () => {
  const source = [
    "const { test: check } = require('node:test')",
    "check('literal', () => {})",
    'check(dynamicName, () => {})',
    "describe('suite', () => check('nested', () => {}))",
    "check('duplicate', () => {})",
    "check('duplicate', () => {})",
  ].join('\n')
  const program = parse(source, 'unit.test.mts')!
  expect(validPath('test/unit.test.mts')).toBe(true)
  expect(validPath('../unit.test.mts')).toBe(false)
  expect(testBindings(program)).toEqual(new Set(['check']))
  expect(callCandidates(program, source, 'unit.test.mts')).toEqual([
    { name: 'literal', line: 2, path: 'unit.test.mts' },
  ])
})

it('prioritizes at most two exact module stems with nearest paths first', () => {
  expect(
    prioritizeExactStemTestPaths(
      [
        'z/widget.spec.mts',
        'widget.test.js',
        'a/widget.test.ts',
        'other.test.js',
      ],
      ['src/widget.js'],
    ),
  ).toEqual(['widget.test.js', 'a/widget.test.ts'])
})

it('appends bounded exact-stem tests after the original 48 paths', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-node-discovery-priority-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const write = (path: string, value: string) => {
    mkdirSync(join(cwd, path, '..'), { recursive: true })
    writeFileSync(join(cwd, path), value)
  }
  try {
    git('init', '-q')
    write('src/widget.js', 'export const value = 1\n')
    write(
      'a00.test.js',
      "import { test } from 'node:test'\nimport './src/widget.js'\ntest('baseline candidate', () => {})\n",
    )
    for (let index = 1; index < 48; index++) {
      write(`a${String(index).padStart(2, '0')}.test.js`, 'export {}\n')
    }
    write(
      'widget.test.js',
      "import { test } from 'node:test'\nimport './src/widget.js'\ntest('exact stem candidate', () => {})\n",
    )
    write(
      'test/widget.spec.mts',
      "import { test } from 'node:test'\nimport '../src/widget.js'\ntest('nearby exact stem candidate', () => {})\n",
    )
    git('add', '.')
    const base = git('write-tree')
    write('src/widget.js', 'export const value = 2\n')
    git('add', 'src/widget.js')
    const head = git('write-tree')

    const result = discoverNodeTestCandidates(cwd, base, head, [
      'src/widget.js',
    ])
    expect(result.candidates.map(({ path, name }) => [path, name])).toEqual([
      ['a00.test.js', 'baseline candidate'],
      ['widget.test.js', 'exact stem candidate'],
      ['test/widget.spec.mts', 'nearby exact stem candidate'],
    ])
    expect(result.scannedPaths).toBe(50)
    expect(result.truncated).toBe(false)
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('rejects exact-stem files without a changed-module import and changed test blobs', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-node-discovery-priority-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const write = (path: string, value: string) => {
    mkdirSync(join(cwd, path, '..'), { recursive: true })
    writeFileSync(join(cwd, path), value)
  }
  try {
    git('init', '-q')
    write('src/widget.js', 'export const value = 1\n')
    for (let index = 0; index < 48; index++) {
      write(`a${String(index).padStart(2, '0')}.test.js`, 'export {}\n')
    }
    write(
      'widget.test.js',
      "import { test } from 'node:test'\nimport './src/other.js'\ntest('wrong import', () => {})\n",
    )
    write(
      'widget.spec.mts',
      "import { test } from 'node:test'\nimport '../src/widget.js'\ntest('changed test', () => {})\n",
    )
    git('add', '.')
    const base = git('write-tree')
    write('src/widget.js', 'export const value = 2\n')
    write(
      'widget.spec.mts',
      "import { test } from 'node:test'\nimport '../src/widget.js'\ntest('changed test now', () => {})\n",
    )
    git('add', '.')
    const head = git('write-tree')

    const result = discoverNodeTestCandidates(cwd, base, head, [
      'src/widget.js',
    ])
    expect(result.candidates).toEqual([])
    expect(result.scannedPaths).toBe(49)
    expect(result.truncated).toBe(true)
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('discovers named top-level Node tests through supported aliases and changed imports', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-node-discovery-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const write = (path: string, value: string) => {
    mkdirSync(join(cwd, path, '..'), { recursive: true })
    writeFileSync(join(cwd, path), value)
  }
  try {
    git('init', '-q')
    write('src/value.js', 'export const value = 1\n')
    write(
      'named.test.js',
      "import { test as it } from 'node:test'\nimport { value } from './src/value.js'\nit('named case', () => value)\n",
    )
    write(
      'default.test.js',
      "import check from 'node:test'\nimport './src/value.js'\ncheck('default case', () => {})\n",
    )
    write(
      'commonjs.test.mts',
      "const { test: verify } = require('node:test')\nrequire('./src/value.js')\nverify('require case', () => {})\n",
    )
    write(
      'noise.test.js',
      "import { test } from 'node:test'\nimport './other.js'\ntest('unrelated', () => {})\n",
    )
    write(
      'duplicate.test.js',
      "const { test } = require('node:test')\nrequire('./src/value.js')\ntest('dup', () => {})\ntest('dup', () => {})\n",
    )
    write(
      'changed.test.js',
      "import { test } from 'node:test'\nimport './src/value.js'\ntest('changed', () => {})\n",
    )
    write(
      'real.test.js',
      "import { test } from 'node:test'\nimport './src/value.js'\ntest('symlink', () => {})\n",
    )
    symlinkSync('real.test.js', join(cwd, 'linked.test.js'))
    git('add', '.')
    const base = git('write-tree')
    write('src/value.js', 'export const value = 2\n')
    write(
      'changed.test.js',
      "import { test } from 'node:test'\nimport './src/value.js'\ntest('changed now', () => {})\n",
    )
    git('add', '.')
    const head = git('write-tree')

    const result = discoverNodeTestCandidates(cwd, base, head, ['src/value.js'])
    expect(result.candidates.map(({ path, name }) => [path, name])).toEqual([
      ['commonjs.test.mts', 'require case'],
      ['default.test.js', 'default case'],
      ['named.test.js', 'named case'],
      ['real.test.js', 'symlink'],
    ])
    expect(
      result.candidates.every(candidate =>
        /^[a-f\d]{40}$/.test(candidate.blobId),
      ),
    ).toBe(true)
    expect(
      result.candidates.some(candidate => candidate.path === 'linked.test.js'),
    ).toBe(false)
    expect(
      result.candidates.some(candidate => candidate.name === 'unrelated'),
    ).toBe(false)
    expect(
      result.candidates.some(candidate => candidate.name === 'changed now'),
    ).toBe(false)
    expect(result.truncated).toBe(false)
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})
