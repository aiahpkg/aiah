import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import nock from 'nock'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import {
  publishVerifiedReview,
  type PublishOptions,
} from '../../../scripts/pullfrog/publish.mts'
import {
  readChanges,
  reportVerifiedFindings,
} from '../../../scripts/pullfrog/review.mts'

const path = '/repos/example/aiah/pulls/12'
const page = '?per_page=100&page='
let cwd: string
let options: PublishOptions
let clean: string

beforeEach(() => {
  cwd = mkdtempSync(join(tmpdir(), 'aiah-publish-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const commit = (message: string) => {
    git('add', '--all')
    git(
      '-c',
      'user.name=Test',
      '-c',
      'user.email=review@example.invalid',
      '-c',
      'commit.gpgsign=false',
      'commit',
      '-qm',
      message,
    )
    return git('rev-parse', 'HEAD')
  }
  const source = (name: string, expression: string) => {
    writeFileSync(
      join(cwd, name + '.mjs'),
      'export function fallback(value) {\n  return ' + expression + '\n}\n',
    )
  }
  git('init', '-q')
  source('fallback', 'value ?? 30')
  source('unsupported', 'value ?? 30')
  writeFileSync(
    join(cwd, 'fallback.test.mjs'),
    "import assert from 'node:assert/strict'\nimport { test } from 'node:test'\nimport { fallback } from './fallback.mjs'\ntest('preserves zero', () => { assert.equal(fallback(0), 0) })\n",
  )
  const base = commit('base')
  source('fallback', 'value === null ? 30 : value')
  source('unsupported', 'value || 30')
  writeFileSync(join(cwd, 'unreviewable.bin'), Buffer.from([0, 1, 2]))
  clean = commit('coverage-only change')
  source('fallback', 'value || 30')
  const head = commit('regression')
  options = {
    repository: 'example/aiah',
    pull: '12',
    base,
    head,
    expectedHead: head,
    token: 'mock-only',
  }
})

afterEach(() => rmSync(cwd, { recursive: true, force: true }))

function snapshot(head = options.head, base = options.base, state = 'open') {
  return { state, head: { sha: head }, base: { sha: base } }
}

function existingReview(login: string) {
  return {
    commit_id: options.head,
    state: 'COMMENTED',
    user: { login, type: login === 'github-actions[bot]' ? 'Bot' : 'User' },
    body: `<!-- aiah-verified-review:${options.base}:${options.head} -->\nA prior review`,
  }
}

it('posts only committed evidence with the exact head and ignores user-supplied dedupe markers', async () => {
  const scope = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot())
    .get(path + '/reviews' + page + '1')
    .reply(200, [existingReview('contributor')])
    .get(path)
    .reply(200, snapshot())
    .post(path + '/reviews', body => {
      expect(body.event).toBe('COMMENT')
      expect(body.commit_id).toBe(options.head)
      expect(body.body).toContain('"fallback.mjs":2')
      expect(body.body).toContain('"fallback.test.mjs":4')
      expect(body.body).toContain('now returns 30')
      expect(body.body).toContain('| 1 | 1 | 1 |')
      expect(body.body).not.toContain('unsupported.mjs')
      return true
    })
    .reply(200, { id: 500 })
  await expect(publishVerifiedReview(options, cwd)).resolves.toBe('published')
  scope.done()
})

it('checks later pages and suppresses a duplicate from the workflow bot', async () => {
  const scope = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot())
    .get(path + '/reviews' + page + '1')
    .reply(
      200,
      Array.from({ length: 100 }, () => existingReview('other-user')),
    )
    .get(path + '/reviews' + page + '2')
    .reply(200, [existingReview('github-actions[bot]')])
  await expect(publishVerifiedReview(options, cwd)).resolves.toBe(
    'already published',
  )
  scope.done()
})

it.each(['new head', 'new base', 'closed'])(
  'refuses to post after the snapshot changes (%s)',
  async scenario => {
    const latest =
      scenario === 'closed'
        ? snapshot(options.head, options.base, 'closed')
        : scenario === 'new head'
          ? snapshot('1'.repeat(40))
          : snapshot(options.head, '2'.repeat(40))
    const scope = nock('https://api.github.com')
      .get(path)
      .reply(200, snapshot())
      .get(path + '/reviews' + page + '1')
      .reply(200, [])
      .get(path)
      .reply(200, latest)
    await expect(publishVerifiedReview(options, cwd)).rejects.toThrow(
      'base or head changed',
    )
    scope.done()
  },
)

it('requires the requested head and skips publication when coverage does not establish a finding', async () => {
  await expect(
    publishVerifiedReview({ ...options, expectedHead: clean }, cwd),
  ).rejects.toThrow('stale')
  const scope = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot(clean))
  await expect(
    publishVerifiedReview(
      { ...options, head: clean, expectedHead: clean },
      cwd,
    ),
  ).resolves.toBe('no verified findings')
  scope.done()
})

it('distinguishes no findings with partial coverage, unsupported scope, and an empty scope', async () => {
  const log = vi.spyOn(console, 'log').mockImplementation(() => undefined)
  try {
    const range = { base: options.base, head: clean, verifyOnly: true }
    const changes = await readChanges(cwd, range)
    expect(changes.gaps).toContain('"unreviewable.bin" (binary change)')
    expect(reportVerifiedFindings(cwd, changes, '')).toMatchObject({
      findings: 0,
      supported: 1,
      unsupported: 1,
    })
    expect(log).toHaveBeenCalledWith(
      'No independently verified findings in the checked assertions.',
    )
    expect(log).toHaveBeenCalledWith(
      expect.stringContaining('Unverified hunk: "unsupported.mjs":2'),
    )
    const unsupported = await readChanges(cwd, {
      ...range,
      path: 'unsupported.mjs',
    })
    reportVerifiedFindings(cwd, unsupported, '')
    expect(log).toHaveBeenCalledWith(
      'Could not verify any changed hunks with supported committed assertions.',
    )
    const empty = await readChanges(cwd, { ...range, path: 'missing.mjs' })
    reportVerifiedFindings(cwd, empty, '')
    expect(log).toHaveBeenCalledWith(
      'No changed text hunks in the selected scope.',
    )
  } finally {
    log.mockRestore()
  }
})

it('suppresses a local duplicate using the identity verified by GitHub', async () => {
  const scope = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot())
    .get('/user')
    .reply(200, { login: 'reviewer', type: 'User' })
    .get(path + '/reviews' + page + '1')
    .reply(200, [existingReview('reviewer')])
  await expect(
    publishVerifiedReview({ ...options, local: true }, cwd),
  ).resolves.toBe('already published')
  scope.done()
})

it('publishes only the broken AVA boundary while an equivalent change stays quiet', async () => {
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const commit = (label: string) => {
    git('add', '--all')
    git(
      '-c',
      'user.name=Test',
      '-c',
      'user.email=review@example.invalid',
      '-c',
      'commit.gpgsign=false',
      'commit',
      '-qm',
      label,
    )
    return git('rev-parse', 'HEAD')
  }
  const implementation = [
    "'use strict';",
    'const isWide = code => {',
    '  if (Number.isNaN(code)) return false;',
    '  if (code >= 0x100 && code <= 0x400) return true;',
    '  return false;',
    '};',
    'module.exports = isWide;',
    'module.exports.default = isWide;',
  ].join('\n')
  writeFileSync(join(cwd, 'package.json'), '{"scripts":{"test":"ava"}}\n')
  writeFileSync(
    join(cwd, 'test.js'),
    [
      "import test from 'ava';",
      "import checkDisplayWidth from '.';",
      "test('boundaries', t => {",
      '  t.true(checkDisplayWidth(0x400));',
      "  t.false(checkDisplayWidth('a'.codePointAt(0)));",
      '  t.false(checkDisplayWidth(NaN));',
      '});',
    ].join('\n'),
  )
  writeFileSync(join(cwd, 'index.js'), implementation)
  const base = commit('stable AVA assertions')
  const equivalent = implementation
    .replace('Number.isNaN(code)', '!Number.isInteger(code)')
    .replace(
      'if (code >= 0x100 && code <= 0x400) return true;\n  return false;',
      'return code >= 0x100 && code <= 0x400;',
    )
  writeFileSync(join(cwd, 'index.js'), equivalent)
  const same = commit('equivalent return')
  const cleanReview = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot(same, base))
  await expect(
    publishVerifiedReview(
      { ...options, base, head: same, expectedHead: same },
      cwd,
    ),
  ).resolves.toBe('no verified findings')
  cleanReview.done()

  writeFileSync(
    join(cwd, 'index.js'),
    equivalent.replace('code <= 0x400', 'code < 0x400'),
  )
  const head = commit('regression at the upper boundary')
  let body: Record<string, unknown> = {}
  const broken = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot(head, same))
    .get(path + '/reviews' + page + '1')
    .reply(200, [])
    .get(path)
    .reply(200, snapshot(head, same))
    .post(path + '/reviews', value => {
      body = value
      return true
    })
    .reply(200, { id: 501 })
  await expect(
    publishVerifiedReview(
      { ...options, base: same, head, expectedHead: head },
      cwd,
    ),
  ).resolves.toBe('published')
  expect(body).toMatchObject({
    commit_id: head,
    event: 'COMMENT',
    body: expect.stringContaining('"test.js":4 expects true'),
  })
  broken.done()
})

it('publishes a verified array regression and suppresses an equivalent edit', async () => {
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const commit = (label: string, code: string) => {
    writeFileSync(join(cwd, 'parts.mjs'), code)
    git('add', '--all')
    git(
      '-c',
      'user.name=Test',
      '-c',
      'user.email=review@example.invalid',
      '-c',
      'commit.gpgsign=false',
      'commit',
      '-qm',
      label,
    )
    return git('rev-parse', 'HEAD')
  }
  writeFileSync(
    join(cwd, 'parts.test.mjs'),
    `import { test } from 'node:test'
import assert from 'node:assert/strict'
import { parts } from './parts.mjs'
test('preserves empty parts', () => assert.deepStrictEqual(parts('a[][].b'), ['a', '', '', 'b']))
`,
  )
  const base = commit(
    'baseline array assertion',
    "export function parts(input) { return input === 'a[][].b' ? ['a', '', '', 'b'] : [] }\n",
  )
  const same = commit(
    'equivalent condition',
    "export function parts(input) { return input !== 'a[][].b' ? [] : ['a', '', '', 'b'] }\n",
  )
  const quiet = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot(same, base))
  await expect(
    publishVerifiedReview(
      { ...options, base, head: same, expectedHead: same },
      cwd,
    ),
  ).resolves.toBe('no verified findings')
  quiet.done()

  const head = commit(
    'drops an empty part',
    "export function parts(input) { return input !== 'a[][].b' ? [] : ['a', '', 'b'] }\n",
  )
  const broken = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot(head, same))
    .get(path + '/reviews' + page + '1')
    .reply(200, [])
    .get(path)
    .reply(200, snapshot(head, same))
    .post(path + '/reviews', body => {
      expect(body.event).toBe('COMMENT')
      expect(body.commit_id).toBe(head)
      expect(body.body).toContain('now returns ["a","","b"]')
      expect(body.body).toContain('"parts.test.mjs":4 expects ["a","","","b"]')
      return true
    })
    .reply(200, { id: 502 })
  await expect(
    publishVerifiedReview(
      { ...options, base: same, head, expectedHead: head },
      cwd,
    ),
  ).resolves.toBe('published')
  broken.done()
})

it('verifies AVA string assertions through equivalent prefix checks and catches a regression', async () => {
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const save = (expression: string) => {
    writeFileSync(
      join(cwd, 'index.js'),
      String.raw`export default function convert(path) {
  const preserve = ${expression};
  if (preserve) return path;
  return path.replace(/\\/g, '/');
}`,
    )
    git('add', '--all')
    git(
      '-c',
      'user.name=Test',
      '-c',
      'user.email=review@example.invalid',
      '-c',
      'commit.gpgsign=false',
      'commit',
      '-qm',
      'prefix case',
    )
    return git('rev-parse', 'HEAD')
  }
  writeFileSync(
    join(cwd, 'package.json'),
    '{"type":"module","exports":"./index.js","scripts":{"test":"ava"}}',
  )
  writeFileSync(
    join(cwd, 'test.js'),
    String.raw`import test from 'ava';
import convert from './index.js';
test('normalize ordinary paths', t => {
  t.is(convert('c:\\hello'), 'c:/hello');
});
test('preserve special paths', t => {
  const path = '\\\\?\\c:\\hello';
  t.is(convert(path), path);
});`,
  )
  const base = save(String.raw`/^\\\\\?\\/.test(path)`)
  const same = save(String.raw`path.startsWith('\\\\?\\')`)
  const quiet = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot(same, base))
  await expect(
    publishVerifiedReview(
      { ...options, base, head: same, expectedHead: same },
      cwd,
    ),
  ).resolves.toBe('no verified findings')
  quiet.done()

  const head = save(`path.startsWith('never')`)
  const broken = nock('https://api.github.com')
    .get(path)
    .reply(200, snapshot(head, same))
    .get(path + '/reviews' + page + '1')
    .reply(200, [])
    .get(path)
    .reply(200, snapshot(head, same))
    .post(path + '/reviews', body => {
      expect(body.commit_id).toBe(head)
      expect(body.body).toContain('"test.js":8 expects')
      expect(body.body).toContain('now returns "//?/c:/hello"')
      return true
    })
    .reply(200, { id: 503 })
  await expect(
    publishVerifiedReview(
      { ...options, base: same, head, expectedHead: head },
      cwd,
    ),
  ).resolves.toBe('published')
  broken.done()
})
