import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'

import { compareModels } from '../../../scripts/pullfrog/check/adapter.mts'
import {
  prepareShadowHunks,
  shadowInspectionHunks,
  type ReviewUnit,
} from '../../../scripts/pullfrog/review.mts'
import { splitModelHunk } from '../../../scripts/pullfrog/review/excerpts.mts'

it('uses function boundaries and keeps the original line coordinates', () => {
  const unit: ReviewUnit = {
    path: 'src/handler.ts',
    line: 30,
    side: 'head',
    patch: [
      '@@ -20,2 +30,4 @@',
      '-function old() {',
      '-}',
      '+function first() {',
      '+}',
      '+function second() {',
      '+}',
    ].join('\n'),
  }
  const originalPatch = unit.patch
  const excerpts = splitModelHunk(unit)
  expect(excerpts.map(({ side, line }) => [side, line])).toEqual([
    ['head', 30],
    ['head', 32],
    ['base', 20],
  ])
  expect(excerpts[1]).toMatchObject({
    excerpt: { index: 3, line: 30, side: 'head' },
    patch: expect.stringContaining('+function second()'),
  })
  expect(excerpts[0]?.patch).not.toContain('function second')
  expect(unit.patch).toBe(originalPatch)
})

it('bounds the number and size of excerpts and preserves later source lines', () => {
  const patch = [
    '@@ -0,0 +1,31 @@',
    '+' + '🧪'.repeat(1000),
    ...Array.from({ length: 30 }, (_, index) => `+function item${index}() {}`),
  ].join('\n')
  const excerpts = splitModelHunk({
    path: 'large.ts',
    line: 1,
    side: 'head',
    patch,
  })
  expect(excerpts).toHaveLength(8)
  expect(excerpts[0]?.line).toBe(2)
  expect(excerpts.every(row => Buffer.byteLength(row.patch) < 1800)).toBe(true)
})

it('prioritizes added executable code ahead of an import or comment section', () => {
  const excerpts = splitModelHunk({
    path: 'handler.ts',
    line: 1,
    side: 'head',
    patch:
      '@@ -0,0 +1,3 @@\n+// return value next\n+function run() {\n+  return 1',
  })
  expect(excerpts.map(row => row.line)).toEqual([2, 1])
})

it('fits shadow excerpts with the same tokenizer and keeps the ten-slot limit', async () => {
  const normal = Array.from({ length: 10 }, (_, line): ReviewUnit => ({
    path: 'normal.ts',
    line,
    side: 'head',
    patch: '@@ -1 +1 @@\n-return false\n+return true',
  }))
  const oversized: ReviewUnit = {
    path: 'large.ts',
    line: 1,
    side: 'head',
    patch: [
      '@@ -0,0 +1,22 @@',
      '+function first() {}',
      ...Array.from({ length: 20 }, () => '+' + 'x'.repeat(200)),
      '+function last() {}',
    ].join('\n'),
  }
  const tokenizer = vi.fn<typeof fetch>(async (_, init) => {
    const body = JSON.parse(String(init?.body))
    const count = body.messages[1].content.includes('Excerpt ') ? 900 : 4000
    return Response.json({ input_tokens: count })
  })
  vi.stubGlobal('fetch', tokenizer)
  try {
    const { original, excerpts, gaps } = await prepareShadowHunks(
      [...normal, oversized],
      2400,
      'http://127.0.0.1:8402/v1',
      new AbortController().signal,
    )
    expect(original).toEqual(normal)
    expect(excerpts.length).toBeGreaterThan(1)
    expect(gaps[0]).toContain('formatted prompt needs 4000 tokens')
    const selected = shadowInspectionHunks(original, excerpts)
    expect(selected).toHaveLength(10)
    expect(selected.slice(0, 8)).toEqual(normal.slice(0, 8))
    expect(selected.slice(8).every(unit => unit.excerpt !== undefined)).toBe(
      true,
    )
  } finally {
    vi.unstubAllGlobals()
  }
})

it('fails closed on a tokenizer error and on cancellation', async () => {
  const unit: ReviewUnit = {
    path: 'large.ts',
    side: 'head',
    line: 1,
    patch: '@@ -1 +1 @@\n+' + 'x'.repeat(3000),
  }
  const request = vi.fn<typeof fetch>(
    async () => new Response(null, { status: 503 }),
  )
  vi.stubGlobal('fetch', request)
  try {
    await expect(
      prepareShadowHunks(
        [unit],
        2400,
        'http://127.0.0.1:8000/v1',
        new AbortController().signal,
      ),
    ).rejects.toThrow('tokenizer unavailable')
    await expect(
      prepareShadowHunks([unit], 2400, undefined, AbortSignal.abort()),
    ).rejects.toThrow()
    expect(request).toHaveBeenCalledTimes(1)
  } finally {
    vi.unstubAllGlobals()
  }
})

it('sends identical oversized-hunk excerpts to both review models', async () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-shadow-excerpts-'))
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
  const prompts = new Map<string, unknown[]>()
  vi.stubGlobal(
    'fetch',
    vi.fn<typeof fetch>(async (input, init) => {
      const url = new URL(String(input))
      const { messages } = JSON.parse(String(init?.body))
      const excerpt = messages[1].content.includes('Excerpt ')
      if (url.pathname.endsWith('/input_tokens')) {
        return Response.json({ input_tokens: excerpt ? 500 : 5000 })
      }
      expect(messages[0].content).toContain(
        'Judge only the visible changed lines',
      )
      prompts.set(url.port, [...(prompts.get(url.port) ?? []), messages])
      return Response.json({
        choices: [
          {
            finish_reason: 'stop',
            message: { content: '{"verdict":"unknown"}' },
          },
        ],
      })
    }),
  )
  vi.stubEnv('AIAH_CONTEXT', '2400')
  try {
    git('init', '-q')
    const path = join(cwd, 'large.mjs')
    writeFileSync(path, 'export function run() { return 0 }\n')
    const base = commit()
    writeFileSync(
      path,
      Array.from(
        { length: 30 },
        (_, index) =>
          `export function example${index}() { return "${'x'.repeat(100)}" }\n`,
      ).join(''),
    )
    const head = commit()
    const report = await compareModels(
      cwd,
      [{ base, head, labels: [] }],
      'http://127.0.0.1:8410/v1',
      'http://127.0.0.1:8411/v1',
    )
    expect(report.shadow[0]).toMatchObject({
      eligibleOriginal: 0,
      eligibleExcerpts: 8,
    })
    expect(prompts.get('8410')).toHaveLength(2)
    expect(prompts.get('8410')).toEqual(prompts.get('8411'))
    expect(report.adapterGate).toMatchObject({ gain: 0, passed: false })
  } finally {
    vi.unstubAllGlobals()
    vi.unstubAllEnvs()
    rmSync(cwd, { recursive: true, force: true })
  }
})
