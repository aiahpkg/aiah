import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { loadBotConfig } from '../../../scripts/bot/config.mts'
import { GitHubClient } from '../../../scripts/bot/github.mts'
import type { BotToolContext } from '../../../scripts/bot/tools.mts'
import { executeBotTool, getChangedFiles } from '../../../scripts/bot/tools.mts'

const repoRoot = fileURLToPath(new URL('../../..', import.meta.url))
const config = loadBotConfig(repoRoot)

function git(cwd: string, ...args: string[]): string {
  return execFileSync('git', ['-c', 'commit.gpgsign=false', ...args], {
    cwd,
    encoding: 'utf8',
    env: {
      ...process.env,
      GIT_CONFIG_GLOBAL: '/dev/null',
      GIT_CONFIG_NOSYSTEM: '1',
      GIT_AUTHOR_NAME: 'Test',
      GIT_AUTHOR_EMAIL: 'test@example.com',
      GIT_COMMITTER_NAME: 'Test',
      GIT_COMMITTER_EMAIL: 'test@example.com',
    },
  }).trim()
}

describe('aiah-bot read-only local git tools', () => {
  let tmpDir = ''
  let baseSha = ''
  let headSha = ''

  beforeAll(() => {
    tmpDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-bot-tools-'))
    git(tmpDir, 'init', '-b', 'main')
    writeFileSync(
      path.join(tmpDir, 'unchanged.txt'),
      'line-1\nline-2\nkeep-me\n',
      'utf8',
    )
    writeFileSync(
      path.join(tmpDir, 'app.ts'),
      'export function greet() {\n  return "hello"\n}\n',
      'utf8',
    )
    git(tmpDir, 'add', '.')
    git(tmpDir, 'commit', '-m', 'base commit')
    baseSha = git(tmpDir, 'rev-parse', 'HEAD')

    git(tmpDir, 'checkout', '-b', 'pr-branch')
    writeFileSync(
      path.join(tmpDir, 'app.ts'),
      'export function greet() {\n  return "hello [world]"\n}\n',
      'utf8',
    )
    const manyLines = Array.from(
      { length: 80 },
      (_, i) => `match-token line-${i + 1}`,
    ).join('\n')
    writeFileSync(path.join(tmpDir, 'pr-only.txt'), manyLines + '\n', 'utf8')
    git(tmpDir, 'add', '.')
    git(tmpDir, 'commit', '-m', 'pr commit')
    headSha = git(tmpDir, 'rev-parse', 'HEAD')

    // Return working tree strictly to default branch (no untrusted PR files on disk).
    git(tmpDir, 'checkout', 'main')
  })

  afterAll(() => {
    if (tmpDir) {
      rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it('reads changed and unchanged files strictly from pinned SHAs while working tree stays on main', async () => {
    const ctx: BotToolContext = {
      cwd: tmpDir,
      baseSha,
      headSha,
      isPullRequest: true,
      config,
    }
    const changed = getChangedFiles(tmpDir, baseSha, headSha, 100)
    expect(changed.files).toEqual(['app.ts', 'pr-only.txt'])

    // pr-only.txt does NOT exist in working tree on main, yet read_file reads it from pinned headSha.
    const prFile = await executeBotTool(
      'read_file',
      { path: 'pr-only.txt', startLine: 1, lineCount: 3 },
      ctx,
    )
    expect(prFile.ok).toBe(true)
    expect(prFile.output).toContain('1: match-token line-1')
    expect(prFile.output).toContain('3: match-token line-3')

    const baseApp = await executeBotTool(
      'read_file',
      { path: 'app.ts', ref: 'base' },
      ctx,
    )
    expect(baseApp.ok).toBe(true)
    expect(baseApp.output).toContain('return "hello"')

    const headApp = await executeBotTool(
      'read_file',
      { path: 'app.ts', ref: 'head' },
      ctx,
    )
    expect(headApp.ok).toBe(true)
    expect(headApp.output).toContain('return "hello [world]"')

    const unchanged = await executeBotTool(
      'read_file',
      { path: 'unchanged.txt' },
      ctx,
    )
    expect(unchanged.ok).toBe(true)
    expect(unchanged.output).toContain('keep-me')
  })

  it('supports git_diff, git_log, and fixed-string bounded git_grep', async () => {
    const ctx: BotToolContext = {
      cwd: tmpDir,
      baseSha,
      headSha,
      isPullRequest: true,
      config,
    }
    const diff = await executeBotTool('git_diff', { path: 'app.ts' }, ctx)
    expect(diff.ok).toBe(true)
    expect(diff.output).toContain('+  return "hello [world]"')

    const log = await executeBotTool('git_log', { limit: 5 }, ctx)
    expect(log.ok).toBe(true)
    expect(log.output).toContain('pr commit')
    expect(log.output).not.toContain('base commit')

    // Fixed-string (-F) grep matches regex metacharacters literally without ReDoS.
    const literalGrep = await executeBotTool(
      'git_grep',
      { query: '[world]' },
      ctx,
    )
    expect(literalGrep.ok).toBe(true)
    expect(literalGrep.output).toContain('app.ts:2:')

    // Flag-like queries starting with '-' are treated as literal search strings via -e.
    const dashGrep = await executeBotTool('git_grep', { query: '-1' }, ctx)
    expect(dashGrep.ok).toBe(true)
    expect(dashGrep.output).toContain('line-1')
  })

  it('enforces 256-char grep limit, 50-line / 16000-char caps, path safety, and rejects unknown tools', async () => {
    const ctx: BotToolContext = {
      cwd: tmpDir,
      baseSha,
      headSha,
      isPullRequest: true,
      config,
    }
    const tooLong = await executeBotTool(
      'git_grep',
      { query: 'a'.repeat(257) },
      ctx,
    )
    expect(tooLong.ok).toBe(false)
    expect(tooLong.output).toMatch(/256-character limit/)

    const traversal = await executeBotTool(
      'read_file',
      { path: '../package.json' },
      ctx,
    )
    expect(traversal.ok).toBe(false)
    expect(traversal.output).toMatch(/Invalid repository path/)

    const boundedDiff = await executeBotTool(
      'git_diff',
      { path: 'pr-only.txt' },
      ctx,
    )
    expect(boundedDiff.ok).toBe(true)
    expect(boundedDiff.truncated).toBe(true)
    expect(boundedDiff.output.split('\n').length).toBeLessThanOrEqual(52)

    const shell = await executeBotTool('bash', { command: 'rm -rf /' }, ctx)
    expect(shell.ok).toBe(false)
    expect(shell.output).toMatch(/not available/i)
  })

  it('uses three-dot merge-base diff so unrelated commits on main do not pollute PR changed files or diffs', async () => {
    // Advance main with an unrelated commit after pr-branch diverged.
    writeFileSync(
      path.join(tmpDir, 'main-only.txt'),
      'added later on main\n',
      'utf8',
    )
    writeFileSync(
      path.join(tmpDir, 'binary.bin'),
      Buffer.from([0x00, 0x01, 0x02, 0xff]),
    )
    git(tmpDir, 'add', '.')
    git(tmpDir, 'commit', '-m', 'unrelated main advance')
    const movedMainSha = git(tmpDir, 'rev-parse', 'HEAD')

    const changed = getChangedFiles(tmpDir, movedMainSha, headSha, 100)
    expect(changed.files).toEqual(['app.ts', 'pr-only.txt'])
    expect(changed.files).not.toContain('main-only.txt')

    const ctx: BotToolContext = {
      cwd: tmpDir,
      baseSha: movedMainSha,
      headSha,
      isPullRequest: true,
      config,
    }
    const diff = await executeBotTool('git_diff', {}, ctx)
    expect(diff.ok).toBe(true)
    expect(diff.output).not.toContain('main-only.txt')

    const binRead = await executeBotTool(
      'read_file',
      { path: 'binary.bin', ref: 'base' },
      ctx,
    )
    expect(binRead.ok).toBe(false)
    expect(binRead.output).toMatch(/binary file/i)

    // Files larger than maxFileReadBytes + 64 KiB still return bounded numbered lines instead of failing on ENOBUFS.
    const largeLines = Array.from(
      { length: 2600 },
      (_, i) => `big-line-${String(i + 1).padStart(4, '0')} ${'x'.repeat(60)}`,
    ).join('\n')
    writeFileSync(path.join(tmpDir, 'large.txt'), largeLines + '\n', 'utf8')
    git(tmpDir, 'add', 'large.txt')
    git(tmpDir, 'commit', '-m', 'add large text file')
    const largeSha = git(tmpDir, 'rev-parse', 'HEAD')
    const largeRead = await executeBotTool(
      'read_file',
      { path: 'large.txt', ref: 'head', startLine: 1, lineCount: 5 },
      { ...ctx, headSha: largeSha },
    )
    expect(largeRead.ok).toBe(true)
    expect(largeRead.truncated).toBe(true)
    expect(largeRead.output).toContain('1: big-line-0001')
    expect(largeRead.output).toContain('capped at 65536 bytes')

    // Reading past EOF returns an explicit hint rather than an empty string.
    const pastEof = await executeBotTool(
      'read_file',
      { path: 'unchanged.txt', startLine: 999, lineCount: 10 },
      ctx,
    )
    expect(pastEof.ok).toBe(true)
    expect(pastEof.output).toContain('past end of file')

    // git_grep errors (e.g. missing cwd / ENOENT) fail loudly instead of returning "(no matches)".
    const badCwdGrep = await executeBotTool(
      'git_grep',
      { query: 'greet' },
      { ...ctx, cwd: path.join(tmpDir, 'does-not-exist') },
    )
    expect(badCwdGrep.ok).toBe(false)
    expect(badCwdGrep.output).toMatch(/git grep failed/i)
  })

  it('fetches CI job logs across 302 redirects without forwarding Authorization and preserves the log tail', async () => {
    const logLines = Array.from({ length: 150 }, (_, i) => `step-line-${i + 1}`)
    let blobSawAuth = false
    const mockGh = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'ghs_secret_token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async (input, init) => {
        const url = new URL(String(input))
        if (url.hostname === 'logs.blob.test') {
          const headers = new Headers(init?.headers)
          blobSawAuth = headers.has('authorization')
          return new Response(logLines.join('\n') + '\n', { status: 200 })
        }
        if (url.pathname.endsWith('/actions/runs')) {
          return new Response(JSON.stringify({ workflow_runs: [{ id: 10 }] }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          })
        }
        if (url.pathname.endsWith('/jobs')) {
          return new Response(
            JSON.stringify({
              jobs: [
                {
                  id: 77,
                  name: 'CI / test',
                  status: 'completed',
                  conclusion: 'failure',
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/jobs/77/logs')) {
          return new Response(null, {
            status: 302,
            headers: {
              location: 'https://logs.blob.test/job-77?sig=presigned',
            },
          })
        }
        return new Response('', { status: 404 })
      },
    })

    const ctx: BotToolContext = {
      cwd: tmpDir,
      baseSha,
      headSha,
      isPullRequest: true,
      config,
      github: mockGh,
    }
    const res = await executeBotTool('ci_logs', {}, ctx)
    expect(res.ok).toBe(true)
    expect(res.truncated).toBe(true)
    expect(blobSawAuth).toBe(false)
    // Tail line (150) must be preserved (never chopped off by head truncation).
    expect(res.output).toContain('Job 77: CI / test (failure)')
    expect(res.output).toContain('step-line-150')
    expect(res.output).not.toContain('step-line-1\n')

    // Missing/expired job logs return ok: false gracefully without throwing.
    const errGh = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'ghs_secret_token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async input => {
        const url = new URL(String(input))
        if (url.pathname.endsWith('/actions/runs')) {
          return new Response(JSON.stringify({ workflow_runs: [{ id: 10 }] }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          })
        }
        if (url.pathname.endsWith('/jobs')) {
          return new Response(
            JSON.stringify({
              jobs: [
                {
                  id: 88,
                  name: 'Expired',
                  status: 'completed',
                  conclusion: 'failure',
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response('Gone', { status: 410 })
      },
    })
    const errRes = await executeBotTool(
      'ci_logs',
      {},
      { ...ctx, github: errGh },
    )
    expect(errRes.ok).toBe(false)
    expect(errRes.output).toMatch(/410/)
  })
})
