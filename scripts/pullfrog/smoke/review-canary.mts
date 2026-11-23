import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { isMainModule } from '../../../src/is-main-module.mts'

const cli = fileURLToPath(new URL('../review.mts', import.meta.url))

export function runReviewCanary(): void {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-pullfrog-canary-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, {
      cwd,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    }).trim()
  const commit = () => {
    git('add', '--all')
    git(
      '-c',
      'user.name=Pullfrog canary',
      '-c',
      'user.email=canary@example.invalid',
      '-c',
      'commit.gpgsign=false',
      'commit',
      '-qm',
      'synthetic review fixture',
    )
    return git('rev-parse', 'HEAD')
  }
  const run = (
    base: string,
    head: string,
    diagnostics = false,
  ): { stderr: string; stdout: string } => {
    const result = spawnSync(
      process.execPath,
      [
        cli,
        '--base',
        base,
        '--head',
        head,
        ...(diagnostics ? [] : ['--verify-only']),
      ],
      {
        cwd,
        encoding: 'utf8',
        env: process.env,
        maxBuffer: 1024 * 1024,
      },
    )
    assert.equal(result.status, 0, result.stderr || result.error?.message)
    return { stderr: result.stderr, stdout: result.stdout }
  }
  try {
    git('init', '-q')
    git('config', 'user.name', 'Pullfrog canary')
    git('config', 'user.email', 'canary@example.invalid')
    writeFileSync(
      join(cwd, 'fallback.mjs'),
      'export function fallback(value) {\n  return value ?? 30\n}\n',
    )
    writeFileSync(
      join(cwd, 'fallback.test.mjs'),
      "import assert from 'node:assert/strict'\nimport { test } from 'node:test'\nimport { fallback } from './fallback.mjs'\ntest('preserves zero', () => { assert.equal(fallback(0), 0) })\n",
    )
    const base = commit()

    writeFileSync(
      join(cwd, 'fallback.mjs'),
      'export function fallback(value) {\n  return value === null ? 30 : value\n}\n',
    )
    const clean = run(base, commit()).stdout
    assert.match(
      clean,
      /Committed assertion coverage: [1-9]\d* supported, \d+ unsupported, 0 findings across 1 hunks\./,
    )

    writeFileSync(
      join(cwd, 'fallback.mjs'),
      'export function fallback(value) {\n  return value || 30\n}\n',
    )
    const brokenHead = commit()
    const broken = run(
      base,
      brokenHead,
      Boolean(process.env['AIAH_REVIEW_BASE_URL']),
    )
    const brokenReport = broken.stdout
    assert.match(brokenReport, /fallback with \{"value":0\} now returns 30/)
    assert.match(brokenReport, /1 findings across 1 hunks/)
    let gemmaSummary = 'not run; no review endpoint was configured'
    if (process.env['AIAH_REVIEW_BASE_URL']) {
      gemmaSummary =
        /Model diagnostics: (\{.*\})/.exec(broken.stderr)?.[1] ?? ''
      assert(
        gemmaSummary,
        'Gemma review diagnostics did not report status counts.',
      )
    }

    writeFileSync(
      join(cwd, 'fallback.mjs'),
      'export function fallback(value) {\n  return Number(value ?? 30)\n}\n',
    )
    const abstained = run(base, commit()).stdout
    assert.match(abstained, /No independently verified findings/)
    assert.match(abstained, /unsupported/)
    const abstention = /Committed assertion coverage: .*\./.exec(abstained)?.[0]
    assert(
      abstention,
      'The abstention case did not report verification coverage.',
    )
    console.log(
      'Review canary clean case: zero false findings with supported assertion coverage.',
    )
    console.log(
      'Review canary broken case: found the known zero-value regression.',
    )
    console.log('Review canary abstention case: ' + abstention)
    console.log('Gemma diagnostic counts: ' + gemmaSummary)
  } finally {
    rmSync(cwd, { force: true, recursive: true })
  }
}

if (isMainModule(import.meta.url)) {
  runReviewCanary()
}
