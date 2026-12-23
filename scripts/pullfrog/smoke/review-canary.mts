import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run the Pullfrog review canary suite covering clean, broken, abstention, and Python cases.',
  help: 'Usage: node scripts/pullfrog/smoke/review-canary.mts',
  category: 'pullfrog',
  tags: ['pullfrog', 'smoke', 'canary', 'review'],
  mutates: false,
}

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
    assert.equal(result.status, 0, result.stderr || result.error?.message || '')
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
    assert.doesNotMatch(
      clean,
      /no related test or caller was found/i,
      'Review canary clean case must resolve related test evidence.',
    )
    assert.match(
      clean,
      /Committed assertion coverage: 1 supported, 0 unsupported, 0 findings across 1 hunks\./,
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
    assert.doesNotMatch(
      brokenReport,
      /no related test or caller was found/i,
      'Review canary broken case must resolve related test evidence.',
    )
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
      const counts = JSON.parse(gemmaSummary) as Record<string, number>
      assert.equal(
        Object.values(counts).reduce((total, count) => total + count, 0),
        1,
        'The review canary must complete exactly one model diagnostic.',
      )
      assert(
        ['candidate', 'unknown', 'no finding'].every(
          key => Number.isSafeInteger(counts[key]) && counts[key]! >= 0,
        ),
        'Gemma review diagnostics reported invalid status counts.',
      )
      assert.match(
        broken.stdout,
        /Model diagnostics attempted 1 of 1 eligible hunks, with 0 request errors\./,
      )
    }

    writeFileSync(
      join(cwd, 'fallback.mjs'),
      'export function fallback(value) {\n  return Number(value ?? 30)\n}\n',
    )
    const abstained = run(base, commit()).stdout
    assert.match(abstained, /Could not verify any changed hunks/)
    assert.match(abstained, /unsupported/)
    const abstention =
      /Committed assertion coverage: 0 supported, 1 unsupported, 0 findings across 1 hunks\./.exec(
        abstained,
      )?.[0]
    assert(
      abstention,
      'The abstention case did not report verification coverage.',
    )
    writeFileSync(
      join(cwd, 'precision.py'),
      'def preserve(number):\n    return number\n',
    )
    writeFileSync(
      join(cwd, 'test_precision.py'),
      'from precision import preserve\ndef test_integral_float():\n    assert preserve(9007199254740991.0) == 9007199254740991.0\n',
    )
    const precisionBase = commit()
    writeFileSync(
      join(cwd, 'precision.py'),
      'def preserve(number):\n    return number + 1\n',
    )
    const precision = run(precisionBase, commit()).stdout
    assert.match(
      precision,
      /Committed assertion coverage: 0 supported, 1 unsupported, 0 findings across 1 hunks\./,
      'An integral Python float must abstain rather than become a false finding.',
    )
    console.log(
      'Review canary clean case: zero false findings with supported assertion coverage.',
    )
    console.log(
      'Review canary broken case: found the known zero-value regression.',
    )
    console.log('Review canary abstention case: ' + abstention)
    console.log('Review canary Python integral-float case: safely abstained.')
    console.log('Gemma diagnostic counts: ' + gemmaSummary)
  } finally {
    rmSync(cwd, { force: true, recursive: true })
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(() => runReviewCanary(), SCRIPT_META)
}
