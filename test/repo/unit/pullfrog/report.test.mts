import { execFileSync, spawnSync } from 'node:child_process'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, it } from 'vitest'

it('keeps model accusations out of the Actions summary and escapes finding text', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-report-'))
  const script = fileURLToPath(
    new URL(
      '../../../../scripts/pullfrog/review-workflow.mts',
      import.meta.url,
    ),
  )
  try {
    const git = (...args: string[]) =>
      execFileSync('git', args, { cwd, encoding: 'utf8' })
    git('init', '-q')
    for (const label of ['base', 'head']) {
      git(
        '-c',
        'user.name=Test',
        '-c',
        'user.email=test@example.org',
        '-c',
        'commit.gpgsign=false',
        'commit',
        '-qm',
        label,
        '--allow-empty',
      )
    }
    mkdirSync(join(cwd, 'scripts/pullfrog'), { recursive: true })
    const summary = join(cwd, 'summary.md')
    const run = (stdout: string, status: number, contract = '') => {
      writeFileSync(summary, '')
      writeFileSync(
        join(cwd, 'scripts/pullfrog/review.mts'),
        `console.error('UNVERIFIED BUG', process.argv.includes('--verify-only') ? 'assertions only' : 'diagnostics enabled'); console.log(${JSON.stringify(stdout)}); process.exitCode=${status}`,
      )
      return spawnSync(process.execPath, [script], {
        cwd,
        encoding: 'utf8',
        env: {
          ...process.env,
          GITHUB_STEP_SUMMARY: summary,
          REVIEW_CONTRACT: contract,
          REVIEW_DIAGNOSTICS: 'false',
          REVIEW_TARGET: git('rev-parse', 'HEAD').trim(),
        },
      })
    }
    const successful = run('literal mismatch for "<title>"', 0)
    expect(successful.status).toBe(0)
    expect(successful.stdout).toContain('UNVERIFIED BUG')
    expect(successful.stdout).toContain('assertions only')
    expect(readFileSync(summary, 'utf8')).toContain('&lt;title&gt;')
    expect(readFileSync(summary, 'utf8')).not.toContain('UNVERIFIED')
    expect(run('', 0, 'preserve zero').stdout).toContain('diagnostics enabled')
    expect(run('', 1).status).not.toBe(0)
    expect(readFileSync(summary, 'utf8')).toContain('incomplete')
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})
