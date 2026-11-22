import { execFileSync } from 'node:child_process'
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
import { expect, it, vi } from 'vitest'

import { runReviewWorkflow } from '../../../../scripts/pullfrog/review-workflow.mts'

it('keeps model accusations out of the Actions summary and escapes finding text', async () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-report-'))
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
    const run = (stdout: string, status: number, contract = '', log = true) => {
      writeFileSync(summary, '')
      writeFileSync(
        join(cwd, 'scripts/pullfrog/review.mts'),
        `${log ? `console.error('UNVERIFIED BUG', process.argv.includes('--verify-only') ? 'assertions only' : 'diagnostics enabled');` : ''} console.log(${JSON.stringify(stdout)}); process.exitCode=${status}`,
      )
      const output = vi.spyOn(process.stdout, 'write').mockReturnValue(true)
      try {
        runReviewWorkflow(
          {
            ...process.env,
            GITHUB_STEP_SUMMARY: summary,
            REVIEW_CONTRACT: contract,
            REVIEW_DIAGNOSTICS: 'false',
            REVIEW_TARGET: git('rev-parse', 'HEAD').trim(),
          },
          cwd,
        )
        return output.mock.calls.map(([line]) => line).join('')
      } finally {
        output.mockRestore()
      }
    }
    const successful = run('literal mismatch for "<title>"', 0)
    expect(successful).toContain('UNVERIFIED BUG')
    expect(successful).toContain('assertions only')
    expect(readFileSync(summary, 'utf8')).toContain('&lt;title&gt;')
    expect(readFileSync(summary, 'utf8')).not.toContain('UNVERIFIED')
    expect(run('', 0, '', false)).toContain(
      'No independently verified findings.',
    )
    expect(run('', 0, 'preserve zero')).toContain('diagnostics enabled')
    expect(() => run('', 1)).toThrow('Focused review failed')
    expect(readFileSync(summary, 'utf8')).toContain('incomplete')
    expect(() => runReviewWorkflow({})).toThrow('summary file')
    expect(() =>
      runReviewWorkflow({ GITHUB_STEP_SUMMARY: summary }, cwd),
    ).toThrow('full commit SHA')

    const originalArgs = process.argv
    const originalCwd = process.cwd()
    const target = git('rev-parse', 'HEAD').trim()
    const log = vi.spyOn(process.stdout, 'write').mockReturnValue(true)
    try {
      writeFileSync(
        join(cwd, 'scripts/pullfrog/review.mts'),
        'console.log("CLI review completed")',
      )
      vi.stubEnv('GITHUB_STEP_SUMMARY', summary)
      vi.stubEnv('REVIEW_TARGET', target)
      process.chdir(cwd)
      process.argv = [
        process.execPath,
        fileURLToPath(
          new URL(
            '../../../../scripts/pullfrog/review-workflow.mts',
            import.meta.url,
          ),
        ),
      ]
      vi.resetModules()
      await import('../../../../scripts/pullfrog/review-workflow.mts')
      expect(readFileSync(summary, 'utf8')).toContain('CLI review completed')
    } finally {
      process.argv = originalArgs
      process.chdir(originalCwd)
      vi.unstubAllEnvs()
      log.mockRestore()
    }
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})
