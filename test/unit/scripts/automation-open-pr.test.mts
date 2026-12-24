import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { describe, expect, it } from 'vitest'

import { assertSingleCommitAhead } from '../../../scripts/ci/automation-open-pr.mts'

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

describe('automation-open-pr single-commit guard', () => {
  it('accepts exactly 1 commit ahead of base and rejects 0 or 2+ commits', () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-open-pr-'))
    try {
      git(tmpDir, 'init', '-b', 'main')
      writeFileSync(path.join(tmpDir, 'file.txt'), 'base\n', 'utf8')
      git(tmpDir, 'add', '.')
      git(tmpDir, 'commit', '-m', 'chore: base')
      const baseSha = git(tmpDir, 'rev-parse', 'HEAD')

      expect(() => assertSingleCommitAhead(baseSha, tmpDir)).toThrow(
        /Expected exactly 1 commit ahead/,
      )

      git(tmpDir, 'checkout', '-b', 'bot-pr')
      writeFileSync(path.join(tmpDir, 'file.txt'), 'one\n', 'utf8')
      git(tmpDir, 'add', '.')
      git(tmpDir, 'commit', '-m', 'chore: update dependencies')
      expect(() => assertSingleCommitAhead(baseSha, tmpDir)).not.toThrow()

      writeFileSync(path.join(tmpDir, 'file.txt'), 'two\n', 'utf8')
      git(tmpDir, 'add', '.')
      git(tmpDir, 'commit', '-m', 'chore: extra fixup commit')
      expect(() => assertSingleCommitAhead(baseSha, tmpDir)).toThrow(
        /found 2\. Keep bot PRs to one commit/,
      )
    } finally {
      rmSync(tmpDir, { recursive: true, force: true })
    }
  })
})
