import { execFileSync, spawnSync } from 'node:child_process'
import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

function hasCommit(sha: string, cwd: string): boolean {
  return (
    spawnSync('git', ['cat-file', '-e', `${sha}^{commit}`], {
      cwd,
      stdio: 'ignore',
    }).status === 0
  )
}

function ensureCommitPresent(
  sha: string,
  extraHeader: string,
  cwd: string,
): void {
  if (!hasCommit(sha, cwd)) {
    execFileSync(
      'git',
      ['-c', extraHeader, 'fetch', '--no-tags', 'origin', sha],
      { cwd, stdio: 'inherit' },
    )
  }
  if (!hasCommit(sha, cwd)) {
    throw new Error(`Failed to verify pinned commit ${sha}.`)
  }
}

export function fetchPinnedPrObjects(
  env: NodeJS.ProcessEnv = process.env,
  cwd = REPO_ROOT,
): void {
  const token = env.GH_TOKEN ?? ''
  const prNumber = env.PR_NUMBER ?? ''
  const baseSha = env.BASE_SHA ?? ''
  const headSha = env.HEAD_SHA ?? ''
  const serverUrl = env.GITHUB_SERVER_URL ?? 'https://github.com'
  if (!token || !baseSha || !headSha) {
    throw new Error('GH_TOKEN, BASE_SHA, and HEAD_SHA are required.')
  }
  const encoded = Buffer.from(`x-access-token:${token}`).toString('base64')
  const extraHeader = `http.${serverUrl}/.extraheader=AUTHORIZATION: basic ${encoded}`

  if (prNumber) {
    spawnSync(
      'git',
      [
        '-c',
        extraHeader,
        'fetch',
        '--no-tags',
        'origin',
        `refs/pull/${prNumber}/head`,
        baseSha,
      ],
      { cwd, stdio: 'inherit' },
    )
  }
  ensureCommitPresent(headSha, extraHeader, cwd)
  ensureCommitPresent(baseSha, extraHeader, cwd)
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for aiah-bot.yml: fetch pinned PR base and head commit objects without checking out untrusted PR code.',
  help: 'Usage: node scripts/ci/bot-fetch-pr.mts',
  category: 'bot',
  tags: ['ci', 'bot', 'git', 'pr', 'security'],
  mutates: false,
}

if (isMainModule(import.meta.url)) {
  void runMain(() => fetchPinnedPrObjects(), SCRIPT_META)
}
