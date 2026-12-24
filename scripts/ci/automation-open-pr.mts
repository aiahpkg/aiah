import { execFileSync, spawnSync } from 'node:child_process'
import process from 'node:process'

import { handleDryRunFlag, isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'
import { controlFromEnv, writeEnabled } from '../ship/control.mts'

function assertLiveWriteAndHead(
  repo: string,
  defaultBranch: string,
  expectedSha: string,
  cwd: string,
  env: NodeJS.ProcessEnv,
): void {
  if (!writeEnabled(controlFromEnv(env), cwd)) {
    throw new Error('Live ship write control is disabled.')
  }
  const current = execFileSync(
    'gh',
    ['api', `repos/${repo}/branches/${defaultBranch}`, '--jq', '.commit.sha'],
    { cwd, env, encoding: 'utf8' },
  ).trim()
  if (current !== expectedSha) {
    throw new Error(
      `Default branch ${defaultBranch} moved (${current} !== ${expectedSha}).`,
    )
  }
}

export function assertSingleCommitAhead(
  baseSha: string,
  cwd: string,
  env: NodeJS.ProcessEnv = process.env,
): void {
  const raw = execFileSync('git', ['rev-list', '--count', `${baseSha}..HEAD`], {
    cwd,
    env,
    encoding: 'utf8',
  }).trim()
  if (!/^\d+$/.test(raw)) {
    throw new Error(
      `Unexpected git rev-list commit count "${raw}" ahead of ${baseSha}.`,
    )
  }
  const count = Number.parseInt(raw, 10)
  if (count !== 1) {
    throw new Error(
      `Expected exactly 1 commit ahead of ${baseSha}, found ${count}. Keep bot PRs to one commit.`,
    )
  }
}

export function openDependencyPullRequest(
  env: NodeJS.ProcessEnv = process.env,
  cwd = REPO_ROOT,
): void {
  const repo = env.GITHUB_REPOSITORY ?? ''
  const defaultBranch = env.SHIP_DEFAULT_BRANCH ?? ''
  const githubSha = env.GITHUB_SHA ?? ''
  if (!repo || !defaultBranch || !githubSha) {
    throw new Error(
      'GITHUB_REPOSITORY, SHIP_DEFAULT_BRANCH, and GITHUB_SHA are required.',
    )
  }

  execFileSync('gh', ['auth', 'setup-git'], { cwd, env, stdio: 'inherit' })
  const branch = execFileSync('git', ['branch', '--show-current'], {
    cwd,
    env,
    encoding: 'utf8',
  }).trim()
  const ref = `refs/heads/${branch}`

  const remoteCheck = spawnSync(
    'git',
    ['ls-remote', '--exit-code', '--heads', 'origin', ref],
    { cwd, env, stdio: 'ignore' },
  )
  if (remoteCheck.status !== 0) {
    assertSingleCommitAhead(githubSha, cwd, env)
    assertLiveWriteAndHead(repo, defaultBranch, githubSha, cwd, env)
    execFileSync(
      'git',
      ['push', `--force-with-lease=${ref}:`, 'origin', `HEAD:${ref}`],
      { cwd, env, stdio: 'inherit' },
    )
  }

  const prior = execFileSync(
    'gh',
    [
      'pr',
      'list',
      '--head',
      branch,
      '--base',
      defaultBranch,
      '--state',
      'all',
      '--json',
      'number',
      '--jq',
      '.[0].number // empty',
    ],
    { cwd, env, encoding: 'utf8' },
  ).trim()

  if (!prior) {
    assertLiveWriteAndHead(repo, defaultBranch, githubSha, cwd, env)
    execFileSync(
      'gh',
      [
        'pr',
        'create',
        '--draft',
        '--base',
        defaultBranch,
        '--head',
        branch,
        '--title',
        'Weekly dependency updates',
        '--body',
        'These patch updates passed the Aiah dependency review workflow and fuzz tests. To undo, close this draft and delete its branch.',
      ],
      { cwd, env, stdio: 'inherit' },
    )
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for automation-review.yml: push tested dependency updates and open a guarded draft PR.',
  help: 'Usage: node scripts/ci/automation-open-pr.mts [--dry-run] [--json]',
  category: 'ship',
  tags: ['ci', 'automation', 'dependencies', 'pr', 'ship'],
  json: 'native',
  mutates: true,
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return 0
    }
    return openDependencyPullRequest()
  }, SCRIPT_META)
}
