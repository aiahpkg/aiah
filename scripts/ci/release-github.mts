import { execFileSync } from 'node:child_process'
import { appendFileSync, readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export interface ResolvedReleaseTarget {
  readonly tag: string
  readonly sha: string
  readonly cutRelease: boolean
}

export function resolveReleaseTarget(
  env: NodeJS.ProcessEnv = process.env,
  cwd = REPO_ROOT,
): ResolvedReleaseTarget {
  if (env.EVENT_NAME === 'workflow_dispatch') {
    const tag = env.INPUT_TAG?.trim() ?? ''
    if (!tag) {
      throw new Error('tag input is required for workflow_dispatch')
    }
    const sha = execFileSync('git', ['rev-parse', `${tag}^{commit}`], {
      cwd,
      encoding: 'utf8',
    }).trim()
    return { tag, sha, cutRelease: env.INPUT_RELEASE === 'true' }
  }
  const tag = env.REF_NAME?.trim() ?? ''
  const sha = env.GITHUB_SHA?.trim() ?? ''
  if (!tag || !sha) {
    throw new Error('REF_NAME and GITHUB_SHA are required for tag pushes.')
  }
  return { tag, sha, cutRelease: true }
}

export function createGitHubRelease(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): void {
  const tag = env.RELEASE_TAG
  const repo = env.GITHUB_REPOSITORY
  if (!tag || !repo) {
    throw new Error('RELEASE_TAG and GITHUB_REPOSITORY are required.')
  }
  const pkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const version = (pkg.version ?? '').split('+')[0] ?? ''
  const isPrerelease = version.includes('-')
  const createArgs = [
    'release',
    'create',
    tag,
    '--repo',
    repo,
    '--verify-tag',
    '--draft',
    '--generate-notes',
    ...(isPrerelease ? ['--prerelease', '--latest=false'] : ['--latest']),
  ]
  execFileSync('gh', createArgs, { cwd: root, stdio: 'inherit' })
  execFileSync(
    'gh',
    ['release', 'edit', tag, '--repo', repo, '--draft=false'],
    { cwd: root, stdio: 'inherit' },
  )
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for release-github.yml: resolve release tag/SHA target and publish GitHub releases.',
  help: 'Usage: node scripts/ci/release-github.mts <resolve-target|create-release>',
  category: 'release',
  tags: ['ci', 'release', 'github', 'tag'],
}

function main(): void {
  const sub = process.argv[2]
  if (sub === 'resolve-target') {
    const target = resolveReleaseTarget()
    if (process.env.GITHUB_OUTPUT) {
      appendFileSync(
        process.env.GITHUB_OUTPUT,
        `tag=${target.tag}\nsha=${target.sha}\ncut_release=${target.cutRelease}\n`,
      )
    }
    process.stdout.write(
      `Resolved release target ${target.tag} at ${target.sha} (cut_release=${target.cutRelease}).\n`,
    )
    return
  }
  if (sub === 'create-release') {
    createGitHubRelease()
    return
  }
  throw new Error(
    `Unknown subcommand "${sub ?? ''}". Expected "resolve-target" or "create-release".`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
