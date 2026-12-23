#!/usr/bin/env node
/**
 * @file CI runners for `packages/ship/github/workflows/release-github.yml`:
 *   resolves release target outputs (`tag`, `sha`, `cut_release`) and creates
 *   the GitHub Release draft + publishes it atomically.
 */

import { spawnSync } from 'node:child_process'
import { appendFileSync, readFileSync, realpathSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { pathToFileURL } from 'node:url'

export const SCRIPT_META = {
  describe:
    'Run release-github.yml CI steps (resolve release target outputs or create GitHub Release)',
  help: 'Usage: node .pulk/scripts/release/github-steps.mts <resolve-target|create-release>',
  intents: ['run github release ci workflow steps'],
  json: 'none',
  mutates: true,
} as const

function resolveDispatchTarget(
  env: NodeJS.ProcessEnv,
  cwd: string,
): { tag: string; sha: string; cutRelease: string } | null {
  const inputTag = env['INPUT_TAG']?.trim() ?? ''
  if (!inputTag) {
    console.error('::error::tag input is required for workflow_dispatch')
    return null
  }
  const rev = spawnSync('git', ['rev-parse', `${inputTag}^{commit}`], {
    cwd,
    encoding: 'utf8',
  })
  const sha = rev.stdout.trim()
  if (rev.status !== 0 || !sha) {
    console.error(
      rev.stderr || `::error::Unable to resolve commit for tag ${inputTag}`,
    )
    return null
  }
  return {
    tag: inputTag,
    sha,
    cutRelease: env['INPUT_RELEASE'] === 'true' ? 'true' : 'false',
  }
}

export function runResolveTargetStep(
  env: NodeJS.ProcessEnv = process.env,
  cwd = process.cwd(),
): number {
  const target =
    env['EVENT_NAME'] === 'workflow_dispatch'
      ? resolveDispatchTarget(env, cwd)
      : {
          tag: env['REF_NAME'] ?? '',
          sha: env['GITHUB_SHA'] ?? '',
          cutRelease: 'true',
        }
  if (!target) {
    return 1
  }
  const outputPath = env['GITHUB_OUTPUT'] ?? ''
  if (outputPath) {
    appendFileSync(
      outputPath,
      `tag=${target.tag}\nsha=${target.sha}\ncut_release=${target.cutRelease}\n`,
      'utf8',
    )
  }
  return 0
}

export function runCreateReleaseStep(
  env: NodeJS.ProcessEnv = process.env,
  cwd = process.cwd(),
): number {
  const pkg = JSON.parse(
    readFileSync(path.join(cwd, 'package.json'), 'utf8'),
  ) as { version?: string }
  const version = String(pkg.version ?? '').split('+', 1)[0] ?? ''
  const tag = env['RELEASE_TAG'] ?? ''
  const repo = env['GITHUB_REPOSITORY'] ?? ''
  const createArgs = [
    'release',
    'create',
    tag,
    '--repo',
    repo,
    '--verify-tag',
    '--draft',
    '--generate-notes',
    ...(version.includes('-')
      ? ['--prerelease', '--latest=false']
      : ['--latest']),
  ]
  const created = spawnSync('gh', createArgs, { cwd, env, stdio: 'inherit' })
  if ((created.status ?? 1) !== 0) {
    return created.status ?? 1
  }
  const published = spawnSync(
    'gh',
    ['release', 'edit', tag, '--repo', repo, '--draft=false'],
    { cwd, env, stdio: 'inherit' },
  )
  return published.status ?? 1
}

export function runReleaseGithubStepsCli(args: readonly string[]): number {
  const mode = args[0]
  if (mode === 'resolve-target') {
    return runResolveTargetStep()
  }
  if (mode === 'create-release') {
    return runCreateReleaseStep()
  }
  console.error(SCRIPT_META.help)
  return 1
}

if (
  process.argv[1] &&
  pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url
) {
  const argv = process.argv.slice(2)
  if (argv.includes('--describe')) {
    console.log(
      argv.includes('--json')
        ? JSON.stringify(SCRIPT_META)
        : SCRIPT_META.describe,
    )
  } else if (argv.includes('--help') || argv.includes('-h')) {
    console.log(`${SCRIPT_META.describe}\n\n${SCRIPT_META.help}`)
  } else {
    process.exitCode = runReleaseGithubStepsCli(argv)
  }
}
