#!/usr/bin/env node
/**
 * @file CI runners for `packages/ship/github/workflows/publish-npm.yml`:
 *   publishes non-private workspace packages via `pnpm stage publish` and
 *   creates or verifies the release git tag via the GitHub API.
 */

import { spawnSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync, realpathSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { pathToFileURL } from 'node:url'

export const SCRIPT_META = {
  describe:
    'Run publish-npm.yml CI steps (stage publish packages or create/verify release tag)',
  help: 'Usage: node .pulk/scripts/publish/npm-steps.mts <publish|tag-release>',
  intents: ['run publish npm ci workflow steps'],
  json: 'none',
  mutates: true,
} as const

function readJsonFile(filePath: string): Record<string, unknown> {
  return JSON.parse(readFileSync(filePath, 'utf8')) as Record<string, unknown>
}

function collectPackageDirs(cwd: string): string[] {
  const dirs = ['.']
  const pkgsRoot = path.join(cwd, 'packages')
  if (!existsSync(pkgsRoot)) {
    return dirs
  }
  for (const entry of readdirSync(pkgsRoot, { withFileTypes: true }).toSorted(
    (a, b) => a.name.localeCompare(b.name),
  )) {
    if (entry.isDirectory()) {
      dirs.push(path.join('packages', entry.name))
    }
  }
  return dirs
}

function shouldPublishDir(
  cwd: string,
  dir: string,
  targetPkg: string,
): boolean {
  const pkgFile = path.join(cwd, dir, 'package.json')
  if (!existsSync(pkgFile)) {
    return false
  }
  const pkg = readJsonFile(pkgFile)
  const pkgName = typeof pkg['name'] === 'string' ? pkg['name'] : ''
  return (
    !pkg['private'] &&
    Boolean(pkgName) &&
    (targetPkg === 'all' || targetPkg === pkgName)
  )
}

export function runPublishPackagesStep(
  env: NodeJS.ProcessEnv = process.env,
  cwd = process.cwd(),
): number {
  const rootPkg = readJsonFile(path.join(cwd, 'package.json'))
  const version = String(rootPkg['version'] ?? '').split('+', 1)[0] ?? ''
  const tag = version.includes('-') ? 'next' : 'latest'
  const flags = [
    'stage',
    'publish',
    '--access',
    'public',
    '--provenance',
    '--no-git-checks',
    '--tag',
    tag,
    ...(env['DRY_RUN'] === 'true' ? ['--dry-run'] : []),
  ]
  const targetPkg = env['TARGET_PKG'] || 'all'
  for (const dir of collectPackageDirs(cwd)) {
    if (!shouldPublishDir(cwd, dir, targetPkg)) {
      continue
    }
    const res = spawnSync('pnpm', flags, {
      cwd: path.join(cwd, dir),
      env,
      stdio: 'inherit',
    })
    if ((res.status ?? 1) !== 0) {
      return res.status ?? 1
    }
  }
  return 0
}

async function resolveExistingTagSha(
  repo: string,
  refRes: Response,
  headers: Record<string, string>,
  fetchImpl: typeof fetch,
): Promise<string | null> {
  const refData = (await refRes.json()) as {
    object?: { type?: string; sha?: string }
  }
  const sha = refData.object?.sha ?? ''
  if (refData.object?.type !== 'tag' || !sha) {
    return sha
  }
  const tagRes = await fetchImpl(
    `https://api.github.com/repos/${repo}/git/tags/${sha}`,
    { headers },
  )
  if (!tagRes.ok) {
    console.error(
      `::error::Failed to inspect tag object ${sha} (HTTP ${tagRes.status}).`,
    )
    return null
  }
  const tagData = (await tagRes.json()) as { object?: { sha?: string } }
  return tagData.object?.sha ?? ''
}

export async function runTagReleaseStep(
  env: NodeJS.ProcessEnv = process.env,
  fetchImpl: typeof fetch = fetch,
): Promise<number> {
  const repo = env['GITHUB_REPOSITORY'] ?? ''
  const sha = env['GITHUB_SHA'] ?? ''
  const tag = `v${env['VERSION'] ?? ''}`
  const headers = {
    Authorization: `Bearer ${env['GH_TOKEN'] ?? ''}`,
    Accept: 'application/vnd.github+json',
    'Content-Type': 'application/json',
  }
  const refRes = await fetchImpl(
    `https://api.github.com/repos/${repo}/git/ref/tags/${encodeURIComponent(tag)}`,
    { headers },
  )
  if (refRes.status === 200) {
    const existing = await resolveExistingTagSha(
      repo,
      refRes,
      headers,
      fetchImpl,
    )
    if (existing === null) {
      return 1
    }
    if (existing === sha) {
      console.log(`Tag ${tag} already points to ${sha}.`)
      return 0
    }
    console.error(`::error::Tag ${tag} points to ${existing}, expected ${sha}.`)
    return 1
  }
  if (refRes.status !== 404) {
    console.error(
      `::error::Unexpected GitHub API status ${refRes.status} checking tag ${tag}.`,
    )
    return 1
  }
  const createRes = await fetchImpl(
    `https://api.github.com/repos/${repo}/git/refs`,
    {
      method: 'POST',
      headers,
      body: JSON.stringify({ ref: `refs/tags/${tag}`, sha }),
    },
  )
  if (!createRes.ok) {
    console.error(
      `::error::Failed to create tag ${tag} (HTTP ${createRes.status}).`,
    )
    return 1
  }
  console.log(`Created tag ${tag} -> ${sha}`)
  return 0
}

export async function runPublishNpmStepsCli(
  args: readonly string[],
): Promise<number> {
  const mode = args[0]
  if (mode === 'publish') {
    return runPublishPackagesStep()
  }
  if (mode === 'tag-release') {
    return await runTagReleaseStep()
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
    process.exitCode = await runPublishNpmStepsCli(argv)
  }
}
