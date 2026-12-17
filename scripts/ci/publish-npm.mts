import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export function resolveDistTag(version: string): 'next' | 'latest' {
  const base = version.split('+')[0] ?? version
  return base.includes('-') ? 'next' : 'latest'
}

export function discoverPublishDirs(
  root: string,
  targetPkg: string,
): Array<{ dir: string; name: string }> {
  const candidates = ['.']
  const packagesDir = path.join(root, 'packages')
  if (existsSync(packagesDir)) {
    for (const entry of readdirSync(packagesDir, {
      withFileTypes: true,
    }).toSorted((a, b) => a.name.localeCompare(b.name))) {
      if (entry.isDirectory()) {
        candidates.push(`packages/${entry.name}`)
      }
    }
  }
  const matched: Array<{ dir: string; name: string }> = []
  for (const rel of candidates) {
    const manifestPath = path.join(root, rel, 'package.json')
    if (!existsSync(manifestPath)) {
      continue
    }
    const pkg = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
      name?: string
      private?: boolean
    }
    if (pkg.private === true || !pkg.name) {
      continue
    }
    if (targetPkg === 'all' || targetPkg === pkg.name) {
      matched.push({ dir: path.resolve(root, rel), name: pkg.name })
    }
  }
  return matched
}

export function runPublishPackages(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): void {
  const rootPkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const version = rootPkg.version ?? ''
  if (!version) {
    throw new Error('Root package.json is missing version.')
  }
  const tag = resolveDistTag(version)
  const dryRun = env.DRY_RUN === 'true'
  const targetPkg = env.TARGET_PKG || 'all'
  const flags = [
    'stage',
    'publish',
    '--access',
    'public',
    '--provenance',
    '--no-git-checks',
    '--tag',
    tag,
    ...(dryRun ? ['--dry-run'] : []),
  ]
  for (const pkg of discoverPublishDirs(root, targetPkg)) {
    execFileSync('pnpm', flags, { cwd: pkg.dir, stdio: 'inherit' })
  }
}

export async function runTagRelease(
  env: NodeJS.ProcessEnv = process.env,
  fetchImpl: typeof fetch = fetch,
): Promise<void> {
  const token = env.GH_TOKEN
  const repo = env.GITHUB_REPOSITORY
  const sha = env.GITHUB_SHA
  const version = env.VERSION
  if (!token || !repo || !sha || !version) {
    throw new Error(
      'GH_TOKEN, GITHUB_REPOSITORY, GITHUB_SHA, and VERSION are required.',
    )
  }
  const tag = `v${version}`
  const headers = {
    Authorization: `Bearer ${token}`,
    Accept: 'application/vnd.github+json',
    'Content-Type': 'application/json',
  }
  const refUrl = `https://api.github.com/repos/${repo}/git/ref/tags/${encodeURIComponent(tag)}`
  const refResp = await fetchImpl(refUrl, { headers })
  if (refResp.status === 200) {
    const refData = (await refResp.json()) as {
      object: { type: string; sha: string }
    }
    let existingSha = refData.object.sha
    if (refData.object.type === 'tag') {
      const tagResp = await fetchImpl(
        `https://api.github.com/repos/${repo}/git/tags/${existingSha}`,
        { headers },
      )
      if (!tagResp.ok) {
        throw new Error(
          `Failed to dereference annotated tag ${tag}: HTTP ${tagResp.status}`,
        )
      }
      const tagData = (await tagResp.json()) as { object: { sha: string } }
      existingSha = tagData.object.sha
    }
    if (existingSha === sha) {
      process.stdout.write(`Tag ${tag} already points to ${sha}.\n`)
      return
    }
    throw new Error(`Tag ${tag} points to ${existingSha}, expected ${sha}.`)
  }
  if (refResp.status !== 404) {
    throw new Error(
      `Unexpected GitHub API status ${refResp.status} checking tag ${tag}.`,
    )
  }
  const createResp = await fetchImpl(
    `https://api.github.com/repos/${repo}/git/refs`,
    {
      method: 'POST',
      headers,
      body: JSON.stringify({ ref: `refs/tags/${tag}`, sha }),
    },
  )
  if (!createResp.ok) {
    throw new Error(`Failed to create tag ${tag}: HTTP ${createResp.status}`)
  }
  process.stdout.write(`Created tag ${tag} -> ${sha}\n`)
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for publish-npm.yml: stage-publish workspace packages and create/verify the GitHub release tag.',
  help: 'Usage: node scripts/ci/publish-npm.mts <publish|tag-release>',
  category: 'release',
  tags: ['ci', 'publish', 'npm', 'tag', 'release'],
}

async function main(): Promise<void> {
  const sub = process.argv[2]
  if (sub === 'publish') {
    runPublishPackages()
    return
  }
  if (sub === 'tag-release') {
    await runTagRelease()
    return
  }
  throw new Error(
    `Unknown subcommand "${sub ?? ''}". Expected "publish" or "tag-release".`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
