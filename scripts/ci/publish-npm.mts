import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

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

export interface PublishPlanSummary {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly subcommand: 'publish'
  readonly version: string
  readonly distTag: 'next' | 'latest'
  readonly targetPkg: string
  readonly packages: readonly string[]
  readonly flags: readonly string[]
}

export function buildPublishPlan(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
  cliDryRun = false,
): PublishPlanSummary {
  const rootPkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const version = rootPkg.version ?? ''
  if (!version) {
    throw new Error('Root package.json is missing version.')
  }
  const distTag = resolveDistTag(version)
  const dryRun = cliDryRun || env.DRY_RUN === 'true'
  const targetPkg = env.TARGET_PKG || 'all'
  const flags = [
    'stage',
    'publish',
    '--access',
    'public',
    '--provenance',
    '--no-git-checks',
    '--tag',
    distTag,
    ...(dryRun ? ['--dry-run'] : []),
  ]
  const dirs = discoverPublishDirs(root, targetPkg)
  return {
    ok: true,
    dryRun,
    subcommand: 'publish',
    version,
    distTag,
    targetPkg,
    packages: dirs.map(d => d.name),
    flags,
  }
}

export function runPublishPackages(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
  options: { readonly quiet?: boolean | undefined } = {},
): PublishPlanSummary {
  const plan = buildPublishPlan(env, root)
  const dirs = discoverPublishDirs(root, plan.targetPkg)
  for (const pkg of dirs) {
    execFileSync('pnpm', [...plan.flags], {
      cwd: pkg.dir,
      stdio: options.quiet ? 'pipe' : 'inherit',
    })
  }
  return plan
}

export interface TagReleaseSummary {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly subcommand: 'tag-release'
  readonly repo: string
  readonly sha: string
  readonly tag: string
  readonly status: 'created' | 'existing' | 'dry-run'
}

async function resolveExistingTagSha(
  repo: string,
  tag: string,
  refData: { object: { type: string; sha: string } },
  headers: Record<string, string>,
  fetchImpl: typeof fetch,
): Promise<string> {
  if (refData.object.type !== 'tag') {
    return refData.object.sha
  }
  const tagResp = await fetchImpl(
    `https://api.github.com/repos/${repo}/git/tags/${refData.object.sha}`,
    { headers },
  )
  if (!tagResp.ok) {
    throw new Error(
      `Failed to dereference annotated tag ${tag}: HTTP ${tagResp.status}`,
    )
  }
  const tagData = (await tagResp.json()) as { object: { sha: string } }
  return tagData.object.sha
}

async function verifyOrCreateTagRef(
  params: {
    repo: string
    sha: string
    tag: string
    quiet: boolean
    headers: Record<string, string>
  },
  fetchImpl: typeof fetch,
): Promise<'created' | 'existing'> {
  const { repo, sha, tag, quiet, headers } = params
  const refUrl = `https://api.github.com/repos/${repo}/git/ref/tags/${encodeURIComponent(tag)}`
  const refResp = await fetchImpl(refUrl, { headers })
  if (refResp.status === 200) {
    const refData = (await refResp.json()) as {
      object: { type: string; sha: string }
    }
    const existingSha = await resolveExistingTagSha(
      repo,
      tag,
      refData,
      headers,
      fetchImpl,
    )
    if (existingSha !== sha) {
      throw new Error(`Tag ${tag} points to ${existingSha}, expected ${sha}.`)
    }
    if (!quiet) {
      process.stdout.write(`Tag ${tag} already points to ${sha}.\n`)
    }
    return 'existing'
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
  if (!quiet) {
    process.stdout.write(`Created tag ${tag} -> ${sha}\n`)
  }
  return 'created'
}

export async function runTagRelease(
  env: NodeJS.ProcessEnv = process.env,
  fetchImpl: typeof fetch = fetch,
  options: {
    readonly dryRun?: boolean | undefined
    readonly quiet?: boolean | undefined
    readonly root?: string | undefined
  } = {},
): Promise<TagReleaseSummary> {
  const root = options.root ?? REPO_ROOT
  const rootPkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const version = env.VERSION || (options.dryRun ? rootPkg.version : undefined)
  if (options.dryRun) {
    return {
      ok: true,
      dryRun: true,
      subcommand: 'tag-release',
      repo: env.GITHUB_REPOSITORY ?? '',
      sha: env.GITHUB_SHA ?? '',
      tag: `v${version ?? '0.0.0'}`,
      status: 'dry-run',
    }
  }
  const token = env.GH_TOKEN
  const repo = env.GITHUB_REPOSITORY
  const sha = env.GITHUB_SHA
  if (!token || !repo || !sha || !version) {
    throw new Error(
      'GH_TOKEN, GITHUB_REPOSITORY, GITHUB_SHA, and VERSION are required.',
    )
  }
  const tag = `v${version}`
  const status = await verifyOrCreateTagRef(
    {
      repo,
      sha,
      tag,
      quiet: Boolean(options.quiet),
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: 'application/vnd.github+json',
        'Content-Type': 'application/json',
      },
    },
    fetchImpl,
  )
  return {
    ok: true,
    dryRun: false,
    subcommand: 'tag-release',
    repo,
    sha,
    tag,
    status,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for publish-npm.yml: stage-publish workspace packages and create/verify the GitHub release tag.',
  help: [
    'Usage: node scripts/ci/publish-npm.mts <publish|tag-release> [--dry-run] [--json]',
    '',
    'Options:',
    '  --dry-run  Print planned publish/tag action without invoking pnpm/GitHub API',
    '  --json     Emit machine-readable JSON output',
  ].join('\n'),
  category: 'release',
  tags: ['ci', 'publish', 'npm', 'tag', 'release'],
  examples: [
    'node scripts/ci/publish-npm.mts publish --dry-run --json',
    'node scripts/ci/publish-npm.mts tag-release --dry-run --json',
  ],
  json: 'native',
  mutates: true,
}

async function main(): Promise<void> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { positionals, values } = parseArgs({
    args,
    options: {
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: true,
  })
  const sub = positionals[0]
  if (!sub && values['dry-run']) {
    const payload = {
      ok: true,
      dryRun: true,
      subcommands: ['publish', 'tag-release'],
    }
    process.stdout.write(
      values.json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : 'Dry-run publish-npm CI helper (subcommands: publish, tag-release).\n',
    )
    return
  }
  if (sub === 'publish') {
    const summary = values['dry-run']
      ? buildPublishPlan(process.env, REPO_ROOT, true)
      : runPublishPackages(process.env, REPO_ROOT, { quiet: values.json })
    if (values.json) {
      process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`)
    } else if (values['dry-run']) {
      process.stdout.write(
        `Dry-run publish plan for v${summary.version} (${summary.distTag}): ${summary.packages.join(', ')}\n`,
      )
    }
    return
  }
  if (sub === 'tag-release') {
    const summary = await runTagRelease(process.env, fetch, {
      dryRun: values['dry-run'],
      quiet: values.json,
    })
    if (values.json) {
      process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`)
    } else if (values['dry-run']) {
      process.stdout.write(
        `Dry-run tag-release plan: would create/verify ${summary.tag}.\n`,
      )
    }
    return
  }
  throw new Error(
    `Unknown subcommand "${sub ?? ''}". Expected "publish" or "tag-release".`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
