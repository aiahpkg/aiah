#!/usr/bin/env node
// max-file-lines: shipped-cli: standalone shipped GitHub Release preflight, provenance check, and dispatch CLI.
/**
 * Release preflight, post-release provenance verification, and local workflow
 * dispatch for GitHub Releases.
 */

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync, realpathSync } from 'node:fs'
import { appendFile, readFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import process from 'node:process'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

export type ReleaseApi = <T>(path: string) => Promise<T>

export interface ReleaseOptions {
  api: ReleaseApi
  repo: string
  tag: string
  sha: string
  version: string
  defaultBranch: string
  ciChecks?: readonly string[] | undefined
  packages?: readonly string[] | undefined
  verifyRegistry?:
    | ((pkg: string, version: string) => Promise<boolean>)
    | undefined
}

export interface DispatchGitHubReleaseOptions {
  tag?: string | undefined
  repo?: string | undefined
  ref?: string | undefined
  dryRun?: boolean | undefined
  root?: string | undefined
}

export interface DispatchGitHubReleaseResult {
  ok: boolean
  verdict: 'dispatched' | 'dry-run'
  dryRun: boolean
  workflow: string
  repo: string
  ref: string
  tag: string
  release: boolean
  plannedCommand: string[]
}

export interface DispatchGitHubReleaseDeps {
  readText?: ((filePath: string) => string) | undefined
  run?:
    | ((cmd: string, args: readonly string[], cwd: string) => string)
    | undefined
}

interface GitObject {
  type: string
  sha: string
}

interface WorkflowRun {
  id: number
  head_sha: string
  head_branch: string
  event: string
  conclusion: string
  run_attempt: number
}

interface PublishedRelease {
  tag_name: string
  target_commitish?: string
  draft: boolean
  prerelease: boolean
}

export const SCRIPT_META = {
  describe:
    'Dispatch release-github.yml locally (defaulting to v<package.json.version>) or run CI release provenance preflight/write-check.',
  help: [
    'Usage:',
    '  pnpm run release:github [--tag <vX.Y.Z>] [--dry-run] [--json]',
    '  node .vowen/scripts/release/github.mts <preflight|write-check>',
    '',
    'Options:',
    '  --tag <vX.Y.Z>  Release tag to dispatch (default: v<package.json.version>)',
    '  --dry-run       Print planned workflow dispatch without calling GitHub',
    '  --json          Emit machine-readable JSON result',
    '  --describe      Print script description (combine with --json for metadata)',
    '  -h, --help      Show usage and options',
  ].join('\n'),
  category: 'release',
  mutates: true,
  tags: ['release', 'github', 'provenance', 'tag', 'dispatch'],
  examples: [
    'pnpm run release:github --dry-run --json',
    'pnpm run release:github',
  ],
  npmScript: 'release:github',
  json: 'native',
  intents: [
    'cut github release',
    'create github release',
    'dispatch github release',
  ],
  replaces: [
    'gh release create',
    'gh release edit',
    'gh release upload',
    'gh release',
  ],
  recipes: [
    {
      intent: 'preview github release dispatch dry run',
      args: ['--dry-run', '--json'],
      mutates: false,
      describe: 'Preview planned GitHub release workflow dispatch without calling GitHub',
    },
  ],
} as const

const shaPattern = /^[a-f0-9]{40}$/

function readLocalPackageVersion(root = process.cwd()): string {
  try {
    const pkg = JSON.parse(
      readFileSync(join(root, 'package.json'), 'utf8'),
    ) as {
      version?: unknown
    }
    return typeof pkg.version === 'string' && pkg.version
      ? pkg.version
      : '0.0.0'
  } catch {
    return '0.0.0'
  }
}

function buildDescribePayload(entryPath = process.argv[1]) {
  return {
    name: entryPath ? basename(entryPath) : 'release-github.mts',
    version: readLocalPackageVersion(),
    description: SCRIPT_META.describe,
    category: SCRIPT_META.category,
    tags: [...SCRIPT_META.tags],
    npmScript: SCRIPT_META.npmScript,
    help: SCRIPT_META.help,
    examples: [...SCRIPT_META.examples],
    json: SCRIPT_META.json,
  }
}

function handleMetaArgs(
  argv: readonly string[],
  entryPath = process.argv[1],
): boolean {
  const args = argv[0] === '--' ? argv.slice(1) : argv
  const json = args.includes('--json')
  if (args.includes('--describe')) {
    const out = json
      ? JSON.stringify(buildDescribePayload(entryPath))
      : SCRIPT_META.describe
    process.stdout.write(`${out}\n`)
    return true
  }
  if (args.includes('-h') || args.includes('--help')) {
    const out = json
      ? JSON.stringify(buildDescribePayload(entryPath))
      : `${SCRIPT_META.describe}\n\n${SCRIPT_META.help}`
    process.stdout.write(`${out}\n`)
    return true
  }
  return false
}

export function resolveDefaultRepo(root = process.cwd()): string {
  try {
    const pkgPath = join(root, 'package.json')
    if (existsSync(pkgPath)) {
      const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as {
        repository?: string | { url?: string }
      }
      const rawUrl =
        typeof pkg.repository === 'string'
          ? pkg.repository
          : pkg.repository?.url
      if (rawUrl) {
        const match = rawUrl.match(/github\.com[:/]([^/]+\/[^/.]+)(?:\.git)?$/)
        if (match?.[1]) {
          return match[1]
        }
      }
    }
  } catch {
    // Fall back to git remote
  }
  try {
    const url = execFileSync('git', ['config', '--get', 'remote.origin.url'], {
      cwd: root,
      encoding: 'utf8',
    }).trim()
    const match = url.match(/github\.com[:/]([^/]+\/[^/.]+)(?:\.git)?$/)
    if (match?.[1]) {
      return match[1]
    }
  } catch {
    // Ignore
  }
  return ''
}

// Resolve public npm package names from root package.json and workspace packages.
export function resolveReleasePackages(root = process.cwd()): string[] {
  const packages: string[] = []
  const seen = new Set<string>()
  const readPkg = (pkgPath: string) => {
    if (!existsSync(pkgPath)) {
      return
    }
    try {
      const parsed = JSON.parse(readFileSync(pkgPath, 'utf8')) as {
        name?: string
        private?: boolean
      }
      if (parsed.name && !parsed.private && !seen.has(parsed.name)) {
        seen.add(parsed.name)
        packages.push(parsed.name)
      }
    } catch {
      // Ignore malformed package.json
    }
  }
  readPkg(join(root, 'package.json'))
  const packagesDir = join(root, 'packages')
  if (existsSync(packagesDir)) {
    for (const entry of readdirSync(packagesDir, {
      withFileTypes: true,
    }).toSorted((a, b) => a.name.localeCompare(b.name))) {
      if (entry.isDirectory()) {
        readPkg(join(packagesDir, entry.name, 'package.json'))
      }
    }
  }
  return packages
}

export async function verifyTag(options: ReleaseOptions): Promise<void> {
  const { api, repo, tag, sha, defaultBranch } = options
  const refPath = `/repos/${repo}/git/ref/tags/${encodeURIComponent(tag)}`
  let { object: tagged } = await api<{ object: GitObject }>(refPath)
  for (let depth = 0; tagged.type === 'tag' && depth < 5; depth++) {
    assert(shaPattern.test(tagged.sha), 'GitHub returned an invalid tag object')
    const tagPath = `/repos/${repo}/git/tags/${tagged.sha}`
    tagged = (await api<{ object: GitObject }>(tagPath)).object
  }
  assert(
    tagged.type === 'commit' && tagged.sha === sha,
    `Remote tag ${tag} does not point to event commit ${sha}`,
  )
  const branch = await api<{ commit: { sha: string } }>(
    `/repos/${repo}/branches/${encodeURIComponent(defaultBranch)}`,
  )
  assert(
    shaPattern.test(branch.commit.sha),
    'GitHub returned an invalid default branch tip',
  )
  const { status } = await api<{ status: string }>(
    `/repos/${repo}/compare/${branch.commit.sha}...${sha}`,
  )
  assert(
    status === 'behind' || status === 'identical',
    `Release commit ${sha} is not reachable from live ${defaultBranch}`,
  )
}

export async function verifyReleaseCi(options: ReleaseOptions): Promise<void> {
  const { api, repo, sha, defaultBranch, ciChecks } = options
  const ci = await api<{ id: number; path: string }>(
    `/repos/${repo}/actions/workflows/ci.yml`,
  )
  assert(
    ci.path === '.github/workflows/ci.yml' && Number.isSafeInteger(ci.id),
    'Trusted CI workflow was not found',
  )
  const { workflow_runs: runs } = await api<{ workflow_runs: WorkflowRun[] }>(
    `/repos/${repo}/actions/workflows/${ci.id}/runs?head_sha=${sha}&event=push&per_page=100`,
  )
  const run = runs.find(
    candidate =>
      candidate.head_sha === sha &&
      candidate.event === 'push' &&
      candidate.head_branch === defaultBranch,
  )
  assert(
    run?.conclusion === 'success' &&
      Number.isSafeInteger(run.id) &&
      Number.isSafeInteger(run.run_attempt),
    `No successful trusted CI run exists for ${sha}`,
  )
  const { jobs } = await api<{
    jobs: Array<{ name: string; conclusion: string }>
  }>(
    `/repos/${repo}/actions/runs/${run.id}/attempts/${run.run_attempt}/jobs?per_page=100`,
  )
  const checksOk =
    ciChecks && ciChecks.length > 0
      ? ciChecks.every(
          name =>
            jobs.filter(job => job.name === name).length === 1 &&
            jobs.some(job => job.name === name && job.conclusion === 'success'),
        )
      : jobs.length > 0 && jobs.every(job => job.conclusion === 'success')
  assert(checksOk, `No successful trusted CI run exists for ${sha}`)
}

export async function verifyNpmPublished(
  options: ReleaseOptions,
): Promise<void> {
  if (!options.verifyRegistry) {
    return
  }
  const baseVersion = options.version.split('+')[0]!
  const packages = options.packages ?? resolveReleasePackages()
  for (const pkg of packages) {
    const published = await options.verifyRegistry(pkg, baseVersion)
    assert(
      published,
      `Package ${pkg}@${baseVersion} is not live on npm yet (Vowen order rule: approve staged publish before tagging)`,
    )
  }
}

export async function verifyRelease(
  options: ReleaseOptions,
): Promise<{ existing: boolean }> {
  const { api, repo, tag, sha, version } = options
  assert(shaPattern.test(sha), 'Expected event SHA must be a full commit SHA')
  assert(
    tag === `v${version}`,
    `Release tag ${tag} does not match package version ${version}`,
  )
  await verifyTag(options)
  await verifyReleaseCi(options)
  await verifyNpmPublished(options)
  const release = await api<PublishedRelease | undefined>(
    `/repos/${repo}/releases/tags/${encodeURIComponent(tag)}`,
  )
  if (!release) {
    return { existing: false }
  }
  const target = release.target_commitish
  assert(
    release.tag_name === tag &&
      !release.draft &&
      release.prerelease === version.split('+')[0]!.includes('-') &&
      (!target || !shaPattern.test(target) || target === sha),
    `Release ${tag} already exists with conflicting metadata`,
  )
  return { existing: true }
}

export function dispatchGitHubRelease(
  options: DispatchGitHubReleaseOptions = {},
  deps: DispatchGitHubReleaseDeps = {},
): DispatchGitHubReleaseResult {
  const root = options.root ?? process.cwd()
  const readText = deps.readText ?? (p => readFileSync(p, 'utf8'))
  const run =
    deps.run ??
    ((cmd, args, cwd) =>
      execFileSync(cmd, [...args], { cwd, encoding: 'utf8', stdio: 'pipe' }))
  const pkg = JSON.parse(readText(join(root, 'package.json'))) as {
    version?: string
  }
  const version = pkg.version?.trim()
  assert(version, 'Root package.json is missing version.')
  const tag = options.tag?.trim() || `v${version}`
  const repo = options.repo?.trim() || resolveDefaultRepo(root)
  assert(repo, 'Unable to resolve GitHub repository slug.')
  const ref = options.ref?.trim() || 'main'
  const dryRun = Boolean(options.dryRun)
  const release = !dryRun
  const workflow = 'release-github.yml'
  const ghArgs = [
    'workflow',
    'run',
    workflow,
    '--repo',
    repo,
    '--ref',
    ref,
    '-f',
    `tag=${tag}`,
    '-f',
    `release=${String(release)}`,
  ]
  if (!dryRun) {
    run('gh', ghArgs, root)
  }
  return {
    ok: true,
    verdict: dryRun ? 'dry-run' : 'dispatched',
    dryRun,
    workflow,
    repo,
    ref,
    tag,
    release,
    plannedCommand: ['gh', ...ghArgs],
  }
}

async function runCiVerification(
  mode: 'preflight' | 'write-check',
  env: NodeJS.ProcessEnv,
): Promise<void> {
  const {
    GITHUB_REPOSITORY: repo,
    RELEASE_TAG: tag,
    RELEASE_SHA: sha,
    RELEASE_CHECK_TOKEN: token,
    GITHUB_OUTPUT,
  } = env
  assert(
    repo && tag && sha && token && GITHUB_OUTPUT,
    'Expected release workflow metadata and read credentials',
  )
  const { version } = JSON.parse(await readFile('package.json', 'utf8')) as {
    version: string
  }
  const api: ReleaseApi = async <T,>(path: string): Promise<T> => {
    const response = await fetch(`https://api.github.com${path}`, {
      headers: {
        accept: 'application/vnd.github+json',
        authorization: `Bearer ${token}`,
        'x-github-api-version': '2022-11-28',
      },
      signal: AbortSignal.timeout(30_000),
    })
    if (response.status === 404 && path.includes('/releases/tags/')) {
      return undefined as T
    }
    assert(
      response.ok,
      `GitHub release provenance request failed with HTTP ${response.status}`,
    )
    return (await response.json()) as T
  }
  const { default_branch: defaultBranch } = await api<{
    default_branch: string
  }>(`/repos/${repo}`)
  const verifyRegistry = async (
    pkg: string,
    pkgVersion: string,
  ): Promise<boolean> => {
    const response = await fetch(
      `https://registry.npmjs.org/${encodeURIComponent(pkg)}`,
      {
        headers: { accept: 'application/json' },
        signal: AbortSignal.timeout(30_000),
      },
    )
    if (response.status === 404) {
      return false
    }
    assert(
      response.ok,
      `npm registry lookup for ${pkg} failed with HTTP ${response.status}`,
    )
    const data = (await response.json()) as {
      versions?: Record<string, unknown>
    }
    return Boolean(data.versions?.[pkgVersion])
  }
  const result = await verifyRelease({
    api,
    repo,
    tag,
    sha,
    version,
    defaultBranch,
    verifyRegistry,
  })
  await appendFile(GITHUB_OUTPUT, `existing=${result.existing}\n`)
  console.log(
    result.existing
      ? `The matching release already exists (${mode}).`
      : `Release provenance verified (${mode}).`,
  )
}

export async function main(
  env = process.env,
  argv = process.argv.slice(2),
): Promise<void> {
  if (handleMetaArgs(argv)) {
    return
  }
  const normalizedArgs = argv[0] === '--' ? argv.slice(1) : [...argv]
  const firstArg = normalizedArgs[0]
  if (firstArg === 'preflight' || firstArg === 'write-check') {
    await runCiVerification(firstArg, env)
    return
  }

  const { values } = parseArgs({
    args: normalizedArgs,
    options: {
      tag: { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const result = dispatchGitHubRelease({
    tag: values.tag,
    dryRun: values['dry-run'],
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return
  }
  if (result.dryRun) {
    console.log(
      `Dry-run release:github plan for ${result.tag} on ${result.repo}@${result.ref}:`,
    )
    console.log(`  ${result.plannedCommand.join(' ')}`)
    return
  }
  console.log(
    `Dispatched ${result.workflow} for ${result.tag} on ${result.repo}@${result.ref} (release=true).`,
  )
}

if (
  process.argv[1] &&
  pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url
) {
  try {
    await main()
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (process.argv.slice(2).includes('--json')) {
      process.stdout.write(
        `${JSON.stringify({ ok: false, error: message }, null, 2)}\n`,
      )
    } else {
      console.error(message)
    }
    process.exitCode = 1
  }
}
