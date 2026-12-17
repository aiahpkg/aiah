import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import semver from 'semver'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'
import {
  npmPublishJournalPath,
  readPublishNpmJournal,
  type PublishNpmJournal,
} from './publish-npm.mts'

export type ReleaseVerdict =
  | 'journal-in-progress'
  | 'version-drift'
  | 'ready-to-publish'
  | 'bump-needed'
  | 'up-to-date'
  | 'offline'

export interface PackageReleaseStatus {
  readonly name: string
  readonly path: string
  readonly localVersion: string
  readonly registryVersion: string | null
  readonly registryError?: string | undefined
}

export interface ReleaseStatusReport {
  readonly ok: boolean
  readonly verdict: ReleaseVerdict
  readonly summary: string
  readonly rootVersion: string
  readonly releaseTag: string | null
  readonly latestGitTag: string | null
  readonly commitsSinceTag: number
  readonly recentCommits: readonly string[]
  readonly packages: readonly PackageReleaseStatus[]
  readonly journal: {
    readonly exists: boolean
    readonly path: string
    readonly targetVersion?: string | undefined
    readonly pendingStages?: number | undefined
  }
  readonly driftErrors: readonly string[]
}

export interface ReleaseStatusDeps {
  readonly fetchRegistryVersion?: (pkgName: string) => Promise<string | null>
  readonly runGit?: (args: readonly string[], cwd: string) => string
}

function defaultRunGit(args: readonly string[], cwd: string): string {
  return execFileSync('git', [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  }).trim()
}

async function defaultFetchRegistryVersion(
  pkgName: string,
): Promise<string | null> {
  const encoded = encodeURIComponent(pkgName).replace('%2F', '/')
  const url = `https://registry.npmjs.org/${encoded}/latest`
  const response = await fetch(url, {
    headers: { accept: 'application/json' },
    signal: AbortSignal.timeout(10_000),
  })
  if (response.status === 404) {
    return null
  }
  if (!response.ok) {
    throw new Error(`npm registry returned HTTP ${response.status}`)
  }
  const data = (await response.json()) as { version?: unknown }
  return typeof data.version === 'string' ? data.version : null
}

function discoverPublishableManifests(
  root: string,
): Array<{ name: string; relPath: string; version: string }> {
  const result: Array<{ name: string; relPath: string; version: string }> = []
  const rootPkgPath = path.join(root, 'package.json')
  const rootPkg = JSON.parse(readFileSync(rootPkgPath, 'utf8')) as {
    name?: string
    version?: string
    private?: boolean
  }
  if (rootPkg.name && rootPkg.version && rootPkg.private !== true) {
    result.push({
      name: rootPkg.name,
      relPath: 'package.json',
      version: rootPkg.version,
    })
  }
  const packagesDir = path.join(root, 'packages')
  if (existsSync(packagesDir)) {
    for (const entry of readdirSync(packagesDir, {
      withFileTypes: true,
    }).toSorted((a, b) => a.name.localeCompare(b.name))) {
      if (!entry.isDirectory()) {
        continue
      }
      const relPath = `packages/${entry.name}/package.json`
      const fullPath = path.join(root, relPath)
      if (!existsSync(fullPath)) {
        continue
      }
      const pkg = JSON.parse(readFileSync(fullPath, 'utf8')) as {
        name?: string
        version?: string
        private?: boolean
      }
      if (pkg.name && pkg.version && pkg.private !== true) {
        result.push({ name: pkg.name, relPath, version: pkg.version })
      }
    }
  }
  return result
}

function readReleaseConfigTag(root: string): string | null {
  const releasePath = path.join(root, '.config/release.json')
  if (!existsSync(releasePath)) {
    return null
  }
  const parsed = JSON.parse(readFileSync(releasePath, 'utf8')) as {
    tag?: unknown
  }
  return typeof parsed.tag === 'string' ? parsed.tag : null
}

function inspectGitHistory(
  root: string,
  runGit: (args: readonly string[], cwd: string) => string,
): {
  latestGitTag: string | null
  commitsSinceTag: number
  recentCommits: string[]
} {
  let latestGitTag: string | null = null
  try {
    const tag = runGit(['describe', '--tags', '--abbrev=0'], root)
    if (tag) {
      latestGitTag = tag
    }
  } catch {
    latestGitTag = null
  }
  try {
    const range = latestGitTag ? `${latestGitTag}..HEAD` : 'HEAD'
    const log = runGit(['log', '--oneline', '--max-count=20', range], root)
    const lines = log ? log.split('\n').filter(Boolean) : []
    const countRaw = runGit(['rev-list', '--count', range], root)
    const commitsSinceTag = Number.parseInt(countRaw, 10)
    return {
      latestGitTag,
      commitsSinceTag: Number.isFinite(commitsSinceTag)
        ? commitsSinceTag
        : lines.length,
      recentCommits: lines,
    }
  } catch {
    return { latestGitTag, commitsSinceTag: 0, recentCommits: [] }
  }
}

function inspectJournal(root: string): {
  exists: boolean
  path: string
  journal?: PublishNpmJournal | undefined
  pendingStages?: number | undefined
} {
  const journalPath = npmPublishJournalPath(root)
  if (!existsSync(journalPath)) {
    return { exists: false, path: journalPath }
  }
  try {
    const journal = readPublishNpmJournal(journalPath)
    const pendingStages = journal?.staged?.length ?? 0
    return {
      exists: journal !== undefined,
      path: journalPath,
      journal,
      pendingStages,
    }
  } catch {
    return { exists: true, path: journalPath }
  }
}

function classifyVerdict(params: {
  offline: boolean
  driftErrors: readonly string[]
  journalExists: boolean
  packages: readonly PackageReleaseStatus[]
  commitsSinceTag: number
  rootVersion: string
}): { verdict: ReleaseVerdict; summary: string } {
  if (params.journalExists) {
    return {
      verdict: 'journal-in-progress',
      summary:
        'An active npm publish journal exists; resume or archive it before bumping.',
    }
  }
  if (params.driftErrors.length > 0) {
    return {
      verdict: 'version-drift',
      summary: `${params.driftErrors.length} local version/release sync mismatch(es) detected.`,
    }
  }
  if (params.offline) {
    return {
      verdict: 'offline',
      summary: `Offline check for v${params.rootVersion} (${params.commitsSinceTag} commit(s) since last tag).`,
    }
  }
  const failedRegistries = params.packages.filter(p => Boolean(p.registryError))
  if (failedRegistries.length > 0) {
    return {
      verdict: 'offline',
      summary: `Registry lookup failed for ${failedRegistries.length} package(s) (${failedRegistries.map(p => `${p.name}: ${p.registryError}`).join('; ')}); rerun with --offline or retry when online.`,
    }
  }
  const registryVersions = params.packages
    .map(p => p.registryVersion)
    .filter((v): v is string => v !== null)
  const anyAhead = params.packages.some(
    p =>
      p.registryVersion === null ||
      (semver.valid(p.localVersion) &&
        semver.valid(p.registryVersion) &&
        semver.gt(p.localVersion, p.registryVersion)),
  )
  const anyBehind = params.packages.some(
    p =>
      p.registryVersion !== null &&
      semver.valid(p.localVersion) &&
      semver.valid(p.registryVersion) &&
      semver.lt(p.localVersion, p.registryVersion),
  )
  if (anyBehind) {
    return {
      verdict: 'version-drift',
      summary: `Local version ${params.rootVersion} is behind published npm version (${registryVersions.join(', ')}).`,
    }
  }
  if (anyAhead) {
    return {
      verdict: 'ready-to-publish',
      summary: `Local v${params.rootVersion} is ahead of npm; ready to publish without another bump.`,
    }
  }
  if (params.commitsSinceTag > 0) {
    return {
      verdict: 'bump-needed',
      summary: `npm already has v${params.rootVersion} and ${params.commitsSinceTag} unreleased commit(s) exist; a version bump is warranted.`,
    }
  }
  return {
    verdict: 'up-to-date',
    summary: `Local v${params.rootVersion} matches live npm with 0 unreleased commits since last tag.`,
  }
}

async function resolvePackageStatuses(
  manifests: ReadonlyArray<{ name: string; relPath: string; version: string }>,
  offline: boolean,
  fetchRegistry: (pkgName: string) => Promise<string | null>,
): Promise<PackageReleaseStatus[]> {
  const packages: PackageReleaseStatus[] = []
  for (const pkg of manifests) {
    if (offline) {
      packages.push({
        name: pkg.name,
        path: pkg.relPath,
        localVersion: pkg.version,
        registryVersion: null,
      })
      continue
    }
    try {
      const registryVersion = await fetchRegistry(pkg.name)
      packages.push({
        name: pkg.name,
        path: pkg.relPath,
        localVersion: pkg.version,
        registryVersion,
      })
    } catch (error) {
      packages.push({
        name: pkg.name,
        path: pkg.relPath,
        localVersion: pkg.version,
        registryVersion: null,
        registryError: error instanceof Error ? error.message : String(error),
      })
    }
  }
  return packages
}

function collectDriftErrors(
  manifests: ReadonlyArray<{ relPath: string; version: string }>,
  rootVersion: string,
  releaseTag: string | null,
): string[] {
  const driftErrors: string[] = []
  if (releaseTag !== null && releaseTag !== `v${rootVersion}`) {
    driftErrors.push(
      `.config/release.json tag (${releaseTag}) does not match package.json (${rootVersion}).`,
    )
  }
  for (const pkg of manifests) {
    if (pkg.version !== rootVersion) {
      driftErrors.push(
        `${pkg.relPath} version (${pkg.version}) does not match root package.json (${rootVersion}).`,
      )
    }
  }
  return driftErrors
}

export async function collectReleaseStatus(
  options: {
    readonly root?: string | undefined
    readonly offline?: boolean | undefined
  } = {},
  deps: ReleaseStatusDeps = {},
): Promise<ReleaseStatusReport> {
  const root = options.root ?? REPO_ROOT
  const offline = Boolean(options.offline)
  const runGit = deps.runGit ?? defaultRunGit
  const fetchRegistry = deps.fetchRegistryVersion ?? defaultFetchRegistryVersion

  const manifests = discoverPublishableManifests(root)
  const rootPkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const rootVersion = rootPkg.version ?? '0.0.0'
  const releaseTag = readReleaseConfigTag(root)
  const driftErrors = collectDriftErrors(manifests, rootVersion, releaseTag)
  const packages = await resolvePackageStatuses(
    manifests,
    offline,
    fetchRegistry,
  )
  const history = inspectGitHistory(root, runGit)
  const journalInfo = inspectJournal(root)
  const { verdict, summary } = classifyVerdict({
    offline,
    driftErrors,
    journalExists: journalInfo.exists,
    packages,
    commitsSinceTag: history.commitsSinceTag,
    rootVersion,
  })

  const hasRegistryErrors = packages.some(p => Boolean(p.registryError))

  return {
    ok: verdict !== 'version-drift' && !hasRegistryErrors,
    verdict,
    summary,
    rootVersion,
    releaseTag,
    latestGitTag: history.latestGitTag,
    commitsSinceTag: history.commitsSinceTag,
    recentCommits: history.recentCommits,
    packages,
    journal: {
      exists: journalInfo.exists,
      path: path.relative(root, journalInfo.path).replaceAll('\\', '/'),
      ...(journalInfo.journal?.targetVersion
        ? { targetVersion: journalInfo.journal.targetVersion }
        : {}),
      ...(journalInfo.pendingStages !== undefined
        ? { pendingStages: journalInfo.pendingStages }
        : {}),
    },
    driftErrors,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Compare live npm versions, package.json, git log since last tag, and active publish journal to emit a release verdict.',
  help: [
    'Usage: pnpm run release:status [--offline] [--json]',
    '',
    'Options:',
    '  --offline   Skip live npm registry queries (inspect git + local manifests + journal only)',
    '  --json      Emit machine-readable JSON status report',
  ].join('\n'),
  category: 'release',
  tags: ['release', 'status', 'npm', 'version', 'bump', 'journal'],
  examples: [
    'pnpm run release:status',
    'pnpm run release:status --json',
    'pnpm run release:status --offline --json',
  ],
  npmScript: 'release:status',
  json: 'native',
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      offline: { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const report = await collectReleaseStatus({
    root: REPO_ROOT,
    offline: values.offline,
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  process.stdout.write(`Release verdict: ${report.verdict}\n`)
  process.stdout.write(`Summary:         ${report.summary}\n`)
  process.stdout.write(
    `Local version:   v${report.rootVersion} (release.json: ${report.releaseTag ?? '<missing>'})\n`,
  )
  process.stdout.write(
    `Git history:     ${report.commitsSinceTag} commit(s) since ${report.latestGitTag ?? '<no tag>'}\n`,
  )
  process.stdout.write(
    `Publish journal: ${report.journal.exists ? `ACTIVE (${report.journal.path})` : 'none'}\n`,
  )
  process.stdout.write('\nPackages:\n')
  for (const pkg of report.packages) {
    const remote = pkg.registryError
      ? `error (${pkg.registryError})`
      : (pkg.registryVersion ?? (values.offline ? 'skipped' : 'unpublished'))
    process.stdout.write(
      `  ${pkg.name.padEnd(16)} local=${pkg.localVersion}  npm=${remote}\n`,
    )
  }
  if (report.driftErrors.length > 0) {
    process.stderr.write('\nDrift errors:\n')
    for (const err of report.driftErrors) {
      process.stderr.write(`  - ${err}\n`)
    }
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
