#!/usr/bin/env node
// max-file-lines: cli-orchestrator: cohesive OIDC staged npm publish orchestrator and CLI runner.
/**
 * Single-command OIDC staged npm publish orchestrator: bump -> local checks ->
 * push -> CI wait -> publish-npm.yml -> stage approve -> npm verify -> git tag
 * -> release-github.yml.
 */

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import {
  existsSync,
  readdirSync,
  readFileSync,
  realpathSync,
  writeFileSync,
} from 'node:fs'
import { basename, join } from 'node:path'
import process from 'node:process'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

import {
  archivePublishNpmJournal,
  extractStageIds,
  isStageApprovalAuthError,
  npmPublishJournalPath,
  readPublishNpmJournal,
  resolveDistTag,
  resolveNextVersion,
  writePublishNpmJournal,
} from './publish-npm-journal.mts'
import type {
  PublishNpmJournal,
  StagedPackage,
} from './publish-npm-journal.mts'

export {
  archivePublishNpmJournal,
  extractStageIds,
  isStageApprovalAuthError,
  npmPublishJournalPath,
  readPublishNpmJournal,
  resolveDistTag,
  resolveNextVersion,
  writePublishNpmJournal,
}
export type { PublishNpmJournal, StagedPackage }

export interface PublishNpmArgs {
  releaseAs?: string | undefined
  dryRun: boolean
  json: boolean
  repo: string
  ref: string
}

export type PublishNpmVerdict = 'published' | 'dry-run' | 'awaiting-approval'

export interface PublishNpmResult {
  ok: boolean
  verdict: PublishNpmVerdict
  dryRun: boolean
  version: string
  currentVersion?: string | undefined
  releaseSha?: string | undefined
  repository: string
  ref: string
  distTag: 'latest' | 'next'
  packages: Array<{ path: string; name: string }>
  staged: StagedPackage[]
  plannedSteps?: string[] | undefined
  approveCommand?: string | undefined
  resumeCommand?: string | undefined
  journalPath?: string | undefined
  journalActive: boolean
}

export interface PublishNpmDeps {
  readText: (filePath: string) => string
  writeText: (filePath: string, content: string) => void
  run: (cmd: string, args: readonly string[]) => string
  verifyRegistry: (pkg: string, version: string) => Promise<boolean>
  sleep: (ms: number) => Promise<void>
  log: (msg: string) => void
  readJournal?: (() => PublishNpmJournal | undefined) | undefined
  writeJournal?: ((journal: PublishNpmJournal) => void) | undefined
  archiveJournal?: ((journal: PublishNpmJournal) => void) | undefined
}

export const SCRIPT_META = {
  describe:
    'Run OIDC staged npm publish orchestrator with auto-resume journal support.',
  help: [
    'Usage: pnpm run publish:npm [--release-as <patch|minor|major|X.Y.Z>] [--dry-run] [--json]',
    '',
    'Options:',
    '  --release-as <target>  Version bump target: patch (default), minor, major, or explicit X.Y.Z',
    '  --dry-run              Compute target version and print non-mutating publish plan',
    '  --json                 Emit machine-readable JSON result',
    '  --describe             Print script description (combine with --json for metadata)',
    '  -h, --help             Show usage and options',
  ].join('\n'),
  category: 'release',
  tags: ['publish', 'npm', 'release', 'oidc', 'journal'],
  examples: [
    'pnpm run publish:npm',
    'pnpm run publish:npm --dry-run --json',
    'pnpm run publish:npm --release-as minor',
  ],
  npmScript: 'publish:npm',
  json: 'native',
  intents: ['publish npm release', 'staged npm publish', 'resume npm publish'],
  replaces: ['npm publish', 'pnpm publish'],
} as const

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
    name: entryPath ? basename(entryPath) : 'publish-npm.mts',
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
  const args = argv.filter(arg => arg !== '--')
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

export function discoverPublishablePackages(
  readText: (filePath: string) => string,
  root = process.cwd(),
): Array<{ path: string; name: string }> {
  const candidates = ['package.json']
  const packagesDir = join(root, 'packages')
  if (existsSync(packagesDir)) {
    for (const entry of readdirSync(packagesDir, {
      withFileTypes: true,
    }).toSorted((a, b) => a.name.localeCompare(b.name))) {
      if (entry.isDirectory()) {
        candidates.push(`packages/${entry.name}/package.json`)
      }
    }
  }
  const found: Array<{ path: string; name: string }> = []
  for (const pkgPath of candidates) {
    try {
      const parsed = JSON.parse(readText(pkgPath)) as {
        name?: string
        private?: boolean
      }
      if (parsed.name && !parsed.private) {
        found.push({ path: pkgPath, name: parsed.name })
      }
    } catch {
      // Ignore missing or unreadable package.json
    }
  }
  return found
}

export function parsePublishNpmArgs(argv: readonly string[]): PublishNpmArgs {
  const args = argv.filter(arg => arg !== '--')
  const { values } = parseArgs({
    args,
    options: {
      'release-as': { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    allowPositionals: false,
    strict: true,
  })
  return {
    ...(values['release-as'] !== undefined
      ? { releaseAs: values['release-as'] }
      : {}),
    dryRun: values['dry-run'],
    json: values.json,
    repo: resolveDefaultRepo(),
    ref: 'main',
  }
}

function updatePackageJsonVersions(
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  nextVersion: string,
): string[] {
  const packageNames = new Set(packages.map(p => p.name))
  const updatedPaths: string[] = []
  for (const { path: pkgPath } of packages) {
    const pkg = JSON.parse(deps.readText(pkgPath)) as {
      version: string
      dependencies?: Record<string, string>
    }
    pkg.version = nextVersion
    if (pkg.dependencies) {
      for (const depName of Object.keys(pkg.dependencies)) {
        if (packageNames.has(depName)) {
          pkg.dependencies[depName] = nextVersion
        }
      }
    }
    deps.writeText(pkgPath, `${JSON.stringify(pkg, null, 2)}\n`)
    updatedPaths.push(pkgPath)
  }
  try {
    const rawRelease = deps.readText('.config/release.json')
    if (typeof rawRelease === 'string' && rawRelease.trim().length > 0) {
      const releaseCfg = JSON.parse(rawRelease) as {
        tag?: string
        [key: string]: unknown
      }
      const nextTag = `v${nextVersion}`
      if (releaseCfg.tag !== nextTag) {
        releaseCfg.tag = nextTag
        deps.writeText(
          '.config/release.json',
          `${JSON.stringify(releaseCfg, null, 2)}\n`,
        )
        updatedPaths.push('.config/release.json')
      }
    }
  } catch {
    // Ignore when .config/release.json is absent in a repository or fixture.
  }
  return updatedPaths
}

async function waitForWorkflowRun(
  deps: PublishNpmDeps,
  repo: string,
  workflow: string,
  target: string,
  isTag = false,
  branch?: string,
): Promise<number> {
  const branchFlag = branch ? ['--branch', branch] : []
  for (let attempt = 0; attempt < 60; attempt++) {
    const raw = deps.run('gh', [
      'run',
      'list',
      '--repo',
      repo,
      '--workflow',
      workflow,
      ...branchFlag,
      '--limit',
      '5',
      '--json',
      'databaseId,headSha,headBranch,status,conclusion',
    ])
    const runs = JSON.parse(raw) as Array<{
      databaseId: number
      headSha: string
      headBranch: string
      status: string
      conclusion: string
    }>
    const match = runs.find(r =>
      isTag ? r.headBranch === target : r.headSha === target,
    )
    if (match && match.status === 'completed') {
      assert(
        match.conclusion === 'success',
        `${workflow} run ${match.databaseId} failed with conclusion=${match.conclusion}`,
      )
      return match.databaseId
    }
    await deps.sleep(10_000)
  }
  throw new Error(`Timed out waiting for ${workflow} (${target})`)
}

function buildDryRunResult(
  args: PublishNpmArgs,
  packages: Array<{ path: string; name: string }>,
  currentVersion: string,
  existing: PublishNpmJournal | undefined,
): PublishNpmResult {
  const targetVersion = existing
    ? existing.targetVersion
    : resolveNextVersion(currentVersion, args.releaseAs)
  const distTag = resolveDistTag(targetVersion)
  const pkgNames = packages.map(p => p.name).join(', ')
  const plannedSteps = existing
    ? [
        `Resume active publish journal for v${targetVersion} (${existing.releaseSha})`,
        ...(existing.staged
          ? [
              `Approve/verify ${existing.staged.length} staged package(s) on npm`,
            ]
          : [
              `Wait for ci.yml and dispatch publish-npm.yml on ${args.repo}@${args.ref}`,
            ]),
        `Verify ${pkgNames} @ ${targetVersion} on npm`,
        `Tag v${targetVersion} and run release-github.yml`,
      ]
    : [
        `Bump ${packages.length} package manifest(s) + .config/release.json from ${currentVersion} -> ${targetVersion} (dist-tag=${distTag})`,
        'Run local oxfmt, oxlint, tsc, build, check:package, check:publish, check:release',
        `Commit chore(release): v${targetVersion} and push origin ${args.ref}`,
        `Wait for ci.yml and dispatch publish-npm.yml on ${args.repo}@${args.ref}`,
        `Approve staged packages (${pkgNames}) and verify on npm`,
        `Tag v${targetVersion} and run release-github.yml`,
      ]
  return {
    ok: true,
    verdict: 'dry-run',
    dryRun: true,
    version: targetVersion,
    currentVersion,
    ...(existing ? { releaseSha: existing.releaseSha } : {}),
    repository: args.repo,
    ref: args.ref,
    distTag,
    packages,
    staged: existing?.staged ?? [],
    plannedSteps,
    journalPath: npmPublishJournalPath(),
    journalActive: Boolean(existing),
  }
}

function resumeExistingJournal(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  journal: PublishNpmJournal,
): {
  journal: PublishNpmJournal
  targetVersion: string
  releaseSha: string
  staged: StagedPackage[]
} {
  assert(
    journal.repository.toLowerCase() === args.repo.toLowerCase(),
    `Active npm publish journal is for ${journal.repository}, not ${args.repo}.`,
  )
  assert(
    journal.ref === args.ref,
    `Active npm publish journal is for ref ${journal.ref}, not ${args.ref}.`,
  )
  const headSha = deps.run('git', ['rev-parse', 'HEAD']).trim()
  assert(
    headSha === journal.releaseSha,
    `Active npm publish journal is bound to ${journal.releaseSha}, but HEAD is ${headSha}; do not reuse v${journal.targetVersion} with different source bytes.`,
  )
  if (args.releaseAs !== undefined) {
    assert(
      args.releaseAs === journal.targetVersion,
      `Active npm publish journal is for v${journal.targetVersion}; finish or remove .cache/vowen/npm-publish/journal.json before starting ${args.releaseAs}.`,
    )
  }
  deps.log(
    `Resuming npm publish journal for v${journal.targetVersion} (${journal.releaseSha})...`,
  )
  return {
    journal,
    targetVersion: journal.targetVersion,
    releaseSha: journal.releaseSha,
    staged: journal.staged ?? [],
  }
}

function startNewRelease(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  currentVersion: string,
): {
  journal: PublishNpmJournal
  targetVersion: string
  releaseSha: string
  staged: StagedPackage[]
} {
  const targetVersion = resolveNextVersion(currentVersion, args.releaseAs)
  const distTag = resolveDistTag(targetVersion)
  if (targetVersion !== currentVersion) {
    const updatedPaths = updatePackageJsonVersions(
      deps,
      packages,
      targetVersion,
    )
    deps.run('./node_modules/.bin/oxfmt', ['--check', '.'])
    deps.run('./node_modules/.bin/oxlint', ['--deny-warnings', '.'])
    deps.run('./node_modules/.bin/tsc', [
      '--project',
      'tsconfig.json',
      '--noEmit',
    ])
    deps.run('node', ['scripts/build.mts'])
    deps.run('node', ['scripts/check/packed-package-is-valid.mts'])
    deps.run('node', [
      '.vowen/scripts/repository/commands.mts',
      'check:publish',
    ])
    deps.run('node', [
      '.vowen/scripts/repository/commands.mts',
      'check:release',
    ])
    deps.run('git', ['add', ...updatedPaths])
    deps.run('git', ['commit', '-m', `chore(release): v${targetVersion}`])
    deps.run('git', ['push', 'origin', args.ref])
  }
  const releaseSha = deps.run('git', ['rev-parse', 'HEAD']).trim()
  const journal: PublishNpmJournal = {
    schemaVersion: 1,
    coordinatorId: randomUUID(),
    repository: args.repo,
    ref: args.ref,
    distTag,
    targetVersion,
    releaseSha,
  }
  deps.writeJournal?.(journal)
  return { journal, targetVersion, releaseSha, staged: [] }
}

async function stagePackagesInCi(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  journal: PublishNpmJournal,
  targetVersion: string,
  releaseSha: string,
): Promise<{
  journal: PublishNpmJournal
  staged: StagedPackage[]
}> {
  deps.log(`Waiting for ci.yml on ${releaseSha}...`)
  await waitForWorkflowRun(
    deps,
    args.repo,
    'ci.yml',
    releaseSha,
    false,
    args.ref,
  )

  let publishRunId = journal.publishRunId
  if (!publishRunId) {
    deps.log(`Dispatching publish-npm.yml for v${targetVersion}...`)
    deps.run('gh', [
      'workflow',
      'run',
      'publish-npm.yml',
      '--repo',
      args.repo,
      '--ref',
      args.ref,
      '-f',
      'package=all',
      '-f',
      'dry_run=false',
    ])
    publishRunId = await waitForWorkflowRun(
      deps,
      args.repo,
      'publish-npm.yml',
      releaseSha,
      false,
      args.ref,
    )
    journal = { ...journal, publishRunId }
    deps.writeJournal?.(journal)
  }

  const publishLog = deps.run('gh', [
    'run',
    'view',
    String(publishRunId),
    '--repo',
    args.repo,
    '--log',
  ])
  const staged = extractStageIds(publishLog)
  assert(
    staged.length >= packages.length && staged.length > 0,
    `Expected at least ${packages.length} staged package(s), found ${staged.length}`,
  )
  for (const item of staged) {
    deps.log(`Staged ${item.pkg}@${item.version} -> ${item.stageId}`)
  }
  journal = { ...journal, staged }
  deps.writeJournal?.(journal)
  return { journal, staged }
}

async function approveAndVerifyPackages(
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  staged: StagedPackage[],
  targetVersion: string,
): Promise<{ awaitingApproval: boolean }> {
  const toVerify = [
    ...new Set([...packages.map(p => p.name), ...staged.map(s => s.pkg)]),
  ]
  const missing: string[] = []
  for (const pkgName of toVerify) {
    if (!(await deps.verifyRegistry(pkgName, targetVersion))) {
      missing.push(pkgName)
    }
  }
  if (missing.length === 0) {
    deps.log(
      `All packages for v${targetVersion} are already live on npm; skipping stage approval.`,
    )
    return { awaitingApproval: false }
  }
  const missingSet = new Set(missing)
  for (const item of staged) {
    if (!missingSet.has(item.pkg)) {
      continue
    }
    deps.log(`Approving ${item.pkg}@${item.version} (${item.stageId})...`)
    try {
      deps.run('pnpm', ['stage', 'approve', item.stageId])
    } catch (error) {
      if (isStageApprovalAuthError(error)) {
        return { awaitingApproval: true }
      }
      throw error
    }
  }
  for (const pkgName of missing) {
    const live = await deps.verifyRegistry(pkgName, targetVersion)
    assert(
      live,
      `${pkgName}@${targetVersion} is not live on npm after approval`,
    )
  }
  return { awaitingApproval: false }
}

async function tagAndReleaseGitHub(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  targetVersion: string,
  releaseSha: string,
): Promise<string> {
  const tag = `v${targetVersion}`
  const remoteTag = deps
    .run('git', ['ls-remote', '--tags', 'origin', `refs/tags/${tag}`])
    .trim()
  if (remoteTag.length > 0) {
    deps.log(
      `Tag ${tag} already exists on origin; dispatching release-github.yml...`,
    )
    deps.run('gh', [
      'workflow',
      'run',
      'release-github.yml',
      '--repo',
      args.repo,
      '--ref',
      args.ref,
      '-f',
      `tag=${tag}`,
      '-f',
      'release=true',
    ])
    await waitForWorkflowRun(
      deps,
      args.repo,
      'release-github.yml',
      releaseSha,
      false,
      args.ref,
    )
    return tag
  }
  deps.log(`Tagging and releasing ${tag} at ${releaseSha}...`)
  deps.run('git', ['tag', '-a', tag, releaseSha, '-m', tag])
  deps.run('git', ['push', 'origin', tag])
  await waitForWorkflowRun(deps, args.repo, 'release-github.yml', tag, true)
  return tag
}

export async function runPublishNpm(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
): Promise<PublishNpmResult> {
  const packages = discoverPublishablePackages(deps.readText)
  assert(packages.length > 0, 'No publishable npm packages found')
  const rootPkg = JSON.parse(deps.readText('package.json')) as {
    version: string
  }
  const existing = deps.readJournal?.()
  if (args.dryRun) {
    return buildDryRunResult(args, packages, rootPkg.version, existing)
  }

  const state = existing
    ? resumeExistingJournal(args, deps, existing)
    : startNewRelease(args, deps, packages, rootPkg.version)

  let { journal, staged } = state
  const { targetVersion, releaseSha } = state
  const distTag = resolveDistTag(targetVersion)

  if (!journal.staged) {
    const stageRes = await stagePackagesInCi(
      args,
      deps,
      packages,
      journal,
      targetVersion,
      releaseSha,
    )
    journal = stageRes.journal
    staged = stageRes.staged
  }

  const approval = await approveAndVerifyPackages(
    deps,
    packages,
    staged,
    targetVersion,
  )
  if (approval.awaitingApproval) {
    return {
      ok: true,
      verdict: 'awaiting-approval',
      dryRun: false,
      version: targetVersion,
      releaseSha,
      repository: args.repo,
      ref: args.ref,
      distTag,
      packages,
      staged,
      approveCommand: 'pnpm run npm:approve',
      resumeCommand: 'pnpm run publish:npm',
      journalPath: npmPublishJournalPath(),
      journalActive: true,
    }
  }

  journal = { ...journal, approved: true }
  deps.writeJournal?.(journal)

  const tag = await tagAndReleaseGitHub(args, deps, targetVersion, releaseSha)
  journal = { ...journal, published: true }
  deps.writeJournal?.(journal)
  deps.archiveJournal?.(journal)
  deps.log(`Release ${tag} published on npm and GitHub.`)
  return {
    ok: true,
    verdict: 'published',
    dryRun: false,
    version: targetVersion,
    releaseSha,
    repository: args.repo,
    ref: args.ref,
    distTag,
    packages,
    staged,
    journalActive: false,
  }
}

function formatHumanPublishResult(result: PublishNpmResult): void {
  if (result.verdict === 'dry-run') {
    console.log(
      `Dry-run publish plan for v${result.version} (${result.repository}@${result.ref}, dist-tag=${result.distTag}):`,
    )
    for (const step of result.plannedSteps ?? []) {
      console.log(`  - ${step}`)
    }
    return
  }
  if (result.verdict === 'awaiting-approval') {
    console.log(
      `Packages for v${result.version} are staged and awaiting interactive 2FA approval.`,
    )
    for (const item of result.staged) {
      console.log(`  - ${item.pkg}@${item.version} (${item.stageId})`)
    }
    console.log(`Journal preserved at: ${result.journalPath}`)
    console.log(`Next steps:`)
    console.log(`  1. Run: ${result.approveCommand}`)
    console.log(`  2. Resume: ${result.resumeCommand}`)
  }
}

export async function main(argv = process.argv.slice(2)): Promise<void> {
  if (handleMetaArgs(argv)) {
    return
  }
  const args = parsePublishNpmArgs(argv)
  const deps: PublishNpmDeps = {
    readText: p => readFileSync(p, 'utf8'),
    writeText: (p, c) => writeFileSync(p, c, 'utf8'),
    run: (cmd, cmdArgs) =>
      execFileSync(cmd, [...cmdArgs], { encoding: 'utf8', stdio: 'pipe' }),
    verifyRegistry: async (pkg, version) => {
      const res = await fetch(
        `https://registry.npmjs.org/${encodeURIComponent(pkg)}`,
        {
          headers: { accept: 'application/json' },
          signal: AbortSignal.timeout(30_000),
        },
      )
      if (res.status === 404) {
        return false
      }
      assert(res.ok, `npm registry lookup failed: HTTP ${res.status}`)
      const data = (await res.json()) as { versions?: Record<string, unknown> }
      return Boolean(data.versions?.[version])
    },
    sleep: ms => new Promise(r => setTimeout(r, ms)),
    log: msg => {
      if (!args.json) {
        console.log(msg)
      }
    },
    readJournal: () => readPublishNpmJournal(),
    writeJournal: j => writePublishNpmJournal(j),
    archiveJournal: j => archivePublishNpmJournal(j),
  }
  const result = await runPublishNpm(args, deps)
  if (args.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return
  }
  formatHumanPublishResult(result)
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
