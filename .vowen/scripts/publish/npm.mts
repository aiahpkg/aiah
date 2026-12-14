#!/usr/bin/env node
/**
 * Single-command OIDC staged npm publish orchestrator:
 * bump -> local checks -> push -> CI wait -> publish-npm.yml -> stage approve -> npm verify -> git tag -> release-github.yml.
 */

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import process from 'node:process'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

export interface PublishNpmArgs {
  releaseAs?: string
  distTag: string
  dryRun: boolean
  skipBump: boolean
  finish: boolean
  repo: string
  ref: string
}

export interface StagedPackage {
  pkg: string
  version: string
  stageId: string
}

export interface PublishNpmDeps {
  readText: (filePath: string) => string
  writeText: (filePath: string, content: string) => void
  run: (cmd: string, args: readonly string[]) => string
  verifyRegistry: (pkg: string, version: string) => Promise<boolean>
  sleep: (ms: number) => Promise<void>
  log: (msg: string) => void
}

const SEMVER_RE = /^(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?$/
const STAGE_LINE_RE =
  /\+\s+(@?[a-z0-9._-]+(?:\/[a-z0-9._-]+)?)@([0-9A-Za-z._-]+)\s+\(staged with id ([a-f0-9-]{36})\)/gi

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
    for (const entry of readdirSync(packagesDir, { withFileTypes: true })) {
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
  const { values } = parseArgs({
    args: [...argv],
    options: {
      'release-as': { type: 'string' },
      'dist-tag': { type: 'string', default: 'latest' },
      'dry-run': { type: 'boolean', default: false },
      'skip-bump': { type: 'boolean', default: false },
      finish: { type: 'boolean', default: false },
      repo: { type: 'string', default: resolveDefaultRepo() },
      ref: { type: 'string', default: 'main' },
    },
    allowPositionals: false,
    strict: true,
  })
  return {
    ...(values['release-as'] !== undefined
      ? { releaseAs: values['release-as'] }
      : {}),
    distTag: values['dist-tag'],
    dryRun: values['dry-run'],
    skipBump: values['skip-bump'],
    finish: values.finish,
    repo: values.repo,
    ref: values.ref,
  }
}

export function resolveNextVersion(
  currentVersion: string,
  releaseAs: string | undefined,
): string {
  const match = SEMVER_RE.exec(currentVersion)
  assert(match, `Invalid current version: ${currentVersion}`)
  const major = Number(match[1])
  const minor = Number(match[2])
  const patch = Number(match[3])
  if (!releaseAs || releaseAs === 'patch') {
    return `${major}.${minor}.${patch + 1}`
  }
  if (releaseAs === 'minor') {
    return `${major}.${minor + 1}.0`
  }
  if (releaseAs === 'major') {
    return `${major + 1}.0.0`
  }
  assert(SEMVER_RE.test(releaseAs), `Invalid --release-as target: ${releaseAs}`)
  return releaseAs
}

export function extractStageIds(logText: string): StagedPackage[] {
  const found: StagedPackage[] = []
  const seen = new Set<string>()
  for (const match of logText.matchAll(STAGE_LINE_RE)) {
    const pkg = match[1]!
    const version = match[2]!
    const stageId = match[3]!
    if (!seen.has(pkg)) {
      seen.add(pkg)
      found.push({ pkg, version, stageId })
    }
  }
  return found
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

export async function runPublishNpm(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
): Promise<{ version: string; staged: StagedPackage[] }> {
  const packages = discoverPublishablePackages(deps.readText)
  assert(packages.length > 0, 'No publishable npm packages found')
  const rootPkg = JSON.parse(deps.readText('package.json')) as {
    version: string
  }
  const targetVersion =
    !args.finish && !args.skipBump
      ? resolveNextVersion(rootPkg.version, args.releaseAs)
      : rootPkg.version
  let staged: StagedPackage[] = []
  let releaseSha = ''

  if (!args.finish) {
    if (!args.skipBump) {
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

    releaseSha = deps.run('git', ['rev-parse', 'HEAD']).trim()
    deps.log(`Waiting for ci.yml on ${releaseSha}...`)
    await waitForWorkflowRun(
      deps,
      args.repo,
      'ci.yml',
      releaseSha,
      false,
      args.ref,
    )

    deps.log(
      `Dispatching publish-npm.yml (dry_run=${String(args.dryRun)}) for v${targetVersion}...`,
    )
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
      `dry_run=${String(args.dryRun)}`,
    ])
    const publishRunId = await waitForWorkflowRun(
      deps,
      args.repo,
      'publish-npm.yml',
      releaseSha,
      false,
      args.ref,
    )
    if (args.dryRun) {
      deps.log(`Dry-run publish-npm.yml (${publishRunId}) succeeded.`)
      return { version: targetVersion, staged: [] }
    }

    const publishLog = deps.run('gh', [
      'run',
      'view',
      String(publishRunId),
      '--repo',
      args.repo,
      '--log',
    ])
    staged = extractStageIds(publishLog)
    assert(
      staged.length >= packages.length && staged.length > 0,
      `Expected at least ${packages.length} staged package(s), found ${staged.length}`,
    )
    for (const item of staged) {
      deps.log(`Staged ${item.pkg}@${item.version} -> ${item.stageId}`)
    }
    for (const item of staged) {
      deps.log(`Approving ${item.pkg}@${item.version} (${item.stageId})...`)
      deps.run('pnpm', ['stage', 'approve', item.stageId])
    }
  } else {
    releaseSha = deps.run('git', ['rev-parse', 'HEAD']).trim()
  }

  const toVerify = new Set([
    ...packages.map(p => p.name),
    ...staged.map(s => s.pkg),
  ])
  for (const pkgName of toVerify) {
    const live = await deps.verifyRegistry(pkgName, targetVersion)
    assert(live, `${pkgName}@${targetVersion} is not live on npm after approval`)
  }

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
  } else {
    deps.log(`Tagging and releasing ${tag} at ${releaseSha}...`)
    deps.run('git', ['tag', '-a', tag, releaseSha, '-m', tag])
    deps.run('git', ['push', 'origin', tag])
    await waitForWorkflowRun(deps, args.repo, 'release-github.yml', tag, true)
  }
  deps.log(`Release ${tag} published on npm and GitHub.`)
  return { version: targetVersion, staged }
}

export async function main(argv = process.argv.slice(2)): Promise<void> {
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
    log: msg => console.log(msg),
  }
  await runPublishNpm(args, deps)
}

if (
  process.argv[1] &&
  pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url
) {
  await main()
}
