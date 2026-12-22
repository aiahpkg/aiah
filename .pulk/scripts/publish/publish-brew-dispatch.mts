/**
 * @file Local workflow dispatch helpers for `publish-brew.mts`
 *   (`publish-brew.yml`).
 */

import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import path from 'node:path'

import {
  FORMULA_NAME_RE,
  GITHUB_REPO_RE,
  TAG_SEMVER_RE,
} from './publish-brew-formula.mts'

export interface DispatchPublishBrewOptions {
  readonly name?: string | undefined
  readonly tag?: string | undefined
  readonly releaseRepo?: string | undefined
  readonly tap?: string | undefined
  readonly mode?: 'pr' | 'push' | undefined
  readonly ref?: string | undefined
  readonly dryRun?: boolean | undefined
  readonly workflowDryRun?: boolean | undefined
  readonly root?: string | undefined
}

export interface DispatchPublishBrewResult {
  readonly ok: boolean
  readonly verdict: 'dispatched' | 'dry-run'
  readonly dryRun: boolean
  readonly workflowDryRun: boolean
  readonly workflow: string
  readonly repo: string
  readonly ref: string
  readonly name: string
  readonly tag: string
  readonly tap?: string | undefined
  readonly mode: 'pr' | 'push'
  readonly plannedCommand: readonly string[]
}

export interface DispatchPublishBrewDeps {
  readonly readText?: ((filePath: string) => string) | undefined
  readonly run?:
    | ((cmd: string, args: readonly string[], cwd: string) => string)
    | undefined
}

export function resolveDefaultRepo(root = process.cwd()): string | undefined {
  try {
    const url = execFileSync('git', ['config', '--get', 'remote.origin.url'], {
      cwd: root,
      encoding: 'utf8',
    }).trim()
    const match = url.match(/github\.com[:/]([^/]+\/[^/.]+)(?:\.git)?$/)
    return match?.[1]
  } catch {
    return undefined
  }
}

function readDispatchDefaults(
  root: string,
  readText: (filePath: string) => string,
): { pkgName: string; pkgVersion: string } {
  try {
    const pkg = JSON.parse(readText(path.join(root, 'package.json'))) as {
      name?: unknown
      version?: unknown
      bin?: unknown
    }
    const pkgVersion =
      typeof pkg.version === 'string' && pkg.version ? pkg.version : '0.0.0'
    const rawName = typeof pkg.name === 'string' ? pkg.name : ''
    const binKey =
      pkg.bin && typeof pkg.bin === 'object'
        ? Object.keys(pkg.bin as Record<string, unknown>)[0]
        : undefined
    return {
      pkgName: binKey || rawName.replace(/^@[^/]+\//, '') || 'app',
      pkgVersion,
    }
  } catch {
    return { pkgName: 'app', pkgVersion: '0.0.0' }
  }
}

function validateDispatchTarget(
  name: string,
  tag: string,
  repo: string,
  tap: string | undefined,
): void {
  if (!FORMULA_NAME_RE.test(name)) {
    throw new Error(
      `--name must match ${FORMULA_NAME_RE.source}, got "${name}"`,
    )
  }
  if (!TAG_SEMVER_RE.test(tag)) {
    throw new Error(`--tag must look like vX.Y.Z, got "${tag}"`)
  }
  if (!GITHUB_REPO_RE.test(repo)) {
    throw new Error(
      `--release-repo must be in owner/repo format, got "${repo}"`,
    )
  }
  if (tap !== undefined && !GITHUB_REPO_RE.test(tap)) {
    throw new Error(`--tap must be in owner/repo format, got "${tap}"`)
  }
}

function buildDispatchGhArgs(params: {
  workflow: string
  repo: string
  ref: string
  tag: string
  name: string
  mode: 'pr' | 'push'
  dryRun: boolean
  tap?: string | undefined
}): string[] {
  const args = [
    'workflow',
    'run',
    params.workflow,
    '--repo',
    params.repo,
    '--ref',
    params.ref,
    '-f',
    `tag=${params.tag}`,
    '-f',
    `name=${params.name}`,
    '-f',
    `mode=${params.mode}`,
    '-f',
    `dry_run=${String(params.dryRun)}`,
  ]
  if (params.tap) {
    args.push('-f', `tap=${params.tap}`)
  }
  return args
}

export function parseDispatchMode(rawMode: string | undefined): 'pr' | 'push' {
  if (rawMode === undefined || rawMode === 'pr') {
    return 'pr'
  }
  if (rawMode === 'push') {
    return 'push'
  }
  throw new Error(`--mode must be "pr" or "push", got "${rawMode}"`)
}

function resolveWorkflowDryRun(
  options: DispatchPublishBrewOptions,
  dryRun: boolean,
): boolean {
  return options.workflowDryRun ?? (dryRun || !options.tap)
}

export function dispatchPublishBrew(
  options: DispatchPublishBrewOptions = {},
  deps: DispatchPublishBrewDeps = {},
): DispatchPublishBrewResult {
  const root = options.root ?? process.cwd()
  const readText = deps.readText ?? (p => readFileSync(p, 'utf8'))
  const run =
    deps.run ??
    ((cmd, cmdArgs, cwd) =>
      execFileSync(cmd, [...cmdArgs], { cwd, encoding: 'utf8', stdio: 'pipe' }))
  const defaults = readDispatchDefaults(root, readText)
  const name = options.name || defaults.pkgName
  const tag = options.tag || `v${defaults.pkgVersion}`
  const repo = options.releaseRepo || resolveDefaultRepo(root) || 'owner/repo'
  const ref = options.ref || 'main'
  const mode = parseDispatchMode(options.mode)
  const dryRun = options.dryRun === true
  const workflowDryRun = resolveWorkflowDryRun(options, dryRun)
  const workflow = 'publish-brew.yml'

  validateDispatchTarget(name, tag, repo, options.tap)
  const ghArgs = buildDispatchGhArgs({
    workflow,
    repo,
    ref,
    tag,
    name,
    mode,
    dryRun: workflowDryRun,
    tap: options.tap,
  })
  if (!dryRun) {
    run('gh', ghArgs, root)
  }
  const result: DispatchPublishBrewResult = {
    ok: true,
    verdict: dryRun ? 'dry-run' : 'dispatched',
    dryRun,
    workflowDryRun,
    workflow,
    repo,
    ref,
    name,
    tag,
    mode,
    plannedCommand: ['gh', ...ghArgs],
  }
  return options.tap ? { ...result, tap: options.tap } : result
}

export function writeDispatchResult(
  result: DispatchPublishBrewResult,
  json: boolean,
): void {
  if (json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return
  }
  const message = result.dryRun
    ? `Dry-run publish-brew plan for ${result.name} ${result.tag}: ${result.plannedCommand.join(' ')}\n`
    : `Dispatched ${result.workflow} for ${result.name} ${result.tag} on ${result.repo}@${result.ref} (dry_run=${String(result.workflowDryRun)}).\n`
  process.stdout.write(message)
}
