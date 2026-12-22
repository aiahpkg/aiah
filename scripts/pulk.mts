import { spawnSync } from 'node:child_process'
import {
  accessSync,
  constants,
  existsSync,
  globSync,
  readFileSync,
} from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { syncSnippetsLock } from './check/codify/snippets-lock-sync.mts'
import { REPO_ROOT } from './paths/root.mts'

export interface PulkDiffReport {
  readonly ok: boolean
  readonly verdict: 'in-sync' | 'drifted' | 'unavailable' | 'dry-run'
  readonly dryRun: boolean
  readonly pulkRoot: string
  readonly pulkAvailable: boolean
  readonly checkedFiles: number
  readonly comparedFiles: number
  readonly driftedFiles: readonly string[]
  readonly missingUpstreamFiles: readonly string[]
  readonly planSummary?: string | undefined
  readonly errors: readonly string[]
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run the adjacent Pulk CLI against Aiah (plan, diff, inline, and sync repository commands).',
  help: [
    'Usage: node scripts/pulk.mts <plan|diff|inline ...> [--dry-run] [--json] [flags]',
    '  pnpm run pulk:plan [--json]',
    '  pnpm run pulk:diff [--dry-run] [--json]',
    '  pnpm run pulk:sync [--dry-run] [--json]',
  ].join('\n'),
  category: 'pulk',
  tags: ['pulk', 'sync', 'plan', 'diff', 'drift', 'commands', 'inline'],
  npmScript: 'pulk:plan',
  json: 'native',
  passthroughArgs: true,
  mutates: false,
}

function resolvePulkCliForRoot(pulkRoot: string): string {
  const pulkCjs = path.join(pulkRoot, 'dist/bin/pulk.cjs')
  return existsSync(pulkCjs)
    ? pulkCjs
    : path.join(pulkRoot, 'dist/bin/pulk.mts')
}

export function resolvePulkPaths(root = REPO_ROOT): {
  pulkRoot: string
  pulkCli: string
} {
  const pulkRoot = path.resolve(root, '../pulk')
  return { pulkRoot, pulkCli: resolvePulkCliForRoot(pulkRoot) }
}

function isReadableDirectory(dirPath: string): boolean {
  if (!existsSync(dirPath)) {
    return false
  }
  try {
    accessSync(dirPath, constants.R_OK)
    return true
  } catch {
    return false
  }
}

function isSafeRelativePath(pulkRoot: string, relPath: string): boolean {
  const rootAbs = path.resolve(pulkRoot)
  const targetAbs = path.resolve(rootAbs, relPath)
  const rel = path.relative(rootAbs, targetAbs)
  return (
    rel.length > 0 &&
    !path.isAbsolute(rel) &&
    rel !== '..' &&
    !rel.startsWith('../') &&
    !rel.startsWith('..\\')
  )
}

function addManifestEntryFiles(
  pulkRoot: string,
  files: unknown,
  destToSrc: Map<string, string>,
): void {
  if (!files || typeof files !== 'object' || Array.isArray(files)) {
    return
  }
  for (const [srcRel, destRel] of Object.entries(
    files as Record<string, unknown>,
  )) {
    if (typeof destRel !== 'string' || !srcRel || !destRel) {
      continue
    }
    const normalizedSrc = srcRel.replaceAll('\\', '/')
    if (isSafeRelativePath(pulkRoot, normalizedSrc)) {
      destToSrc.set(destRel.replaceAll('\\', '/'), normalizedSrc)
    }
  }
}

function loadPulkCatalogMap(pulkRoot: string): Map<string, string> {
  const destToSrc = new Map<string, string>()
  const manifestCandidates = [
    path.join(pulkRoot, 'src/pulk/catalog/manifest.json'),
    path.join(pulkRoot, 'dist/src/pulk/catalog/manifest.json'),
  ]
  for (const manifestPath of manifestCandidates) {
    if (!existsSync(manifestPath)) {
      continue
    }
    try {
      const parsed = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
        entries?: unknown
      }
      if (
        !parsed ||
        typeof parsed !== 'object' ||
        !Array.isArray(parsed.entries)
      ) {
        continue
      }
      for (const entry of parsed.entries) {
        if (entry && typeof entry === 'object') {
          addManifestEntryFiles(
            pulkRoot,
            (entry as { files?: unknown }).files,
            destToSrc,
          )
        }
      }
      return destToSrc
    } catch {
      destToSrc.clear()
    }
  }
  return destToSrc
}

function packageFallbackCandidates(
  pulkRoot: string,
  localRel: string,
): string[] {
  const candidates: string[] = []
  if (localRel.startsWith('.pulk/scripts/repository/')) {
    candidates.push(
      path.join(
        pulkRoot,
        'packages/check/repo',
        localRel.slice('.pulk/scripts/repository/'.length),
      ),
    )
  } else if (localRel.startsWith('.pulk/scripts/coverage/')) {
    candidates.push(
      path.join(
        pulkRoot,
        'packages/check/coverage',
        localRel.slice('.pulk/scripts/coverage/'.length),
      ),
    )
  } else if (localRel.startsWith('.pulk/scripts/code-is-law/')) {
    candidates.push(
      path.join(
        pulkRoot,
        'packages/check/codify',
        localRel.slice('.pulk/scripts/code-is-law/'.length),
      ),
    )
  } else if (localRel.startsWith('.pulk/scripts/publish/')) {
    const rest = localRel.slice('.pulk/scripts/publish/'.length)
    candidates.push(
      path.join(pulkRoot, 'packages/ship/scripts', `publish-${rest}`),
      path.join(pulkRoot, 'packages/ship/scripts', rest),
    )
  } else if (localRel.startsWith('.pulk/scripts/release/')) {
    const rest = localRel.slice('.pulk/scripts/release/'.length)
    candidates.push(
      path.join(pulkRoot, 'packages/ship/scripts', `release-${rest}`),
      path.join(pulkRoot, 'packages/ship/scripts', rest),
    )
  }
  return candidates
}

export function findUpstreamPulkFile(
  pulkRoot: string,
  localRel: string,
  catalogMap?: ReadonlyMap<string, string>,
): string | undefined {
  const normalizedRel = localRel.replaceAll('\\', '/')
  const subPath = normalizedRel.startsWith('.pulk/')
    ? normalizedRel.slice('.pulk/'.length)
    : normalizedRel
  const mappedSrc = catalogMap?.get(normalizedRel)
  const safeMapped =
    mappedSrc && isSafeRelativePath(pulkRoot, mappedSrc)
      ? [path.join(pulkRoot, mappedSrc)]
      : []
  const candidates = [
    ...safeMapped,
    ...packageFallbackCandidates(pulkRoot, normalizedRel),
    path.join(pulkRoot, normalizedRel),
    path.join(pulkRoot, subPath),
    path.join(pulkRoot, 'templates', subPath),
    path.join(pulkRoot, 'src', subPath),
  ]
  return candidates.find(candidate => existsSync(candidate))
}

function compareLocalPulkFiles(
  root: string,
  pulkRoot: string,
  localFiles: readonly string[],
): {
  comparedFiles: number
  driftedFiles: string[]
  missingUpstreamFiles: string[]
} {
  let comparedFiles = 0
  const driftedFiles: string[] = []
  const missingUpstreamFiles: string[] = []
  const catalogMap = loadPulkCatalogMap(pulkRoot)
  for (const rel of localFiles) {
    const upstream = findUpstreamPulkFile(pulkRoot, rel, catalogMap)
    if (!upstream) {
      missingUpstreamFiles.push(rel)
      continue
    }
    comparedFiles += 1
    if (
      readFileSync(path.join(root, rel), 'utf8') !==
      readFileSync(upstream, 'utf8')
    ) {
      driftedFiles.push(rel)
    }
  }
  return { comparedFiles, driftedFiles, missingUpstreamFiles }
}

function readOptionalPulkPlan(
  pulkCli: string,
  root: string,
): string | undefined {
  if (!existsSync(pulkCli)) {
    return undefined
  }
  const planRes = spawnSync(process.execPath, [pulkCli, 'plan'], {
    cwd: root,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 30_000,
  })
  const out = (planRes.stdout ?? '').trim()
  return out ? out.split('\n').slice(0, 20).join('\n') : undefined
}

export function runPulkDiff(
  options: {
    readonly root?: string | undefined
    readonly pulkRoot?: string | undefined
    readonly dryRun?: boolean | undefined
  } = {},
): PulkDiffReport {
  const root = options.root ?? REPO_ROOT
  const resolved = resolvePulkPaths(root)
  const pulkRoot = options.pulkRoot ?? resolved.pulkRoot
  const pulkCli = resolvePulkCliForRoot(pulkRoot)
  const pulkAvailable = isReadableDirectory(pulkRoot)
  const localFiles = globSync('.pulk/scripts/**/*.mts', { cwd: root })
    .map(f => f.replaceAll('\\', '/'))
    .toSorted()

  if (options.dryRun || !pulkAvailable) {
    return {
      ok: true,
      verdict: options.dryRun ? 'dry-run' : 'unavailable',
      dryRun: Boolean(options.dryRun),
      pulkRoot,
      pulkAvailable,
      checkedFiles: localFiles.length,
      comparedFiles: 0,
      driftedFiles: [],
      missingUpstreamFiles: [],
      errors: [],
    }
  }

  const { comparedFiles, driftedFiles, missingUpstreamFiles } =
    compareLocalPulkFiles(root, pulkRoot, localFiles)
  const planSummary = readOptionalPulkPlan(pulkCli, root)

  if (localFiles.length > 0 && comparedFiles === 0) {
    return {
      ok: true,
      verdict: 'unavailable',
      dryRun: false,
      pulkRoot,
      pulkAvailable: false,
      checkedFiles: localFiles.length,
      comparedFiles: 0,
      driftedFiles: [],
      missingUpstreamFiles,
      ...(planSummary ? { planSummary } : {}),
      errors: [],
    }
  }

  const ok = driftedFiles.length === 0
  return {
    ok,
    verdict: ok ? 'in-sync' : 'drifted',
    dryRun: false,
    pulkRoot,
    pulkAvailable: true,
    checkedFiles: localFiles.length,
    comparedFiles,
    driftedFiles,
    missingUpstreamFiles,
    ...(planSummary ? { planSummary } : {}),
    errors: driftedFiles.map(
      file => `${file} differs from adjacent Pulk checkout at ${pulkRoot}.`,
    ),
  }
}

function emitSpawnOutcome(
  exitCode: number,
  subcommand: string,
  pulkCli: string,
  stdout: string,
  stderr: string,
): void {
  const errors =
    exitCode === 0
      ? []
      : (stderr || stdout || `Pulk exited with status ${exitCode}`)
          .split('\n')
          .map(l => l.trim())
          .filter(Boolean)
          .slice(0, 20)
  process.stdout.write(
    `${JSON.stringify(
      {
        ok: exitCode === 0,
        verdict: exitCode === 0 ? 'pass' : 'fail',
        dryRun: false,
        exitCode,
        subcommand,
        pulkCli,
        output: stdout,
        errors,
      },
      null,
      2,
    )}\n`,
  )
}

function handleDiffMode(dryRun: boolean, json: boolean): number {
  const report = runPulkDiff({ dryRun })
  if (json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }
  process.stdout.write(
    `pulk:diff ${report.verdict} (checked=${report.checkedFiles}, drifted=${report.driftedFiles.length}, available=${report.pulkAvailable})\n`,
  )
  for (const file of report.driftedFiles) {
    process.stderr.write(`  - drifted: ${file}\n`)
  }
  return report.ok ? 0 : 1
}

function syncSnippetsLockAfterApply(
  exitCode: number,
  subcommand: string,
  forwardedArgs: readonly string[],
): void {
  if (
    exitCode === 0 &&
    subcommand === 'inline' &&
    forwardedArgs.includes('--apply')
  ) {
    syncSnippetsLock(REPO_ROOT, false)
  }
}

function main(): number {
  const { pulkCli } = resolvePulkPaths(REPO_ROOT)
  const normalized = process.argv.slice(2).filter(arg => arg !== '--')
  const dryRun = normalized.includes('--dry-run')
  const json = normalized.includes('--json')
  const forwardedArgs = normalized.filter(
    arg => arg !== '--dry-run' && arg !== '--json',
  )
  const subcommand = forwardedArgs[0] ?? 'plan'

  if (subcommand === 'diff') {
    return handleDiffMode(dryRun, json)
  }

  const plannedCommand = [process.execPath, pulkCli, ...forwardedArgs]

  if (dryRun) {
    const payload = {
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
      subcommand,
      pulkCli,
      pulkAvailable: existsSync(pulkCli),
      plannedCommand,
      errors: [],
    }
    process.stdout.write(
      json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would run: ${plannedCommand.join(' ')}\n`,
    )
    return 0
  }

  if (!existsSync(pulkCli)) {
    const message = `Adjacent Pulk CLI not found at ${pulkCli}.`
    if (json) {
      emitSpawnOutcome(1, subcommand, pulkCli, '', message)
    } else {
      process.stderr.write(`${message}\n`)
    }
    return 1
  }

  const result = spawnSync(process.execPath, [pulkCli, ...forwardedArgs], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    stdio: json ? ['ignore', 'pipe', 'pipe'] : 'inherit',
  })
  if (result.error) {
    const message = `Cannot run adjacent Pulk CLI at ${pulkCli}: ${result.error.message}`
    if (json) {
      emitSpawnOutcome(1, subcommand, pulkCli, '', message)
    } else {
      process.stderr.write(`${message}\n`)
    }
    return 1
  }
  const exitCode = result.status ?? 1
  syncSnippetsLockAfterApply(exitCode, subcommand, forwardedArgs)
  if (json) {
    emitSpawnOutcome(
      exitCode,
      subcommand,
      pulkCli,
      (result.stdout ?? '').trim(),
      (result.stderr ?? '').trim(),
    )
  }
  return exitCode
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
