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
import { REPO_ROOT } from './paths/root.mts'

export interface VowenDiffReport {
  readonly ok: boolean
  readonly verdict: 'in-sync' | 'drifted' | 'unavailable' | 'dry-run'
  readonly dryRun: boolean
  readonly vowenRoot: string
  readonly vowenAvailable: boolean
  readonly checkedFiles: number
  readonly comparedFiles: number
  readonly driftedFiles: readonly string[]
  readonly missingUpstreamFiles: readonly string[]
  readonly planSummary?: string | undefined
  readonly errors: readonly string[]
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run the adjacent Vowen CLI against Aiah (plan, diff, inline, and sync repository commands).',
  help: [
    'Usage: node scripts/vowen.mts <plan|diff|inline ...> [--dry-run] [--json] [flags]',
    '  pnpm run vowen:plan [--json]',
    '  pnpm run vowen:diff [--dry-run] [--json]',
    '  pnpm run vowen:sync [--dry-run] [--json]',
  ].join('\n'),
  category: 'vowen',
  tags: ['vowen', 'sync', 'plan', 'diff', 'drift', 'commands', 'inline'],
  npmScript: 'vowen:plan',
  json: 'native',
  passthroughArgs: true,
  mutates: false,
}

function resolveVowenCliForRoot(vowenRoot: string): string {
  const vowenCjs = path.join(vowenRoot, 'dist/bin/vowen.cjs')
  return existsSync(vowenCjs)
    ? vowenCjs
    : path.join(vowenRoot, 'dist/bin/vowen.mts')
}

export function resolveVowenPaths(root = REPO_ROOT): {
  vowenRoot: string
  vowenCli: string
} {
  const vowenRoot = path.resolve(root, '../vowen')
  return { vowenRoot, vowenCli: resolveVowenCliForRoot(vowenRoot) }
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

function findUpstreamVowenFile(
  vowenRoot: string,
  relUnderVowen: string,
): string | undefined {
  const candidates = [
    path.join(vowenRoot, relUnderVowen),
    path.join(vowenRoot, 'templates', relUnderVowen),
    path.join(vowenRoot, 'src', relUnderVowen),
  ]
  return candidates.find(candidate => existsSync(candidate))
}

function compareLocalVowenFiles(
  root: string,
  vowenRoot: string,
  localFiles: readonly string[],
): {
  comparedFiles: number
  driftedFiles: string[]
  missingUpstreamFiles: string[]
} {
  let comparedFiles = 0
  const driftedFiles: string[] = []
  const missingUpstreamFiles: string[] = []
  for (const rel of localFiles) {
    const subPath = rel.slice('.vowen/'.length)
    const upstream = findUpstreamVowenFile(vowenRoot, subPath)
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

function readOptionalVowenPlan(
  vowenCli: string,
  root: string,
): string | undefined {
  if (!existsSync(vowenCli)) {
    return undefined
  }
  const planRes = spawnSync(process.execPath, [vowenCli, 'plan'], {
    cwd: root,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 30_000,
  })
  const out = (planRes.stdout ?? '').trim()
  return out ? out.split('\n').slice(0, 20).join('\n') : undefined
}

export function runVowenDiff(
  options: {
    readonly root?: string | undefined
    readonly vowenRoot?: string | undefined
    readonly dryRun?: boolean | undefined
  } = {},
): VowenDiffReport {
  const root = options.root ?? REPO_ROOT
  const resolved = resolveVowenPaths(root)
  const vowenRoot = options.vowenRoot ?? resolved.vowenRoot
  const vowenCli = resolveVowenCliForRoot(vowenRoot)
  const vowenAvailable = isReadableDirectory(vowenRoot)
  const localFiles = globSync('.vowen/scripts/**/*.mts', { cwd: root })
    .map(f => f.replaceAll('\\', '/'))
    .toSorted()

  if (options.dryRun || !vowenAvailable) {
    return {
      ok: true,
      verdict: options.dryRun ? 'dry-run' : 'unavailable',
      dryRun: Boolean(options.dryRun),
      vowenRoot,
      vowenAvailable,
      checkedFiles: localFiles.length,
      comparedFiles: 0,
      driftedFiles: [],
      missingUpstreamFiles: [],
      errors: [],
    }
  }

  const { comparedFiles, driftedFiles, missingUpstreamFiles } =
    compareLocalVowenFiles(root, vowenRoot, localFiles)
  const planSummary = readOptionalVowenPlan(vowenCli, root)

  if (localFiles.length > 0 && comparedFiles === 0) {
    return {
      ok: true,
      verdict: 'unavailable',
      dryRun: false,
      vowenRoot,
      vowenAvailable: false,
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
    vowenRoot,
    vowenAvailable: true,
    checkedFiles: localFiles.length,
    comparedFiles,
    driftedFiles,
    missingUpstreamFiles,
    ...(planSummary ? { planSummary } : {}),
    errors: driftedFiles.map(
      file => `${file} differs from adjacent Vowen checkout at ${vowenRoot}.`,
    ),
  }
}

function emitSpawnOutcome(
  exitCode: number,
  subcommand: string,
  vowenCli: string,
  stdout: string,
  stderr: string,
): void {
  const errors =
    exitCode === 0
      ? []
      : (stderr || stdout || `Vowen exited with status ${exitCode}`)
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
        vowenCli,
        output: stdout,
        errors,
      },
      null,
      2,
    )}\n`,
  )
}

function handleDiffMode(dryRun: boolean, json: boolean): number {
  const report = runVowenDiff({ dryRun })
  if (json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }
  process.stdout.write(
    `vowen:diff ${report.verdict} (checked=${report.checkedFiles}, drifted=${report.driftedFiles.length}, available=${report.vowenAvailable})\n`,
  )
  for (const file of report.driftedFiles) {
    process.stderr.write(`  - drifted: ${file}\n`)
  }
  return report.ok ? 0 : 1
}

function main(): number {
  const { vowenCli } = resolveVowenPaths(REPO_ROOT)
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

  const plannedCommand = [process.execPath, vowenCli, ...forwardedArgs]

  if (dryRun) {
    const payload = {
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
      subcommand,
      vowenCli,
      vowenAvailable: existsSync(vowenCli),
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

  if (!existsSync(vowenCli)) {
    const message = `Adjacent Vowen CLI not found at ${vowenCli}.`
    if (json) {
      emitSpawnOutcome(1, subcommand, vowenCli, '', message)
    } else {
      process.stderr.write(`${message}\n`)
    }
    return 1
  }

  const result = spawnSync(process.execPath, [vowenCli, ...forwardedArgs], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    stdio: json ? ['ignore', 'pipe', 'pipe'] : 'inherit',
  })
  if (result.error) {
    const message = `Cannot run adjacent Vowen CLI at ${vowenCli}: ${result.error.message}`
    if (json) {
      emitSpawnOutcome(1, subcommand, vowenCli, '', message)
    } else {
      process.stderr.write(`${message}\n`)
    }
    return 1
  }
  const exitCode = result.status ?? 1
  if (json) {
    emitSpawnOutcome(
      exitCode,
      subcommand,
      vowenCli,
      (result.stdout ?? '').trim(),
      (result.stderr ?? '').trim(),
    )
  }
  return exitCode
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
