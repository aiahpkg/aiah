import { execFileSync, spawnSync } from 'node:child_process'
import { appendFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

const DEP_FILES = [
  'package.json',
  'pnpm-workspace.yaml',
  'pnpm-lock.yaml',
] as const

export function detectDependencyChanges(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): boolean {
  const res = spawnSync('git', ['diff', '--quiet', '--', ...DEP_FILES], {
    cwd: root,
    stdio: 'ignore',
  })
  const hasChanges = res.status !== 0
  if (env.GITHUB_OUTPUT) {
    appendFileSync(env.GITHUB_OUTPUT, `changes=${hasChanges}\n`)
  }
  return hasChanges
}

export function checkCandidateDependencyUpdates(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): string {
  execFileSync('pnpm', ['install', '--no-frozen-lockfile'], {
    cwd: root,
    env,
    stdio: 'inherit',
  })
  execFileSync('pnpm', ['install', '--frozen-lockfile'], {
    cwd: root,
    env,
    stdio: 'inherit',
  })
  execFileSync('pnpm', ['run', 'check'], { cwd: root, env, stdio: 'inherit' })
  execFileSync(process.execPath, ['scripts/check/snapshot-files.mts'], {
    cwd: root,
    env,
    stdio: 'inherit',
  })
  execFileSync('pnpm', ['run', 'fuzz'], { cwd: root, env, stdio: 'inherit' })
  const diff = execFileSync('git', ['diff', '--binary', '--', ...DEP_FILES], {
    cwd: root,
    env,
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
  })
  if (diff.length === 0) {
    throw new Error('dependency-updates.patch is empty after candidate update.')
  }
  const patchPath = path.join(root, 'dependency-updates.patch')
  writeFileSync(patchPath, diff, 'utf8')
  return patchPath
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI workflow helper for automation-review.yml: detect dependency diffs and verify candidate dependency updates.',
  help: 'Usage: node scripts/ci/automation-review.mts <detect-changes|check-updates> [--dry-run] [--json]',
  category: 'check',
  tags: ['ci', 'automation', 'dependencies', 'patch', 'review'],
  json: 'native',
  mutates: true,
}

function main(): number {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const dryRun = args.includes('--dry-run')
  const json = args.includes('--json')
  const sub = args.find(arg => !arg.startsWith('-')) ?? 'detect-changes'
  if (dryRun) {
    const payload = { ok: true, dryRun: true, subcommand: sub }
    process.stdout.write(
      json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would run automation-review subcommand: ${sub}\n`,
    )
    return 0
  }
  if (sub === 'detect-changes') {
    detectDependencyChanges()
    return 0
  }
  if (sub === 'check-updates') {
    checkCandidateDependencyUpdates()
    return 0
  }
  throw new Error(
    `Unknown automation-review subcommand "${sub}". Expected detect-changes or check-updates.`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
