import { existsSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { spawnSync } from 'node:child_process'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run the adjacent Vowen CLI against Aiah (plan, inline, and sync repository commands).',
  help: 'Usage: node scripts/vowen.mts <plan|inline ...> [flags]\n  pnpm run vowen:plan\n  pnpm run vowen:sync',
  category: 'vowen',
  tags: ['vowen', 'sync', 'plan', 'commands', 'inline'],
  npmScript: 'vowen:plan',
  passthroughArgs: true,
}

function main(): number {
  const vowenCjs = path.resolve(REPO_ROOT, '../vowen/dist/bin/vowen.cjs')
  const vowenCli = existsSync(vowenCjs)
    ? vowenCjs
    : path.resolve(REPO_ROOT, '../vowen/dist/bin/vowen.mts')
  const args = process.argv.slice(2)
  const result = spawnSync(process.execPath, [vowenCli, ...args], {
    cwd: REPO_ROOT,
    stdio: 'inherit',
  })
  if (result.error) {
    process.stderr.write(
      `Cannot run adjacent Vowen CLI at ${vowenCli}: ${result.error.message}\n`,
    )
    return 1
  }
  return result.status ?? 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
