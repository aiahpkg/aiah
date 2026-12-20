import process from 'node:process'

import { spawn } from '@socketsecurity/lib/process/spawn/child'

import { handleDryRunFlag, isMainModule, runMain } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'
import { SERVER_SUBMODULE } from './paths/llama-cpp.mts'

export async function clonePartialSubmodule(
  submodulePath: string,
): Promise<void> {
  if (submodulePath !== SERVER_SUBMODULE) {
    throw new Error(`Only ${SERVER_SUBMODULE} is configured for checkout.`)
  }
  await spawn(
    'git',
    ['submodule', 'update', '--init', '--depth', '1', SERVER_SUBMODULE],
    { cwd: REPO_ROOT, stdio: 'inherit' },
  )
  await spawn(
    'git',
    [
      '-C',
      SERVER_SUBMODULE,
      'sparse-checkout',
      'set',
      '--cone',
      'tools/server',
    ],
    { cwd: REPO_ROOT, stdio: 'inherit' },
  )
}

async function main(): Promise<void> {
  const [command, submodulePath] = process.argv.slice(2)
  if (command !== 'clone' || !submodulePath) {
    throw new Error(
      `Usage: node scripts/submodule.mts clone ${SERVER_SUBMODULE}`,
    )
  }
  await clonePartialSubmodule(submodulePath)
}

const SCRIPT_META = {
  describe: 'Initialize the sparse upstream llama.cpp test submodule.',
  help: `Usage: node scripts/submodule.mts clone ${SERVER_SUBMODULE} [--dry-run] [--json]`,
  json: 'native' as const,
  mutates: true,
}

if (isMainModule(import.meta.url)) {
  runMain(() => {
    if (handleDryRunFlag(SCRIPT_META, { submodule: SERVER_SUBMODULE })) {
      return 0
    }
    return main()
  }, SCRIPT_META)
}
