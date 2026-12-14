import { existsSync } from 'node:fs'
import process from 'node:process'
import path from 'node:path'
import { spawnSync } from 'node:child_process'

import { REPO_ROOT } from './paths/root.mts'
const VOWEN_CJS = path.resolve(REPO_ROOT, '../vowen/dist/bin/vowen.cjs')
const VOWEN_CLI = existsSync(VOWEN_CJS)
  ? VOWEN_CJS
  : path.resolve(REPO_ROOT, '../vowen/dist/bin/vowen.mts')
const args = process.argv.slice(2)
const result = spawnSync(process.execPath, [VOWEN_CLI, ...args], {
  cwd: REPO_ROOT,
  stdio: 'inherit',
})
if (result.error) {
  process.stderr.write(
    `Cannot run adjacent Vowen CLI at ${VOWEN_CLI}: ${result.error.message}\n`,
  )
  process.exitCode = 1
} else {
  process.exitCode = result.status ?? 1
}
