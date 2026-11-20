import process from 'node:process'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const REPO_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../..',
)
const VOWEN_CLI = path.resolve(REPO_ROOT, '../vowen/dist/bin/vowen.mjs')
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
