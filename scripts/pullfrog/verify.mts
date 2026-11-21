// Check that the local Aiah backend actually finished a Pullfrog request.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const { RUNNER_TEMP } = process.env
assert(
  RUNNER_TEMP,
  'Set RUNNER_TEMP to the directory containing aiah-serve.log',
)
const log = readFileSync(join(RUNNER_TEMP, 'aiah-serve.log'), 'utf8')
assert.match(
  log,
  /^POST \/v1\/chat\/completions model=llama-server .*\n(?:[\s\S]*?\n)?  -> finish_reason=\S+/m,
)
