// Validate that Pullfrog returned the value it had to read from the smoke fixture.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Validate Pullfrog structured task output against the smoke fixture.',
  help: 'Usage: node scripts/pullfrog/check/task-result.mts',
  category: 'pullfrog',
  tags: ['pullfrog', 'task', 'result', 'smoke', 'check'],
  mutates: false,
}
import { FIXTURE_PATH } from '../smoke/fixture.mts'

export function checkTaskResult(
  result: string | undefined,
  fixtureText: string,
): void {
  assert(
    result?.trim(),
    'Pullfrog did not produce its required structured output.',
  )
  let output: unknown
  let fixture: unknown
  try {
    output = JSON.parse(result!)
    fixture = JSON.parse(fixtureText)
  } catch {
    throw new Error('Pullfrog output or smoke fixture was not valid JSON.')
  }
  assert(
    output !== null && typeof output === 'object' && !Array.isArray(output),
    'Pullfrog output must be a JSON object.',
  )
  assert(
    fixture !== null && typeof fixture === 'object' && !Array.isArray(fixture),
    'Smoke fixture must be a JSON object.',
  )
  const actual = output as Record<string, unknown>
  const expected = fixture as Record<string, unknown>
  assert.deepStrictEqual(
    Object.keys(actual).toSorted(),
    ['answer', 'source'],
    'Pullfrog output must contain only the required answer and source fields.',
  )
  assert(
    typeof expected.answer === 'string' && expected.answer.length > 0,
    'Smoke fixture answer must be a nonempty string.',
  )
  assert.strictEqual(
    actual.answer,
    expected.answer,
    'Pullfrog did not return the value read from the fixture.',
  )
  assert.strictEqual(
    actual.source,
    FIXTURE_PATH,
    'Pullfrog returned the wrong fixture source.',
  )
  assert.strictEqual(
    expected.source,
    actual.source,
    'Smoke fixture source did not match the result.',
  )
}

export function main(env = process.env, cwd = process.cwd()): void {
  checkTaskResult(
    env.PULLFROG_RESULT,
    readFileSync(join(cwd, FIXTURE_PATH), 'utf8'),
  )
  console.log(
    'Pullfrog returned the schema-checked value read from the smoke fixture.',
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(() => main(), SCRIPT_META)
}
