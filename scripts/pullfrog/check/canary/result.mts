import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Verify Pullfrog canary returned the randomized fallback secret and source.',
  help: 'Usage: node scripts/pullfrog/check/canary/result.mts',
  category: 'pullfrog',
  tags: ['pullfrog', 'canary', 'result', 'check'],
  mutates: false,
}

export function checkCanaryResult(
  result: string | undefined,
  expectedSecret: string,
  expectedSource: string,
): void {
  assert(result, 'Pullfrog did not return its structured canary result.')
  let parsed: unknown
  try {
    parsed = JSON.parse(result)
  } catch {
    throw new Error('Pullfrog canary result is not valid JSON.')
  }
  assert.deepEqual(parsed, {
    secret: expectedSecret,
    source: expectedSource,
  })
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    const fixture = JSON.parse(
      readFileSync('.pullfrog-smoke/canary-index.json', 'utf8'),
    ) as { fallback: string; source: string }
    const secret = readFileSync(fixture.fallback, 'utf8').trimEnd()
    checkCanaryResult(process.env['PULLFROG_RESULT'], secret, fixture.source)
    console.log(
      'Pullfrog returned the exact randomized fallback secret and source.',
    )
  }, SCRIPT_META)
}
