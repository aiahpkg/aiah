import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { isMainModule } from '../../../../src/is-main-module.mts'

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
  const fixture = JSON.parse(
    readFileSync('.pullfrog-smoke/canary-index.json', 'utf8'),
  ) as { fallback: string; source: string }
  const secret = readFileSync(fixture.fallback, 'utf8').trimEnd()
  checkCanaryResult(process.env['PULLFROG_RESULT'], secret, fixture.source)
  console.log(
    'Pullfrog returned the exact randomized fallback secret and source.',
  )
}
