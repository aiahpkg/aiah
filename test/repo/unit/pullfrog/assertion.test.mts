import { expect, it } from 'vitest'

import { assertionWitness } from '../../../../scripts/pullfrog/review/assertion.mts'

const source =
  'export function classify(value) { return value > 3 ? "large" : "small" }'
const test = `import { test } from 'node:test'
import assert from 'node:assert/strict'
import { classify } from '../../src/classify.mts'
test('classifies', () => { assert.equal(classify(4), 'large') })`

it('extracts a literal assertion witness from a pure exported function', () => {
  expect(
    assertionWitness(
      'src/classify.mts',
      'test/repo/classify.test.mts',
      source,
      test,
    ),
  ).toEqual({
    name: 'classify',
    input: { value: 4 },
    expected: 'large',
    expression: 'value > 3 ? "large" : "small"',
    line: 4,
  })
})

it('rejects source with extra behavior, nonliteral inputs, and inactive assertions', () => {
  expect(
    assertionWitness(
      'src/classify.ts',
      'test/repo/classify.test.mts',
      source,
      test,
    ),
  ).toBeUndefined()
  expect(
    assertionWitness(
      'src/classify.mts',
      'test/repo/classify.test.mts',
      source + '\nconsole.log(1)',
      test,
    ),
  ).toBeUndefined()
  expect(
    assertionWitness(
      'src/classify.mts',
      'test/repo/classify.test.mts',
      source,
      test.replace('classify(4)', 'classify(process.argv.length)'),
    ),
  ).toBeUndefined()
  expect(
    assertionWitness(
      'src/classify.mts',
      'test/repo/classify.test.mts',
      source,
      test.replace('assert.equal', 'assert.notEqual'),
    ),
  ).toBeUndefined()
})

it('requires exact same-directory imports and rejects type-only imports', () => {
  const sameDirectory = `import { test } from 'node:test'
import assert from 'node:assert/strict'
import { quota } from './quota.mjs'
test('quota', () => { assert.equal(quota(2), true) })`
  expect(
    assertionWitness(
      'scripts/quota.mjs',
      'scripts/quota.test.mjs',
      'export function quota(value) { return value > 1 }',
      sameDirectory,
    ),
  ).toMatchObject({ name: 'quota', input: { value: 2 }, expected: true })
  expect(
    assertionWitness(
      'scripts/quota.mts',
      'scripts/quota.test.mts',
      'export function quota(value: number): boolean { return value > 1 }',
      sameDirectory
        .replaceAll('.mjs', '.mts')
        .replace('import { test }', 'import type { test }'),
    ),
  ).toBeUndefined()
})
