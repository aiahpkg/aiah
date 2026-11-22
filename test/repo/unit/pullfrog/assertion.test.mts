import { expect, it } from 'vitest'

import {
  assertionWitness,
  parse,
  safeExpression,
} from '../../../../scripts/pullfrog/review/assertion.mts'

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

it('accepts only supported expression forms', () => {
  const names = new Set(['value'])
  for (const expression of [
    'value.length',
    'Boolean(value)',
    '!value',
    '-value',
    'value && false',
    'value || true',
    'value ?? null',
  ]) {
    const node = parse(expression, 'case.mjs')?.body[0]
    expect(node?.type).toBe('ExpressionStatement')
    if (node?.type === 'ExpressionStatement') {
      expect(
        safeExpression(
          node.expression as unknown as Parameters<typeof safeExpression>[0],
          names,
        ),
      ).toBe(true)
    }
  }
  for (const expression of [
    'value?.length',
    "value['length']",
    'value.name',
    'value.trim()',
    'Boolean(value, false)',
    'Boolean?.(value)',
    '+value',
    'value + 1',
    'unknown',
    '[value]',
  ]) {
    const node = parse(expression, 'case.mjs')?.body[0]
    expect(node?.type).toBe('ExpressionStatement')
    if (node?.type === 'ExpressionStatement') {
      expect(
        safeExpression(
          node.expression as unknown as Parameters<typeof safeExpression>[0],
          names,
        ),
      ).toBe(false)
    }
  }
  expect(safeExpression(undefined, names)).toBe(false)
  expect(parse('export function {', 'invalid.mjs')).toBeUndefined()
})

it('rejects ambiguous source, imports and assertion call shapes before replay', () => {
  const cases = [
    [source.replace('export function', 'export async function'), test],
    [source.replace('value > 3', 'value + 3'), test],
    [source, test + '\nconsole.log("extra")'],
    [source, test.replace('node:test', './untrusted-test.mts')],
    [source, test.replace("'node:test'", "'node:test' with { type: 'json' }")],
    [source, test.replace("test('classifies'", 'test(42')],
    [source, test.replace('() =>', '(context) =>')],
    [source, test.replace('classify(4)', 'classify()')],
  ] as const
  for (const [implementation, suite] of cases) {
    expect(
      assertionWitness(
        'src/classify.mts',
        'test/repo/classify.test.mts',
        implementation,
        suite,
      ),
    ).toBeUndefined()
  }
})
