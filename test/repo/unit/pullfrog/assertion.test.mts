import { expect, it } from 'vitest'

import {
  callerPassthrough,
  assertionWitness,
  assertionWitnesses,
  child,
  children,
  parse as parseModule,
  passthroughTestSource,
  parse,
  returnFlow,
  safeExpression,
  singleAssertionWitness,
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

it('exposes the single-test parser used by the bounded suite parser', () => {
  expect(
    singleAssertionWitness(
      'src/classify.mts',
      'test/repo/classify.test.mts',
      source,
      test,
    ),
  ).toMatchObject({ name: 'classify', input: { value: 4 }, expected: 'large' })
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

it('accepts bounded multi-test files only when every top-level test is a pure literal assertion', () => {
  const suite =
    test +
    `\ntest('classifies another value', () => { assert.equal(classify(1), 'small') })`
  expect(
    assertionWitnesses(
      'src/classify.mts',
      'test/repo/classify.test.mts',
      source,
      suite,
    ),
  ).toHaveLength(2)
  expect(
    assertionWitnesses(
      'src/classify.mts',
      'test/repo/classify.test.mts',
      source,
      suite + '\nglobalThis.changed = true',
    ),
  ).toEqual([])
  expect(
    assertionWitnesses(
      'src/classify.mts',
      'test/repo/classify.test.mts',
      source,
      suite.replace(
        "assert.equal(classify(1), 'small')",
        "globalThis.changed = true; assert.equal(classify(1), 'small')",
      ),
    ),
  ).toEqual([])
})

it('exports and tests the guarded-return and one-hop caller recognizers', () => {
  const guardedSource = `export function classify(value) {
  if (value < 0) return 'small';
  return value > 3 ? 'large' : 'small';
}`
  const program = parseModule(guardedSource, 'classify.mjs')!
  const exported = program.body[0] as unknown as Parameters<typeof child>[0]
  const fn = child(exported, 'declaration')!
  const body = child(fn, 'body')!
  const statements = children(body!, 'body')!
  expect(returnFlow(guardedSource, statements, new Set(['value']))).toBe(
    "(value < 0) ? ('small') : (value > 3 ? 'large' : 'small')",
  )
  expect(
    returnFlow(
      source,
      [
        ...statements,
        parseModule('console.log(value)', 'side-effect.mjs')!
          .body[0] as unknown as Parameters<typeof child>[0],
      ],
      new Set(['value']),
    ),
  ).toBeUndefined()

  const caller = `import { classify as run } from './classify.mjs'
export function publicClassify(value) { return run(value) }`
  expect(callerPassthrough('public.mjs', 'classify.mjs', caller)).toEqual({
    callerName: 'publicClassify',
    targetName: 'classify',
  })
  expect(
    callerPassthrough(
      'public.mjs',
      'classify.mjs',
      caller.replace(
        'return run(value)',
        'console.log(value); return run(value)',
      ),
    ),
  ).toBeUndefined()
  const testSource = `import { test } from 'node:test'
import assert from 'node:assert/strict'
import { publicClassify as check } from '../public.mjs'
test('classifies', () => { assert.equal(check(4), 'large') })`
  expect(
    passthroughTestSource(
      'public.mjs',
      'classify.mjs',
      'publicClassify',
      'classify',
      'test/classify.test.mjs',
      testSource,
    ),
  ).toContain('import { classify as check } from "../classify.mjs"')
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
