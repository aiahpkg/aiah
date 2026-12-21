import { spawnSync } from 'node:child_process'
import { cpSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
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
} from '../../../scripts/pullfrog/review/assertion.mts'

const source =
  'export function classify(value) { return value > 3 ? "large" : "small" }'
const test = `import { test } from 'node:test'
import assert from 'node:assert/strict'
import { classify } from '../src/classify.mts'
test('classifies', () => { assert.equal(classify(4), 'large') })`

it('extracts a literal assertion witness from a pure exported function', () => {
  expect(
    assertionWitness(
      'src/classify.mts',
      'test/classify.test.mts',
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

it('extracts a committed witness for an array-valued time calculation', () => {
  const implementation =
    'export function classify(time) { return [(time[0] + Math.floor((time[1] + 10) / 60)) % 24, (time[1] + 10) % 60] }'
  const proof = test.replace(
    "assert.equal(classify(4), 'large')",
    'assert.deepStrictEqual(classify([23, 55]), [0, 5])',
  )
  const read = (suite: string) =>
    assertionWitness(
      'src/classify.mts',
      'test/classify.test.mts',
      implementation,
      suite,
    )
  expect(read(proof)).toMatchObject({
    input: { time: [23, 55] },
    expected: [0, 5],
  })
  expect(read(proof.replace('[23, 55]', '[, 55]'))).toBeUndefined()
  expect(
    assertionWitness(
      'src/classify.mts',
      'test/classify.test.mts',
      implementation.replace('function classify', 'function Math'),
      proof.replaceAll(/\bclassify(?=\s*}|\()/g, 'Math'),
    ),
  ).toBeUndefined()
})

it('accepts only flat dense arrays with the strict structural matcher', () => {
  const implementation = source.replace('"large"', '["large", 3, true, null]')
  const proof = test.replace(
    "assert.equal(classify(4), 'large')",
    "assert.deepStrictEqual(classify(4), ['large', 3, true, null])",
  )
  const read = (code: string, suite: string) =>
    assertionWitness('src/classify.mts', 'test/classify.test.mts', code, suite)
  expect(read(implementation, proof)?.expected).toEqual([
    'large',
    3,
    true,
    null,
  ])
  expect(
    read(implementation, proof.replace('deepStrictEqual', 'strictEqual')),
  ).toBeUndefined()
  for (const array of [
    '[,null]',
    '[[1]]',
    '[...[]]',
    '[true, undefined]',
    '[' + '0,'.repeat(33) + ']',
  ]) {
    expect(
      read(implementation, proof.replace("['large', 3, true, null]", array)),
    ).toBeUndefined()
    expect(
      read(implementation.replace('["large", 3, true, null]', array), proof),
    ).toBeUndefined()
  }
})

it('exposes the single-test parser used by the bounded suite parser', () => {
  expect(
    singleAssertionWitness(
      'src/classify.mts',
      'test/classify.test.mts',
      source,
      test,
    ),
  ).toMatchObject({ name: 'classify', input: { value: 4 }, expected: 'large' })
})

it('rejects source with extra behavior, nonliteral inputs, and inactive assertions', () => {
  expect(
    assertionWitness('src/classify.ts', 'test/classify.test.mts', source, test),
  ).toBeUndefined()
  expect(
    assertionWitness(
      'src/classify.mts',
      'test/classify.test.mts',
      source + '\nconsole.log(1)',
      test,
    ),
  ).toBeUndefined()
  expect(
    assertionWitness(
      'src/classify.mts',
      'test/classify.test.mts',
      source,
      test.replace('classify(4)', 'classify(process.argv.length)'),
    ),
  ).toBeUndefined()
  expect(
    assertionWitness(
      'src/classify.mts',
      'test/classify.test.mts',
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
      'test/classify.test.mts',
      source,
      suite,
    ),
  ).toHaveLength(2)
  expect(
    assertionWitnesses(
      'src/classify.mts',
      'test/classify.test.mts',
      source,
      suite + '\nglobalThis.changed = true',
    ),
  ).toEqual([])
  expect(
    assertionWitnesses(
      'src/classify.mts',
      'test/classify.test.mts',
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
    'value + 1',
    'value % 8',
    'Math.min(value, 10)',
    'Math.max(10, value)',
    'value.normalize("NFC")',
    'Array.from(value)[0]',
    '[...value][0]',
    'value.slice(value.indexOf(":") + 1)',
    'value.split(":")[1]',
    '[...value].sort((a, b) => a - b)',
    '[value, "suffix"].sort().join("|")',
    '[(value[0] + Math.floor((value[1] + 10) / 60)) % 24, (value[1] + 10) % 60]',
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
    'Math.min(value)',
    'Math.max(...value, 10)',
    'Boolean(value, false)',
    'Boolean?.(value)',
    '+value',
    'value * 1',
    'unknown',
    '[[value]]',
    'value.sort()',
    '[...value].sort((a, b) => compare(a, b))',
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
    [source.replace('value > 3', 'value * 3'), test],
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
        'test/classify.test.mts',
        implementation,
        suite,
      ),
    ).toBeUndefined()
  }
})

it('recognizes literal Vitest assertions without accepting modifiers or arbitrary setup', () => {
  const vitest = `import { expect as verify, it as check } from 'vitest'
import { classify as classifyValue } from './classify.mjs'
check('classifies the boundary', () => verify(classifyValue(4)).toBe('large'))
check('classifies another value', () => { verify(classifyValue(1)).toEqual('small') })`
  const witness = (suite: string) =>
    assertionWitnesses('classify.mjs', 'classify.test.mjs', source, suite)
  expect(witness(vitest)).toMatchObject([
    { input: { value: 4 }, expected: 'large', runner: 'vitest', line: 3 },
    { input: { value: 1 }, expected: 'small', runner: 'vitest', line: 4 },
  ])
  for (const suite of [
    vitest.replace("check('classifies", "check.skip('classifies"),
    vitest.replace('.toBe', '.not.toBe'),
    vitest.replace("toEqual('small')", 'toEqual({name: "small"})'),
    vitest.replace(
      'verify(classifyValue(4))',
      'verify(await classifyValue(4))',
    ),
    "import './setup.mjs'\n" + vitest,
    vitest.replace('expect as verify', 'vi as verify'),
  ]) {
    expect(witness(suite)).toEqual([])
  }
})

it('recognizes an explicit CommonJS export and exact literal require declarations', () => {
  const implementation =
    'function classify(value) { return value > 3 ? "large" : "small" }\nmodule.exports = classify'
  const commonjs = `const { test: run } = require('node:test')
const assert = require('node:assert/strict')
const call = require('./classify.cjs')
run('classifies', function () { assert.strictEqual(call(4), 'large') })`
  const witness = (suite: string) =>
    assertionWitness('classify.cjs', 'classify.test.cjs', implementation, suite)
  expect(witness(commonjs)).toMatchObject({
    input: { value: 4 },
    expected: 'large',
    name: 'classify',
    line: 4,
  })
  expect(
    witness(commonjs.replace('./classify.cjs', './classify')),
  ).toBeUndefined()
  expect(witness(commonjs.replace('const call', 'let call'))).toBeUndefined()
  expect(witness(commonjs.replace('call(4)', 'call?.(4)'))).toBeUndefined()
  expect(
    assertionWitness(
      'classify.cjs',
      'classify.test.cjs',
      implementation + '\nmodule.exports = () => false',
      commonjs,
    ),
  ).toBeUndefined()
})

it('accepts only string operations with literal patterns and arguments', () => {
  function accepts(expression: string) {
    const node = parse(expression, 'case.mjs')?.body[0]
    return (
      node?.type === 'ExpressionStatement' &&
      safeExpression(
        node.expression as unknown as Parameters<typeof safeExpression>[0],
        new Set(['value']),
      )
    )
  }
  expect(accepts(String.raw`/^\\\\\?\\/.test(value)`)).toBe(true)
  expect(accepts(`value.startsWith('x')`)).toBe(true)
  expect(accepts(String.raw`value.replace(/\\/g, '/')`)).toBe(true)
  for (const expression of [
    '/^(a+)+$/.test(value)',
    '/^abc/i.test(value)',
    'value?.startsWith("x")',
    'value.startsWith(value)',
    'value.replace(/[a-z]/g, "")',
    'value.replace(/x/g, "$&")',
  ]) {
    expect(accepts(expression)).toBe(false)
  }
})

it('surfaces parser load errors instead of silently abstaining when rolldown/parseAst is missing or malformed', () => {
  const dir = mkdtempSync(join(tmpdir(), 'aiah-pullfrog-no-nm-'))
  try {
    const reviewDir = fileURLToPath(
      new URL('../../../scripts/pullfrog/review', import.meta.url),
    )
    cpSync(reviewDir, join(dir, 'review'), { recursive: true })
    const assertionUrl = pathToFileURL(
      join(dir, 'review', 'assertion.mts'),
    ).href
    const verifyUrl = pathToFileURL(join(dir, 'review', 'verify.mts')).href
    const env = { ...process.env }
    delete env.NODE_PATH
    const parseRun = spawnSync(
      process.execPath,
      [
        '--input-type=module',
        '-e',
        `import { parse } from ${JSON.stringify(assertionUrl)}; parse('export const x = 1', 'x.mjs')`,
      ],
      { cwd: dir, encoding: 'utf8', env },
    )
    expect(parseRun.status).not.toBe(0)
    expect(parseRun.stderr).toContain('rolldown/parseAst')
    expect(parseRun.stderr).toMatch(/MODULE_NOT_FOUND|Cannot find module/)

    const verifyRun = spawnSync(
      process.execPath,
      [
        '--input-type=module',
        '-e',
        `import { jsResult } from ${JSON.stringify(verifyUrl)}; jsResult('value ?? 30', { value: 0 })`,
      ],
      { cwd: dir, encoding: 'utf8', env },
    )
    expect(verifyRun.status).not.toBe(0)
    expect(verifyRun.stderr).toContain('rolldown/parseAst')
    expect(verifyRun.stderr).toMatch(/MODULE_NOT_FOUND|Cannot find module/)

    const brokenPkgDir = join(dir, 'node_modules', 'rolldown')
    mkdirSync(brokenPkgDir, { recursive: true })
    writeFileSync(
      join(brokenPkgDir, 'package.json'),
      JSON.stringify({
        name: 'rolldown',
        exports: { './parseAst': './parseAst.cjs' },
      }),
    )
    writeFileSync(join(brokenPkgDir, 'parseAst.cjs'), 'module.exports = {}\n')
    const malformedRun = spawnSync(
      process.execPath,
      [
        '--input-type=module',
        '-e',
        `import { parse } from ${JSON.stringify(assertionUrl)}; parse('export const x = 1', 'x.mjs')`,
      ],
      { cwd: dir, encoding: 'utf8', env },
    )
    expect(malformedRun.status).not.toBe(0)
    expect(malformedRun.stderr).toContain(
      'Expected "rolldown/parseAst" to export a parseAst function.',
    )
  } finally {
    rmSync(dir, { force: true, recursive: true })
  }
})
