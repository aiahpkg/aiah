import { expect, it } from 'vitest'

import {
  childNodes,
  directCalls,
  indexFunctions,
  isFunctionBinding,
  isFunctionExpression,
  main,
  retrieveUnchangedHelpers,
} from '../../../scripts/pullfrog/review/helpers.mts'

it('retrieves unchanged direct and transitive helpers from both versions', () => {
  const helpers =
    'function resolve(x) { return x }\nfunction first(x) { return resolve(x) }\nfunction second(x) { return x }\n'
  const before = helpers + 'function run(x) { return first(x) }'
  const after = helpers + 'function run(x) { return second(x) }'
  expect(
    retrieveUnchangedHelpers(before, after, 'file.js', 'run').map(
      row => row.name,
    ),
  ).toEqual(['first', 'second', 'resolve'])
})

it('skips modified and ambiguous declarations and terminates on recursion', () => {
  const shared =
    'function recur(x) { return recur(x) }\nfunction amb(x) {}\nfunction amb(x) {}\n'
  const before =
    shared +
    'function changed(x) { return 1 }\nfunction run(x) { return changed(amb(recur(x))) }'
  const after = before.replace('return 1', 'return 2')
  expect(
    retrieveUnchangedHelpers(before, after, 'file.js', 'run').map(
      row => row.name,
    ),
  ).toEqual(['recur'])
})

it('skips unsupported paths and bounds quoted helper bytes', () => {
  const huge =
    'function helper() { return "' +
    'x'.repeat(4000) +
    '" }\nfunction run() { return helper() }'
  expect(retrieveUnchangedHelpers(huge, huge, 'file.js', 'run')).toEqual([])
  expect(retrieveUnchangedHelpers(huge, huge, 'file.py', 'run')).toEqual([])
})

it('follows helpers whose invocation changed ahead of unchanged call sites', () => {
  const shared =
    'function common() {}\nfunction leaf() {}\nfunction target(x) { return leaf(x) }\n'
  const before = shared + 'function run(x) { common(); return target(x) }'
  const after = shared + 'function run(x) { common(); return target([x]) }'
  expect(
    retrieveUnchangedHelpers(before, after, 'file.js', 'run').map(
      row => row.name,
    ),
  ).toEqual(['target', 'leaf', 'common'])
})

it('follows calls inside arrow functions and single callback wrappers', () => {
  const helpers = 'function target(x) { return x }\n'
  const before = helpers + 'const run = wrap(x => target(x))'
  const after = helpers + 'const run = wrap(x => target([x]))'
  expect(
    retrieveUnchangedHelpers(before, after, 'file.js', 'run').map(
      row => row.name,
    ),
  ).toEqual(['target'])
})

it('exposes the AST traversal and binding predicates', () => {
  const arrow = { type: 'ArrowFunctionExpression' }
  const nonFunction = { type: 'Literal' }
  expect(
    childNodes({ type: 'Program', body: [arrow, null], retained: nonFunction }),
  ).toEqual([arrow, nonFunction])
  expect(isFunctionExpression(arrow)).toBe(true)
  expect(isFunctionExpression(nonFunction)).toBe(false)
  expect(isFunctionBinding({ type: 'VariableDeclarator', init: arrow })).toBe(
    true,
  )
  expect(
    isFunctionBinding({
      type: 'VariableDeclarator',
      init: { type: 'CallExpression', arguments: [arrow, arrow] },
    }),
  ).toBe(false)
})

it('indexes wrapped functions and tracks arguments at their actual call site', () => {
  const source =
    'function wrap(fn) { return fn }\nconst run = wrap(x => target([x]))'
  const functions = indexFunctions(source, 'file.js')
  expect([...functions.keys()].toSorted()).toEqual(['run', 'wrap'])
  const run = functions.get('run')!
  expect(source.slice(run.start, run.end)).toBe('run = wrap(x => target([x]))')
  expect([...directCalls(run.node, source)]).toEqual([
    ['wrap', ['["ArrowFunctionExpression"]']],
    ['target', ['["[x]"]']],
  ])
})

it('validates the helper retrieval command arguments directly', () => {
  expect(() => main(['base', 'head', 'missing-symbol.js'])).toThrow(
    'scripts/pullfrog/review/helpers.mts',
  )
})

it('retrieves a named callback added or removed at the changed call site', () => {
  const stable =
    'function transform(x) { return String(x) }\nfunction map(rows, fn) { return rows.map(fn) }\n'
  const before = stable + 'function run(rows) { return rows }'
  const after = stable + 'function run(rows) { return map(rows, transform) }'
  expect(
    retrieveUnchangedHelpers(before, after, 'file.js', 'run').map(
      row => row.name,
    ),
  ).toEqual(['transform', 'map'])
})
