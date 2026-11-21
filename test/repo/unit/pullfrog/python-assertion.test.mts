import { execFileSync } from 'node:child_process'
import { expect, it } from 'vitest'

const oracle = 'scripts/pullfrog/review/python-assertion.py'
const source = 'def normalize(value):\n    return value + 1\n'
const makeTest = (assertion: string) =>
  `from sample import normalize\ninput_value = 4\nexpected = 5\ndef test_normalize():\n    ${assertion}\n`

const run = (test: string, implementation = source) => {
  try {
    return JSON.parse(
      execFileSync('python3', [oracle], {
        input: JSON.stringify({
          path: 'sample.py',
          testPath: 'test_sample.py',
          source: implementation,
          test,
        }),
        encoding: 'utf8',
      }),
    )
  } catch {
    return undefined
  }
}

it('extracts a replayable witness from one active equality assertion', () => {
  expect(run(makeTest('assert normalize(input_value) == expected'))).toEqual({
    name: 'normalize',
    input: { value: 4 },
    expected: 5,
    expression: 'value + 1',
    line: 5,
  })
})

it('keeps the witness when the assertion expectation disagrees', () => {
  expect(run(makeTest('assert normalize(input_value) == 6'))).toMatchObject({
    name: 'normalize',
    input: { value: 4 },
    expected: 6,
  })
})

it('accepts a direct literal call without module-level bindings', () => {
  expect(
    run(
      'from sample import normalize\ndef test_normalize():\n    assert normalize(4) == 6\n',
    ),
  ).toEqual({
    name: 'normalize',
    input: { value: 4 },
    expected: 6,
    expression: 'value + 1',
    line: 3,
  })
})

it.each([
  [
    'extra assertion',
    makeTest('assert normalize(input_value) == expected\n    assert True'),
  ],
  [
    'guarded assertion',
    makeTest(
      'if input_value:\n        assert normalize(input_value) == expected',
    ),
  ],
  [
    'skipped test',
    `import pytest\npytestmark = pytest.mark.skip\n${makeTest('assert normalize(input_value) == expected').split('\n').slice(0, -1).join('\n')}\n`,
  ],
  [
    'function rebinding',
    makeTest('assert normalize(input_value) == expected').replace(
      'expected = 5',
      'expected = 5\nnormalize = input_value',
    ),
  ],
  [
    'complex implementation',
    makeTest('assert normalize(input_value) == expected'),
    'def normalize(value):\n    if value:\n        return value\n    return 0\n',
  ],
])('fails closed for %s', (_label, test, implementation = source) => {
  expect(run(test, implementation)).toBeUndefined()
})
