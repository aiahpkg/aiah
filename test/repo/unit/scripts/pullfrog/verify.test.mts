import { describe, expect, it } from 'vitest'

import { verifyCounterexample } from '../../../../../scripts/pullfrog/review/verify.mts'

const hunk = (before: string, after: string) =>
  '@@ -5,1 +5,1 @@\n-  ' + before + '\n+  ' + after

describe('verifyCounterexample', () => {
  it('replays numerical defaults with zero and equal-valued controls', () => {
    const patch = hunk('return configured ?? 12;', 'return configured || 12;')
    expect(
      verifyCounterexample(patch, 'src/setting.mts', { configured: 0 }),
    ).toEqual({ before: 0, after: 12 })
    expect(
      verifyCounterexample(patch, 'src/setting.mts', { configured: 1 }),
    ).toEqual({ before: 1, after: 1 })
  })

  it('checks nested properties and a conditional in a changed object field', () => {
    const patch = hunk(
      'role: turn.role,',
      "role: turn.role === 'assistant' ? 'assistant' : 'user',",
    )
    expect(
      verifyCounterexample(patch, 'shim.ts', { turn: { role: 'system' } }),
    ).toEqual({ before: 'system', after: 'user' })
    expect(
      verifyCounterexample(patch, 'shim.ts', { turn: { role: 'assistant' } }),
    ).toEqual({ before: 'assistant', after: 'assistant' })
    expect(verifyCounterexample(patch, 'shim.ts', {})).toBeUndefined()
  })

  it('can replay other expressions composed from the supported operations', () => {
    expect(
      verifyCounterexample(
        hunk('return -(n) > -3;', 'return -(n) >= -3;'),
        'code.js',
        { n: 3 },
      ),
    ).toEqual({ before: false, after: true })
    expect(
      verifyCounterexample(
        hunk('return Boolean(count);', 'return count !== 0;'),
        'code.ts',
        { count: 0 },
      ),
    ).toEqual({ before: false, after: false })
    expect(
      verifyCounterexample(
        hunk('return x.flag && x.name;', "return x.flag ? x.name : 'off';"),
        'code.js',
        { x: { flag: false, name: 'test' } },
      ),
    ).toEqual({ before: false, after: 'off' })
  })

  it('uses Python-native duplicate and slicing semantics', () => {
    expect(
      verifyCounterexample(
        hunk('return list(names)', 'return list(dict.fromkeys(names))'),
        'names.py',
        { names: ['a', 'b', 'a'] },
      ),
    ).toEqual({ before: ['a', 'b', 'a'], after: ['a', 'b'] })
    expect(
      verifyCounterexample(
        hunk('return values[:-1]', 'return values[:max(0, len(values)-1)]'),
        'values.py',
        { values: [] },
      ),
    ).toEqual({ before: [], after: [] })
    expect(
      verifyCounterexample(
        hunk('return values[:-1]', 'return values[:max(0, len(values)-1)]'),
        'values.py',
        { values: [3, 4, 9] },
      ),
    ).toEqual({ before: [3, 4], after: [3, 4] })
  })

  it('uses distinct Python string operations and supports dictionary membership', () => {
    expect(
      verifyCounterexample(
        hunk('return s.removeprefix("id:")', 'return s.lstrip("id:")'),
        'str.py',
        { s: 'disk' },
      ),
    ).toEqual({ before: 'disk', after: 'sk' })
    expect(
      verifyCounterexample(
        hunk('return key in data.keys()', 'return key in data'),
        'map.py',
        { data: { a: 0 }, key: 'a' },
      ),
    ).toEqual({ before: true, after: true })
  })

  it('abstains when source does not describe one supported expression in the same position', () => {
    for (const [patch, path] of [
      [hunk('return transform(a);', 'return a;'), 'code.ts'],
      [hunk('return transform(a);', 'return a;'), 'code.py'],
      [hunk('return a;', 'different: a,'), 'code.ts'],
      [hunk('return a;', 'return a;') + '\n+  return a;', 'code.ts'],
      [
        hunk('return a;', 'return a;') + '\n' + hunk('return a;', 'return a;'),
        'code.ts',
      ],
      [hunk('return a;', 'return a;'), 'code.rs'],
      [hunk('return a;', 'return (a;'), 'code.ts'],
      [hunk('return a;', 'return 1e1000;'), 'code.ts'],
      [hunk('return a', 'return 999999999999999999999'), 'code.py'],
      [hunk('return a;', 'return a; sideEffect();'), 'code.ts'],
      [hunk('return a;', 'return missing;'), 'code.ts'],
      [hunk('return data.toString;', 'return a;'), 'code.ts'],
    ]) {
      expect(
        verifyCounterexample(patch!, path!, { a: 0, data: {} }),
      ).toBeUndefined()
    }
  })
})

it('replays string length and logical negation on literal bindings', () => {
  expect(
    verifyCounterexample(
      hunk('return value.length;', 'return !value;'),
      'sample.mts',
      { value: '' },
    ),
  ).toEqual({ before: 0, after: true })
})

it.each([
  ['computed member', 'return value["length"];', 'return 1;', { value: 'x' }],
  [
    'unsupported ordering',
    'return value < 2;',
    'return false;',
    { value: 'x' },
  ],
  ['array expression', 'return [value];', 'return null;', { value: 1 }],
  ['invalid syntax', 'return value +;', 'return 1;', { value: 1 }],
  ['missing return', 'let value = 1;', 'return 1;', {}],
  ['non-object bindings', 'return 0;', 'return 1;', []],
])('abstains for %s', (_label, before, after, input) => {
  expect(
    verifyCounterexample(hunk(before, after), 'sample.mts', input),
  ).toBeUndefined()
})

it('rejects non-adjacent diff lines', () => {
  expect(
    verifyCounterexample(
      '@@ -1 +1 @@\n-return 1\n unchanged line\n+return 2',
      'sample.mts',
      {},
    ),
  ).toBeUndefined()
})
