import { describe, expect, it } from 'vitest'

import { verifyCounterexample } from '../../../../scripts/pullfrog/review/verify.mts'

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

  it('replays literal string slices and compares a path guard with startsWith', () => {
    expect(
      verifyCounterexample(
        hunk(
          "return p.startsWith('/data/');",
          "return p.slice(0, 6) === '/data/';",
        ),
        'paths.ts',
        { p: '/data/file' },
      ),
    ).toEqual({ before: true, after: true })
    expect(
      verifyCounterexample(
        hunk('return p.slice(2);', 'return p.slice(2, 5);'),
        'paths.ts',
        { p: 'abcdefg' },
      ),
    ).toEqual({ before: 'cdefg', after: 'cde' })
    expect(
      verifyCounterexample(
        hunk('return p.slice(-3);', 'return p.slice(-3, -1);'),
        'paths.ts',
        { p: 'abcdefg' },
      ),
    ).toEqual({ before: 'efg', after: 'ef' })
  })

  it('replays primitive string joins and Unicode normalization', () => {
    expect(
      verifyCounterexample(
        hunk('return key + ":" + value;', 'return key + "=" + value;'),
        'entry.mts',
        { key: 'role', value: 'reader' },
      ),
    ).toEqual({ before: 'role:reader', after: 'role=reader' })
    expect(
      verifyCounterexample(
        hunk('return value.normalize();', 'return value.normalize("NFD");'),
        'names.mjs',
        { value: 'e\u0301' },
      ),
    ).toEqual({ before: 'é', after: 'e\u0301' })
  })

  it('replays exact integer arithmetic and abstains on coercion or overflow', () => {
    expect(
      verifyCounterexample(
        hunk('return ((x % 5) + 5) % 5;', 'return x % 5;'),
        'offsets.mts',
        { x: -7 },
      ),
    ).toEqual({ before: 3, after: -2 })
    for (const [after, input] of [
      ['return 2 + x;', { x: '1' }],
      ['return x % 0;', { x: 7 }],
      ['return x + 1;', { x: Number.MAX_SAFE_INTEGER }],
    ] as const) {
      expect(
        verifyCounterexample(hunk('return x;', after), 'offsets.mts', input),
      ).toBeUndefined()
    }
    expect(
      verifyCounterexample(
        hunk('return x.normalize();', 'return x.normalize(form);'),
        'names.mjs',
        { x: 'é', form: 'NFD' },
      ),
    ).toBeUndefined()
  })

  it('distinguishes code points from UTF-16 indexing', () => {
    const input = { text: '🧪lab' }
    expect(
      verifyCounterexample(
        hunk('return Array.from(text)[0];', 'return [...text][0];'),
        'name.mts',
        input,
      ),
    ).toEqual({ before: '🧪', after: '🧪' })
    expect(
      verifyCounterexample(
        hunk('return Array.from(text)[0];', 'return text[0];'),
        'name.mts',
        input,
      ),
    ).toEqual({ before: '🧪', after: '\ud83e' })
    expect(
      verifyCounterexample(
        hunk('return Array.from(text)[0];', 'return text[0];'),
        'name.mts',
        { ...input, Array: null },
      ),
    ).toBeUndefined()
  })

  it('replays a literal delimiter without dropping later occurrences', () => {
    expect(
      verifyCounterexample(
        hunk(
          'return text.slice(text.indexOf(":") + 1);',
          'return text.split(":")[1];',
        ),
        'record.mts',
        { text: 'key:west:east' },
      ),
    ).toEqual({ before: 'west:east', after: 'west' })
    expect(
      verifyCounterexample(
        hunk(
          'return text.slice(text.indexOf(":") + 1);',
          'return text.split(separator)[1];',
        ),
        'record.mts',
        { text: 'key:west:east', separator: ':' },
      ),
    ).toBeUndefined()
  })

  it('replays numeric and default sort without changing the input', () => {
    const input = { values: [2, 11] }
    expect(
      verifyCounterexample(
        hunk(
          'return [...values].sort((a, b) => a - b);',
          'return [...values].sort();',
        ),
        'order.mts',
        input,
      ),
    ).toEqual({ before: [2, 11], after: [11, 2] })
    expect(input.values).toEqual([2, 11])
    for (const expression of [
      'values.sort()',
      '[...values].sort((a, b) => compare(a, b))',
    ]) {
      expect(
        verifyCounterexample(
          hunk('return values;', `return ${expression};`),
          'order.mts',
          input,
        ),
      ).toBeUndefined()
    }
  })

  it('replays sorted strings and preserves equivalent results', () => {
    const patch = hunk(
      'return [left, right].sort().join("|");',
      'return left + "|" + right;',
    )
    expect(
      verifyCounterexample(patch, 'key.mts', { left: 'z', right: 'a' }),
    ).toEqual({ before: 'a|z', after: 'z|a' })
    expect(
      verifyCounterexample(patch, 'key.mts', { left: 'a', right: 'z' }),
    ).toEqual({ before: 'a|z', after: 'a|z' })
  })

  it('distinguishes a cap from a floor using the actual operands', () => {
    const patch = hunk('return Math.max(n, 10);', 'return Math.min(n, 10);')
    expect(verifyCounterexample(patch, 'delay.mts', { n: 12 })).toEqual({
      before: 12,
      after: 10,
    })
    expect(verifyCounterexample(patch, 'delay.mts', { n: 10 })).toEqual({
      before: 10,
      after: 10,
    })
    for (const bindings of [{ n: '12' }, { n: null }, { n: 12, Math: {} }]) {
      expect(verifyCounterexample(patch, 'delay.mts', bindings)).toBeUndefined()
    }
    for (const call of [
      'Math.min(n)',
      'Math.max(n, 1, 2)',
      'Math.min(n, ...values)',
      'Math.max(n, missing)',
    ]) {
      expect(
        verifyCounterexample(
          hunk('return n;', 'return ' + call + ';'),
          'delay.mts',
          { n: 12 },
        ),
      ).toBeUndefined()
    }
  })

  it('replays minute overflow without flagging equivalent time calculations', () => {
    const patch = hunk(
      'return [(time[0] + Math.floor((time[1] + 10) / 60)) % 24, (time[1] + 10) % 60];',
      'return [time[0], (time[1] + 10) % 60];',
    )
    expect(
      verifyCounterexample(patch, 'clock.mts', { time: [23, 55] }),
    ).toEqual({ before: [0, 5], after: [23, 5] })
    expect(
      verifyCounterexample(patch, 'clock.mts', { time: [23, 10] }),
    ).toEqual({ before: [23, 20], after: [23, 20] })
    expect(
      verifyCounterexample(patch, 'clock.mts', { time: [23, 55], Math: null }),
    ).toBeUndefined()
    expect(
      verifyCounterexample(patch, 'clock.mts', { time: [23, '55'] }),
    ).toBeUndefined()
    expect(
      verifyCounterexample(
        hunk('return Math.floor(55 / 0);', 'return 0;'),
        'clock.mts',
        {},
      ),
    ).toBeUndefined()
  })

  it('reports an empty reduction throw only with a verified returning baseline', () => {
    const before = 'return values.reduce((sum, value) => sum + value, 0);'
    const after = 'return values.reduce((left, right) => left + right);'
    const replay = (previous: string, next: string, values: unknown[]) =>
      verifyCounterexample(hunk(previous, next), 'sum.mts', { values })
    expect(replay(before, after, [])).toEqual({
      before: 0,
      after: undefined,
      afterError: 'TypeError',
    })
    expect(replay(before, after, [2, 3])).toEqual({ before: 5, after: 5 })
    expect(replay(after, before, [])).toBeUndefined()
    expect(replay(before, 'return values.reduce(add);', [])).toBeUndefined()
    expect(replay(before, after, ['2', '3'])).toBeUndefined()
    expect(
      replay(before, 'return 1 + values.reduce((a, b) => a + b);', []),
    ).toBeUndefined()
  })

  it('replays literal BOM removal with and without a start anchor', () => {
    const patch = hunk(
      String.raw`return text.replace(/^\uFEFF/g, '');`,
      String.raw`return text.replace(/\uFEFF/g, '');`,
    )
    expect(
      verifyCounterexample(patch, 'strip-bom.mjs', { text: 'x\uFEFFy' }),
    ).toEqual({ before: 'x\uFEFFy', after: 'xy' })
    expect(
      verifyCounterexample(patch, 'strip-bom.mjs', { text: '\uFEFFxy' }),
    ).toEqual({ before: 'xy', after: 'xy' })
    const multiline = hunk(
      String.raw`return text.replace(/^\uFEFF/gm, '');`,
      'return text;',
    )
    expect(
      verifyCounterexample(multiline, 'strip-bom.mjs', { text: 'x\n\uFEFFy' }),
    ).toBeUndefined()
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

  it('replays Python half-away and ties-to-even rounding with native semantics', () => {
    const patch = hunk(
      'return math.copysign(math.floor(abs(value) + 0.5), value)',
      'return round(value)',
    )
    expect(verifyCounterexample(patch, 'sample.py', { value: -2.5 })).toEqual({
      before: -3,
      after: -2,
    })
    expect(verifyCounterexample(patch, 'sample.py', { value: 1.5 })).toEqual({
      before: 2,
      after: 2,
    })
    expect(
      verifyCounterexample(patch, 'sample.py', { value: -2.5, math: null }),
    ).toBeUndefined()
    expect(
      verifyCounterexample(patch, 'sample.py', { value: true }),
    ).toBeUndefined()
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
  [
    'nested array expression',
    'return [value];',
    'return null;',
    { value: [1] },
  ],
  ['invalid syntax', 'return value +;', 'return 1;', { value: 1 }],
  ['missing return', 'let value = 1;', 'return 1;', {}],
  [
    'slice nonnumeric offset',
    'return value.slice(offset);',
    'return 1;',
    { value: 'abc', offset: '1' },
  ],
  [
    'slice unsafe offset',
    'return value.slice(9007199254740992);',
    'return 1;',
    { value: 'abc' },
  ],
  [
    'slice nonstring receiver',
    'return value.slice(0);',
    'return 1;',
    { value: 12 },
  ],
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
