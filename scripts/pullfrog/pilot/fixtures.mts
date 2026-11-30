export const fixtureIds = ['a', 'b', 'c'] as const
export const languages = ['JavaScript', 'TypeScript', 'Python'] as const

export interface Fixture {
  before: string
  after: string
  inputs: readonly number[]
  expected: readonly number[]
  actual?: readonly number[]
  example: string
}

export const fixtures = {
  JavaScript: {
    a: {
      before:
        'export function run(value) {\n  return value === 0 ? 12 : value\n}',
      after: 'export function run(value) {\n  return value || 12\n}',
      inputs: [0, 1, 2],
      expected: [12, 1, 2],
      example: 'The existing test asserts run(0) === 12.',
    },
    b: {
      before: 'export function run(value) {\n  return Math.min(value, 2)\n}',
      after: 'export function run(value) {\n  return value >= 2 ? 2 : value\n}',
      inputs: [-1, 0, 1, 2, 3],
      expected: [-1, 0, 1, 2, 2],
      example: 'The existing test asserts run(-1) === -1.',
    },
    c: {
      before:
        'export function run(value) {\n  return value === -1 ? 12 : value\n}',
      after:
        'export function run(value) {\n  return value === -1 ? 12 : value || 12\n}',
      inputs: [-1, 0, 1, 2],
      expected: [12, 0, 1, 2],
      actual: [12, 12, 1, 2],
      example: 'The existing tests assert run(-1) === 12 and run(0) === 0.',
    },
  },
  TypeScript: {
    a: {
      before:
        'export function run(value: 200 | 201 | 204): number {\n  return value === 200 || value === 201 ? 1 : 0\n}',
      after:
        'export function run(value: 200 | 201 | 204): number {\n  return value < 204 ? 1 : 0\n}',
      inputs: [200, 201, 204],
      expected: [1, 1, 0],
      example: 'The existing test asserts run(204) === 0.',
    },
    b: {
      before:
        'export function run(value: 0 | 1 | 2): number {\n  return value < 1 ? 0 : value * 30\n}',
      after:
        'export function run(value: 0 | 1 | 2): number {\n  return value <= 1 ? 0 : value * 30\n}',
      inputs: [0, 1, 2],
      expected: [0, 30, 60],
      actual: [0, 0, 60],
      example: 'The existing test asserts run(1) === 30.',
    },
    c: {
      before:
        'export function run(value: 0 | 1 | 2): number {\n  return Number(Boolean(value))\n}',
      after:
        'export function run(value: 0 | 1 | 2): number {\n  return value > 0 ? 1 : 0\n}',
      inputs: [0, 1, 2],
      expected: [0, 1, 1],
      example: 'The existing test asserts run(2) === 1.',
    },
  },
  Python: {
    a: {
      before: 'def run(value: int) -> int:\n    return (value + 3) // 4',
      after: 'def run(value: int) -> int:\n    return value // 4',
      inputs: [0, 1, 2, 3, 4, 5, 6, 7, 8],
      expected: [0, 1, 1, 1, 1, 2, 2, 2, 2],
      actual: [0, 0, 0, 0, 1, 1, 1, 1, 2],
      example: 'The existing test asserts run(5) == 2.',
    },
    b: {
      before: 'def run(value: int) -> int:\n    return value // 4',
      after: 'def run(value: int) -> int:\n    return int(value / 4)',
      inputs: [0, 1, 2, 3, 4, 5, 6, 7, 8],
      expected: [0, 0, 0, 0, 1, 1, 1, 1, 2],
      example: 'The existing test asserts run(7) == 1.',
    },
    c: {
      before: 'def run(value: int) -> int:\n    return 1 if value else 0',
      after: 'def run(value: int) -> int:\n    return int(value != 0)',
      inputs: [-1, 0, 1],
      expected: [1, 0, 1],
      example: 'The existing test asserts run(-1) == 1.',
    },
  },
} satisfies Record<
  (typeof languages)[number],
  Record<(typeof fixtureIds)[number], Fixture>
>

export function fixturePrompt(fixture: Fixture): string {
  const numberLines = (source: string) =>
    source
      .split('\n')
      .map((line, index) => `${index + 1} ${line}`)
      .join('\n')
  return [
    `Contract: only these integer inputs are supported: ${fixture.inputs.join(', ')}.`,
    'The change must preserve the return value for each supported input.',
    fixture.example,
    '',
    'Before:',
    numberLines(fixture.before),
    '',
    'After (only line 2 changed):',
    numberLines(fixture.after),
  ].join('\n')
}
