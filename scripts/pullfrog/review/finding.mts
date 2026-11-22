// A model's expected value is never evidence for a visible finding.
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { isDeepStrictEqual } from 'node:util'

import type { ReviewUnit } from '../review.mts'
import { assertionWitness } from './assertion.mts'
import { verifyCounterexample } from './verify.mts'

export function run(
  command: string,
  args: string[],
  cwd: string,
  input?: string,
) {
  const result = spawnSync(command, args, {
    cwd,
    input,
    encoding: 'utf8',
    timeout: 3000,
    maxBuffer: 256 * 1024,
    stdio: ['pipe', 'pipe', 'ignore'],
  })
  return result.status === 0 ? result.stdout : undefined
}

export function regularBlob(cwd: string, revision: string, path: string) {
  const git = (args: string[]) =>
    run('git', ['--no-replace-objects', '--literal-pathspecs', ...args], cwd)
  const entry = git(['ls-tree', '-z', revision, '--', path])
  const id = /^100(?:644|755) blob ([a-f\d]+)\t/.exec(entry ?? '')?.[1]
  const source = id && git(['cat-file', 'blob', id])
  return source && !source.includes('\uFFFD') ? source : undefined
}

export function witness(
  cwd: string,
  path: string,
  testPath: string,
  source: string,
  test: string,
) {
  if (!path.endsWith('.py')) {
    return assertionWitness(path, testPath, source, test)
  }
  const reply = run(
    'python3',
    [
      '-I',
      '-S',
      fileURLToPath(new URL('./python-assertion.py', import.meta.url)),
    ],
    cwd,
    JSON.stringify({ path, testPath, source, test }),
  )
  return reply
    ? (JSON.parse(reply) as ReturnType<typeof assertionWitness> | null)
    : undefined
}

export function plainPythonModules(
  cwd: string,
  base: string,
  head: string,
  path: string,
) {
  // A package with the same name or local pytest hooks can redirect import
  // or collection. The witness only models plain sibling modules.
  const module = path.slice(0, -3)
  for (const revision of [base, head]) {
    const listing = run(
      'git',
      ['--no-replace-objects', 'ls-tree', '--name-only', '-z', revision],
      cwd,
    )
    if (
      !listing ||
      listing
        .split('\0')
        .some(
          name =>
            name === module ||
            name === 'conftest.py' ||
            name === '__init__.py' ||
            (name.startsWith(module + '.') && /\.(?:so|pyd|pyc)$/.test(name)),
        )
    ) {
      return false
    }
  }
  return true
}

export function matchingCalls(
  cwd: string,
  base: string,
  head: string,
  path: string,
  testPath: string,
  test: string,
) {
  const oldSource = regularBlob(cwd, base, path)
  const newSource = regularBlob(cwd, head, path)
  if (!oldSource || !newSource) {
    return
  }
  const oldCall = witness(cwd, path, testPath, oldSource, test)
  const newCall = witness(cwd, path, testPath, newSource, test)
  if (
    !oldCall ||
    !newCall ||
    oldCall.name !== newCall.name ||
    !isDeepStrictEqual(oldCall.input, newCall.input) ||
    !isDeepStrictEqual(oldCall.expected, newCall.expected) ||
    oldCall.line !== newCall.line
  ) {
    return
  }
  return [oldCall, newCall] as const
}

export function breaksAssertion(
  python: boolean,
  expected: unknown,
  observed: { before: unknown; after: unknown },
) {
  // Python equality permits bool/int coercion. Abstain on cross-type results.
  if (
    python &&
    (typeof observed.before !== typeof expected ||
      typeof observed.after !== typeof expected)
  ) {
    return false
  }
  const matches = python
    ? (value: unknown) => value === expected
    : (value: unknown) => isDeepStrictEqual(value, expected)
  return matches(observed.before) && !matches(observed.after)
}

export function confirmedFinding(
  cwd: string,
  base: string,
  head: string,
  unit: ReviewUnit,
) {
  const evidence = unit.evidence
  if (!evidence || evidence.kind !== 'test' || unit.side !== 'head') {
    return
  }
  if (
    unit.path.endsWith('.py') &&
    !plainPythonModules(cwd, base, head, unit.path)
  ) {
    return
  }
  const test = regularBlob(cwd, head, evidence.path)
  if (!test || test !== regularBlob(cwd, base, evidence.path)) {
    return
  }
  const calls = matchingCalls(cwd, base, head, unit.path, evidence.path, test)
  if (!calls) {
    return
  }
  const [oldCall, newCall] = calls
  // The accepted function consists solely of its return. Require this very
  // hunk to change that expression and to yield the same replay.
  const observed = verifyCounterexample(unit.patch, unit.path, newCall.input)
  const complete = verifyCounterexample(
    '-return ' + oldCall.expression + '\n+return ' + newCall.expression,
    unit.path,
    newCall.input,
  )
  if (!observed || !isDeepStrictEqual(complete, observed)) {
    return
  }
  const expected = newCall.expected
  if (!breaksAssertion(unit.path.endsWith('.py'), expected, observed)) {
    return
  }
  return {
    test: evidence.path,
    line: newCall.line,
    function: newCall.name,
    input: newCall.input,
    expected,
    actual: observed.after,
  }
}
