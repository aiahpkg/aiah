// A model's expected value is never evidence for a visible finding.
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { isDeepStrictEqual } from 'node:util'

import type { ReviewUnit } from '../review.mts'
import {
  callerPassthrough,
  assertionWitness,
  assertionWitnesses,
  passthroughTestSource,
} from './assertion.mts'
import { applySnapshotHunk, verifyCounterexample } from './verify.mts'
import { findEvidenceCandidates } from './evidence.mts'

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

export function witnesses(
  cwd: string,
  path: string,
  testPath: string,
  source: string,
  test: string,
) {
  if (!path.endsWith('.py')) {
    return assertionWitnesses(path, testPath, source, test)
  }
  const only = witness(cwd, path, testPath, source, test)
  return only ? [only] : []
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

export function matchingCallPairs(
  cwd: string,
  base: string,
  head: string,
  path: string,
  testPath: string,
  test: string,
): Array<
  readonly [
    NonNullable<ReturnType<typeof assertionWitness>>,
    NonNullable<ReturnType<typeof assertionWitness>>,
  ]
> {
  const oldSource = regularBlob(cwd, base, path)
  const newSource = regularBlob(cwd, head, path)
  if (!oldSource || !newSource) {
    return []
  }
  const oldCalls = witnesses(cwd, path, testPath, oldSource, test)
  const newCalls = witnesses(cwd, path, testPath, newSource, test)
  return pairCalls(oldCalls, newCalls)
}

export function pairCalls(
  oldCalls: ReturnType<typeof witnesses>,
  newCalls: ReturnType<typeof witnesses>,
): Array<
  readonly [
    NonNullable<ReturnType<typeof assertionWitness>>,
    NonNullable<ReturnType<typeof assertionWitness>>,
  ]
> {
  const pairs: Array<
    readonly [
      NonNullable<ReturnType<typeof assertionWitness>>,
      NonNullable<ReturnType<typeof assertionWitness>>,
    ]
  > = []
  for (const oldCall of oldCalls) {
    const newCall = newCalls.find(
      call =>
        call.name === oldCall.name &&
        isDeepStrictEqual(call.input, oldCall.input) &&
        isDeepStrictEqual(call.expected, oldCall.expected) &&
        call.line === oldCall.line,
    )
    if (newCall) {
      pairs.push([oldCall, newCall])
    }
  }
  return pairs
}

export function matchingCalls(
  cwd: string,
  base: string,
  head: string,
  path: string,
  testPath: string,
  test: string,
) {
  return matchingCallPairs(cwd, base, head, path, testPath, test)[0]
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

// oxlint-disable-next-line complexity -- combine bounded evidence, hunk isolation, and replay gates fail-closed.
export function checkCommittedAssertion(
  cwd: string,
  base: string,
  head: string,
  unit: ReviewUnit,
) {
  if (unit.side !== 'head') {
    return { supported: false as const, finding: undefined }
  }
  if (
    unit.path.endsWith('.py') &&
    !plainPythonModules(cwd, base, head, unit.path)
  ) {
    return { supported: false as const, finding: undefined }
  }
  const evidenceSites =
    unit.evidence?.kind === 'caller'
      ? [unit.evidence]
      : unit.witnesses?.length
        ? unit.witnesses
        : unit.evidence
          ? [unit.evidence]
          : []
  let supported = false
  const targetBefore = regularBlob(cwd, base, unit.path)
  const targetAfter = regularBlob(cwd, head, unit.path)
  if (!targetBefore || !targetAfter) {
    return { supported: false as const, finding: undefined }
  }
  for (const evidence of evidenceSites) {
    const testSites: Array<{
      path: string
      source: string
      calls: ReturnType<typeof pairCalls>
    }> = []
    if (evidence.kind === 'test') {
      const test = regularBlob(cwd, head, evidence.path)
      if (!test || test !== regularBlob(cwd, base, evidence.path)) {
        continue
      }
      testSites.push({
        path: evidence.path,
        source: test,
        calls: pairCalls(
          witnesses(cwd, unit.path, evidence.path, targetBefore, test),
          witnesses(cwd, unit.path, evidence.path, targetAfter, test),
        ),
      })
    } else {
      const callerBefore = regularBlob(cwd, base, evidence.path)
      const callerAfter = regularBlob(cwd, head, evidence.path)
      if (!callerBefore || callerBefore !== callerAfter) {
        continue
      }
      const passthrough = callerPassthrough(
        evidence.path,
        unit.path,
        callerAfter,
      )
      if (!passthrough) {
        continue
      }
      const callerTests = findEvidenceCandidates(cwd, head, {
        path: evidence.path,
        line: evidence.line,
        patch: unit.patch,
      }).filter(site => site.kind === 'test')
      for (const callerTest of callerTests) {
        const test = regularBlob(cwd, head, callerTest.path)
        if (!test || test !== regularBlob(cwd, base, callerTest.path)) {
          continue
        }
        const targetTest = passthroughTestSource(
          evidence.path,
          unit.path,
          passthrough.callerName,
          passthrough.targetName,
          callerTest.path,
          test,
        )
        if (!targetTest) {
          continue
        }
        testSites.push({
          path: callerTest.path,
          source: targetTest,
          calls: pairCalls(
            witnesses(
              cwd,
              unit.path,
              callerTest.path,
              targetBefore,
              targetTest,
            ),
            witnesses(cwd, unit.path, callerTest.path, targetAfter, targetTest),
          ),
        })
      }
    }
    for (const site of testSites) {
      for (const [oldCall, newCall] of site.calls) {
        const oldSource = regularBlob(cwd, base, unit.path)
        if (!oldSource) {
          continue
        }
        const isolatedSource = applySnapshotHunk(oldSource, unit.patch)
        if (isolatedSource === undefined) {
          continue
        }
        const isolatedCalls = witnesses(
          cwd,
          unit.path,
          site.path,
          isolatedSource,
          site.source,
        )
        const isolatedCall = isolatedCalls.find(
          call =>
            call.name === oldCall.name &&
            isDeepStrictEqual(call.input, oldCall.input) &&
            isDeepStrictEqual(call.expected, oldCall.expected) &&
            call.line === oldCall.line,
        )
        if (!isolatedCall) {
          continue
        }
        const isolated = verifyCounterexample(
          '-return ' +
            oldCall.expression +
            '\n+return ' +
            isolatedCall.expression,
          unit.path,
          newCall.input,
        )
        const complete = verifyCounterexample(
          '-return ' + oldCall.expression + '\n+return ' + newCall.expression,
          unit.path,
          newCall.input,
        )
        if (!isolated || !complete || !isDeepStrictEqual(isolated, complete)) {
          continue
        }
        supported = true
        const expected = newCall.expected
        if (!breaksAssertion(unit.path.endsWith('.py'), expected, isolated)) {
          continue
        }
        return {
          supported: true as const,
          finding: {
            test: site.path,
            line: newCall.line,
            function: newCall.name,
            input: newCall.input,
            expected,
            actual: isolated.after,
          },
        }
      }
    }
  }
  return {
    supported,
    finding: undefined,
  }
}

export function confirmedFinding(
  cwd: string,
  base: string,
  head: string,
  unit: ReviewUnit,
) {
  return checkCommittedAssertion(cwd, base, head, unit).finding
}
