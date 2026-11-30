// A model's expected value is never evidence for a visible finding.
import { spawnSync } from 'node:child_process'
import { posix } from 'node:path'
import { fileURLToPath } from 'node:url'
import { isDeepStrictEqual } from 'node:util'

import type { ReviewUnit } from '../review.mts'
import {
  callerPassthrough,
  assertionWitness,
  assertionWitnesses,
  passthroughTestSource,
  readPureFunction,
} from './assertion.mts'
import {
  applySnapshotHunk,
  verifyExpressions,
  type ReplayResult,
} from './verify.mts'
import { avaWitnesses, readAvaFunction } from './ava-assertion.mts'
import { findEvidenceCandidates, readGit } from './evidence.mts'
import type { ReviewGit } from './evidence.mts'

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

export function regularBlobId(
  cwd: string,
  revision: string,
  path: string,
  read: ReviewGit = (args, maxBuffer, timeout) =>
    readGit(cwd, args, maxBuffer, timeout),
) {
  const entry = read(
    ['--literal-pathspecs', 'ls-tree', '-z', revision, '--', path],
    256 * 1024,
    3000,
  )
  return /^100(?:644|755) blob ([a-f\d]+)\t/.exec(entry ?? '')?.[1]
}

export function regularBlob(
  cwd: string,
  revision: string,
  path: string,
  read: ReviewGit = (args, maxBuffer, timeout) =>
    readGit(cwd, args, maxBuffer, timeout),
) {
  const id = regularBlobId(cwd, revision, path, read)
  const source = id && read(['cat-file', 'blob', id], 256 * 1024, 3000)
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
      fileURLToPath(new URL('./python/assertion.py', import.meta.url)),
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
  if (path === 'index.js') {
    return testPath === 'test.js' ? avaWitnesses(source, test) : []
  }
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
            name === 'math.py' ||
            [module, 'math'].some(
              stem =>
                name === stem ||
                (name.startsWith(stem + '.') && /\.(?:so|pyd|pyc)$/.test(name)),
            ) ||
            name === 'conftest.py' ||
            name === '__init__.py',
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
  observed: ReplayResult,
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
  return (
    matches(observed.before) &&
    (observed.afterError !== undefined || !matches(observed.after))
  )
}

export function plainVitestModules(
  cwd: string,
  base: string,
  head: string,
  testPath: string,
): boolean {
  if (posix.isAbsolute(testPath) || testPath.split('/').includes('..')) {
    return false
  }
  // Conventional project configs can replace imports, add mocks, or change
  // matcher behavior. The snapshot verifier cannot evaluate a runner config.
  const configs = [
    'vitest.config',
    'vite.config',
    'vitest.workspace',
    'vitest.projects',
  ].flatMap(name =>
    ['js', 'mjs', 'cjs', 'ts', 'mts', 'cts', 'json'].map(
      ext => name + '.' + ext,
    ),
  )
  const paths: string[] = []
  let parent = posix.dirname(testPath)
  while (parent !== '.') {
    paths.push(...configs.map(config => posix.join(parent, config)))
    parent = posix.dirname(parent)
  }
  paths.push(...configs)
  return [base, head].every(
    revision =>
      run(
        'git',
        [
          '--no-replace-objects',
          '--literal-pathspecs',
          'ls-tree',
          '-r',
          '--name-only',
          '-z',
          revision,
          '--',
          ...paths,
        ],
        cwd,
      ) === '',
  )
}

export function avaPackageEntry(
  pkg: { type?: unknown; exports?: unknown },
  esm: boolean,
) {
  return esm
    ? pkg.type === 'module' && pkg.exports === './index.js'
    : pkg.exports === undefined &&
        (pkg.type === undefined || pkg.type === 'commonjs')
}

export function plainAvaModules(
  cwd: string,
  base: string,
  head: string,
  esm = false,
): boolean {
  const manifest = regularBlob(cwd, base, 'package.json')
  if (!manifest || manifest !== regularBlob(cwd, head, 'package.json')) {
    return false
  }
  try {
    const pkg = JSON.parse(manifest)
    if (
      !pkg ||
      pkg.ava !== undefined ||
      pkg.babel !== undefined ||
      !avaPackageEntry(pkg, esm) ||
      ![undefined, 'index.js', './index.js'].includes(pkg.main)
    ) {
      return false
    }
    const commands = pkg.scripts?.test
    if (
      typeof commands !== 'string' ||
      !commands.split('&&').some(command => command.trim() === 'ava')
    ) {
      return false
    }
  } catch {
    return false
  }
  return [base, head].every(revision => {
    const entries = run(
      'git',
      ['--no-replace-objects', 'ls-tree', '--name-only', '-z', revision],
      cwd,
    )
    return (
      entries !== undefined &&
      !entries
        .split('\0')
        .some(path =>
          /^(?:ava\.config\.|babel\.config\.|\.babelrc|\.avarc)/.test(path),
        )
    )
  })
}

export const abstentionReasons = {
  deletion: 'the hunk only deletes lines',
  pythonImports: 'Python import or test collection context is ambiguous',
  vitestConfig:
    'the Vitest or Vite project configuration is outside static verification',
  noSource: 'a regular source file is missing from one revision',
  noEvidence: 'no related test or caller was found',
  moduleFormat: 'the file is outside the supported module formats',
  avaConfig:
    'the AVA package entry point or runner configuration is outside static verification',
  sourceGrammar:
    'the changed implementation is outside the pure function grammar',
  changedTest:
    'a related test or caller is missing or changed between revisions',
  wrapper: 'the caller is outside the supported one-hop wrapper grammar',
  noCallerTest: 'no related test was found for the wrapper',
  assertion:
    'no unchanged assertion and implementation pair fits the supported grammar',
  replay:
    'the assertion could not be replayed consistently against the isolated hunk',
} as const

export type AbstentionReason = keyof typeof abstentionReasons

export function unsupportedAssertion(...reasons: AbstentionReason[]) {
  return { supported: false as const, finding: undefined, reasons }
}

export function canVerifyModule(path: string): boolean {
  return path === 'index.js' || /\.(?:mts|mjs|cjs|py)$/.test(path)
}

// oxlint-disable-next-line complexity -- combine bounded evidence, hunk isolation, and replay gates fail-closed.
export function checkCommittedAssertion(
  cwd: string,
  base: string,
  head: string,
  unit: ReviewUnit,
  read?: ReviewGit,
  selectedAssertion?: { path: string; line: number },
) {
  if (unit.side !== 'head') {
    return unsupportedAssertion('deletion')
  }
  const ava = unit.path === 'index.js'
  if (!canVerifyModule(unit.path)) {
    return unsupportedAssertion('moduleFormat')
  }
  if (
    unit.path.endsWith('.py') &&
    !plainPythonModules(cwd, base, head, unit.path)
  ) {
    return unsupportedAssertion('pythonImports')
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
  let clean = true
  const targetBefore = regularBlob(cwd, base, unit.path, read)
  const targetAfter = regularBlob(cwd, head, unit.path, read)
  if (!targetBefore || !targetAfter) {
    return unsupportedAssertion('noSource')
  }
  if (!evidenceSites.length) {
    return unsupportedAssertion('noEvidence')
  }
  if (ava) {
    const before = readAvaFunction(targetBefore)
    const after = readAvaFunction(targetAfter)
    if (!before || !after) {
      return unsupportedAssertion('sourceGrammar')
    }
    if (
      before.esm !== after.esm ||
      !plainAvaModules(cwd, base, head, before.esm)
    ) {
      return unsupportedAssertion('avaConfig')
    }
  }
  if (
    !ava &&
    !unit.path.endsWith('.py') &&
    (!readPureFunction(unit.path, targetBefore) ||
      !readPureFunction(unit.path, targetAfter))
  ) {
    return unsupportedAssertion('sourceGrammar')
  }
  const isolatedSource = applySnapshotHunk(targetBefore, unit.patch)
  const reasons = new Set<AbstentionReason>()
  for (const evidence of evidenceSites) {
    const testSites: Array<{
      path: string
      source: string
      calls: ReturnType<typeof pairCalls>
    }> = []
    if (evidence.kind === 'test') {
      const test = regularBlob(cwd, head, evidence.path, read)
      const previousTest = regularBlob(cwd, base, evidence.path, read)
      if (!test || !previousTest || (!ava && test !== previousTest)) {
        reasons.add('changedTest')
        continue
      }
      const calls = pairCalls(
        witnesses(cwd, unit.path, evidence.path, targetBefore, previousTest),
        witnesses(cwd, unit.path, evidence.path, targetAfter, test),
      )
      if (test !== previousTest && !calls.length) {
        reasons.add('changedTest')
        continue
      }
      testSites.push({
        path: evidence.path,
        source: test,
        calls,
      })
    } else {
      const callerBefore = regularBlob(cwd, base, evidence.path, read)
      const callerAfter = regularBlob(cwd, head, evidence.path, read)
      if (!callerBefore || callerBefore !== callerAfter) {
        reasons.add('changedTest')
        continue
      }
      const passthrough = callerPassthrough(
        evidence.path,
        unit.path,
        callerAfter,
      )
      if (!passthrough) {
        reasons.add('wrapper')
        continue
      }
      const callerTests = findEvidenceCandidates(
        cwd,
        head,
        {
          path: evidence.path,
          line: evidence.line,
          patch: unit.patch,
        },
        passthrough.callerName,
        read,
      ).filter(site => site.kind === 'test')
      if (!callerTests.length) {
        reasons.add('noCallerTest')
      }
      for (const callerTest of callerTests) {
        const test = regularBlob(cwd, head, callerTest.path, read)
        if (!test || test !== regularBlob(cwd, base, callerTest.path, read)) {
          reasons.add('changedTest')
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
          reasons.add('assertion')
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
      const calls = selectedAssertion
        ? site.calls.filter(
            ([, call]) =>
              site.path === selectedAssertion.path &&
              call.line === selectedAssertion.line,
          )
        : site.calls
      if (!calls.length) {
        reasons.add('assertion')
        continue
      }
      if (
        calls.some(([call]) => call.runner === 'vitest') &&
        !plainVitestModules(cwd, base, head, site.path)
      ) {
        reasons.add('vitestConfig')
        continue
      }
      if (isolatedSource === undefined) {
        reasons.add('replay')
        continue
      }
      const isolatedCalls = witnesses(
        cwd,
        unit.path,
        site.path,
        isolatedSource,
        site.source,
      )
      for (const [oldCall, newCall] of calls) {
        const isolatedCall = isolatedCalls.find(
          call =>
            call.name === oldCall.name &&
            isDeepStrictEqual(call.input, oldCall.input) &&
            isDeepStrictEqual(call.expected, oldCall.expected) &&
            call.line === oldCall.line,
        )
        if (!isolatedCall) {
          reasons.add('replay')
          continue
        }
        const isolated = verifyExpressions(
          [oldCall.expression, isolatedCall.expression],
          unit.path,
          newCall.input,
        )
        const complete = verifyExpressions(
          [oldCall.expression, newCall.expression],
          unit.path,
          newCall.input,
        )
        if (!isolated || !complete || !isDeepStrictEqual(isolated, complete)) {
          reasons.add('replay')
          continue
        }
        supported = true
        const expected = newCall.expected
        clean &&=
          isolated.afterError === undefined &&
          isDeepStrictEqual(isolated.before, expected) &&
          isDeepStrictEqual(isolated.after, expected)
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
            ...(isolated.afterError
              ? { actualError: isolated.afterError }
              : {}),
          },
        }
      }
    }
  }
  return supported
    ? { supported: true as const, finding: undefined, clean }
    : unsupportedAssertion(...reasons)
}

export function confirmedFinding(
  cwd: string,
  base: string,
  head: string,
  unit: ReviewUnit,
) {
  return checkCommittedAssertion(cwd, base, head, unit).finding
}
