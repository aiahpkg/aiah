import { spawnSync } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import {
  chmodSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  closeSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../../_shared/cli.mts'

const probeTimeoutMs = 600_000
const maxProbeBytes = 64 * 1024
const commitId = /^(?:[a-f0-9]{40}|[a-f0-9]{64})$/i
const imageId = /^sha256:[a-f0-9]{64}$/
type ProbeOutcome = ReturnType<typeof probeOutcome>
type ProbeExpectation = 'regression' | 'fix' | 'clean'

export function describeProbeFailure(
  status: number | null,
  errorCode?: string,
): string {
  if (errorCode === 'ETIMEDOUT') {
    return 'deadline exceeded'
  }
  if (errorCode === 'ENOBUFS') {
    return 'output limit exceeded'
  }
  return status === null ? 'could not complete' : `exit status ${status}`
}

export function buildProbeArgs(name: string, directory: string, image: string) {
  if (/[,"\r\n]/.test(directory)) {
    throw new TypeError(
      'The probe directory cannot be represented as a bind mount',
    )
  }
  return [
    'run',
    '--rm',
    '--name',
    name,
    '--pull=never',
    '--network=none',
    '--read-only',
    '--cap-drop=ALL',
    '--security-opt=no-new-privileges',
    '--user=65534:65534',
    '--pids-limit=256',
    '--memory=8g',
    '--cpus=4',
    '--tmpfs=/work:rw,exec,nosuid,nodev,mode=1777,size=6442450944',
    '--tmpfs=/tmp:rw,exec,nosuid,nodev,mode=1777,size=536870912',
    '--mount',
    `type=bind,source=${join(directory, 'source.tar')},destination=/source.tar,readonly`,
    '--mount',
    `type=bind,source=${join(directory, 'probe.sh')},destination=/probe.sh,readonly`,
    '--workdir=/work',
    '--env=HOME=/work',
    '--entrypoint=/bin/sh',
    image,
    '-ec',
    // Keep build logs inside the bounded tmpfs and forward only their tails.
    'mkdir /work/repo; tar -xf /source.tar -C /work/repo; cd /work/repo; ' +
      'status=0; /bin/sh /probe.sh >/work/probe.stdout 2>/work/probe.stderr || status=$?; ' +
      'tail -c 4096 /work/probe.stdout; tail -c 4096 /work/probe.stderr >&2; exit "$status"',
  ]
}

export function probeOutcome(result: {
  status: number | null
  error?: Error | undefined
}) {
  if (!result.error && result.status === 0) {
    return 'pass'
  }
  if (!result.error && result.status === 10) {
    return 'regression'
  }
  return 'inconclusive'
}

export function probeTransition(before: ProbeOutcome, after: ProbeOutcome) {
  if (before === 'inconclusive' || after === 'inconclusive') {
    return 'inconclusive'
  }
  if (before === after) {
    return 'unchanged'
  }
  return before === 'pass' ? 'regression' : 'fix'
}

export function matchesProbeExpectation(
  expectation: ProbeExpectation,
  before: ProbeOutcome,
  after: ProbeOutcome,
): boolean {
  return expectation === 'clean'
    ? before === 'pass' && after === 'pass'
    : probeTransition(before, after) === expectation
}

export function archiveSnapshot(cwd: string, sha: string, destination: string) {
  if (!commitId.test(sha)) {
    throw new TypeError('Provide a full Git commit SHA for the snapshot')
  }
  const revision = spawnSync(
    'git',
    ['--no-replace-objects', 'cat-file', '-t', sha],
    { cwd, encoding: 'utf8', timeout: 10_000 },
  )
  if (revision.status !== 0 || revision.stdout.trim() !== 'commit') {
    throw new Error(`Cannot resolve commit ${sha}`)
  }
  const objects = spawnSync(
    'git',
    ['rev-parse', '--path-format=absolute', '--git-path', 'objects'],
    { cwd, encoding: 'utf8', timeout: 10_000 },
  )
  const objectPath = objects.stdout?.trimEnd()
  if (objects.status !== 0 || !objectPath || /[\r\n]/.test(objectPath)) {
    throw new Error('Cannot identify the repository object directory')
  }
  const archiveRepo = mkdtempSync(join(tmpdir(), 'aiah-probe-objects-'))
  try {
    // Local info attributes override branch-controlled export directives.
    const init = spawnSync(
      'git',
      [
        'init',
        '--quiet',
        '--bare',
        '--template=',
        '--object-format=' + (sha.length === 64 ? 'sha256' : 'sha1'),
        archiveRepo,
      ],
      { timeout: 10_000 },
    )
    if (init.status !== 0) {
      throw new Error('Cannot initialize the snapshot repository')
    }
    writeFileSync(
      join(archiveRepo, 'objects', 'info', 'alternates'),
      objectPath + '\n',
    )
    mkdirSync(join(archiveRepo, 'info'), { recursive: true })
    writeFileSync(
      join(archiveRepo, 'info', 'attributes'),
      '* -export-ignore -export-subst\n',
    )
    const output = openSync(destination, 'w', 0o644)
    try {
      const archive = spawnSync(
        'git',
        [
          '--git-dir=' + archiveRepo,
          '--no-replace-objects',
          'archive',
          '--format=tar',
          sha,
        ],
        {
          cwd: archiveRepo,
          timeout: 30_000,
          stdio: ['ignore', output, 'ignore'],
        },
      )
      if (archive.status !== 0) {
        throw new Error(`Cannot archive commit ${sha}`)
      }
    } finally {
      closeSync(output)
    }
  } finally {
    rmSync(archiveRepo, { recursive: true, force: true })
  }
}

export function validateExactGitPath(filePath: string) {
  if (
    !filePath ||
    filePath.startsWith('/') ||
    filePath.split('/').some(part => !part || part === '.' || part === '..') ||
    filePath.includes('\\') ||
    /[\0\r\n]/.test(filePath)
  ) {
    throw new TypeError('Expected an exact relative Git test path')
  }
}

export function parseTrackedRegularBlob(
  entryOutput: Buffer,
  sha: string,
  filePath: string,
) {
  const entries = entryOutput.toString('utf8').split('\0').filter(Boolean)
  if (entries.length !== 1) {
    throw new Error(`Expected one tracked test file at ${filePath} in ${sha}`)
  }
  const tab = entries[0]!.indexOf('\t')
  const metadata = entries[0]!.slice(0, tab).split(' ')
  const entryPath = entries[0]!.slice(tab + 1)
  const [mode, type, oid] = metadata
  if (
    entryPath !== filePath ||
    (mode !== '100644' && mode !== '100755') ||
    type !== 'blob' ||
    !oid
  ) {
    throw new Error(
      `Expected a regular tracked test blob at ${filePath} in ${sha}`,
    )
  }
  return oid
}

export function trackedRegularBlob(cwd: string, sha: string, filePath: string) {
  validateExactGitPath(filePath)
  const entry = spawnSync(
    'git',
    [
      '--no-replace-objects',
      'ls-tree',
      '-z',
      '--full-tree',
      sha,
      '--',
      `:(literal)${filePath}`,
    ],
    { cwd, encoding: 'buffer', timeout: 10_000, maxBuffer: 1024 * 1024 },
  )
  if (entry.status !== 0 || entry.error) {
    throw new Error(`Cannot inspect tracked test path in ${sha}`)
  }
  const oid = parseTrackedRegularBlob(entry.stdout, sha, filePath)
  const objectType = spawnSync(
    'git',
    ['--no-replace-objects', 'cat-file', '-t', oid],
    { cwd, encoding: 'utf8', timeout: 10_000 },
  )
  if (objectType.status !== 0 || objectType.stdout.trim() !== 'blob') {
    throw new Error(`Cannot verify tracked test blob at ${filePath} in ${sha}`)
  }
  return oid
}

export function unchangedTestProvenance(
  cwd: string,
  base: string,
  head: string,
  filePath: string,
) {
  const baseBlob = trackedRegularBlob(cwd, base, filePath)
  const headBlob = trackedRegularBlob(cwd, head, filePath)
  if (baseBlob !== headBlob) {
    throw new Error(`Tracked test file changed between snapshots: ${filePath}`)
  }
  return { path: filePath, baseBlob, headBlob }
}

export function validateNodeTestName(name: string) {
  if (!name || name.length > 256 || /[\0-\x1f\x7f]/.test(name)) {
    throw new TypeError('Expected an exact Node test name up to 256 characters')
  }
}

export function javascriptString(value: string) {
  return JSON.stringify(value)
    .replaceAll('\u2028', '\\u2028')
    .replaceAll('\u2029', '\\u2029')
}

export function buildNodeTestDriverSource(testPath: string, testName: string) {
  validateExactGitPath(testPath)
  validateNodeTestName(testName)
  const escapedName = testName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const patternSource = `^${escapedName}$`
  return `import { realpathSync } from 'node:fs'
import { resolve } from 'node:path'
import { run } from 'node:test'

const testPath = ${javascriptString(testPath)}
const testName = ${javascriptString(testName)}
const testNamePattern = new RegExp(${javascriptString(patternSource)})
const expectedPaths = new Set([resolve(testPath)])
try { expectedPaths.add(realpathSync(testPath)) } catch {}
let targetMatch
let targetMatchCount = 0
let targetCompletionCount = 0
let fileSummary
let fileSummaryCount = 0
try {
  for await (const event of run({ files: [testPath], testNamePatterns: [testNamePattern], execArgv: [] })) {
    const { type, data } = event
    if ((type === 'test:pass' || type === 'test:fail') && data.name === testName && data.nesting === 0) {
      targetMatchCount++
      if (targetMatchCount === 1) targetMatch = event
    }
    if (type === 'test:complete' && data.name === testName && data.nesting === 0) {
      targetCompletionCount++
    }
    if (type === 'test:summary' && [data.file, data.entryFile]
        .filter(Boolean)
        .some(file => expectedPaths.has(resolve(file)))) {
      fileSummaryCount++
      if (fileSummaryCount === 1) fileSummary = data
    }
  }
} catch {
  process.stdout.write(JSON.stringify({ outcome: 'inconclusive', reason: 'runner-failure' }))
  process.exit(0)
}
const counts = fileSummary?.counts
if (targetMatchCount !== 1 || targetCompletionCount !== 1) {
  const reason = targetMatchCount > 1 ? 'duplicate-name' : counts?.failed ? 'setup-failure' : 'no-match'
  process.stdout.write(JSON.stringify({ outcome: 'inconclusive', reason }))
  process.exit(0)
}
if (fileSummaryCount !== 1 || !counts || counts.tests !== 1 || counts.topLevel !== 1 ||
    counts.cancelled !== 0 || counts.skipped !== 0 || counts.todo !== 0) {
  process.stdout.write(JSON.stringify({ outcome: 'inconclusive', reason: 'invalid-summary' }))
  process.exit(0)
}
const match = targetMatch
if (match.type === 'test:pass' && counts.passed === 1 && counts.failed === 0) {
  process.stdout.write(JSON.stringify({ outcome: 'pass' }))
  process.exit(0)
}
const error = match.data.details?.error
if (match.type === 'test:fail' && counts.failed === 1 && counts.passed === 0 &&
    error?.failureType === 'testCodeFailure' && error.cause?.code === 'ERR_ASSERTION') {
  process.stdout.write(JSON.stringify({ outcome: 'assertion-failure' }))
  process.exit(0)
}
process.stdout.write(JSON.stringify({ outcome: 'inconclusive', reason: 'non-assertion-failure' }))
`
}

export function buildNodeTestProbe(testPath: string, testName: string) {
  const driver = buildNodeTestDriverSource(testPath, testName)
  return Buffer.from(
    `cat > /work/aiah-node-test-driver.mjs <<'AIAH_NODE_TEST_DRIVER'\n${driver}AIAH_NODE_TEST_DRIVER\n` +
      'node /work/aiah-node-test-driver.mjs > /work/aiah-node-test-result 2>/dev/null\n' +
      'runner_status=$?\n' +
      'if [ "$runner_status" -ne 0 ]; then printf \'%s\\n\' \'{"nodeTest":"inconclusive","reason":"runner-exit"}\'; exit 11; fi\n' +
      'result=$(cat /work/aiah-node-test-result 2>/dev/null)\n' +
      'case "$result" in\n' +
      '  \'{"outcome":"pass"}\') printf \'%s\\n\' \'{"nodeTest":"pass"}\'; exit 0 ;;\n' +
      '  \'{"outcome":"assertion-failure"}\') printf \'%s\\n\' \'{"nodeTest":"assertion-failure"}\'; exit 10 ;;\n' +
      '  *) printf \'%s\\n\' \'{"nodeTest":"inconclusive","reason":"invalid-runner-result"}\'; exit 11 ;;\n' +
      'esac\n',
  )
}

export function runProbe(
  cwd: string,
  sha: string,
  image: string,
  probe: Buffer,
) {
  const startedAt = performance.now()
  const directory = mkdtempSync(join(tmpdir(), 'aiah-regression-'))
  const name = 'aiah-regression-' + randomUUID()
  let dockerStarted = false
  try {
    const archive = join(directory, 'source.tar')
    const script = join(directory, 'probe.sh')
    archiveSnapshot(cwd, sha, archive)
    writeFileSync(script, probe)
    chmodSync(archive, 0o444)
    chmodSync(script, 0o444)
    const args = buildProbeArgs(name, directory, image)
    dockerStarted = true
    const result = spawnSync('docker', args, {
      cwd,
      timeout: probeTimeoutMs,
      killSignal: 'SIGKILL',
      maxBuffer: 256 * 1024,
      encoding: 'utf8',
    })
    const outcome = probeOutcome(result)
    return {
      sha,
      outcome,
      status: result.status,
      elapsedMs: Math.round(performance.now() - startedAt),
      ...(result.error ? { error: result.error.message } : {}),
      ...(outcome === 'inconclusive'
        ? {
            reason: describeProbeFailure(
              result.status,
              (result.error as NodeJS.ErrnoException | undefined)?.code,
            ),
          }
        : {}),
      stdout: result.stdout?.slice(-4096),
      stderr: result.stderr?.slice(-4096),
    }
  } catch (error) {
    return {
      sha,
      outcome: 'inconclusive' as const,
      reason: 'snapshot preparation failed',
      status: null,
      elapsedMs: Math.round(performance.now() - startedAt),
      error: error instanceof Error ? error.message : String(error),
    }
  } finally {
    if (dockerStarted) {
      spawnSync('docker', ['rm', '-f', name], {
        cwd,
        timeout: 10_000,
        stdio: 'ignore',
      })
    }
    rmSync(directory, { recursive: true, force: true })
  }
}

export function validateCommitPair(base: string, head: string) {
  if (
    !commitId.test(base) ||
    !commitId.test(head) ||
    base.toLowerCase() === head.toLowerCase()
  ) {
    throw new TypeError(
      'Provide distinct full Git commit SHAs for base and head',
    )
  }
}

export function prepareTrustedProbe(options: {
  cwd: string
  image: string
  probe?: Buffer
  nodeTest?: string
  unchangedTest?: string
  base: string
  head: string
}) {
  const { cwd, image, probe, nodeTest, unchangedTest, base, head } = options
  const hasNodeTest = nodeTest !== undefined
  if (hasNodeTest === (probe !== undefined)) {
    throw new TypeError('Provide either --probe or --node-test')
  }
  if (hasNodeTest) {
    if (!unchangedTest) {
      throw new TypeError('--node-test requires --unchanged-test PATH')
    }
    validateNodeTestName(nodeTest)
  }
  if (!imageId.test(image)) {
    throw new TypeError('Provide a local Docker image ID')
  }
  if (probe && (!probe.length || probe.length > maxProbeBytes)) {
    throw new TypeError('Provide a non-empty probe up to 64 KiB')
  }
  const provenance =
    unchangedTest !== undefined
      ? unchangedTestProvenance(cwd, base, head, unchangedTest)
      : undefined
  const trustedProbe = probe ?? buildNodeTestProbe(unchangedTest!, nodeTest!)
  return { trustedProbe, provenance, hasNodeTest }
}

export function checkRegression(options: {
  cwd: string
  base: string
  head: string
  image: string
  probe?: Buffer
  nodeTest?: string
  unchangedTest?: string
}) {
  const { cwd, base, head, image, unchangedTest, nodeTest } = options
  validateCommitPair(base, head)
  const { trustedProbe, provenance, hasNodeTest } = prepareTrustedProbe(options)
  const before = runProbe(cwd, base, image, trustedProbe)
  const after = runProbe(cwd, head, image, trustedProbe)
  const transition = probeTransition(
    before.outcome as Parameters<typeof probeTransition>[0],
    after.outcome as Parameters<typeof probeTransition>[1],
  )
  return {
    advisory: true,
    reproduced: transition === 'regression',
    transition,
    image,
    probeSha256: createHash('sha256').update(trustedProbe).digest('hex'),
    ...(provenance ? { unchangedTest: provenance } : {}),
    ...(hasNodeTest
      ? { nodeTest: { name: nodeTest, path: unchangedTest } }
      : {}),
    before,
    after,
  }
}

export function parseRegressionArgs(args: readonly string[]) {
  return parseArgs({
    args: [...args],
    options: {
      repo: { type: 'string' },
      base: { type: 'string' },
      head: { type: 'string' },
      image: { type: 'string' },
      probe: { type: 'string' },
      'node-test': { type: 'string' },
      'unchanged-test': { type: 'string' },
      expect: { type: 'string', default: 'regression' },
    },
  }).values
}

export function validateRequiredArgs(
  values: ReturnType<typeof parseRegressionArgs>,
) {
  const selectionValid =
    (values.probe === undefined) !== (values['node-test'] === undefined)
  if (!values.base || !values.head || !values.image || !selectionValid) {
    throw new TypeError(
      'Provide --base, --head, --image, and exactly one of --probe or --node-test',
    )
  }
}

export function validateExpectation(expectation: string) {
  if (
    expectation !== 'regression' &&
    expectation !== 'fix' &&
    expectation !== 'clean'
  ) {
    throw new TypeError('--expect must be regression, fix, or clean')
  }
  return expectation
}

export function main(args: readonly string[]): number {
  const values = parseRegressionArgs(args)
  validateRequiredArgs(values)
  const expectation = validateExpectation(values.expect)
  const { repo, base, head, image, probe } = values
  const nodeTest = values['node-test']
  const unchangedTest = values['unchanged-test']
  const result = checkRegression({
    cwd: repo ?? process.cwd(),
    base: base!,
    head: head!,
    image: image!,
    ...(probe !== undefined ? { probe: readFileSync(probe) } : {}),
    ...(nodeTest !== undefined ? { nodeTest } : {}),
    ...(unchangedTest !== undefined ? { unchangedTest } : {}),
  })
  console.log(JSON.stringify(result))
  return matchesProbeExpectation(
    expectation,
    result.before.outcome as Parameters<typeof matchesProbeExpectation>[1],
    result.after.outcome as Parameters<typeof matchesProbeExpectation>[2],
  )
    ? 0
    : 1
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(process.argv.slice(2)), {
    describe:
      'Run one trusted probe or exact Node test on two committed snapshots in offline containers.',
    help: 'Usage: node scripts/pullfrog/check/regression.mts [--repo DIR] --base SHA --head SHA --image sha256:ID (--probe SCRIPT | --node-test NAME --unchanged-test PATH) [--expect regression|fix|clean]',
    mutates: false,
  })
}
