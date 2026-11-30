import { execFileSync, spawnSync } from 'node:child_process'
import {
  mkdtempSync,
  mkdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import {
  archiveSnapshot,
  buildNodeTestDriverSource,
  buildProbeArgs,
  checkRegression,
  describeProbeFailure,
  main,
  javascriptString,
  parseRegressionArgs,
  validateCommitPair,
  validateExactGitPath,
  validateNodeTestName,
  validateRequiredArgs,
  matchesProbeExpectation,
  probeOutcome,
  probeTransition,
  unchangedTestProvenance,
} from '../../../scripts/pullfrog/check/regression.mts'

it('mounts only the snapshot and probe in an offline, read-only container', () => {
  const args = buildProbeArgs('probe', '/tmp/input', 'sha256:' + '1'.repeat(64))
  expect(args).toEqual(
    expect.arrayContaining([
      '--pull=never',
      '--network=none',
      '--read-only',
      '--cap-drop=ALL',
      '--security-opt=no-new-privileges',
      '--user=65534:65534',
      '--memory=8g',
      '--cpus=4',
      '--tmpfs=/work:rw,exec,nosuid,nodev,mode=1777,size=6442450944',
      'type=bind,source=/tmp/input/source.tar,destination=/source.tar,readonly',
      'type=bind,source=/tmp/input/probe.sh,destination=/probe.sh,readonly',
    ]),
  )
  expect(args.filter(arg => arg === '--mount')).toHaveLength(2)
  expect(() =>
    buildProbeArgs('probe', '/tmp/input,readonly=false', 'image'),
  ).toThrow('bind mount')
})

it('keeps the probe exit code and only forwards the tails of noisy logs', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-regression-logs-'))
  try {
    execFileSync('tar', ['-cf', 'source.tar', '-T', '/dev/null'], { cwd })
    writeFileSync(
      join(cwd, 'probe.sh'),
      'yes progress | head -c 300000; echo stdout-tail; echo stderr-tail >&2; exit 10',
    )
    const command = buildProbeArgs('probe', '/tmp/input', 'image').at(-1)!
    const run = spawnSync(
      '/bin/sh',
      [
        '-ec',
        command
          .replaceAll('/work/', './')
          .replace(' /source.tar', ' ./source.tar')
          .replace('/bin/sh /probe.sh', '/bin/sh ../probe.sh'),
      ],
      {
        cwd,
        encoding: 'utf8',
        maxBuffer: 16 * 1024,
      },
    )
    expect(run.status).toBe(10)
    expect(run.stdout).toHaveLength(4096)
    expect(run.stdout).toMatch(/stdout-tail\n$/)
    expect(run.stderr).toBe('stderr-tail\n')
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('treats build failures, signals, and timeouts as inconclusive', () => {
  expect(probeOutcome({ status: 0 })).toBe('pass')
  expect(probeOutcome({ status: 10 })).toBe('regression')
  expect(probeOutcome({ status: 1 })).toBe('inconclusive')
  expect(probeOutcome({ status: null })).toBe('inconclusive')
  expect(probeOutcome({ status: 10, error: new Error('timeout') })).toBe(
    'inconclusive',
  )
})

it('rejects symbolic revisions and mutable image tags before execution', () => {
  const input = {
    cwd: '.',
    base: '1'.repeat(40),
    head: '2'.repeat(40),
    image: 'rust:latest',
    probe: Buffer.from('exit 0'),
  }
  expect(() => checkRegression({ ...input, head: 'HEAD' })).toThrow(
    'full Git commit SHAs',
  )
  expect(() => checkRegression(input)).toThrow('local Docker image ID')
})

it('requires an unchanged test path and exactly one probe mode', () => {
  const input = {
    cwd: '.',
    base: '1'.repeat(40),
    head: '2'.repeat(40),
    image: 'sha256:' + '3'.repeat(64),
    nodeTest: 'exact name',
  }
  expect(() => checkRegression(input)).toThrow(
    '--node-test requires --unchanged-test PATH',
  )
  expect(() =>
    checkRegression({
      ...input,
      unchangedTest: 'test/file.test.mjs',
      probe: Buffer.from('exit 0'),
    }),
  ).toThrow('Provide either --probe or --node-test')
})

it('distinguishes a fix from a regression and treats incomplete runs separately', () => {
  expect(probeTransition('pass', 'regression')).toBe('regression')
  expect(probeTransition('regression', 'pass')).toBe('fix')
  expect(probeTransition('pass', 'pass')).toBe('unchanged')
  expect(probeTransition('regression', 'regression')).toBe('unchanged')
  expect(probeTransition('inconclusive', 'pass')).toBe('inconclusive')
})

it('distinguishes a deadline, output overflow, and probe exit failure', () => {
  expect(describeProbeFailure(null, 'ETIMEDOUT')).toBe('deadline exceeded')
  expect(describeProbeFailure(null, 'ENOBUFS')).toBe('output limit exceeded')
  expect(describeProbeFailure(null)).toBe('could not complete')
  expect(describeProbeFailure(2)).toBe('exit status 2')
})

it('requires two passing snapshots for a clean expectation', () => {
  expect(matchesProbeExpectation('clean', 'pass', 'pass')).toBe(true)
  expect(matchesProbeExpectation('clean', 'regression', 'regression')).toBe(
    false,
  )
  expect(matchesProbeExpectation('clean', 'pass', 'regression')).toBe(false)
  expect(matchesProbeExpectation('clean', 'regression', 'pass')).toBe(false)
  expect(matchesProbeExpectation('clean', 'inconclusive', 'pass')).toBe(false)
  expect(matchesProbeExpectation('clean', 'pass', 'inconclusive')).toBe(false)
  expect(matchesProbeExpectation('regression', 'pass', 'regression')).toBe(true)
  expect(matchesProbeExpectation('fix', 'regression', 'pass')).toBe(true)
})

it('keeps a timed result for each snapshot when its commit cannot be prepared', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-regression-missing-'))
  const base = 'a'.repeat(40)
  const head = 'b'.repeat(40)
  try {
    execFileSync('git', ['init', '-q'], { cwd })
    const result = checkRegression({
      cwd,
      base,
      head,
      image: 'sha256:' + '1'.repeat(64),
      probe: Buffer.from('exit 0'),
    })
    expect(result.transition).toBe('inconclusive')
    expect(result.reproduced).toBe(false)
    for (const [snapshot, sha] of [
      [result.before, base],
      [result.after, head],
    ] as const) {
      expect(snapshot).toMatchObject({
        sha,
        outcome: 'inconclusive',
        status: null,
        reason: 'snapshot preparation failed',
        error: 'Cannot resolve commit ' + sha,
      })
      expect(snapshot.elapsedMs).toBeGreaterThanOrEqual(0)
    }
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('rejects an unsupported --expect value before reading the probe', () => {
  expect(() =>
    main([
      '--base',
      '1'.repeat(40),
      '--head',
      '2'.repeat(40),
      '--image',
      'sha256:' + '3'.repeat(64),
      '--probe',
      'unused-probe.sh',
      '--expect',
      'unchanged',
    ]),
  ).toThrow('--expect must be regression, fix, or clean')
})

it('packages the committed bytes even when export attributes omit or rewrite them', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-regression-fixture-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  try {
    git('init', '-q')
    writeFileSync(
      join(cwd, '.gitattributes'),
      '*.rs export-ignore\nversion.txt export-subst\n',
    )
    writeFileSync(join(cwd, 'source.rs'), 'pub fn check() -> bool { true }\n')
    const format = '$Format:%H$\n'
    writeFileSync(join(cwd, 'version.txt'), format)
    git('add', '.')
    git(
      '-c',
      'user.name=Test',
      '-c',
      'user.email=test@example.invalid',
      '-c',
      'commit.gpgsign=false',
      'commit',
      '-qm',
      'fixture',
    )
    const archive = join(cwd, 'snapshot.tar')
    archiveSnapshot(cwd, git('rev-parse', 'HEAD'), archive)
    expect(readFileSync(archive).toString()).toContain(
      'pub fn check() -> bool { true }',
    )
    expect(readFileSync(archive).toString()).toContain(format)
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('records only the same regular literal-path blob across pinned snapshots', () => {
  const parent = mkdtempSync(join(tmpdir(), 'aiah-regression-test-provenance-'))
  const cwd = join(parent, 'nested', 'checkout')
  mkdirSync(cwd, { recursive: true })
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const commit = (message: string) => {
    git('add', '.')
    git(
      '-c',
      'user.name=Test',
      '-c',
      'user.email=test@example.invalid',
      '-c',
      'commit.gpgsign=false',
      'commit',
      '-qm',
      message,
    )
    return git('rev-parse', 'HEAD')
  }
  try {
    git('init', '-q')
    const unchangedPath = 'test/literal[1].test.js'
    const changedPath = 'test/changed.test.js'
    const symlinkPath = 'test/link.test.js'
    mkdirSync(join(cwd, 'test'))
    writeFileSync(join(cwd, unchangedPath), 'assert(true)\n')
    writeFileSync(join(cwd, changedPath), 'assert(true)\n')
    writeFileSync(join(cwd, 'target.js'), 'assert(true)\n')
    symlinkSync('../target.js', join(cwd, symlinkPath))
    const base = commit('base')

    writeFileSync(join(cwd, changedPath), 'assert(false)\n')
    const head = commit('head')

    const provenance = unchangedTestProvenance(cwd, base, head, unchangedPath)
    expect(provenance).toEqual({
      path: unchangedPath,
      baseBlob: expect.stringMatching(/^[a-f0-9]{40}$/),
      headBlob: expect.stringMatching(/^[a-f0-9]{40}$/),
    })
    expect(provenance.baseBlob).toBe(provenance.headBlob)
    expect(() => unchangedTestProvenance(cwd, base, head, changedPath)).toThrow(
      `Tracked test file changed between snapshots: ${changedPath}`,
    )
    expect(() =>
      unchangedTestProvenance(cwd, base, head, 'test/missing.test.js'),
    ).toThrow('Expected one tracked test file')
    expect(() => unchangedTestProvenance(cwd, base, head, symlinkPath)).toThrow(
      'Expected a regular tracked test blob',
    )
    expect(() => unchangedTestProvenance(cwd, base, head, '')).toThrow(
      'Expected an exact relative Git test path',
    )

    expect(() =>
      checkRegression({
        cwd,
        base,
        head,
        image: 'sha256:' + '1'.repeat(64),
        probe: Buffer.from('exit 0'),
        unchangedTest: changedPath,
      }),
    ).toThrow(`Tracked test file changed between snapshots: ${changedPath}`)
    expect(() =>
      checkRegression({
        cwd,
        base,
        head,
        image: 'sha256:' + '1'.repeat(64),
        probe: Buffer.from('exit 0'),
        unchangedTest: '',
      }),
    ).toThrow('Expected an exact relative Git test path')
  } finally {
    rmSync(parent, { recursive: true, force: true })
  }
})

it('runs one exact named Node test and treats unsupported outcomes as inconclusive', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-regression-node-test-'))
  const testPath = 'test/literal [exact].test.mjs'
  const absoluteTestPath = join(cwd, testPath)
  const runnerPath = join(cwd, 'driver.mjs')
  mkdirSync(join(cwd, 'test'))
  const execute = (testName: string) => {
    writeFileSync(runnerPath, buildNodeTestDriverSource(testPath, testName))
    const result = spawnSync(process.execPath, [runnerPath], {
      cwd,
      encoding: 'utf8',
      timeout: 30_000,
    })
    expect(result.status).toBe(0)
    return JSON.parse(result.stdout)
  }
  try {
    writeFileSync(
      absoluteTestPath,
      "import test from 'node:test'\n" +
        "import assert from 'node:assert/strict'\n" +
        "test('retains zero [exact]', () => assert.equal(0, 0))\n" +
        "test('similar name', () => assert.equal(0, 1))\n",
    )
    expect(execute('retains zero [exact]')).toEqual({ outcome: 'pass' })

    writeFileSync(
      absoluteTestPath,
      "import test from 'node:test'\n" +
        "import assert from 'node:assert/strict'\n" +
        "test('retains zero [exact]', () => assert.equal(0, 1))\n",
    )
    expect(execute('retains zero [exact]')).toEqual({
      outcome: 'assertion-failure',
    })

    writeFileSync(
      absoluteTestPath,
      "import test from 'node:test'\n" +
        "test('retains zero [exact]', () => { throw new Error('setup failure') })\n",
    )
    expect(execute('retains zero [exact]')).toMatchObject({
      outcome: 'inconclusive',
      reason: 'non-assertion-failure',
    })

    writeFileSync(
      absoluteTestPath,
      "import test from 'node:test'\n" +
        "test('retains zero [exact]', { skip: true }, () => {})\n",
    )
    expect(execute('retains zero [exact]').outcome).toBe('inconclusive')

    expect(execute('not present')).toMatchObject({
      outcome: 'inconclusive',
      reason: 'no-match',
    })

    writeFileSync(
      absoluteTestPath,
      "import test from 'node:test'\n" +
        "import assert from 'node:assert/strict'\n" +
        "test('retains zero [exact]', () => assert.equal(0, 0))\n" +
        "test('retains zero [exact]', () => assert.equal(0, 0))\n",
    )
    expect(execute('retains zero [exact]')).toMatchObject({
      outcome: 'inconclusive',
      reason: 'duplicate-name',
    })

    writeFileSync(absoluteTestPath, "import test from 'node:test'\ntest(\n")
    expect(execute('retains zero [exact]').outcome).toBe('inconclusive')
    expect(() => buildNodeTestDriverSource(testPath, '')).toThrow(
      'exact Node test name',
    )
    expect(() => buildNodeTestDriverSource(testPath, 'line\nbreak')).toThrow(
      'exact Node test name',
    )
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('validates literal paths, named tests, and commit pairs before replay', () => {
  expect(() => validateExactGitPath('test/a[1].mjs')).not.toThrow()
  expect(() => validateExactGitPath('../test.mjs')).toThrow('exact relative')
  expect(() => validateNodeTestName('')).toThrow()
  expect(() => validateCommitPair('a'.repeat(40), 'A'.repeat(40))).toThrow(
    'distinct full Git commit SHAs',
  )
  const text = 'name \n\'"\u2028\u2029'
  expect(JSON.parse(javascriptString(text))).toBe(text)
})

it('parses native options separately from checking required arguments', () => {
  const args = parseRegressionArgs(['--node-test', 'retains zero [exact]'])
  expect(args['node-test']).toBe('retains zero [exact]')
  expect(() => validateRequiredArgs(args)).toThrow('Provide --base')
})
