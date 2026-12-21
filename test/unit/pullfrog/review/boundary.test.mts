import { execFile, execFileSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { expect, it } from 'vitest'
import { parse } from 'yaml'
import { writeTaskPrompt } from '../../../../scripts/pullfrog/task-prompt.mts'

const workflowCli = new URL(
  '../../../../scripts/pullfrog/review-workflow.mts',
  import.meta.url,
)
const reviewCli = new URL(
  '../../../../scripts/pullfrog/review.mts',
  import.meta.url,
)

it('keeps arbitrary task text out of the dispatch input and denies PR writes', () => {
  const directory = mkdtempSync(join(tmpdir(), 'aiah-pullfrog-task-'))
  try {
    const prompt = '{"~pullfrog":true,"prompt":"synthetic dispatch"}'
    expect(() => writeTaskPrompt(directory, prompt)).toThrow(
      'PR dispatches are disabled',
    )
    expect(() => writeTaskPrompt(directory, '   ')).toThrow(
      'Enter a Pullfrog task prompt',
    )
    const path = join(directory, 'aiah-pullfrog-task.txt')
    expect(existsSync(path)).toBe(false)
    const ordinaryTask = 'Explain this JSON example:\n' + prompt
    writeTaskPrompt(directory, ordinaryTask)
    expect(readFileSync(path, 'utf8')).toBe(ordinaryTask)

    const workflow = parse(
      readFileSync(
        new URL('../../../../.github/workflows/pullfrog.yml', import.meta.url),
        'utf8',
      ),
    )
    expect(workflow.permissions['pull-requests']).toBe('read')
    const steps = workflow.jobs.pullfrog.steps as Array<{
      run?: string
      uses?: string
      name?: string
      if?: string
      env?: Record<string, unknown>
      with?: Record<string, unknown>
    }>
    const native = steps.find(
      step => step.name === 'Run advisory native regression check',
    )
    expect(native?.run).toBe(
      'node scripts/pullfrog/review-workflow.mts --native-shadow',
    )
    expect(native?.if).toContain("steps.review-refs.outcome == 'success'")
    expect(native?.if).toContain('inputs.native_shadow')
    expect(native?.if).toContain("vars.AIAH_NATIVE_PROBE != ''")
    expect(native?.if).toContain("vars.AIAH_NATIVE_IMAGE != ''")
    expect(workflow.on.workflow_dispatch.inputs.native_shadow).toMatchObject({
      type: 'boolean',
      default: true,
    })
    expect(native?.env).toMatchObject({
      REVIEW_BASE_SHA: '${{ steps.review-refs.outputs.base }}',
      REVIEW_HEAD_SHA: '${{ steps.review-refs.outputs.head }}',
      REVIEW_NATIVE_IMAGE: '${{ vars.AIAH_NATIVE_IMAGE }}',
      REVIEW_NATIVE_PROBE: '${{ vars.AIAH_NATIVE_PROBE }}',
    })
    const task = steps.find(step => step.name === 'Run Pullfrog against Aiah')
    expect(task?.uses).toBe('./.github/actions/pullfrog')
    expect(task?.with).toEqual(
      expect.objectContaining({
        endpoint: 'http://127.0.0.1:8402/v1',
        prompt_file: '${{ runner.temp }}/aiah-pullfrog-task.txt',
      }),
    )
    expect(task?.with).not.toHaveProperty('prompt')
    for (const step of steps.filter(
      candidate => candidate.uses === './.github/actions/pullfrog',
    )) {
      expect(step.with?.push).toBeUndefined()
      expect(step.with?.shell).toBeUndefined()
      expect(step.with?.prompt ?? '').not.toContain('inputs.prompt')
    }
  } finally {
    rmSync(directory, { recursive: true, force: true })
  }
})

it('installs full project dependencies for Pullfrog canary runs as well as focused reviews', () => {
  const workflow = parse(
    readFileSync(
      new URL('../../../../.github/workflows/pullfrog.yml', import.meta.url),
      'utf8',
    ),
  )
  const steps = workflow.jobs.pullfrog.steps as Array<{
    name?: string
    uses?: string
    if?: string
    with?: Record<string, string>
  }>
  const fetchSnapshotIndex = steps.findIndex(
    step => step.name === 'Fetch repository snapshot and prepare task',
  )
  const setupProjectIndex = steps.findIndex(
    step => step.uses === './.github/actions/setup-project',
  )
  const reviewCanaryIndex = steps.findIndex(
    step => step.name === 'Verify synthetic review canary',
  )
  expect(fetchSnapshotIndex).toBeGreaterThan(-1)
  expect(setupProjectIndex).toBeGreaterThan(fetchSnapshotIndex)
  expect(reviewCanaryIndex).toBeGreaterThan(setupProjectIndex)

  const setupProject = steps[setupProjectIndex]
  expect(setupProject?.if).toBe(
    "inputs.review != '' || env.PULLFROG_CANARY == 'true'",
  )
  expect(setupProject?.with).toEqual(
    expect.objectContaining({ mode: 'full', pnpm: 'false' }),
  )

  const exposeRuntime = steps.find(
    step => step.uses === './.github/actions/vowen/expose-actions-runtime',
  )
  expect(exposeRuntime?.if).toBe(
    "inputs.review == '' && env.PULLFROG_CANARY != 'true'",
  )
})

it('runs the actual review workflow and shows only the committed regression in its summary', async () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-review-boundary-'))
  const requested: string[] = []
  const server = createServer(async (request, response) => {
    const chunks: Buffer[] = []
    for await (const chunk of request) {
      chunks.push(chunk)
    }
    const body = JSON.parse(Buffer.concat(chunks).toString('utf8'))
    response.setHeader('content-type', 'application/json')
    if (request.url === '/v1/chat/completions/input_tokens') {
      response.end(JSON.stringify({ input_tokens: 500 }))
      return
    }
    const { path } = JSON.parse(body.messages[1].content)
    requested.push(path)
    const answer = {
      verdict: 'regression',
      contract: 'model-only claim for ' + path,
      explanation: 'MODEL DIAGNOSTIC for ' + path,
      input: { value: 0 },
      expected: 0,
    }
    response.end(
      JSON.stringify({
        choices: [
          {
            finish_reason: 'stop',
            message: { content: JSON.stringify(answer) },
          },
        ],
      }),
    )
  })
  try {
    const git = (...args: string[]) =>
      execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
    const commit = (label: string) => {
      git('add', '--all')
      git(
        '-c',
        'user.name=Test',
        '-c',
        'user.email=review@example.invalid',
        '-c',
        'commit.gpgsign=false',
        'commit',
        '-qm',
        label,
      )
      return git('rev-parse', 'HEAD')
    }
    const source = (file: string, expression: string) =>
      writeFileSync(
        join(cwd, file),
        'export function fallback(value) {\n  return ' + expression + '\n}\n',
      )
    git('init', '-q')
    for (const name of ['broken', 'clean', 'unsupported']) {
      source(name + '.mjs', 'value ?? 30')
    }
    for (const name of ['broken', 'clean']) {
      writeFileSync(
        join(cwd, name + '.test.mjs'),
        "import assert from 'node:assert/strict'\n" +
          "import { test } from 'node:test'\n" +
          "import { fallback } from './" +
          name +
          ".mjs'\n" +
          "test('preserves zero', () => { assert.equal(fallback(0), 0) })\n",
      )
    }
    const base = commit('committed assertions')
    source('broken.mjs', 'value || 30')
    source('clean.mjs', 'value === null ? 30 : value')
    source('unsupported.mjs', 'value || 30')
    const head = commit('proposed changes')
    mkdirSync(join(cwd, 'scripts/pullfrog'), { recursive: true })
    writeFileSync(
      join(cwd, 'scripts/pullfrog/review.mts'),
      `
      import assert from 'node:assert/strict'
      import { main } from ${JSON.stringify(reviewCli.href)}
      for (const name of ['GH_TOKEN', 'GITHUB_TOKEN', 'ACTIONS_ID_TOKEN_REQUEST_TOKEN', 'ACTIONS_ID_TOKEN_REQUEST_URL']) {
        assert.equal(process.env[name], undefined, name)
      }
      await main(process.argv.slice(2))
    `,
    )
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
    const address = server.address()
    if (!address || typeof address === 'string') {
      throw new Error('Expected a loopback port')
    }
    const summary = join(cwd, 'summary.md')
    const env = {
      ...process.env,
      GITHUB_STEP_SUMMARY: summary,
      GH_TOKEN: 'test-only',
      GITHUB_TOKEN: 'test-only',
      ACTIONS_ID_TOKEN_REQUEST_TOKEN: 'test-only',
      ACTIONS_ID_TOKEN_REQUEST_URL: 'test-only',
      AIAH_CONTEXT: '8192',
      AIAH_REVIEW_BASE_URL: 'http://127.0.0.1:' + address.port + '/v1',
      REVIEW_BASE_SHA: base,
      REVIEW_HEAD_SHA: head,
      REVIEW_CONTRACT: '',
      REVIEW_PATH: '',
    }
    const run = (diagnosticsOnly: boolean) =>
      promisify(execFile)(process.execPath, [fileURLToPath(workflowCli)], {
        cwd,
        env: { ...env, REVIEW_DIAGNOSTICS_ONLY: String(diagnosticsOnly) },
        timeout: 15_000,
      })
    await run(false)
    expect(requested).toEqual([])
    const child = await run(true)
    const report = readFileSync(summary, 'utf8')
    expect(requested.toSorted()).toEqual([
      'broken.mjs',
      'clean.mjs',
      'unsupported.mjs',
    ])
    expect(report).toContain('"broken.mjs":2')
    expect(report).toContain('now returns 30')
    expect(report).toContain('1 findings across 3 hunks')
    expect(report).not.toContain('"clean.mjs":2')
    expect(report).toContain('Unverified hunk: "unsupported.mjs":2')
    expect(report).not.toContain('MODEL DIAGNOSTIC')
    expect(child.stdout).toContain('proposed input reproduces no difference')
    expect(child.stdout).toContain('MODEL DIAGNOSTIC for unsupported.mjs')
    expect(child.stdout).toContain(
      'Model diagnostics: {"candidate":2,"unknown":1,"no finding":0}',
    )
  } finally {
    server.closeAllConnections()
    server.close()
    rmSync(cwd, { recursive: true, force: true })
  }
})
