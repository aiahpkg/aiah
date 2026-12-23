import type { spawnSync } from 'node:child_process'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { describe, expect, it } from 'vitest'
import packageJson from '../../../package.json' with { type: 'json' }
import { loadBotConfig } from '../../../scripts/bot/config.mts'
import {
  heuristicAutoChecks,
  loadCheckResultsFromPath,
  planAutoChecks,
  planFollowUpCheck,
  validatePlannedChecks,
} from '../../../scripts/bot/planner.mts'
import type { CheckRunResult } from '../../../scripts/bot/run-check.mts'
import {
  buildCheckArgv,
  buildScrubbedCheckEnv,
  checkSpecKey,
  revalidateCheckSpec,
  runValidatedCheck,
} from '../../../scripts/bot/run-check.mts'
import {
  buildTemplatePayload,
  parseAndValidateJsonOutput,
  validateCompletionBody,
} from '../../../scripts/boot/metal/serve/schema.mts'

const repoRoot = fileURLToPath(new URL('../../..', import.meta.url))
const config = loadBotConfig(repoRoot)
const HEAD_SHA = 'a'.repeat(40)

function mockModelFetch(
  contentObj: unknown,
  validateOutput = false,
): typeof fetch {
  return async (_url, init) => {
    const reqBody = JSON.parse(String(init?.body ?? '{}')) as Record<
      string,
      unknown
    >
    const validated = validateCompletionBody(reqBody)
    buildTemplatePayload(
      validated.messages,
      validated.responseFormat,
      validated.tools,
      validated.toolChoice,
      validated.parallelToolCalls,
    )
    const content = JSON.stringify(contentObj)
    if (validateOutput && validated.responseFormat !== null) {
      parseAndValidateJsonOutput(content, validated.responseFormat)
    }
    return new Response(
      JSON.stringify({
        choices: [
          {
            message: {
              content,
            },
          },
        ],
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    )
  }
}

describe('aiah-bot auto planner and follow-up planner', () => {
  it('plans up to 3 validated checks, dropping invalid/hallucinated entries and duplicates', async () => {
    const fetchImpl = mockModelFetch({
      checks: [
        { name: 'lint', flags: [] },
        { name: 'rm-rf', flags: [] },
        { name: 'test', file: '../etc/passwd', flags: ['--bail=1'] },
        {
          name: 'test',
          file: 'test/unit/bot/grammar.test.mts',
          flags: ['--bail=1', '--maxWorkers=1'],
        },
        { name: 'lint', flags: [] },
        { name: 'typecheck', flags: [] },
        { name: 'build', flags: [] },
      ],
    })
    const planned = await planAutoChecks(
      'Check the bot parser',
      ['scripts/bot/grammar.mts', 'test/unit/bot/grammar.test.mts'],
      config,
      { endpoint: 'http://127.0.0.1:8402/v1', fetchImpl },
    )
    expect(planned).toEqual([
      { name: 'lint', flags: [] },
      {
        name: 'test',
        file: 'test/unit/bot/grammar.test.mts',
        flags: ['--bail=1', '--maxWorkers=1'],
      },
      { name: 'typecheck', flags: [] },
    ])
  })

  it('caps changed files at 100 and falls back deterministically when model fails', async () => {
    const manyFiles = Array.from({ length: 140 }, (_, i) => `src/file-${i}.mts`)
    let seenFileCount = 0
    const failingFetch: typeof fetch = async (_url, init) => {
      const parsed = JSON.parse(String(init?.body)) as {
        messages: Array<{ content: string }>
      }
      const userPayload = JSON.parse(parsed.messages[1]!.content) as {
        changedFiles: string[]
      }
      seenFileCount = userPayload.changedFiles.length
      return new Response('server error', { status: 500 })
    }
    const planned = await planAutoChecks('Check types', manyFiles, config, {
      endpoint: 'http://127.0.0.1:8402/v1',
      fetchImpl: failingFetch,
    })
    expect(seenFileCount).toBe(100)
    expect(planned.length).toBeGreaterThan(0)
    expect(planned.length).toBeLessThanOrEqual(3)
    expect(planned.some(c => c.name === 'typecheck')).toBe(true)
  })

  it('selects at most 1 different follow-up check and refuses to repeat already-run checks', async () => {
    const initial: CheckRunResult[] = [
      {
        key: checkSpecKey({ name: 'lint', flags: [] }),
        spec: { name: 'lint', flags: [] },
        headSha: HEAD_SHA,
        ok: true,
        exitCode: 0,
        durationMs: 1200,
        output: 'ok',
        truncated: false,
      },
    ]

    const duplicateReply = await planFollowUpCheck(
      'Is everything green?',
      initial,
      ['src/index.mts'],
      config,
      {
        endpoint: 'http://127.0.0.1:8402/v1',
        fetchImpl: mockModelFetch({ followup: { name: 'lint', flags: [] } }),
      },
    )
    expect(duplicateReply).toBeNull()

    const differentReply = await planFollowUpCheck(
      'Is everything green?',
      initial,
      ['src/index.mts'],
      config,
      {
        endpoint: 'http://127.0.0.1:8402/v1',
        fetchImpl: mockModelFetch(
          {
            followup: { name: 'typecheck', flags: [] },
          },
          true,
        ),
      },
    )
    expect(differentReply).toEqual({ name: 'typecheck', flags: [] })

    const nullFollowup = await planFollowUpCheck(
      'Is everything green?',
      initial,
      ['src/index.mts'],
      config,
      {
        endpoint: 'http://127.0.0.1:8402/v1',
        fetchImpl: mockModelFetch({ followup: null }, true),
      },
    )
    expect(nullFollowup).toBeNull()

    expect(
      validatePlannedChecks([{ name: 'typecheck', flags: [] }], config, 1),
    ).toEqual([{ name: 'typecheck', flags: [] }])

    // Custom config without --bail=1 in test.allowFlags still selects the changed test file.
    const noBailConfig = {
      ...config,
      checks: {
        ...config.checks,
        allowed: {
          ...config.checks.allowed,
          test: {
            ...config.checks.allowed['test']!,
            allowFlags: [],
          },
        },
      },
    }
    const heuristic = heuristicAutoChecks(
      ['test/unit/bot/config.test.mts'],
      '',
      noBailConfig,
    )
    expect(heuristic).toContainEqual({
      name: 'test',
      file: 'test/unit/bot/config.test.mts',
      flags: [],
    })

    // Heuristic planner selects typecheck:scripts for scripts/*.mts and check:codify for workflows/schemas/configs.
    const scriptsHeuristic = heuristicAutoChecks(
      ['scripts/bot/planner.mts'],
      '',
      config,
    )
    expect(scriptsHeuristic.map(c => c.name)).toContain('typecheck:scripts')
    expect(scriptsHeuristic.map(c => c.name)).toContain('lint')

    const codifyHeuristic = heuristicAutoChecks(
      ['.github/workflows/aiah-bot.yml', 'schemas/bench-pulk-setup.json'],
      'verify codify guardrails',
      config,
    )
    expect(codifyHeuristic.map(c => c.name)).toContain('check:codify')

    for (const governedFile of [
      'pnpm-workspace.yaml',
      '.oxfmtrc.json',
      '.pulk/snippets.lock.json',
      'patches/brace-expansion.patch',
    ]) {
      expect(
        heuristicAutoChecks([governedFile], '', config).map(c => c.name),
      ).toContain('check:codify')
    }

    // loadCheckResultsFromPath skips invalid JSON and sorts deterministically.
    const tmp = mkdtempSync(path.join(os.tmpdir(), 'aiah-results-'))
    try {
      writeFileSync(path.join(tmp, 'bad.json'), '{not-json', 'utf8')
      writeFileSync(path.join(tmp, 'other.json'), '{"foo":1}', 'utf8')
      writeFileSync(
        path.join(tmp, 'b.json'),
        JSON.stringify({ ...initial[0], key: 'typecheck' }),
        'utf8',
      )
      writeFileSync(
        path.join(tmp, 'a.json'),
        JSON.stringify(initial[0]),
        'utf8',
      )
      const loaded = loadCheckResultsFromPath(tmp)
      expect(loaded.map(r => r.key)).toEqual(['lint', 'typecheck'])
    } finally {
      rmSync(tmp, { recursive: true, force: true })
    }
  })
})

describe('aiah-bot isolated check runner', () => {
  it('scrubs GitHub, Actions, cloud key, and secret tokens from the child environment', () => {
    const clean = buildScrubbedCheckEnv({
      PATH: '/usr/bin:/bin',
      HOME: '/home/runner',
      GITHUB_TOKEN: 'ghs_secret',
      GITHUB_ENV: '/tmp/github_env',
      GITHUB_PATH: '/tmp/github_path',
      GITHUB_OUTPUT: '/tmp/github_output',
      GITHUB_STATE: '/tmp/github_state',
      GITHUB_STEP_SUMMARY: '/tmp/github_summary',
      GH_TOKEN: 'ghp_secret',
      ACTIONS_RUNTIME_TOKEN: 'eyJ_secret',
      ACTIONS_RUNTIME_URL: 'https://pipelines.actions.githubusercontent.com/',
      ACTIONS_RESULTS_URL: 'https://results.actions.githubusercontent.com/',
      ACTIONS_CACHE_MODE: 'v2',
      ACTIONS_ID_TOKEN_REQUEST_TOKEN: 'oidc_secret',
      AIAH_PR_BOT_PRIVATE_KEY: '-----BEGIN PRIVATE KEY-----',
      AWS_SECRET_ACCESS_KEY: 'aws_secret',
      OPENAI_API_KEY: 'sk-test',
      NPM_TOKEN: 'npm_secret',
      CUSTOM_API_SECRET: 'xyz',
      NODE_ENV: 'test',
    })
    expect(clean['PATH']).toBe('/usr/bin:/bin')
    expect(clean['NODE_ENV']).toBe('test')
    expect(clean['CI']).toBe('true')
    expect(clean['GITHUB_TOKEN']).toBeUndefined()
    expect(clean['GITHUB_ENV']).toBeUndefined()
    expect(clean['GITHUB_PATH']).toBeUndefined()
    expect(clean['GITHUB_OUTPUT']).toBeUndefined()
    expect(clean['GITHUB_STATE']).toBeUndefined()
    expect(clean['GITHUB_STEP_SUMMARY']).toBeUndefined()
    expect(clean['GH_TOKEN']).toBeUndefined()
    expect(clean['ACTIONS_RUNTIME_TOKEN']).toBeUndefined()
    expect(clean['ACTIONS_RUNTIME_URL']).toBeUndefined()
    expect(clean['ACTIONS_RESULTS_URL']).toBeUndefined()
    expect(clean['ACTIONS_CACHE_MODE']).toBeUndefined()
    expect(clean['ACTIONS_ID_TOKEN_REQUEST_TOKEN']).toBeUndefined()
    expect(clean['AIAH_PR_BOT_PRIVATE_KEY']).toBeUndefined()
    expect(clean['AWS_SECRET_ACCESS_KEY']).toBeUndefined()
    expect(clean['OPENAI_API_KEY']).toBeUndefined()
    expect(clean['NPM_TOKEN']).toBeUndefined()
    expect(clean['CUSTOM_API_SECRET']).toBeUndefined()
  })

  it('re-validates specs and runs argv without passing tokens to the subprocess', () => {
    const { spec, entry } = revalidateCheckSpec(
      {
        name: 'test',
        file: 'test/unit/bot/config.test.mts',
        flags: ['--bail=1'],
      },
      config,
    )
    expect(buildCheckArgv(spec, entry)).toEqual([
      'pnpm',
      'exec',
      'vitest',
      'run',
      '--bail=1',
      'test/unit/bot/config.test.mts',
    ])

    let capturedEnv: NodeJS.ProcessEnv | undefined
    let capturedCmd = ''
    let capturedArgs: readonly string[] = []
    const result = runValidatedCheck({ name: 'lint', flags: [] }, config, {
      headSha: HEAD_SHA,
      env: { PATH: '/usr/bin', GITHUB_TOKEN: 'must-not-leak' },
      spawnImpl: ((
        cmd: string,
        args: readonly string[],
        opts: { env?: NodeJS.ProcessEnv },
      ) => {
        capturedCmd = cmd
        capturedArgs = args
        capturedEnv = opts.env
        return { status: 0, stdout: '0 warnings, 0 errors\n', stderr: '' }
      }) as unknown as typeof spawnSync,
    })
    expect(capturedCmd).toBe('pnpm')
    expect(capturedArgs).toEqual(['run', 'lint'])
    expect(capturedEnv?.['GITHUB_TOKEN']).toBeUndefined()
    expect(result.ok).toBe(true)
    expect(result.exitCode).toBe(0)
    expect(result.headSha).toBe(HEAD_SHA)

    // Records runner error details (e.g. ETIMEDOUT) and signal termination (e.g. SIGKILL).
    const timedOut = runValidatedCheck({ name: 'lint', flags: [] }, config, {
      headSha: HEAD_SHA,
      spawnImpl: (() => ({
        status: null,
        stdout: '',
        stderr: '',
        error: new Error('spawnSync pnpm ETIMEDOUT'),
      })) as unknown as typeof spawnSync,
    })
    expect(timedOut.ok).toBe(false)
    expect(timedOut.output).toContain('ETIMEDOUT')

    const killed = runValidatedCheck({ name: 'lint', flags: [] }, config, {
      headSha: HEAD_SHA,
      spawnImpl: (() => ({
        status: null,
        signal: 'SIGKILL',
        stdout: '',
        stderr: '',
      })) as unknown as typeof spawnSync,
    })
    expect(killed.ok).toBe(false)
    expect(killed.output).toContain('SIGKILL')
  })

  it('executes scripts/bot/run-check.mts as a standalone CLI subprocess and scrubs tokens', () => {
    const tmp = mkdtempSync(path.join(os.tmpdir(), 'aiah-check-cli-'))
    try {
      const cfgPath = path.join(tmp, 'bot.json')
      const outPath = path.join(tmp, 'result.json')
      const cliConfig = {
        ...config,
        checks: {
          ...config.checks,
          allowed: {
            ...config.checks.allowed,
            lint: {
              command: [
                process.execPath,
                '-e',
                'console.log("TOK=" + (process.env.GITHUB_TOKEN || "SCRUBBED"))',
              ],
              allowSingleFile: false,
              allowFlags: [],
              description: 'Verify scrubbed child env',
            },
          },
        },
      }
      writeFileSync(cfgPath, JSON.stringify(cliConfig), 'utf8')
      execFileSync(
        process.execPath,
        [
          path.join(repoRoot, 'scripts/bot/run-check.mts'),
          '--config',
          cfgPath,
          '--spec',
          JSON.stringify({ name: 'lint', flags: [] }),
          '--head-sha',
          HEAD_SHA,
          '--out',
          outPath,
        ],
        {
          cwd: tmp,
          env: {
            ...process.env,
            GITHUB_TOKEN: 'must-never-leak',
            ACTIONS_RUNTIME_TOKEN: 'must-never-leak-either',
          },
        },
      )
      const written = JSON.parse(
        readFileSync(outPath, 'utf8'),
      ) as CheckRunResult
      expect(written.ok).toBe(true)
      expect(written.headSha).toBe(HEAD_SHA)
      expect(written.output).toContain('TOK=SCRUBBED')
    } finally {
      rmSync(tmp, { recursive: true, force: true })
    }
  })

  it('spawns scripts/bot/planner.mts and run-check.mts CLI metadata and end-to-end initial/followup planning', () => {
    const plannerScript = path.join(repoRoot, 'scripts/bot/planner.mts')
    const runCheckScript = path.join(repoRoot, 'scripts/bot/run-check.mts')

    for (const [script, expectedName] of [
      [plannerScript, 'planner.mts'],
      [runCheckScript, 'run-check.mts'],
    ] as const) {
      const desc = execFileSync(
        process.execPath,
        [script, '--describe', '--json'],
        { cwd: repoRoot, encoding: 'utf8' },
      )
      expect(JSON.parse(desc)).toMatchObject({
        name: expectedName,
        version: packageJson.version,
      })
      const help = execFileSync(process.execPath, [script, '--help'], {
        cwd: repoRoot,
        encoding: 'utf8',
      })
      expect(help).toContain('Usage: node scripts/bot/')
    }

    // requiresBuild runs build first when dist/ is absent and short-circuits on build failure.
    const tmpNoDist = mkdtempSync(path.join(os.tmpdir(), 'aiah-req-build-'))
    try {
      const cmds: string[] = []
      const failedBuild = runValidatedCheck(
        { name: 'check:package', flags: [] },
        config,
        {
          cwd: tmpNoDist,
          headSha: HEAD_SHA,
          spawnImpl: ((cmd: string, args: readonly string[]) => {
            cmds.push([cmd, ...args].join(' '))
            return { status: 1, stdout: '', stderr: 'build failed\n' }
          }) as unknown as typeof spawnSync,
        },
      )
      expect(cmds).toEqual(['pnpm run build'])
      expect(failedBuild.ok).toBe(false)
      expect(failedBuild.output).toContain('build failed')
    } finally {
      rmSync(tmpNoDist, { recursive: true, force: true })
    }

    const tmp = mkdtempSync(path.join(os.tmpdir(), 'aiah-planner-cli-'))
    try {
      const outInitial = path.join(tmp, 'out-initial')
      const outFollowup = path.join(tmp, 'out-followup')
      const resultsDir = path.join(tmp, 'results')
      const preloadPath = path.join(tmp, 'mock-model.mjs')

      writeFileSync(
        preloadPath,
        `globalThis.fetch = async (_url, init) => {
  const req = JSON.parse(String(init?.body ?? '{}'));
  const schemaName = req?.response_format?.json_schema?.name;
  const content = schemaName === 'auto_checks_plan'
    ? JSON.stringify({ checks: [{ name: 'lint', flags: [] }, { name: 'typecheck', flags: [] }] })
    : JSON.stringify({ followup: { name: 'build', flags: [] } });
  return new Response(JSON.stringify({ choices: [{ message: { content } }] }), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
};
`,
        'utf8',
      )

      const initStdout = execFileSync(
        process.execPath,
        [
          '--import',
          pathToFileURL(preloadPath).href,
          plannerScript,
          'initial',
          '--endpoint',
          'http://127.0.0.1:8402/v1',
          '--question',
          'Verify lint and types',
        ],
        {
          cwd: repoRoot,
          encoding: 'utf8',
          env: { ...process.env, GITHUB_OUTPUT: outInitial },
        },
      )
      expect(JSON.parse(initStdout)).toEqual([
        { name: 'lint', flags: [] },
        { name: 'typecheck', flags: [] },
      ])
      const initGhOut = readFileSync(outInitial, 'utf8')
      expect(initGhOut).toContain('has_checks=true\n')

      writeFileSync(
        resultsDir + '.json',
        JSON.stringify({
          key: 'lint',
          spec: { name: 'lint', flags: [] },
          headSha: HEAD_SHA,
          ok: true,
          exitCode: 0,
          durationMs: 1000,
          output: 'ok',
          truncated: false,
        }),
        'utf8',
      )

      const followStdout = execFileSync(
        process.execPath,
        [
          '--import',
          pathToFileURL(preloadPath).href,
          plannerScript,
          'followup',
          '--endpoint',
          'http://127.0.0.1:8402/v1',
          '--results',
          resultsDir + '.json',
          '--question',
          'Verify build next',
        ],
        {
          cwd: repoRoot,
          encoding: 'utf8',
          env: { ...process.env, GITHUB_OUTPUT: outFollowup },
        },
      )
      expect(JSON.parse(followStdout)).toEqual({ name: 'build', flags: [] })
      const followGhOut = readFileSync(outFollowup, 'utf8')
      expect(followGhOut).toContain('has_followup=true\n')
    } finally {
      rmSync(tmp, { recursive: true, force: true })
    }
  })
})
