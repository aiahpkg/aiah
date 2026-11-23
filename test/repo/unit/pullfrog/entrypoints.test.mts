import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, it, vi } from 'vitest'

import { configureAdapter } from '../../../../scripts/pullfrog/adapter.mts'
import {
  checkCompletion,
  main as checkLog,
} from '../../../../scripts/pullfrog/check/finish-reason.mts'
import { checkTaskResult } from '../../../../scripts/pullfrog/check/task-result.mts'
import { FIXTURE_PATH } from '../../../../scripts/pullfrog/smoke/fixture.mts'

it('writes the matching OpenCode provider configuration and rejects missing inputs', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-adapter-'))
  try {
    const envFile = join(cwd, 'env')
    expect(() => configureAdapter({}, cwd)).toThrow('GITHUB_ENV')
    expect(() => configureAdapter({ GITHUB_ENV: envFile }, cwd)).toThrow(
      'AIAH_CONTEXT',
    )
    expect(() =>
      configureAdapter({ GITHUB_ENV: envFile, AIAH_CONTEXT: 'oops' }, cwd),
    ).toThrow('AIAH_CONTEXT')
    configureAdapter({ GITHUB_ENV: envFile, AIAH_CONTEXT: '2400' }, cwd)
    expect(readFileSync(envFile, 'utf8')).toContain(
      'OPENAI_COMPATIBLE_CONTEXT=2400\n',
    )
    expect(
      JSON.parse(readFileSync(join(cwd, '.opencode/opencode.json'), 'utf8')),
    ).toMatchObject({
      agent: { build: { permission: { '*': 'deny', read: 'allow' } } },
    })
    configureAdapter(
      {
        GITHUB_ENV: envFile,
        AIAH_CONTEXT: '2400',
        PULLFROG_TOOL_SMOKE: 'true',
      },
      cwd,
    )
    expect(
      JSON.parse(readFileSync(join(cwd, '.opencode/opencode.json'), 'utf8')),
    ).toMatchObject({
      agent: {
        build: {
          permission: {
            '*': 'deny',
            read: 'allow',
            pullfrog_set_output: 'allow',
          },
        },
      },
    })
  } finally {
    rmSync(cwd, { force: true, recursive: true })
  }
})

it('requires the last completion to match when checking the smoke answer', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-smoke-'))
  const request = (id: string, native = false) =>
    `POST /v1/chat/completions model=llama-server turns=1 tools=1 stream=true input~7tok${native ? ' transport=native' : ''} request_id=${id}\n`
  const finish = (id: string, details: string) =>
    `  -> finish_reason=${details} request_id=${id}\n`
  const matched = finish('answer', 'stop output~6tok expected_output=matched')
  const tool =
    request('read', true) +
    finish(
      'read',
      'tool_calls output~6tok transport=native tools=["read","list"]',
    )
  const genericRead =
    request('generic-read') +
    finish('generic-read', 'tool_calls output~6tok tool=read')
  const outputFinish = finish(
    'output',
    'tool_calls output~6tok transport=native tools=["pullfrog_set_output"]',
  )
  const outputTool = request('output', true) + outputFinish
  const answer = request('answer') + matched
  try {
    expect(() => checkLog([], '')).toThrow('RUNNER_TEMP')
    expect(() => checkCompletion('')).toThrow()
    expect(() => checkCompletion(tool)).not.toThrow()
    expect(() => checkCompletion(tool + outputTool, false, true)).not.toThrow()
    expect(() => checkCompletion(answer, false, true)).toThrow(
      'native tool calling',
    )
    expect(() => checkCompletion(outputTool, false, true)).toThrow('read tool')
    expect(() =>
      checkCompletion(outputTool + genericRead, false, true),
    ).toThrow('read tool')
    expect(() => checkCompletion(tool, false, true)).toThrow(
      'structured output tool',
    )
    expect(() => checkCompletion(answer + tool, true)).toThrow(
      'expected final response',
    )
    expect(() => checkCompletion(answer + request('later'), true)).toThrow(
      'expected final response',
    )
    expect(() =>
      checkCompletion(request('answer') + request('later') + matched, true),
    ).toThrow('expected final response')
    expect(() => checkCompletion(tool + outputFinish, false, true)).toThrow(
      'structured output tool',
    )
    expect(() => checkCompletion(request('unrelated') + matched)).toThrow(
      'did not complete an Aiah request',
    )
    expect(() => checkCompletion(request('answer', true) + matched)).toThrow(
      'transport disagrees',
    )
    writeFileSync(join(cwd, 'aiah-serve.log'), tool + answer)
    expect(() => checkLog(['--expect-answer'], cwd)).not.toThrow()
  } finally {
    rmSync(cwd, { force: true, recursive: true })
  }
})

it('requires the exact answer read from the task smoke fixture', () => {
  const fixture = JSON.stringify({
    answer: 'randomized-value',
    source: '.pullfrog-smoke/fixture.json',
  })
  expect(() =>
    checkTaskResult(
      JSON.stringify({
        answer: 'randomized-value',
        source: '.pullfrog-smoke/fixture.json',
      }),
      fixture,
    ),
  ).not.toThrow()
  for (const result of [
    undefined,
    '',
    'refused',
    JSON.stringify({
      answer: 'guessed',
      source: '.pullfrog-smoke/fixture.json',
    }),
    JSON.stringify({
      answer: fixture,
      source: '.pullfrog-smoke/fixture.json',
    }),
    JSON.stringify({ answer: 'randomized-value' }),
    JSON.stringify({
      answer: 'randomized-value',
      source: '.pullfrog-smoke/fixture.json',
      extra: true,
    }),
  ]) {
    expect(() => checkTaskResult(result, fixture)).toThrow()
  }
})

it('runs the adapter, context resolver, and completion checker as CLI entrypoints', async () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-entrypoints-'))
  const originalArgs = process.argv
  const originalCwd = process.cwd()
  const output = vi.spyOn(console, 'log').mockImplementation(() => {})
  const scriptPath = (name: string) =>
    fileURLToPath(
      new URL('../../../../scripts/pullfrog/' + name, import.meta.url),
    )
  try {
    vi.stubEnv('AIAH_CONTEXT', '2400')
    vi.stubEnv('GITHUB_ENV', join(cwd, 'env'))
    vi.stubEnv('RUNNER_TEMP', cwd)
    writeFileSync(
      join(cwd, 'aiah-serve.log'),
      'POST /v1/chat/completions model=llama-server turns=1 tools=0 stream=true input~5tok request_id=cli\n' +
        '  -> finish_reason=stop output~6tok expected_output=matched request_id=cli\n',
    )
    process.argv = [process.execPath, scriptPath('context.mts'), '--focused']
    vi.resetModules()
    await import('../../../../scripts/pullfrog/context.mts')
    expect(output).toHaveBeenCalledWith('AIAH_CONTEXT=2400')
    process.argv = [
      process.execPath,
      scriptPath('check/finish-reason.mts'),
      '--expect-answer',
    ]
    await expect(
      import('../../../../scripts/pullfrog/check/finish-reason.mts'),
    ).resolves.toBeDefined()
    process.chdir(cwd)
    process.argv = [process.execPath, scriptPath('smoke/fixture.mts')]
    vi.resetModules()
    await import('../../../../scripts/pullfrog/smoke/fixture.mts')
    const fixture = readFileSync(join(cwd, FIXTURE_PATH), 'utf8')
    expect(JSON.parse(fixture)).toMatchObject({
      answer: expect.stringMatching(/^[\da-f-]{36}$/),
      source: FIXTURE_PATH,
    })
    vi.stubEnv('PULLFROG_RESULT', fixture)
    process.argv = [process.execPath, scriptPath('check/task-result.mts')]
    await import('../../../../scripts/pullfrog/check/task-result.mts')
    expect(output).toHaveBeenCalledWith(
      'Pullfrog returned the schema-checked value read from the smoke fixture.',
    )
    process.argv = [process.execPath, scriptPath('adapter.mts')]
    await import('../../../../scripts/pullfrog/adapter.mts')
    expect(readFileSync(join(cwd, 'env'), 'utf8')).toContain(
      'OPENAI_COMPATIBLE_CONTEXT=2400',
    )
  } finally {
    process.chdir(originalCwd)
    process.argv = originalArgs
    vi.unstubAllEnvs()
    rmSync(cwd, { force: true, recursive: true })
  }
})
