import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'

import { configureAdapter } from '../../../../scripts/pullfrog/adapter.mts'
import {
  checkCompletion,
  main as checkLog,
} from '../../../../scripts/pullfrog/check/finish-reason.mts'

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
  } finally {
    rmSync(cwd, { force: true, recursive: true })
  }
})

it('requires the last completion to match when checking the smoke answer', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-smoke-'))
  const request = 'POST /v1/chat/completions model=llama-server stream=true\n'
  const tool =
    request + '  -> finish_reason=tool_calls expected_output=unmatched\n'
  const answer = request + '  -> finish_reason=stop expected_output=matched\n'
  try {
    expect(() => checkLog([], '')).toThrow('RUNNER_TEMP')
    expect(() => checkCompletion('')).toThrow()
    expect(() => checkCompletion(tool)).not.toThrow()
    expect(() => checkCompletion(answer + tool, true)).toThrow(
      'expected final response',
    )
    writeFileSync(join(cwd, 'aiah-serve.log'), tool + answer)
    expect(() => checkLog(['--expect-answer'], cwd)).not.toThrow()
  } finally {
    rmSync(cwd, { force: true, recursive: true })
  }
})
