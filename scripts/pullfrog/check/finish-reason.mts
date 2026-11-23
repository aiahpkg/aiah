// Check that the local Aiah backend finished a Pullfrog request.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import { isMainModule } from '../../../src/is-main-module.mts'

export function completedNativeTools(log: string): Set<string> {
  const tools = new Set<string>()
  for (const [, list] of log.matchAll(
    /^  -> finish_reason=tool_calls output~\d+tok transport=native tools=(\[.*\])$/gm,
  )) {
    for (const name of JSON.parse(list!) as string[]) {
      tools.add(name)
    }
  }
  return tools
}

export function checkCompletion(
  log: string,
  expectAnswer = false,
  expectTaskTools = false,
): void {
  assert.match(
    log,
    /^POST \/v1\/chat\/completions model=llama-server .*\n(?:[\s\S]*?\n)?  -> finish_reason=\S+/m,
  )
  if (expectTaskTools) {
    const tools = completedNativeTools(log)
    assert(
      tools.size > 0,
      'Pullfrog did not use native tool calling through Aiah.',
    )
    assert(
      tools.has('read'),
      'Pullfrog did not call the read tool through Aiah.',
    )
    assert(
      tools.has('pullfrog_set_output'),
      'Pullfrog did not call the structured output tool through Aiah.',
    )
  }
  if (expectAnswer) {
    const lastRequest = log.lastIndexOf(
      'POST /v1/chat/completions model=llama-server ',
    )
    assert.match(
      log.slice(lastRequest),
      /^  -> finish_reason=stop .* expected_output=matched$/m,
      'Pullfrog did not return the expected final response.',
    )
  }
}

export function main(
  args = process.argv.slice(2),
  runnerTemp = process.env.RUNNER_TEMP,
): void {
  assert(
    runnerTemp,
    'Set RUNNER_TEMP to the directory containing aiah-serve.log',
  )
  checkCompletion(
    readFileSync(join(runnerTemp, 'aiah-serve.log'), 'utf8'),
    args.includes('--expect-answer'),
    args.includes('--expect-task-tools'),
  )
}

if (isMainModule(import.meta.url)) {
  main()
}
