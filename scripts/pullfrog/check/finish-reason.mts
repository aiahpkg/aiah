// Check that the local Aiah backend finished a Pullfrog request.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe: 'Check aiah-serve.log completion finish reasons for Pullfrog runs.',
  help: 'Usage: node scripts/pullfrog/check/finish-reason.mts [--expect-answer] [--expect-task-tools]',
  category: 'pullfrog',
  tags: ['pullfrog', 'finish-reason', 'check', 'logs'],
  mutates: false,
}

export interface LoggedChatRequest {
  native: boolean
  completion?: { reason: string; details: string }
}

export function readLoggedChatRequests(log: string): LoggedChatRequest[] {
  const requests = new Map<string, LoggedChatRequest>()
  for (const line of log.split(/\r?\n/)) {
    const start =
      /^POST \/v1\/chat\/completions model=llama-server turns=\d+ tools=\d+ stream=(?:true|false) input~\d+tok( transport=native)? request_id=([\w-]+)$/.exec(
        line,
      )
    if (start) {
      const id = start[2]!
      assert(
        !requests.has(id),
        'Duplicate Aiah request ID in the Pullfrog log.',
      )
      requests.set(id, { native: start[1] !== undefined })
      continue
    }
    const finish =
      /^  -> finish_reason=(stop|length|tool_calls) output~\d+tok(?: (.+))? request_id=([\w-]+)$/.exec(
        line,
      )
    const request = finish && requests.get(finish[3]!)
    if (finish && request) {
      const details = finish[2] ?? ''
      const native =
        details === 'transport=native' ||
        details.startsWith('transport=native ')
      assert.equal(
        native,
        request.native,
        'Aiah completion transport disagrees with its request.',
      )
      assert(
        request.completion === undefined,
        'Duplicate Aiah completion in the Pullfrog log.',
      )
      request.completion = { reason: finish[1]!, details }
    }
  }
  return [...requests.values()]
}

export function completedNativeTools(
  requests: LoggedChatRequest[],
): Set<string> {
  const tools = new Set<string>()
  for (const { native, completion } of requests) {
    if (!native || completion?.reason !== 'tool_calls') {
      continue
    }
    const match = /^transport=native tools=(\[.*\])$/.exec(completion.details)
    assert(match, 'Aiah emitted an invalid native tool completion diagnostic.')
    for (const name of JSON.parse(match[1]!) as string[]) {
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
  const requests = readLoggedChatRequests(log)
  assert(
    requests.some(request => request.completion !== undefined),
    'Pullfrog did not complete an Aiah request.',
  )
  if (expectTaskTools) {
    const tools = completedNativeTools(requests)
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
    const last = requests.at(-1)?.completion
    assert(
      last?.reason === 'stop' &&
        /(?:^| )expected_output=matched$/.test(last.details),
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
  void runMain(() => main(), SCRIPT_META)
}
