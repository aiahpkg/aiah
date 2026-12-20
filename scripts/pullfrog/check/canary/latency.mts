import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Verify Pullfrog canary ordered file reads met request-scoped latency budgets.',
  help: 'Usage: node scripts/pullfrog/check/canary/latency.mts',
  category: 'pullfrog',
  tags: ['pullfrog', 'canary', 'latency', 'check'],
  mutates: false,
}
import { checkToolTrace } from '../tool-trace.mts'

const DEFAULT_FIRST_OUTPUT_BUDGET_MS = 120_000
const DEFAULT_STREAM_BUDGET_MS = 180_000

function budget(name: string, fallback: number): number {
  const value = process.env[name]
  if (value === undefined || value === '') {
    return fallback
  }
  const parsed = Number(value)
  assert(
    Number.isSafeInteger(parsed) && parsed > 0,
    `${name} must be a positive integer number of milliseconds.`,
  )
  return parsed
}

export function checkCanaryLatency(
  log: string,
  paths: { index: string; missing: string; fallback: string },
  limits = {
    firstOutputMs: budget(
      'AIAH_CANARY_FIRST_OUTPUT_MAX_MS',
      DEFAULT_FIRST_OUTPUT_BUDGET_MS,
    ),
    streamDurationMs: budget(
      'AIAH_CANARY_STREAM_MAX_MS',
      DEFAULT_STREAM_BUDGET_MS,
    ),
  },
): void {
  const lines = log.split(/\r?\n/)
  const tracedRequests = checkToolTrace(log, paths)
  const taskRequests = new Set<string>()
  const completions = new Set<string>()
  const firstOutput = new Map<string, number>()
  const streamDuration = new Map<string, number>()
  for (const line of lines) {
    const request =
      /^POST \/v1\/chat\/completions model=llama-server turns=\d+ tools=(\d+) stream=true input~\d+tok transport=native request_id=([\w-]+)$/.exec(
        line,
      )
    if (request && Number(request[1]) > 0) {
      taskRequests.add(request[2]!)
    }
    const finish =
      /^  -> finish_reason=(?:stop|length|tool_calls) output~\d+tok(?: .+)? request_id=([\w-]+)$/.exec(
        line,
      )
    if (finish) {
      completions.add(finish[1]!)
    }
    const first = /^  -> first_output_ms=(\d+) request_id=([\w-]+)$/.exec(line)
    if (first && tracedRequests.has(first[2]!)) {
      assert(
        !firstOutput.has(first[2]!),
        `Duplicate first_output_ms for request ${first[2]}.`,
      )
      firstOutput.set(first[2]!, Number(first[1]))
    }
    const duration = /^  -> stream_duration_ms=(\d+) request_id=([\w-]+)$/.exec(
      line,
    )
    if (duration && tracedRequests.has(duration[2]!)) {
      assert(
        !streamDuration.has(duration[2]!),
        `Duplicate stream_duration_ms for request ${duration[2]}.`,
      )
      streamDuration.set(duration[2]!, Number(duration[1]))
    }
  }
  for (const id of tracedRequests) {
    assert(
      taskRequests.has(id),
      `Canary trace request ${id} was not a native stream.`,
    )
    assert(completions.has(id), `Canary trace request ${id} did not complete.`)
    const first = firstOutput.get(id)
    const duration = streamDuration.get(id)
    assert(
      Number.isSafeInteger(first),
      `Canary first_output_ms is missing for request ${id}.`,
    )
    assert(
      Number.isSafeInteger(duration),
      `Canary stream_duration_ms is missing for request ${id}.`,
    )
    assert(
      first! <= duration!,
      `Canary first output followed stream completion for request ${id}.`,
    )
    assert(
      first! <= limits.firstOutputMs,
      `Canary first output took ${first}ms, over ${limits.firstOutputMs}ms.`,
    )
    assert(
      duration! <= limits.streamDurationMs,
      `Canary stream took ${duration}ms, over ${limits.streamDurationMs}ms.`,
    )
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    const index = JSON.parse(
      readFileSync('.pullfrog-smoke/canary-index.json', 'utf8'),
    ) as {
      fallback: string
      missing: string
    }
    checkCanaryLatency(
      readFileSync(`${process.env['RUNNER_TEMP']}/aiah-serve.log`, 'utf8'),
      {
        ...index,
        index: '.pullfrog-smoke/canary-index.json',
      },
    )
    console.log(
      'Aiah verified the ordered reads and met their request-scoped latency budgets.',
    )
  }, SCRIPT_META)
}
