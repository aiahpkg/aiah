import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Confirm ordered index, missing-read, and fallback-read tool trace in aiah-serve.log.',
  help: 'Usage: node scripts/pullfrog/check/tool-trace.mts',
  category: 'pullfrog',
  tags: ['pullfrog', 'tool-trace', 'canary', 'check'],
  mutates: false,
}

export function hash(value: string): string {
  return createHash('sha256').update(value).digest('hex').slice(0, 16)
}

export function checkToolTrace(
  log: string,
  paths: { index: string; missing: string; fallback: string },
): ReadonlySet<string> {
  const events = log
    .split(/\r?\n/)
    .filter(line => line.startsWith('  -> tool_trace '))
    .map(line => {
      const match =
        /^  -> tool_trace seq=(\d+) call_sha256=([a-f\d]{16}) tool=read path_sha256=([a-f\d]{16}) outcome=(success|missing) request_id=([\w-]+)$/.exec(
          line,
        )
      assert(match, 'Aiah emitted a malformed tool trace diagnostic.')
      return {
        call: match[2],
        outcome: match[4],
        path: match[3],
        requestId: match[5]!,
        seq: Number(match[1]),
      }
    })
  assert(
    events.every(
      (event, index) =>
        Number.isSafeInteger(event.seq) &&
        event.seq > (events[index - 1]?.seq ?? 0),
    ),
    'Aiah tool trace sequence numbers must strictly increase.',
  )
  const expected = [
    { path: hash(paths.index), outcome: 'success' },
    { path: hash(paths.missing), outcome: 'missing' },
    { path: hash(paths.fallback), outcome: 'success' },
  ]
  const relevant = events.filter(event =>
    expected.some(item => item.path === event.path),
  )
  assert.equal(
    relevant.length,
    expected.length,
    'Each canary path must have exactly one read result.',
  )
  assert.equal(
    new Set(relevant.map(event => event.call)).size,
    relevant.length,
    'Each tool result must have a unique call ID.',
  )
  assert.deepEqual(
    relevant.map(event => [event.path, event.outcome]),
    [
      [expected[0]!.path, expected[0]!.outcome],
      [expected[1]!.path, expected[1]!.outcome],
      [expected[2]!.path, expected[2]!.outcome],
    ],
    'Pullfrog did not read the index, encounter the expected missing path, then read the fallback in order.',
  )
  assert(
    !log.includes(paths.index) &&
      !log.includes(paths.missing) &&
      !log.includes(paths.fallback),
  )
  return new Set(relevant.map(event => event.requestId))
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    const index = JSON.parse(
      readFileSync('.pullfrog-smoke/canary-index.json', 'utf8'),
    ) as { fallback: string; missing: string }
    checkToolTrace(
      readFileSync(`${process.env['RUNNER_TEMP']}/aiah-serve.log`, 'utf8'),
      {
        fallback: index.fallback,
        index: '.pullfrog-smoke/canary-index.json',
        missing: index.missing,
      },
    )
    console.log(
      'Aiah confirmed the ordered index, missing-read, and fallback-read trace.',
    )
  }, SCRIPT_META)
}
