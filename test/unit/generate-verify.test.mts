import { describe, expect, it } from 'vitest'

import { generateVerified } from '../../src/generate-verify.mts'
import type { TaskResult } from '../../src/types.mts'

function ok(data: number): TaskResult<number> {
  return { data, ok: true, raw: String(data) }
}

function fail(error: string): TaskResult<number> {
  return { error, ok: false, raw: '' }
}

describe('generateVerified', () => {
  it('returns the first result that verifies', async () => {
    const queue: Array<TaskResult<number>> = [ok(1), ok(2), ok(3)]
    let calls = 0
    const result = await generateVerified(
      async () => {
        calls += 1
        return queue.shift()!
      },
      data => data >= 2,
      5,
    )
    expect(result).toEqual(ok(2))
    // Stops as soon as an attempt verifies rather than exhausting `attempts`.
    expect(calls).toBe(2)
  })

  it('records first-attempt and eventual acceptance separately', async () => {
    const observed: Array<{ attempt: number; verified: boolean }> = []
    const queue: Array<TaskResult<number>> = [ok(1), ok(2)]
    await generateVerified(
      async () => queue.shift()!,
      data => data === 2,
      5,
      ({ attempt, verified }) => observed.push({ attempt, verified }),
    )
    expect(observed).toEqual([
      { attempt: 1, verified: false },
      { attempt: 2, verified: true },
    ])
  })

  it('rejects the last candidate when none verifies', async () => {
    const queue: Array<TaskResult<number>> = [ok(1), fail('boom'), ok(2)]
    const result = await generateVerified(
      async () => queue.shift()!,
      () => false,
      3,
    )
    expect(result.ok).toBe(false)
    expect(result.data).toBeUndefined()
    expect(result.raw).toBe('2')
  })

  it('returns the last result when no attempt is ok', async () => {
    const queue: Array<TaskResult<number>> = [fail('a'), fail('b'), fail('c')]
    const result = await generateVerified(
      async () => queue.shift()!,
      () => true,
      3,
    )
    expect(result).toEqual(fail('c'))
  })

  it('runs a single attempt and returns it when it verifies', async () => {
    let calls = 0
    const result = await generateVerified(
      async () => {
        calls += 1
        return ok(42)
      },
      data => data === 42,
      1,
    )
    expect(result).toEqual(ok(42))
    expect(calls).toBe(1)
  })

  it('rejects an unverified single attempt', async () => {
    const result = await generateVerified(
      async () => ok(7),
      () => false,
      1,
    )
    expect(result.ok).toBe(false)
    expect(result.data).toBeUndefined()
    expect(result.raw).toBe('7')
  })

  it('rejects an ok result with no data and reports that verification could not run', async () => {
    const observed: Array<{ attempt: number; verified: boolean }> = []
    const result = await generateVerified(
      async () => ({ ok: true, raw: 'empty result' }),
      () => true,
      1,
      ({ attempt, verified }) => observed.push({ attempt, verified }),
    )
    expect(result).toEqual({
      error: 'model result has no data to verify',
      model: undefined,
      ok: false,
      raw: 'empty result',
    })
    expect(observed).toEqual([{ attempt: 1, verified: false }])
  })

  it('passes deterministic verifier feedback to retry attempts so greedy loops can self-correct', async () => {
    const seenFeedback: Array<string | undefined> = []
    const observed: Array<{
      attempt: number
      feedback?: string | undefined
      verified: boolean
    }> = []
    const result = await generateVerified(
      async ({ attempt, previousFeedback }) => {
        seenFeedback.push(previousFeedback)
        if (attempt === 1) {
          return ok(1)
        }
        if (attempt === 2) {
          return fail('transient parse error')
        }
        return ok(10)
      },
      data => data >= 10,
      4,
      entry =>
        observed.push({
          attempt: entry.attempt,
          feedback: entry.feedback,
          verified: entry.verified,
        }),
      data => `value ${data} must be >= 10`,
    )
    expect(result).toEqual(ok(10))
    expect(seenFeedback).toEqual([
      undefined,
      'value 1 must be >= 10',
      'transient parse error',
    ])
    expect(observed).toEqual([
      { attempt: 1, feedback: 'value 1 must be >= 10', verified: false },
      { attempt: 2, feedback: 'transient parse error', verified: false },
      { attempt: 3, feedback: undefined, verified: true },
    ])
  })
})
