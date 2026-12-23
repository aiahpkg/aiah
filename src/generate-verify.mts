/**
 * @file Generate-and-verify reliability loop for code-generation tasks. A small
 *   on-device model produces a well-formed answer only some of the time, so
 *   re-running the same task and keeping the first output that passes a general
 *   oracle collapses that variance. Unlike best-of-N (majority vote over a
 *   discrete key) this returns as soon as one attempt verifies. Exhausted
 *   attempts report failure and preserve the last response for diagnostics.
 */

import type { TaskResult } from './types.mts'

export interface GenerateVerifiedAttempt<T> {
  attempt: number
  feedback?: string | undefined
  result: TaskResult<T>
  verified: boolean
}

export interface GenerateVerifiedRunContext {
  attempt: number
  previousFeedback?: string | undefined
  previousRaw?: string | undefined
}

/**
 * Run `run` up to `attempts` times and return the first result that is `ok`,
 * carries `data`, and passes `verify`. Rejected candidates never become a
 * successful result merely because the attempt budget is exhausted. When a
 * previous attempt fails verification, `diagnose` supplies concrete failure
 * feedback to subsequent retry attempts so greedy-decoding loops can
 * self-correct instead of repeating the same candidate.
 */
export async function generateVerified<T>(
  run: (context: GenerateVerifiedRunContext) => Promise<TaskResult<T>>,
  verify: (data: T) => boolean,
  attempts: number,
  onAttempt?: ((attempt: GenerateVerifiedAttempt<T>) => void) | undefined,
  diagnose?: ((data: T) => string | undefined) | undefined,
): Promise<TaskResult<T>> {
  let last: TaskResult<T> = {
    error: 'model produced no result',
    ok: false,
    raw: '',
  }
  let previousFeedback: string | undefined
  let previousRaw: string | undefined
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    // Attempts are intentionally sequential: each re-ask gets a fresh clone
    // inside the model wrapper, and a stateful backend rejects overlapping use.
    // oxlint-disable-next-line no-await-in-loop -- sequential attempts
    const result = await run({
      attempt: attempt + 1,
      previousFeedback,
      previousRaw,
    })
    last = result
    let verified = false
    let feedback: string | undefined
    if (result.ok && result.data !== undefined) {
      verified = verify(result.data)
      if (verified) {
        onAttempt?.({ attempt: attempt + 1, result, verified })
        return result
      }
      feedback = diagnose?.(result.data)
      last = {
        error: 'model result failed verification',
        model: result.model,
        ok: false,
        raw: result.raw,
      }
    } else if (result.ok) {
      feedback = 'model result has no data to verify'
      last = {
        error: feedback,
        model: result.model,
        ok: false,
        raw: result.raw,
      }
    } else {
      feedback = result.error
    }
    previousFeedback = feedback
    previousRaw = result.raw
    onAttempt?.({
      attempt: attempt + 1,
      ...(feedback !== undefined ? { feedback } : {}),
      result,
      verified,
    })
  }
  return last
}
