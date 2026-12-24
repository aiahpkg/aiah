import { EventEmitter } from 'node:events'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { PassThrough } from 'node:stream'
import { afterEach, describe, expect, it } from 'vitest'

import {
  MULTIREQ_OP_COMMIT_SPEC,
  MULTIREQ_OP_RESET_SLOT,
  MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
  MULTIREQ_STATUS_DONE,
} from '../../../../../scripts/boot/metal/guest.mts'
import type {
  MultiReqWaveInput,
  MultiReqWaveOutput,
} from '../../../../../scripts/boot/metal/guest.mts'
import { MetalAdapter } from '../../../../../scripts/boot/metal/serve/adapter.mts'
import type {
  BatchCompletionRequest,
  BatchSlotHandle,
  BatchWaveStats,
  ContinuousBatchExecutor,
} from '../../../../../scripts/boot/metal/serve/adapter.mts'
import {
  ContinuousBatchScheduler,
  ServerBusyError,
} from '../../../../../scripts/boot/metal/serve/batch-scheduler.mts'
import { createHttpRequestHandler } from '../../../../../scripts/boot/metal/serve/http-server.mts'
import type { HttpAdapter } from '../../../../../scripts/boot/metal/serve/http-server.mts'
import { AdapterError } from '../../../../../scripts/boot/metal/serve/state.mts'

interface SyntheticReq {
  readonly id: string
  readonly tokens: readonly number[]
}

interface WaveSlotSnapshot {
  readonly id: string
  readonly slotId: number
  readonly stepIndex: number
}

function makeDeterministicExecutor(
  waveDelayMs = 2,
  onRelease?: (
    handle: BatchSlotHandle<SyntheticReq>,
    reason: 'completed' | 'cancelled' | 'error',
  ) => void,
): {
  readonly executor: ContinuousBatchExecutor<SyntheticReq, number>
  readonly waves: Array<readonly WaveSlotSnapshot[]>
} {
  const waves: Array<readonly WaveSlotSnapshot[]> = []

  const executor: ContinuousBatchExecutor<SyntheticReq, number> = {
    async executeWave(batch) {
      waves.push(
        batch.map(h => ({
          id: h.request.id,
          slotId: h.slotId,
          stepIndex: h.stepIndex,
        })),
      )
      if (waveDelayMs > 0) {
        await new Promise<void>(resolve => setTimeout(resolve, waveDelayMs))
      }
      return batch.map(handle => {
        const seq = handle.request.tokens
        const idx = handle.stepIndex
        const token = seq[idx] ?? 0
        const done = idx + 1 >= seq.length
        return {
          token,
          done,
          finishReason: done ? 'stop' : undefined,
        }
      })
    },
    onSlotRelease(handle, reason) {
      onRelease?.(handle, reason)
    },
  }
  return { executor, waves }
}

interface MockHttpResult {
  readonly status: number
  readonly headers: Record<string, string | number | readonly string[]>
  readonly body: string
}

async function invokeHandler(
  handler: (req: IncomingMessage, res: ServerResponse) => Promise<void>,
  method: string,
  url: string,
  body?: unknown,
): Promise<MockHttpResult> {
  const reqStream = new PassThrough()
  const req = Object.assign(reqStream, {
    method,
    url,
    httpVersion: '1.1',
    headers: {} as Record<string, string>,
    socket: { destroyed: false },
  })
  if (body !== undefined) {
    const raw = Buffer.from(JSON.stringify(body), 'utf8')
    req.headers['content-type'] = 'application/json'
    req.headers['content-length'] = String(raw.byteLength)
    reqStream.end(raw)
  } else {
    reqStream.end()
  }

  let statusCode = 200
  const headers: Record<string, string | number | readonly string[]> = {}
  const chunks: Buffer[] = []
  let ended = false
  const emitter = new EventEmitter()

  const res = Object.assign(emitter, {
    destroyed: false,
    writableEnded: false,
    headersSent: false,
    socket: {
      setNoDelay: () => {},
    },
    writeHead(
      status: number,
      hdrs?: Record<string, string | number | readonly string[]>,
    ) {
      statusCode = status
      res.headersSent = true
      if (hdrs !== undefined) {
        for (const [k, v] of Object.entries(hdrs)) {
          headers[k.toLowerCase()] = v
        }
      }
      return res
    },
    flushHeaders() {
      res.headersSent = true
    },
    write(chunk: string | Buffer) {
      chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, 'utf8'))
      return true
    },
    end(chunk?: string | Buffer) {
      if (chunk !== undefined) {
        chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, 'utf8'))
      }
      ended = true
      res.writableEnded = true
      emitter.emit('close')
      return res
    },
  })

  await handler(
    req as unknown as IncomingMessage,
    res as unknown as ServerResponse,
  )
  if (!ended) {
    res.end()
  }
  return {
    status: statusCode,
    headers,
    body: Buffer.concat(chunks).toString('utf8'),
  }
}

const cleanupAdapters: MetalAdapter[] = []

function registerAdapter(adapter: MetalAdapter): MetalAdapter {
  cleanupAdapters.push(adapter)
  return adapter
}

afterEach(async () => {
  while (cleanupAdapters.length > 0) {
    await cleanupAdapters.pop()!.close()
  }
})

describe('ContinuousBatchScheduler', () => {
  it('coalesces 4 concurrent requests into shared lockstep waves with >= 60% weight-read savings', async () => {
    const waveStats: BatchWaveStats[] = []
    const { executor, waves } = makeDeterministicExecutor(2)
    const scheduler = new ContinuousBatchScheduler(executor, {
      maxBatchSize: 4,
      maxQueueSize: 16,
      coalesceWindowMs: 2,
      onWave: stats => waveStats.push(stats),
    })

    const requests: SyntheticReq[] = [
      { id: 'r1', tokens: [10, 11, 12, 13, 14, 15, 16, 17] },
      { id: 'r2', tokens: [20, 21, 22, 23, 24, 25, 26, 27] },
      { id: 'r3', tokens: [30, 31, 32, 33, 34, 35] },
      { id: 'r4', tokens: [40, 41, 42, 43, 44, 45, 46, 47] },
    ]

    const streamed: Record<string, number[]> = {
      r1: [],
      r2: [],
      r3: [],
      r4: [],
    }
    const results = await Promise.all(
      requests.map(req =>
        scheduler.submit(req, {
          onToken: token => {
            streamed[req.id]!.push(token)
          },
        }),
      ),
    )

    // Verify all 4 requests coalesced into 8 shared lockstep waves (30 total token steps).
    const telemetry = scheduler.getTelemetry()
    expect(telemetry.totalRequests).toBe(4)
    expect(telemetry.totalCompleted).toBe(4)
    expect(telemetry.maxBatchSizeObserved).toBe(4)
    expect(telemetry.totalWaves).toBe(8)
    expect(telemetry.totalTokenSteps).toBe(30)
    expect(telemetry.avgBatchSize).toBeGreaterThan(2.5)
    expect(telemetry.estimatedWeightReadSavingsPct).toBeGreaterThanOrEqual(60)

    // Exact wave-level inspection: first 6 waves run all 4 slots in ascending slot order 1..4.
    expect(waves.length).toBe(8)
    expect(waveStats[0]!.slotIds).toEqual([1, 2, 3, 4])
    expect(waveStats[5]!.batchSize).toBe(4)
    expect(waveStats[6]!.batchSize).toBe(3)

    // Streamed tokens match completed results bit-for-bit.
    for (let i = 0; i < requests.length; i++) {
      expect(results[i]!.tokens).toEqual(requests[i]!.tokens)
      expect(streamed[requests[i]!.id]).toEqual(requests[i]!.tokens)
    }
  })

  it('produces bit-identical token outputs vs serial single-request execution', async () => {
    // Stateful per-slot recurrence simulator where each slot computes next token
    // purely from its own prompt seed + step index (verifying zero cross-slot bleed).
    const makeStatefulExecutor = (): ContinuousBatchExecutor<
      { readonly seed: number; readonly len: number },
      number
    > => {
      const slotStates = new Map<number, number>()
      return {
        async executeWave(batch) {
          return batch.map(handle => {
            const prev =
              handle.stepIndex === 0
                ? handle.request.seed
                : (slotStates.get(handle.slotId) ?? handle.request.seed)
            const next =
              ((prev * 1_103_515_245 + 12_345 + handle.pos) >>> 0) % 4096
            slotStates.set(handle.slotId, next)
            const done = handle.stepIndex + 1 >= handle.request.len
            return { token: next, done }
          })
        },
        onSlotRelease(handle) {
          slotStates.delete(handle.slotId)
        },
      }
    }

    const workload = [
      { seed: 7, len: 6, startPos: 0 },
      { seed: 42, len: 9, startPos: 3 },
      { seed: 1337, len: 4, startPos: 7 },
      { seed: 9999, len: 7, startPos: 1 },
    ]

    // Serial execution (maxBatchSize = 1, one at a time)
    const serialScheduler = new ContinuousBatchScheduler(
      makeStatefulExecutor(),
      {
        maxBatchSize: 1,
        coalesceWindowMs: 0,
      },
    )
    const serialOutputs: Array<readonly number[]> = []
    for (const item of workload) {
      const res = await serialScheduler.submit(
        { seed: item.seed, len: item.len },
        { startPos: item.startPos },
      )
      serialOutputs.push(res.tokens)
    }

    // Batched lockstep execution (maxBatchSize = 4)
    const batchScheduler = new ContinuousBatchScheduler(
      makeStatefulExecutor(),
      {
        maxBatchSize: 4,
        coalesceWindowMs: 2,
      },
    )
    const batchResults = await Promise.all(
      workload.map(item =>
        batchScheduler.submit(
          { seed: item.seed, len: item.len },
          { startPos: item.startPos },
        ),
      ),
    )

    for (let i = 0; i < workload.length; i++) {
      expect(batchResults[i]!.tokens).toEqual(serialOutputs[i])
    }
    expect(batchScheduler.getTelemetry().maxBatchSizeObserved).toBe(4)
  })

  it('performs true iteration-level admission: short request finishes mid-batch and queued 5th request enters on the next wave', async () => {
    const released: Array<{ id: string; slotId: number; reason: string }> = []
    const { executor, waves } = makeDeterministicExecutor(
      2,
      (handle, reason) => {
        released.push({ id: handle.request.id, slotId: handle.slotId, reason })
      },
    )
    const scheduler = new ContinuousBatchScheduler(executor, {
      maxBatchSize: 4,
      maxQueueSize: 4,
      coalesceWindowMs: 2,
    })

    // Req B finishes in 2 waves; Req E is 5th in queue and must take slot 2 on wave 3!
    const pA = scheduler.submit({ id: 'A', tokens: [1, 2, 3, 4, 5] })
    const pB = scheduler.submit({ id: 'B', tokens: [10, 11] })
    const pC = scheduler.submit({ id: 'C', tokens: [20, 21, 22, 23, 24] })
    const pD = scheduler.submit({ id: 'D', tokens: [30, 31, 32, 33, 34] })
    const pE = scheduler.submit({ id: 'E', tokens: [40, 41, 42] })

    const [rA, rB, rC, rD, rE] = await Promise.all([pA, pB, pC, pD, pE])

    expect(rA.tokens).toEqual([1, 2, 3, 4, 5])
    expect(rB.tokens).toEqual([10, 11])
    expect(rC.tokens).toEqual([20, 21, 22, 23, 24])
    expect(rD.tokens).toEqual([30, 31, 32, 33, 34])
    expect(rE.tokens).toEqual([40, 41, 42])

    // Wave 1 & Wave 2: A, B, C, D in slots 1..4
    expect(waves[0]!.map(x => `${x.id}@${x.slotId}`)).toEqual([
      'A@1',
      'B@2',
      'C@3',
      'D@4',
    ])
    expect(waves[1]!.map(x => `${x.id}@${x.slotId}`)).toEqual([
      'A@1',
      'B@2',
      'C@3',
      'D@4',
    ])
    // Wave 3: B released slot 2, E immediately admitted into slot 2!
    expect(waves[2]!.map(x => `${x.id}@${x.slotId}`)).toEqual([
      'A@1',
      'E@2',
      'C@3',
      'D@4',
    ])
    // All 5 requests completed in ONLY 5 total waves (20 token steps -> 75% savings)!
    expect(waves.length).toBe(5)
    expect(scheduler.getTelemetry().estimatedWeightReadSavingsPct).toBe(75)
    expect(released[0]).toEqual({ id: 'B', slotId: 2, reason: 'completed' })
  })

  it('cancels an individual request via AbortSignal without disturbing sibling requests', async () => {
    const released: Array<{ id: string; reason: string }> = []
    const { executor, waves } = makeDeterministicExecutor(
      4,
      (handle, reason) => {
        released.push({ id: handle.request.id, reason })
      },
    )
    const scheduler = new ContinuousBatchScheduler(executor, {
      maxBatchSize: 4,
      maxQueueSize: 4,
      coalesceWindowMs: 2,
    })

    const abortActive = new AbortController()
    const abortQueued = new AbortController()

    const p1 = scheduler.submit({ id: 'S1', tokens: [1, 2, 3, 4, 5] })
    const p2 = scheduler.submit(
      { id: 'S2_ABORT', tokens: [10, 11, 12, 13, 14] },
      {
        signal: abortActive.signal,
        onToken: (_tok, idx) => {
          if (idx === 1) {
            abortActive.abort()
          }
        },
      },
    )
    const p3 = scheduler.submit({ id: 'S3', tokens: [20, 21, 22, 23, 24] })
    const p4 = scheduler.submit({ id: 'S4', tokens: [30, 31, 32, 33, 34] })
    const p5 = scheduler.submit(
      { id: 'S5_QUEUED_ABORT', tokens: [50, 51] },
      { signal: abortQueued.signal },
    )
    // Abort queued request immediately before it ever gets admitted
    abortQueued.abort()

    const [r1, r2, r3, r4, r5] = await Promise.allSettled([p1, p2, p3, p4, p5])

    expect(r1.status).toBe('fulfilled')
    expect(r3.status).toBe('fulfilled')
    expect(r4.status).toBe('fulfilled')
    if (r1.status === 'fulfilled') {
      expect(r1.value.tokens).toEqual([1, 2, 3, 4, 5])
    }
    if (r3.status === 'fulfilled') {
      expect(r3.value.tokens).toEqual([20, 21, 22, 23, 24])
    }
    if (r4.status === 'fulfilled') {
      expect(r4.value.tokens).toEqual([30, 31, 32, 33, 34])
    }

    expect(r2.status).toBe('rejected')
    if (r2.status === 'rejected') {
      expect(r2.reason).toBeInstanceOf(AdapterError)
      expect((r2.reason as AdapterError).status).toBe(499)
    }
    expect(r5.status).toBe('rejected')
    if (r5.status === 'rejected') {
      expect(r5.reason).toBeInstanceOf(AdapterError)
      expect((r5.reason as AdapterError).status).toBe(499)
    }

    // Wave 3+ should no longer contain S2_ABORT
    expect(waves[2]!.map(x => x.id)).toEqual(['S1', 'S3', 'S4'])
    expect(released).toContainEqual({ id: 'S2_ABORT', reason: 'cancelled' })
    expect(scheduler.getTelemetry().totalCancelled).toBe(2)
    expect(scheduler.getTelemetry().totalCompleted).toBe(3)
  })

  it('enforces capacity overflow backpressure with ServerBusyError (HTTP 503 server_busy)', async () => {
    const { executor } = makeDeterministicExecutor(5)
    const scheduler = new ContinuousBatchScheduler(executor, {
      maxBatchSize: 2,
      maxQueueSize: 1,
      coalesceWindowMs: 2,
    })

    // Capacity = maxBatchSize (2) + maxQueueSize (1) = 3 total in-flight
    const p1 = scheduler.submit({ id: 'R1', tokens: [1, 2, 3] })
    const p2 = scheduler.submit({ id: 'R2', tokens: [4, 5, 6] })
    const p3 = scheduler.submit({ id: 'R3', tokens: [7, 8] })

    await expect(
      scheduler.submit({ id: 'R4_OVERFLOW', tokens: [9] }),
    ).rejects.toSatisfy((err: unknown) => {
      return (
        err instanceof ServerBusyError &&
        err instanceof AdapterError &&
        err.status === 503 &&
        err.code === 'server_busy'
      )
    })

    const settled = await Promise.all([p1, p2, p3])
    expect(settled.map(r => r.tokens)).toEqual([
      [1, 2, 3],
      [4, 5, 6],
      [7, 8],
    ])
    expect(scheduler.getTelemetry().totalRejected).toBe(1)
  })

  it('emits multi-token BatchStepResult.tokens sequentially with maxTokens clamping and onToken early-stop', async () => {
    const observedHandles: Array<{
      readonly id: string
      readonly pos: number
      readonly tokensGenerated: number
      readonly stepIndex: number
    }> = []
    const executor: ContinuousBatchExecutor<
      { readonly id: string; readonly waves: ReadonlyArray<readonly number[]> },
      number
    > = {
      async executeWave(batch) {
        return batch.map(handle => {
          observedHandles.push({
            id: handle.request.id,
            pos: handle.pos,
            tokensGenerated: handle.tokensGenerated,
            stepIndex: handle.stepIndex,
          })
          const waveIdx = handle.tokensGenerated === 0 ? 0 : 1
          const chunk = handle.request.waves[waveIdx] ?? [999]
          const isLast = waveIdx + 1 >= handle.request.waves.length
          return {
            token: chunk[0]!,
            tokens: chunk,
            done: isLast,
            finishReason: isLast ? 'stop' : undefined,
          }
        })
      },
    }

    const scheduler = new ContinuousBatchScheduler(executor, {
      maxBatchSize: 4,
      maxQueueSize: 4,
      coalesceWindowMs: 2,
    })

    const r1Events: Array<{ tok: number; idx: number }> = []
    const r2Events: Array<{ tok: number; idx: number }> = []
    const r3Events: Array<{ tok: number; idx: number }> = []

    const [r1, r2, r3] = await Promise.all([
      scheduler.submit(
        {
          id: 'multi-full',
          waves: [
            [100, 101, 102],
            [103, 104],
          ],
        },
        {
          startPos: 10,
          maxTokens: 10,
          onToken: (tok, idx) => {
            r1Events.push({ tok, idx })
          },
        },
      ),
      scheduler.submit(
        {
          id: 'max-clamped',
          waves: [[200, 201, 202, 203]],
        },
        {
          startPos: 20,
          maxTokens: 2,
          onToken: (tok, idx) => {
            r2Events.push({ tok, idx })
          },
        },
      ),
      scheduler.submit(
        {
          id: 'early-stop',
          waves: [
            [300, 301, 302],
            [303, 304],
          ],
        },
        {
          startPos: 30,
          maxTokens: 10,
          onToken: (tok, idx) => {
            r3Events.push({ tok, idx })
            return idx < 1
          },
        },
      ),
    ])

    expect(r1.tokens).toEqual([100, 101, 102, 103, 104])
    expect(r1.finishReason).toBe('stop')
    expect(r1.wavesParticipated).toBe(2)
    expect(r1Events).toEqual([
      { tok: 100, idx: 0 },
      { tok: 101, idx: 1 },
      { tok: 102, idx: 2 },
      { tok: 103, idx: 3 },
      { tok: 104, idx: 4 },
    ])
    // Wave 2 saw pos advanced by all 3 tokens emitted in wave 1 (10 -> 13).
    expect(observedHandles.filter(h => h.id === 'multi-full')).toEqual([
      { id: 'multi-full', pos: 10, tokensGenerated: 0, stepIndex: 0 },
      { id: 'multi-full', pos: 13, tokensGenerated: 3, stepIndex: 3 },
    ])

    // maxTokens=2 clamped [200, 201, 202, 203] to [200, 201] with finishReason='length'.
    expect(r2.tokens).toEqual([200, 201])
    expect(r2.finishReason).toBe('length')
    expect(r2Events).toEqual([
      { tok: 200, idx: 0 },
      { tok: 201, idx: 1 },
    ])

    // onToken returning false at idx=1 stopped emission after [300, 301].
    expect(r3.tokens).toEqual([300, 301])
    expect(r3.finishReason).toBe('stop')
    expect(r3.wavesParticipated).toBe(1)
    expect(r3Events).toEqual([
      { tok: 300, idx: 0 },
      { tok: 301, idx: 1 },
    ])

    const telemetry = scheduler.getTelemetry()
    expect(telemetry.totalWaves).toBe(2)
    expect(telemetry.totalTokenSteps).toBe(9)
    expect(telemetry.estimatedWeightReadSavingsPct).toBeGreaterThan(75)
  })
})

describe('MetalAdapter + HTTP server continuous batching integration', () => {
  it('preserves 100% backwards compatibility when maxConcurrentRequests = 1 (default)', async () => {
    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: () => ({}),
      }),
    )
    expect(adapter.maxConcurrentRequests).toBe(1)
    expect(adapter.batchScheduler).toBeNull()
    expect(adapter.getBatchTelemetry()).toBeNull()

    const handler = createHttpRequestHandler(
      adapter as unknown as HttpAdapter,
      {
        log: () => {},
      },
    )
    const health = await invokeHandler(handler, 'GET', '/health')
    expect(health.status).toBe(200)
    expect(JSON.parse(health.body)).toEqual({ status: 'ok' })

    // Holding transactionLock triggers 503 server_busy identically to single-request mode
    adapter.lockTimeoutMs = 15
    await adapter.transactionLock.acquire()
    try {
      const busy = await invokeHandler(
        handler,
        'POST',
        '/v1/chat/completions',
        {
          messages: [{ role: 'user', content: 'hi' }],
        },
      )
      expect(busy.status).toBe(503)
      expect(JSON.parse(busy.body)).toEqual({
        error: { message: 'The metal guest is busy', type: 'server_busy' },
      })
    } finally {
      adapter.transactionLock.release()
    }
  })

  it('routes concurrent JSON and SSE HTTP completions through ContinuousBatchScheduler when AIAH_METAL_MAX_BATCH=4', async () => {
    // Map token IDs -> deterministic ASCII characters so decode() works cleanly
    const tokenTable: Record<number, string> = {
      1000: 'A',
      1001: 'p',
      1002: 'p',
      1003: 'r',
      1004: 'o',
      1005: 'v',
      1006: 'e',
      1007: 'd',
      2000: 'R',
      2001: 'e',
      2002: 'v',
      2003: 'i',
      2004: 'e',
      2005: 'w',
      3000: 'O',
      3001: 'K',
      3002: '!',
      4000: 'L',
      4001: 'G',
      4002: 'T',
      4003: 'M',
    }
    const outputsByPrompt: Record<string, readonly number[]> = {
      c1: [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007],
      c2: [2000, 2001, 2002, 2003, 2004, 2005],
      c3: [3000, 3001, 3002],
      c4: [4000, 4001, 4002, 4003],
    }

    const batchExecutor: ContinuousBatchExecutor<
      BatchCompletionRequest,
      number
    > = {
      async executeWave(batch) {
        await new Promise<void>(resolve => setTimeout(resolve, 2))
        return batch.map(handle => {
          const firstMsg = handle.request.validated.messages[0]
          const key =
            typeof firstMsg?.['content'] === 'string'
              ? firstMsg['content']
              : 'c3'
          const seq = outputsByPrompt[key] ?? [300, 301]
          const tok = seq[handle.stepIndex] ?? 248_044
          const done = handle.stepIndex + 1 >= seq.length
          return { token: tok, done, finishReason: done ? 'stop' : undefined }
        })
      },
    }

    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_MAX_BATCH: '4' },
        maxBatchQueueSize: 0,
        batchCoalesceWindowMs: 4,
        batchExecutor,
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            return { prompt: 'user prompt', tokens: [1, 2, 3, 4] }
          }
          if (op === 'detokenize') {
            const ids = (payload['tokens'] as number[]) ?? []
            return {
              content: ids.map(id => tokenTable[id] ?? '').join(''),
            }
          }
          return {}
        },
      }),
    )

    expect(adapter.maxConcurrentRequests).toBe(4)
    expect(adapter.batchScheduler).not.toBeNull()

    const handler = createHttpRequestHandler(
      adapter as unknown as HttpAdapter,
      {
        log: () => {},
      },
    )

    // Fire 4 concurrent requests (2 buffered JSON + 2 SSE streaming) + 1 overflow (503)
    const p1 = invokeHandler(handler, 'POST', '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'c1' }],
      stream: false,
    })
    const p2 = invokeHandler(handler, 'POST', '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'c2' }],
      stream: true,
    })
    const p3 = invokeHandler(handler, 'POST', '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'c3' }],
      stream: false,
    })
    const p4 = invokeHandler(handler, 'POST', '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'c4' }],
      stream: true,
    })
    const p5 = invokeHandler(handler, 'POST', '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'c3' }],
      stream: false,
    })

    const [res1, res2, res3, res4, res5] = await Promise.all([
      p1,
      p2,
      p3,
      p4,
      p5,
    ])

    expect(res5.status).toBe(503)
    expect(JSON.parse(res5.body)).toMatchObject({
      error: { type: 'server_busy' },
    })

    expect(res1.status).toBe(200)
    const json1 = JSON.parse(res1.body) as {
      choices: Array<{ message: { content: string } }>
    }
    expect(json1.choices[0]!.message.content).toBe('Approved')

    expect(res3.status).toBe(200)
    const json3 = JSON.parse(res3.body) as {
      choices: Array<{ message: { content: string } }>
    }
    expect(json3.choices[0]!.message.content).toBe('OK!')

    // Verify SSE streaming responses assembled full text deltas cleanly
    expect(res2.status).toBe(200)
    expect(res2.headers['content-type']).toBe('text/event-stream')
    const sse2Text = res2.body
      .split('\n\n')
      .filter(line => line.startsWith('data: {'))
      .map(
        line =>
          (
            JSON.parse(line.slice(6)) as {
              choices?: Array<{ delta?: { content?: string } }>
            }
          ).choices?.[0]?.delta?.content ?? '',
      )
      .join('')
    expect(sse2Text).toBe('Review')
    expect(res2.body).toContain('data: [DONE]')

    expect(res4.status).toBe(200)
    const sse4Text = res4.body
      .split('\n\n')
      .filter(line => line.startsWith('data: {'))
      .map(
        line =>
          (
            JSON.parse(line.slice(6)) as {
              choices?: Array<{ delta?: { content?: string } }>
            }
          ).choices?.[0]?.delta?.content ?? '',
      )
      .join('')
    expect(sse4Text).toBe('LGTM')

    // Verify /health and /metrics expose continuous batching telemetry
    const health = await invokeHandler(handler, 'GET', '/health')
    expect(health.status).toBe(200)
    const healthJson = JSON.parse(health.body) as {
      status: string
      batching: {
        totalCompleted: number
        maxBatchSizeObserved: number
        estimatedWeightReadSavingsPct: number
      }
    }
    expect(healthJson.status).toBe('ok')
    expect(healthJson.batching.totalCompleted).toBe(4)
    expect(healthJson.batching.maxBatchSizeObserved).toBe(4)
    expect(healthJson.batching.estimatedWeightReadSavingsPct).toBeGreaterThan(
      50,
    )

    const metrics = await invokeHandler(handler, 'GET', '/metrics')
    expect(metrics.status).toBe(200)
    const metricsJson = JSON.parse(metrics.body) as {
      max_concurrent_requests: number
      batching: { totalWaves: number }
    }
    expect(metricsJson.max_concurrent_requests).toBe(4)
    expect(metricsJson.batching.totalWaves).toBe(8)
  })

  it('enables ContinuousBatchScheduler when AIAH_METAL_BATCH_CONCURRENCY=4 while default leaves it off', () => {
    const defaultAdapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        env: {},
        tokenizer: () => ({}),
      }),
    )
    expect(defaultAdapter.maxConcurrentRequests).toBe(1)
    expect(defaultAdapter.batchScheduler).toBeNull()

    const enabledAdapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '4' },
        tokenizer: () => ({}),
      }),
    )
    expect(enabledAdapter.maxConcurrentRequests).toBe(4)
    expect(enabledAdapter.batchScheduler).not.toBeNull()
    expect(enabledAdapter.batchScheduler?.maxBatchSize).toBe(4)
  })

  it('passes native grammar sampler, reasoning budget, and endThinkToken on single-request batch fallback', async () => {
    interface CapturedGenerateCall {
      readonly count: number
      readonly sampler: Record<string, unknown> | null | undefined
      readonly batchTokenDrain: boolean | undefined
      readonly pendingReasoningBudget: number
      readonly pendingEndThinkToken: number
    }
    const captured: CapturedGenerateCall[] = []

    class InspectFallbackMetalAdapter extends MetalAdapter {
      override async generate(
        _tokens: readonly number[],
        count: number,
        options: {
          sampler?: Record<string, unknown> | null | undefined
          batchTokenDrain?: boolean | undefined
        } = {},
      ): Promise<number[]> {
        const internal = this as unknown as {
          _pendingReasoningBudget: number
          _pendingEndThinkToken: number
        }
        captured.push({
          count,
          sampler: options.sampler,
          batchTokenDrain: options.batchTokenDrain,
          pendingReasoningBudget: internal._pendingReasoningBudget,
          pendingEndThinkToken: internal._pendingEndThinkToken,
        })
        return [101, 102, 248_044]
      }
    }

    const adapter = registerAdapter(
      new InspectFallbackMetalAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '2' },
        batchCoalesceWindowMs: 0,
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            return {
              prompt: '<|im_start|>assistant\n<think>\n',
              tokens: [1, 2, 3, 4],
            }
          }
          if (op === 'tokenize') {
            const text = String(payload['content'] ?? '')
            if (text === '</think>') {
              return { tokens: [248_069] }
            }
            return { tokens: [50, 51, 52] }
          }
          if (op === 'detokenize') {
            return {
              content:
                'brief thought</think>\n{"summary":"All good","keyPoints":["Fixed fallback"]}',
            }
          }
          return {}
        },
      }),
    )
    // Simulate warm-init endThinkTokenId discovery for Qwen3.5.
    ;(adapter as unknown as { _endThinkTokenId: number })._endThinkTokenId =
      248_069

    const schemaFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'aiah_summarize',
        strict: true,
        schema: {
          type: 'object',
          additionalProperties: false,
          required: ['summary', 'keyPoints'],
          properties: {
            summary: { type: 'string' },
            keyPoints: { type: 'array', items: { type: 'string' } },
          },
        },
      },
    }

    const result1024 = await adapter.completion({
      messages: [{ role: 'user', content: 'Summarize PR' }],
      temperature: 0,
      top_k: 1,
      max_tokens: 1024,
      response_format: schemaFormat,
    })
    expect(result1024.finishReason).toBe('stop')
    expect(JSON.parse(result1024.text)).toEqual({
      summary: 'All good',
      keyPoints: ['Fixed fallback'],
    })

    const result200 = await adapter.completion({
      messages: [{ role: 'user', content: 'Summarize short' }],
      temperature: 0,
      top_k: 1,
      max_tokens: 200,
      response_format: schemaFormat,
    })
    expect(result200.finishReason).toBe('stop')

    expect(captured).toHaveLength(2)
    expect(captured[0]).toMatchObject({
      count: 1024,
      batchTokenDrain: true,
      pendingReasoningBudget: 256,
      pendingEndThinkToken: 248_069,
    })
    expect(captured[0]!.sampler).toMatchObject({
      temperature: 0,
      top_k: 1,
    })
    expect(captured[1]).toMatchObject({
      count: 200,
      batchTokenDrain: true,
      pendingReasoningBudget: 136,
      pendingEndThinkToken: 248_069,
    })
    expect(captured[1]!.sampler).toMatchObject({
      temperature: 0,
      top_k: 1,
      reasoning_budget: 136,
    })
  })

  it('routes concurrent non-greedy or tool requests to native-sampler fallback instead of greedy multi-req lockstep', async () => {
    let multiReqCalls = 0
    const seenSamplers: Array<Record<string, unknown> | null | undefined> = []

    class WarmFallbackCheckAdapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      override async runWarmMultiReqWave(): Promise<never> {
        multiReqCalls += 1
        throw new Error('multi-req lockstep must not run for non-greedy batch')
      }

      override async generate(
        _tokens: readonly number[],
        _count: number,
        options: { sampler?: Record<string, unknown> | null | undefined } = {},
      ): Promise<number[]> {
        seenSamplers.push(options.sampler)
        return [201, 248_044]
      }
    }

    const adapter = registerAdapter(
      new WarmFallbackCheckAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '2' },
        batchCoalesceWindowMs: 5,
        tokenizer: op => {
          if (op === 'apply-template') {
            return { prompt: 'plain prompt', tokens: [1, 2, 3, 4] }
          }
          if (op === 'detokenize') {
            return { content: 'ok' }
          }
          return {}
        },
      }),
    )

    const [a, b] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'creative A' }],
        temperature: 0.7,
        max_tokens: 16,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'creative B' }],
        temperature: 0.7,
        max_tokens: 16,
      }),
    ])
    expect(a.text).toBe('ok')
    expect(b.text).toBe('ok')
    expect(multiReqCalls).toBe(0)
    expect(seenSamplers).toHaveLength(2)
    expect(seenSamplers[0]).toMatchObject({ temperature: 0.7 })
    expect(seenSamplers[1]).toMatchObject({ temperature: 0.7 })
  })

  it('drains active multi-req slots before running a newly admitted non-greedy fallback request', async () => {
    const events: string[] = []
    const seqBySlot = new Map<number, number[]>()

    class MixedWaveDrainAdapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      override canUseFusedMultiReqDraftRun(): boolean {
        return false
      }

      override canUseWarmMultiReqMtp(): boolean {
        return false
      }

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        if (packet.op === MULTIREQ_OP_RESET_SLOT) {
          events.push(`multireq:reset:${packet.slotIds.join(',')}`)
          return {
            status: MULTIREQ_STATUS_DONE,
            nanMask: 0,
            argmaxOut: [],
          }
        }
        if (packet.op === MULTIREQ_OP_COMMIT_SPEC) {
          events.push(`multireq:commit:${packet.slotIds.join(',')}`)
          return {
            status: MULTIREQ_STATUS_DONE,
            nanMask: 0,
            argmaxOut: [],
          }
        }
        if (packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC) {
          events.push(`multireq:step:${packet.slotIds.join(',')}`)
          const argmaxOut: number[] = []
          for (let i = 0; i < packet.slotIds.length; i++) {
            const slotId = packet.slotIds[i]!
            const cnt = (packet.tokenCounts?.[i] ?? 1) & 0xff
            const queue = seqBySlot.get(slotId)
            const nextTok = queue?.shift() ?? 248_044
            for (let k = 0; k < cnt; k++) {
              argmaxOut.push(nextTok)
            }
          }
          return {
            status: MULTIREQ_STATUS_DONE,
            nanMask: 0,
            argmaxOut,
          }
        }
        return {
          status: MULTIREQ_STATUS_DONE,
          nanMask: 0,
          argmaxOut: [],
        }
      }

      override async generate(
        tokens: readonly number[],
        _count: number,
        options: { sampler?: Record<string, unknown> | null | undefined } = {},
      ): Promise<number[]> {
        events.push(
          `fallback:generate:tok0=${tokens[0]}:temp=${String(options.sampler?.['temperature'] ?? 'none')}`,
        )
        return [901, 902, 248_044]
      }
    }

    const adapter = registerAdapter(
      new MixedWaveDrainAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '2' },
        batchCoalesceWindowMs: 5,
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const msgs = payload['messages'] as Array<{ content?: string }>
            const content = msgs[0]?.content ?? ''
            if (content === 'GREEDY_LONG') {
              return { prompt: content, tokens: [10, 11] }
            }
            if (content === 'GREEDY_SHORT') {
              return { prompt: content, tokens: [20, 21] }
            }
            return { prompt: content, tokens: [30, 31] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            return { content: toks.join(',') }
          }
          return {}
        },
      }),
    )

    // Slot 1 gets GREEDY_LONG (3 tokens -> stop), Slot 2 gets GREEDY_SHORT (1 token -> stop).
    seqBySlot.set(1, [101, 102, 103, 248_044])
    seqBySlot.set(2, [201, 248_044])

    const [longRes, shortRes, creativeRes] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'GREEDY_LONG' }],
        max_tokens: 4,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'GREEDY_SHORT' }],
        max_tokens: 1,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'CREATIVE_QUEUED' }],
        temperature: 0.7,
        max_tokens: 4,
      }),
    ])

    expect(longRes.text).toBe('101,102,103')
    expect(shortRes.text).toBe('201')
    expect(creativeRes.text).toBe('901,902')
    const fallbackIdx = events.findIndex(e => e.startsWith('fallback:generate'))
    expect(fallbackIdx).toBeGreaterThan(0)
    // All multi-req steps must complete before fallback generate touches slot 0.
    const lastMultiReqIdx = events.findLastIndex(e => e.startsWith('multireq:'))
    expect(lastMultiReqIdx).toBeLessThan(fallbackIdx)
    expect(events[fallbackIdx]).toBe('fallback:generate:tok0=30:temp=0.7')
  })

  it('isolates per-request client abort in a multi-request fallback wave without killing healthy siblings', async () => {
    const abortA = new AbortController()
    const generatedPrompts: number[] = []

    class AbortSiblingFallbackAdapter extends MetalAdapter {
      override async generate(
        tokens: readonly number[],
        _count: number,
        options: { signal?: AbortSignal | undefined } = {},
      ): Promise<number[]> {
        generatedPrompts.push(tokens[0]!)
        if (tokens[0] === 10) {
          abortA.abort()
          if (options.signal?.aborted) {
            throw new AdapterError(
              'Client disconnected',
              499,
              'client_cancelled',
            )
          }
        }
        return [801, 248_044]
      }
    }

    const adapter = registerAdapter(
      new AbortSiblingFallbackAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '2' },
        batchCoalesceWindowMs: 5,
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const msgs = payload['messages'] as Array<{ content?: string }>
            const content = msgs[0]?.content ?? ''
            return {
              prompt: content,
              tokens: content === 'REQ_A' ? [10] : [20],
            }
          }
          if (op === 'detokenize') {
            return { content: 'sibling-ok' }
          }
          return {}
        },
      }),
    )

    const [resA, resB] = await Promise.allSettled([
      adapter.completion(
        {
          messages: [{ role: 'user', content: 'REQ_A' }],
          temperature: 0.7,
          max_tokens: 4,
        },
        { signal: abortA.signal },
      ),
      adapter.completion({
        messages: [{ role: 'user', content: 'REQ_B' }],
        temperature: 0.7,
        max_tokens: 4,
      }),
    ])

    expect(resA.status).toBe('rejected')
    expect((resA as PromiseRejectedResult).reason).toMatchObject({
      status: 499,
      code: 'client_cancelled',
    })
    expect(resB.status).toBe('fulfilled')
    expect((resB as PromiseFulfilledResult<{ text: string }>).value.text).toBe(
      'sibling-ok',
    )
    expect(generatedPrompts).toEqual([10, 20])
    expect(adapter.batchScheduler?.getTelemetry().totalCancelled).toBe(1)
    expect(adapter.batchScheduler?.getTelemetry().totalCompleted).toBe(1)
  })

  it('stops draining an active multi-req slot immediately when its client aborts mid-drain', async () => {
    const abortLong = new AbortController()
    let longSlotSteps = 0

    class AbortMidDrainAdapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      override canUseFusedMultiReqDraftRun(): boolean {
        return false
      }

      override canUseWarmMultiReqMtp(): boolean {
        return false
      }

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        if (packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC) {
          const argmaxOut: number[] = []
          for (let i = 0; i < packet.slotIds.length; i++) {
            const slotId = packet.slotIds[i]!
            const cnt = (packet.tokenCounts?.[i] ?? 1) & 0xff
            if (slotId === 1) {
              longSlotSteps += 1
              if (longSlotSteps === 2) {
                abortLong.abort()
              }
            }
            const nextTok = slotId === 2 ? 248_044 : 100 + longSlotSteps
            for (let k = 0; k < cnt; k++) {
              argmaxOut.push(nextTok)
            }
          }
          return {
            status: MULTIREQ_STATUS_DONE,
            nanMask: 0,
            argmaxOut,
          }
        }
        return {
          status: MULTIREQ_STATUS_DONE,
          nanMask: 0,
          argmaxOut: [],
        }
      }

      override async generate(): Promise<number[]> {
        return [777, 248_044]
      }
    }

    const adapter = registerAdapter(
      new AbortMidDrainAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '2' },
        batchCoalesceWindowMs: 5,
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const msgs = payload['messages'] as Array<{ content?: string }>
            const content = msgs[0]?.content ?? ''
            if (content === 'LONG') {
              return { prompt: content, tokens: [10, 11] }
            }
            if (content === 'SHORT') {
              return { prompt: content, tokens: [20, 21] }
            }
            return { prompt: content, tokens: [30, 31] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            return { content: toks.join(',') }
          }
          return {}
        },
      }),
    )

    const [longRes, shortRes, creativeRes] = await Promise.allSettled([
      adapter.completion(
        {
          messages: [{ role: 'user', content: 'LONG' }],
          max_tokens: 64,
        },
        { signal: abortLong.signal },
      ),
      adapter.completion({
        messages: [{ role: 'user', content: 'SHORT' }],
        max_tokens: 1,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'CREATIVE' }],
        temperature: 0.7,
        max_tokens: 4,
      }),
    ])

    expect(longRes.status).toBe('rejected')
    expect((longRes as PromiseRejectedResult).reason).toMatchObject({
      status: 499,
      code: 'client_cancelled',
    })
    expect(shortRes.status).toBe('fulfilled')
    expect(creativeRes.status).toBe('fulfilled')
    expect(
      (creativeRes as PromiseFulfilledResult<{ text: string }>).value.text,
    ).toBe('777')
    // Must stop right when aborted (step 2) rather than draining all 64 tokens.
    expect(longSlotSteps).toBe(2)
  })

  it('preserves per-request cachedTokens across concurrent fallback requests in the same wave', async () => {
    class CachedTokensFallbackAdapter extends MetalAdapter {
      override async generate(): Promise<number[]> {
        return [501, 248_044]
      }
    }

    const adapter = registerAdapter(
      new CachedTokensFallbackAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '2' },
        batchCoalesceWindowMs: 5,
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const msgs = payload['messages'] as Array<{ content?: string }>
            const content = msgs[0]?.content ?? ''
            return {
              prompt: content,
              tokens: content === 'HIT' ? [10, 11, 12] : [20, 21, 22],
            }
          }
          if (op === 'detokenize') {
            return { content: 'ok' }
          }
          return {}
        },
      }),
    )

    ;(
      adapter as unknown as {
        _planCompletionPrefix: (
          validated: unknown,
          tokens: readonly number[],
        ) => Promise<{
          reuseCheckpoint: number
          saveCheckpoint: number
          prefixWaitMs: number
        }>
      }
    )._planCompletionPrefix = async (_validated, tokens) => ({
      reuseCheckpoint: tokens[0] === 10 ? 256 : 0,
      saveCheckpoint: 0,
      prefixWaitMs: 0,
    })

    const [hitRes, missRes] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'HIT' }],
        temperature: 0.7,
        max_tokens: 4,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'MISS' }],
        temperature: 0.7,
        max_tokens: 4,
      }),
    ])

    expect(hitRes.cachedTokens).toBe(256)
    expect(missRes.cachedTokens).toBe(0)
  })
})
