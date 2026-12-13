import { randomUUID } from 'node:crypto'
import { performance } from 'node:perf_hooks'

import { AdapterError } from './state.mts'

export const MAX_CONCURRENT_REQUESTS = 4
export const DEFAULT_MAX_QUEUE_SIZE = 16
export const DEFAULT_COALESCE_WINDOW_MS = 2

export class ServerBusyError extends AdapterError {
  constructor(message = 'The metal guest is busy') {
    super(message, 503, 'server_busy')
    this.name = 'ServerBusyError'
  }
}

export interface BatchSlotHandle<TReq> {
  readonly requestId: string
  readonly slotId: number
  readonly request: TReq
  readonly pos: number
  readonly tokensGenerated: number
  readonly stepIndex: number
}

export interface BatchStepResult<TToken> {
  readonly token: TToken
  readonly tokens?: readonly TToken[] | undefined
  readonly done: boolean
  readonly finishReason?: string | undefined
}

export interface BatchWaveStats {
  readonly waveIndex: number
  readonly batchSize: number
  readonly slotIds: readonly number[]
  readonly admittedCount: number
  readonly completedCount: number
  readonly cancelledCount: number
  readonly durationMs: number
}

export interface ContinuousBatchTelemetry {
  readonly maxBatchSize: number
  readonly maxQueueSize: number
  readonly activeRequests: number
  readonly queuedRequests: number
  readonly totalRequests: number
  readonly totalCompleted: number
  readonly totalCancelled: number
  readonly totalRejected: number
  readonly totalWaves: number
  readonly totalTokenSteps: number
  readonly avgBatchSize: number
  readonly maxBatchSizeObserved: number
  readonly estimatedWeightReadSavingsPct: number
  readonly recentWaves?: readonly BatchWaveStats[] | undefined
}

export interface ContinuousBatchOptions {
  readonly maxBatchSize?: number | undefined
  readonly maxQueueSize?: number | undefined
  readonly coalesceWindowMs?: number | undefined
  readonly onWave?: ((stats: BatchWaveStats) => void) | undefined
}

export interface ContinuousBatchSubmitOptions<TToken> {
  readonly startPos?: number | undefined
  readonly maxTokens?: number | undefined
  readonly signal?: AbortSignal | undefined
  readonly onToken?:
    | ((
        token: TToken,
        stepIndex: number,
      ) => Promise<boolean | void> | boolean | void)
    | undefined
}

export interface ContinuousBatchRunResult<TToken> {
  readonly requestId: string
  readonly slotId: number
  readonly tokens: readonly TToken[]
  readonly finishReason: string
  readonly wavesParticipated: number
}

export interface ContinuousBatchExecutor<TReq, TToken> {
  executeWave(
    batch: ReadonlyArray<BatchSlotHandle<TReq>>,
  ): Promise<ReadonlyArray<BatchStepResult<TToken>>>
  onSlotRelease?(
    handle: BatchSlotHandle<TReq>,
    reason: 'completed' | 'cancelled' | 'error',
  ): Promise<void> | void
}

interface InternalRequestEntry<TReq, TToken> {
  readonly requestId: string
  readonly request: TReq
  readonly maxTokens: number | undefined
  readonly signal: AbortSignal | undefined
  readonly onToken:
    | ((
        token: TToken,
        stepIndex: number,
      ) => Promise<boolean | void> | boolean | void)
    | undefined
  readonly resolve: (value: ContinuousBatchRunResult<TToken>) => void
  readonly reject: (error: unknown) => void
  readonly tokens: TToken[]
  slotId: number
  pos: number
  tokensGenerated: number
  wavesParticipated: number
  cancelled: boolean
  settled: boolean
  abortListener: (() => void) | null
}

function clampBatchSize(value: number | undefined): number {
  if (value === undefined || !Number.isFinite(value)) {
    return MAX_CONCURRENT_REQUESTS
  }
  const rounded = Math.trunc(value)
  return Math.max(1, Math.min(MAX_CONCURRENT_REQUESTS, rounded))
}

function clampNonNegativeInt(
  value: number | undefined,
  fallback: number,
): number {
  if (value === undefined || !Number.isFinite(value)) {
    return fallback
  }
  return Math.max(0, Math.trunc(value))
}

function clampCoalesceMs(value: number | undefined): number {
  if (value === undefined || !Number.isFinite(value)) {
    return DEFAULT_COALESCE_WINDOW_MS
  }
  return Math.max(0, value)
}

function round2(value: number): number {
  return Math.round(value * 100) / 100
}

function makeCancelledError(): AdapterError {
  return new AdapterError('Client disconnected', 499, 'client_cancelled')
}

export class ContinuousBatchScheduler<TReq, TToken> {
  readonly maxBatchSize: number
  readonly maxQueueSize: number
  readonly coalesceWindowMs: number

  private readonly _executor: ContinuousBatchExecutor<TReq, TToken>
  private readonly _onWave: ((stats: BatchWaveStats) => void) | undefined
  private readonly _active = new Map<
    number,
    InternalRequestEntry<TReq, TToken>
  >()
  private readonly _pending: Array<InternalRequestEntry<TReq, TToken>> = []

  private _running = false
  private _closed = false
  private _coalesceTimer: ReturnType<typeof setTimeout> | null = null
  private _microtaskScheduled = false

  private _totalRequests = 0
  private _totalCompleted = 0
  private _totalCancelled = 0
  private _totalRejected = 0
  private _totalWaves = 0
  private _totalTokenSteps = 0
  private _maxBatchSizeObserved = 0
  private readonly _recentWaves: BatchWaveStats[] = []

  constructor(
    executor: ContinuousBatchExecutor<TReq, TToken>,
    options: ContinuousBatchOptions = {},
  ) {
    this._executor = executor
    this.maxBatchSize = clampBatchSize(options.maxBatchSize)
    this.maxQueueSize = clampNonNegativeInt(
      options.maxQueueSize,
      DEFAULT_MAX_QUEUE_SIZE,
    )
    this.coalesceWindowMs = clampCoalesceMs(options.coalesceWindowMs)
    this._onWave = options.onWave
  }

  get activeCount(): number {
    return this._active.size
  }

  get queuedCount(): number {
    return this._pending.length
  }

  get isClosed(): boolean {
    return this._closed
  }

  getTelemetry(): ContinuousBatchTelemetry {
    const avgBatchSize =
      this._totalWaves > 0 ? this._totalTokenSteps / this._totalWaves : 0
    const savingsPct =
      this._totalTokenSteps > 0
        ? (1 - this._totalWaves / this._totalTokenSteps) * 100
        : 0
    return {
      maxBatchSize: this.maxBatchSize,
      maxQueueSize: this.maxQueueSize,
      activeRequests: this._active.size,
      queuedRequests: this._pending.length,
      totalRequests: this._totalRequests,
      totalCompleted: this._totalCompleted,
      totalCancelled: this._totalCancelled,
      totalRejected: this._totalRejected,
      totalWaves: this._totalWaves,
      totalTokenSteps: this._totalTokenSteps,
      avgBatchSize: round2(avgBatchSize),
      maxBatchSizeObserved: this._maxBatchSizeObserved,
      estimatedWeightReadSavingsPct: round2(savingsPct),
      recentWaves: this._recentWaves.map(w => ({
        ...w,
        slotIds: [...w.slotIds],
      })),
    }
  }

  submit(
    request: TReq,
    options: ContinuousBatchSubmitOptions<TToken> = {},
  ): Promise<ContinuousBatchRunResult<TToken>> {
    if (this._closed) {
      this._totalRejected += 1
      return Promise.reject(
        new ServerBusyError('The batch scheduler is closed'),
      )
    }
    if (options.signal?.aborted) {
      this._totalCancelled += 1
      return Promise.reject(makeCancelledError())
    }
    const maxInFlight = this.maxBatchSize + this.maxQueueSize
    if (this._active.size + this._pending.length >= maxInFlight) {
      this._totalRejected += 1
      return Promise.reject(
        new ServerBusyError(
          `The metal batch queue is full (${this._active.size} active, ${this._pending.length} queued)`,
        ),
      )
    }

    const requestId = `req_${randomUUID().replaceAll('-', '').slice(0, 16)}`
    const startPos = clampNonNegativeInt(options.startPos, 0)
    const maxTokens =
      options.maxTokens !== undefined && Number.isFinite(options.maxTokens)
        ? Math.max(0, Math.trunc(options.maxTokens))
        : undefined

    return new Promise<ContinuousBatchRunResult<TToken>>((resolve, reject) => {
      const entry: InternalRequestEntry<TReq, TToken> = {
        requestId,
        request,
        maxTokens,
        signal: options.signal,
        onToken: options.onToken,
        resolve,
        reject,
        tokens: [],
        slotId: 0,
        pos: startPos,
        tokensGenerated: 0,
        wavesParticipated: 0,
        cancelled: false,
        settled: false,
        abortListener: null,
      }

      if (options.signal !== undefined) {
        const onAbort = (): void => {
          this._handleAbort(entry)
        }
        entry.abortListener = onAbort
        options.signal.addEventListener('abort', onAbort, { once: true })
      }

      this._totalRequests += 1
      this._pending.push(entry)
      this._schedulePump()
    })
  }

  close(): void {
    this._closed = true
    this._clearCoalesceTimer()
    while (this._pending.length > 0) {
      const entry = this._pending.shift()!
      this._rejectEntry(entry, new ServerBusyError('Batch scheduler closed'))
    }
    for (const entry of this._active.values()) {
      entry.cancelled = true
    }
  }

  private _clearCoalesceTimer(): void {
    if (this._coalesceTimer !== null) {
      clearTimeout(this._coalesceTimer)
      this._coalesceTimer = null
    }
  }

  private _cleanupAbortListener(
    entry: InternalRequestEntry<TReq, TToken>,
  ): void {
    if (entry.signal !== undefined && entry.abortListener !== null) {
      entry.signal.removeEventListener('abort', entry.abortListener)
      entry.abortListener = null
    }
  }

  private _resolveEntry(
    entry: InternalRequestEntry<TReq, TToken>,
    finishReason: string,
  ): void {
    if (entry.settled) {
      return
    }
    entry.settled = true
    this._cleanupAbortListener(entry)
    entry.resolve({
      requestId: entry.requestId,
      slotId: entry.slotId,
      tokens: entry.tokens,
      finishReason,
      wavesParticipated: entry.wavesParticipated,
    })
  }

  private _rejectEntry(
    entry: InternalRequestEntry<TReq, TToken>,
    error: unknown,
  ): void {
    if (entry.settled) {
      return
    }
    entry.settled = true
    this._cleanupAbortListener(entry)
    entry.reject(error)
  }

  private _handleAbort(entry: InternalRequestEntry<TReq, TToken>): void {
    if (entry.settled) {
      return
    }
    entry.cancelled = true
    // If still queued (not yet assigned an active slot), cancel immediately.
    if (entry.slotId === 0) {
      const idx = this._pending.indexOf(entry)
      if (idx >= 0) {
        this._pending.splice(idx, 1)
      }
      this._totalCancelled += 1
      this._rejectEntry(entry, makeCancelledError())
    }
  }

  private _allocateFreeSlotId(): number | null {
    for (let slotId = 1; slotId <= this.maxBatchSize; slotId++) {
      if (!this._active.has(slotId)) {
        return slotId
      }
    }
    return null
  }

  private _makeHandle(
    entry: InternalRequestEntry<TReq, TToken>,
  ): BatchSlotHandle<TReq> {
    return {
      requestId: entry.requestId,
      slotId: entry.slotId,
      request: entry.request,
      pos: entry.pos,
      tokensGenerated: entry.tokensGenerated,
      stepIndex: entry.tokensGenerated,
    }
  }

  private _schedulePump(): void {
    if (this._running) {
      return
    }
    const readyToFill =
      this._active.size + this._pending.length >= this.maxBatchSize
    if (readyToFill || this.coalesceWindowMs <= 0) {
      this._clearCoalesceTimer()
      if (!this._microtaskScheduled) {
        this._microtaskScheduled = true
        queueMicrotask(() => {
          this._microtaskScheduled = false
          if (
            !this._running &&
            (this._active.size > 0 || this._pending.length > 0)
          ) {
            void this._runLoop()
          }
        })
      }
      return
    }
    if (this._coalesceTimer === null) {
      this._coalesceTimer = setTimeout(() => {
        this._coalesceTimer = null
        if (
          !this._running &&
          (this._active.size > 0 || this._pending.length > 0)
        ) {
          void this._runLoop()
        }
      }, this.coalesceWindowMs)
    }
  }

  private async _releaseActiveSlot(
    entry: InternalRequestEntry<TReq, TToken>,
    reason: 'completed' | 'cancelled' | 'error',
  ): Promise<void> {
    const handle = this._makeHandle(entry)
    this._active.delete(entry.slotId)
    if (this._executor.onSlotRelease !== undefined) {
      try {
        await this._executor.onSlotRelease(handle, reason)
      } catch {}
    }
  }

  private async _pruneCancelledActive(): Promise<number> {
    let cancelled = 0
    for (const entry of this._active.values()) {
      if (!entry.cancelled && !entry.signal?.aborted) {
        continue
      }
      entry.cancelled = true
      await this._releaseActiveSlot(entry, 'cancelled')
      this._totalCancelled += 1
      this._rejectEntry(entry, makeCancelledError())
      cancelled += 1
    }
    return cancelled
  }

  private _admitPendingSlots(): number {
    let admitted = 0
    while (this._active.size < this.maxBatchSize && this._pending.length > 0) {
      const next = this._pending.shift()!
      if (next.cancelled || next.signal?.aborted) {
        next.cancelled = true
        this._totalCancelled += 1
        this._rejectEntry(next, makeCancelledError())
        continue
      }
      const slotId = this._allocateFreeSlotId()
      if (slotId === null) {
        this._pending.unshift(next)
        break
      }
      next.slotId = slotId
      this._active.set(slotId, next)
      admitted += 1
    }
    return admitted
  }

  private async _cancelActiveInWave(
    entry: InternalRequestEntry<TReq, TToken>,
  ): Promise<void> {
    entry.cancelled = true
    await this._releaseActiveSlot(entry, 'cancelled')
    this._totalCancelled += 1
    this._rejectEntry(entry, makeCancelledError())
  }

  private _isEntryCancelled(
    entry: InternalRequestEntry<TReq, TToken>,
  ): boolean {
    return entry.cancelled || entry.signal?.aborted === true
  }

  private _hasReachedMaxTokens(
    entry: InternalRequestEntry<TReq, TToken>,
  ): boolean {
    return (
      entry.maxTokens !== undefined &&
      entry.maxTokens > 0 &&
      entry.tokensGenerated >= entry.maxTokens
    )
  }

  private _resolveFinishReason(
    entry: InternalRequestEntry<TReq, TToken>,
    step: BatchStepResult<TToken>,
    stoppedByCallback: boolean,
    truncatedByMax: boolean,
    truncatedByCallback: boolean,
  ): string | null {
    if (truncatedByMax) {
      return 'length'
    }
    if (truncatedByCallback) {
      return 'stop'
    }
    const hitMax = this._hasReachedMaxTokens(entry)
    if (!step.done && !hitMax && !stoppedByCallback) {
      return null
    }
    return step.finishReason ?? (hitMax && !step.done ? 'length' : 'stop')
  }

  private async _applyWaveStep(
    entry: InternalRequestEntry<TReq, TToken>,
    step: BatchStepResult<TToken>,
  ): Promise<{
    readonly outcome: 'active' | 'completed' | 'cancelled' | 'error'
    readonly tokensEmitted: number
  }> {
    if (this._isEntryCancelled(entry)) {
      await this._cancelActiveInWave(entry)
      return { outcome: 'cancelled', tokensEmitted: 0 }
    }

    const waveTokens: readonly TToken[] =
      step.tokens !== undefined && step.tokens.length > 0
        ? step.tokens
        : [step.token]

    entry.wavesParticipated += 1
    let tokensEmitted = 0
    let stoppedByCallback = false
    let hitMax = false

    for (let i = 0; i < waveTokens.length; i++) {
      if (this._isEntryCancelled(entry)) {
        await this._cancelActiveInWave(entry)
        return { outcome: 'cancelled', tokensEmitted }
      }
      if (this._hasReachedMaxTokens(entry)) {
        hitMax = true
        break
      }

      const token = waveTokens[i]!
      const stepIdx = entry.tokensGenerated
      entry.tokens.push(token)
      entry.pos += 1
      entry.tokensGenerated += 1
      tokensEmitted += 1

      if (entry.onToken !== undefined) {
        try {
          const keepGoing = await entry.onToken(token, stepIdx)
          if (keepGoing === false) {
            stoppedByCallback = true
            break
          }
        } catch (cbError: unknown) {
          await this._releaseActiveSlot(entry, 'error')
          this._rejectEntry(entry, cbError)
          return { outcome: 'error', tokensEmitted }
        }
      }

      if (this._isEntryCancelled(entry)) {
        await this._cancelActiveInWave(entry)
        return { outcome: 'cancelled', tokensEmitted }
      }
      if (this._hasReachedMaxTokens(entry)) {
        hitMax = true
        break
      }
    }

    const finishReason = this._resolveFinishReason(
      entry,
      step,
      stoppedByCallback,
      hitMax && tokensEmitted < waveTokens.length,
      stoppedByCallback && tokensEmitted < waveTokens.length,
    )
    if (finishReason !== null) {
      await this._releaseActiveSlot(entry, 'completed')
      this._totalCompleted += 1
      this._resolveEntry(entry, finishReason)
      return { outcome: 'completed', tokensEmitted }
    }
    return { outcome: 'active', tokensEmitted }
  }

  private async _executeSingleWave(): Promise<void> {
    let cancelledInWave = await this._pruneCancelledActive()
    const admittedCount = this._admitPendingSlots()

    if (this._active.size === 0) {
      return
    }

    // Canonical ascending slot order matching bare-metal batch_slots_build_plan().
    const orderedEntries = [...this._active.values()].toSorted(
      (a, b) => a.slotId - b.slotId,
    )
    const handles = orderedEntries.map(entry => this._makeHandle(entry))
    const slotIds = handles.map(h => h.slotId)

    const waveStart = performance.now()
    let stepResults: ReadonlyArray<BatchStepResult<TToken>>
    try {
      stepResults = await this._executor.executeWave(handles)
      if (stepResults.length !== handles.length) {
        throw new AdapterError(
          `Batch wave result count mismatch: expected ${handles.length}, got ${stepResults.length}`,
          500,
          'batch_executor_error',
        )
      }
    } catch (error: unknown) {
      for (const entry of orderedEntries) {
        await this._releaseActiveSlot(entry, 'error')
        this._rejectEntry(entry, error)
      }
      return
    }

    const durationMs = performance.now() - waveStart
    this._totalWaves += 1
    if (handles.length > this._maxBatchSizeObserved) {
      this._maxBatchSizeObserved = handles.length
    }

    let completedCount = 0
    for (let i = 0; i < orderedEntries.length; i++) {
      const { outcome, tokensEmitted } = await this._applyWaveStep(
        orderedEntries[i]!,
        stepResults[i]!,
      )
      this._totalTokenSteps += tokensEmitted
      if (outcome === 'completed') {
        completedCount += 1
      } else if (outcome === 'cancelled') {
        cancelledInWave += 1
      }
    }

    const waveStats: BatchWaveStats = {
      waveIndex: this._totalWaves,
      batchSize: handles.length,
      slotIds,
      admittedCount,
      completedCount,
      cancelledCount: cancelledInWave,
      durationMs: round2(durationMs),
    }
    this._recentWaves.push(waveStats)
    if (this._recentWaves.length > 16) {
      this._recentWaves.shift()
    }
    this._onWave?.(waveStats)
  }

  private async _runLoop(): Promise<void> {
    if (this._running) {
      return
    }
    this._running = true
    try {
      while (this._active.size > 0 || this._pending.length > 0) {
        await this._executeSingleWave()
      }
    } finally {
      this._running = false
      if (this._pending.length > 0 && !this._closed) {
        this._schedulePump()
      }
    }
  }
}
