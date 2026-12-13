export class AdapterError extends Error {
  readonly status: number
  readonly code: string

  constructor(message: string, status = 400, code = 'invalid_request_error') {
    super(message)
    this.name = 'AdapterError'
    this.status = status
    this.code = code
  }
}

export class StateTransitionError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'StateTransitionError'
  }
}

export interface StateMachineOptions {
  name?: string
  stickyTerminal?: boolean
}

export class StateMachine<S extends string> {
  protected _state: S
  private readonly _transitions: Readonly<Record<S, ReadonlySet<S>>>
  private readonly _name: string
  private readonly _stickyTerminal: boolean

  constructor(
    initial: S,
    transitions: Readonly<Record<S, ReadonlySet<S>>>,
    options?: StateMachineOptions,
  ) {
    this._state = initial
    this._transitions = transitions
    this._name = options?.name ?? 'state'
    this._stickyTerminal = options?.stickyTerminal ?? false
  }

  get state(): S {
    return this._state
  }

  get isTerminal(): boolean {
    return this._transitions[this._state].size === 0
  }

  transition(target: S): boolean {
    const allowed = this._transitions[this._state]
    if (this._stickyTerminal && allowed.size === 0) {
      return false
    }
    if (!allowed.has(target)) {
      throw new StateTransitionError(
        `Invalid ${this._name} transition: ${this._state} -> ${target}`,
      )
    }
    this._state = target
    return true
  }
}

export const PrefixCacheState = {
  EMPTY: 'empty',
  READY: 'ready',
  IN_FLIGHT: 'in_flight',
  CANCELLED_CONFIRMED: 'cancelled_confirmed',
} as const

export type PrefixCacheStateValue =
  (typeof PrefixCacheState)[keyof typeof PrefixCacheState]

const PREFIX_TRANSITIONS: Readonly<
  Record<PrefixCacheStateValue, ReadonlySet<PrefixCacheStateValue>>
> = {
  [PrefixCacheState.EMPTY]: new Set([
    PrefixCacheState.EMPTY,
    PrefixCacheState.IN_FLIGHT,
  ]),
  [PrefixCacheState.READY]: new Set([
    PrefixCacheState.EMPTY,
    PrefixCacheState.IN_FLIGHT,
  ]),
  [PrefixCacheState.IN_FLIGHT]: new Set([
    PrefixCacheState.EMPTY,
    PrefixCacheState.READY,
    PrefixCacheState.CANCELLED_CONFIRMED,
  ]),
  [PrefixCacheState.CANCELLED_CONFIRMED]: new Set([
    PrefixCacheState.EMPTY,
    PrefixCacheState.READY,
  ]),
}

export type ModelIdentity = string | ReadonlyArray<number | bigint> | null

export interface PrefixCacheEntry {
  tokens: number[]
  checkpoint: number
  context: number
  model: ModelIdentity
  abi: string
}

export interface PendingPrefix {
  tokens: number[]
  checkpoint: number
  reuse: number
  started: boolean
  saved: boolean
  confirmedOnCancel?: boolean
}

export class PrefixCacheMachine extends StateMachine<PrefixCacheStateValue> {
  cache: PrefixCacheEntry | null
  pending: PendingPrefix | null

  constructor() {
    super(PrefixCacheState.EMPTY, PREFIX_TRANSITIONS, { name: 'prefix cache' })
    this.cache = null
    this.pending = null
  }

  invalidate(): void {
    this.transition(PrefixCacheState.EMPTY)
    this.cache = null
    this.pending = null
  }

  setCache(value: PrefixCacheEntry | null): void {
    if (value === null) {
      this.invalidate()
      return
    }
    this.cache = value
    this.pending = null
    this._state = PrefixCacheState.READY
  }

  plan(tokens: readonly number[], save: number, reuse: number): void {
    this.transition(PrefixCacheState.IN_FLIGHT)
    if (reuse === 0) {
      this.cache = null
    }
    this.pending = {
      tokens: tokens.slice(0, save),
      checkpoint: save,
      reuse,
      started: false,
      saved: false,
    }
  }

  markStarted(): void {
    if (this.state === PrefixCacheState.IN_FLIGHT && this.pending !== null) {
      this.pending.started = true
    }
  }

  markSaved(): void {
    if (this.state === PrefixCacheState.IN_FLIGHT && this.pending !== null) {
      this.pending.saved = true
    }
  }

  confirmCancelled(acknowledged: number): void {
    this.transition(PrefixCacheState.CANCELLED_CONFIRMED)
    if (this.pending !== null) {
      this.pending.tokens = this.pending.tokens.slice(0, acknowledged)
      this.pending.checkpoint = acknowledged
      this.pending.confirmedOnCancel = true
    }
  }

  commit(
    context: number,
    modelIdentity: ModelIdentity,
    abi: string,
    keepExisting = false,
  ): void {
    if (
      this.state !== PrefixCacheState.IN_FLIGHT &&
      this.state !== PrefixCacheState.CANCELLED_CONFIRMED
    ) {
      throw new StateTransitionError(
        `Cannot commit prefix cache from state ${this.state}`,
      )
    }
    if (keepExisting) {
      this.transition(
        this.cache !== null ? PrefixCacheState.READY : PrefixCacheState.EMPTY,
      )
      this.pending = null
      return
    }
    const pending = this.pending
    if (pending !== null && pending.checkpoint > 0) {
      this.transition(PrefixCacheState.READY)
      this.cache = {
        tokens: pending.tokens,
        checkpoint: pending.checkpoint,
        context,
        model: modelIdentity,
        abi,
      }
    } else {
      this.transition(PrefixCacheState.EMPTY)
      this.cache = null
    }
    this.pending = null
  }
}

export const GuestRunState = {
  LAUNCHING: 'launching',
  RUNNING: 'running',
  SAMPLING: 'sampling',
  COMPLETED: 'completed',
  STOPPED_BY_CALLBACK: 'stopped_by_callback',
  CANCELLED: 'cancelled',
  TIMED_OUT: 'timed_out',
  FAILED: 'failed',
} as const

export type GuestRunStateValue =
  (typeof GuestRunState)[keyof typeof GuestRunState]

const GUEST_RUN_TRANSITIONS: Readonly<
  Record<GuestRunStateValue, ReadonlySet<GuestRunStateValue>>
> = {
  [GuestRunState.LAUNCHING]: new Set([
    GuestRunState.RUNNING,
    GuestRunState.CANCELLED,
    GuestRunState.TIMED_OUT,
    GuestRunState.FAILED,
  ]),
  [GuestRunState.RUNNING]: new Set([
    GuestRunState.SAMPLING,
    GuestRunState.COMPLETED,
    GuestRunState.STOPPED_BY_CALLBACK,
    GuestRunState.CANCELLED,
    GuestRunState.TIMED_OUT,
    GuestRunState.FAILED,
  ]),
  [GuestRunState.SAMPLING]: new Set([
    GuestRunState.RUNNING,
    GuestRunState.CANCELLED,
    GuestRunState.TIMED_OUT,
    GuestRunState.FAILED,
  ]),
  [GuestRunState.COMPLETED]: new Set(),
  [GuestRunState.STOPPED_BY_CALLBACK]: new Set(),
  [GuestRunState.CANCELLED]: new Set(),
  [GuestRunState.TIMED_OUT]: new Set(),
  [GuestRunState.FAILED]: new Set(),
}

export class GuestRunMachine extends StateMachine<GuestRunStateValue> {
  constructor() {
    super(GuestRunState.LAUNCHING, GUEST_RUN_TRANSITIONS, {
      name: 'guest run',
      stickyTerminal: true,
    })
  }
}

export const StreamState = {
  IDLE: 'idle',
  TEXT_STREAMING: 'text_streaming',
  TOOL_EMITTED: 'tool_emitted',
  FINISHED: 'finished',
} as const

export type StreamStateValue = (typeof StreamState)[keyof typeof StreamState]

const STREAM_TRANSITIONS: Readonly<
  Record<StreamStateValue, ReadonlySet<StreamStateValue>>
> = {
  [StreamState.IDLE]: new Set([
    StreamState.TEXT_STREAMING,
    StreamState.TOOL_EMITTED,
    StreamState.FINISHED,
  ]),
  [StreamState.TEXT_STREAMING]: new Set([
    StreamState.TEXT_STREAMING,
    StreamState.TOOL_EMITTED,
    StreamState.FINISHED,
  ]),
  [StreamState.TOOL_EMITTED]: new Set([
    StreamState.TOOL_EMITTED,
    StreamState.FINISHED,
  ]),
  [StreamState.FINISHED]: new Set(),
}

export class StreamStateMachine extends StateMachine<StreamStateValue> {
  constructor() {
    super(StreamState.IDLE, STREAM_TRANSITIONS, { name: 'stream' })
  }

  get started(): boolean {
    return this.state !== StreamState.IDLE
  }
}

interface LockWaiter {
  resolve: (acquired: boolean) => void
  timer: ReturnType<typeof setTimeout> | null
  settled: boolean
}

export class AsyncLock {
  private _locked = false
  private readonly _waiters: LockWaiter[] = []

  get locked(): boolean {
    return this._locked
  }

  tryAcquire(): boolean {
    if (this._locked) {
      return false
    }
    this._locked = true
    return true
  }

  acquire(timeoutMs?: number): Promise<boolean> {
    if (!this._locked) {
      this._locked = true
      return Promise.resolve(true)
    }
    if (
      timeoutMs !== undefined &&
      (timeoutMs <= 0 || Number.isNaN(timeoutMs))
    ) {
      return Promise.resolve(false)
    }
    return new Promise<boolean>(resolve => {
      const waiter: LockWaiter = {
        resolve,
        timer: null,
        settled: false,
      }
      if (timeoutMs !== undefined && Number.isFinite(timeoutMs)) {
        waiter.timer = setTimeout(() => {
          if (waiter.settled) {
            return
          }
          waiter.settled = true
          waiter.timer = null
          const idx = this._waiters.indexOf(waiter)
          if (idx >= 0) {
            this._waiters.splice(idx, 1)
          }
          waiter.resolve(false)
        }, timeoutMs)
      }
      this._waiters.push(waiter)
    })
  }

  release(): void {
    if (!this._locked) {
      throw new Error('Cannot release an unlocked AsyncLock')
    }
    while (this._waiters.length > 0) {
      const next = this._waiters.shift()!
      if (next.settled) {
        continue
      }
      next.settled = true
      if (next.timer !== null) {
        clearTimeout(next.timer)
        next.timer = null
      }
      next.resolve(true)
      return
    }
    this._locked = false
  }
}
