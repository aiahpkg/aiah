import { spawn } from 'node:child_process'
import type { SpawnOptions } from 'node:child_process'
import { createConnection } from 'node:net'
import type { Socket } from 'node:net'
import type { Readable, Writable } from 'node:stream'

import { AdapterError, AsyncLock } from './state.mts'

export const MAX_RESPONSE_BYTES = 2 * 1024 * 1024

const DEFAULT_BUFFER_CAPACITY = 4096
const MAX_RETAINED_BUFFER_CAPACITY = 65_536
const DEFAULT_CLOSE_TIMEOUT_MS = 2000
const SIGKILL_WAIT_TIMEOUT_MS = 1000
const LF_BYTE = 0x0a
const CR_BYTE = 0x0d
const DECIMAL_RE = /^\d+$/

type TryReadResult =
  | { readonly kind: 'pending' }
  | { readonly kind: 'line'; readonly value: string }
  | { readonly kind: 'eof' }
  | { readonly kind: 'error'; readonly error: Error }

interface LineWaiter {
  readonly maxBytes: number | undefined
  readonly resolve: (line: string | null) => void
  readonly reject: (error: Error) => void
  readonly cleanupAbort: () => void
  settled: boolean
}

function toBuffer(chunk: unknown): Buffer {
  if (Buffer.isBuffer(chunk)) {
    return chunk
  }
  if (typeof chunk === 'string') {
    return Buffer.from(chunk, 'utf8')
  }
  if (chunk instanceof Uint8Array) {
    return Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength)
  }
  return Buffer.from(String(chunk), 'utf8')
}

function toAbortError(signal: AbortSignal): Error {
  const reason: unknown = signal.reason
  if (reason instanceof Error) {
    return reason
  }
  const error = new Error(
    reason === undefined ? 'The operation was aborted' : String(reason),
  )
  error.name = 'AbortError'
  return error
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function parseDecimalInteger(raw: string): number {
  if (!DECIMAL_RE.test(raw)) {
    throw new Error('invalid decimal integer')
  }
  const parsed = Number(raw)
  if (!Number.isSafeInteger(parsed)) {
    throw new Error('integer out of safe range')
  }
  return parsed
}

function writeToStdin(stdin: Writable, data: string): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    if (stdin.destroyed || stdin.writableEnded) {
      reject(new Error('Tokenizer stdin is closed'))
      return
    }
    let settled = false
    const cleanup = (): void => {
      stdin.off('error', onError)
      stdin.off('close', onClose)
    }
    const fail = (error: Error): void => {
      if (settled) {
        return
      }
      settled = true
      cleanup()
      reject(error)
    }
    const onError = (error: Error): void => {
      fail(error)
    }
    const onClose = (): void => {
      fail(new Error('Tokenizer stdin closed during write'))
    }
    stdin.once('error', onError)
    stdin.once('close', onClose)
    try {
      stdin.write(data, 'utf8', error => {
        if (settled) {
          return
        }
        if (error !== null && error !== undefined) {
          fail(error)
          return
        }
        settled = true
        cleanup()
        resolve()
      })
    } catch (error: unknown) {
      fail(error instanceof Error ? error : new Error(String(error)))
    }
  })
}

export class LineReader {
  private readonly _stream: Readable
  private readonly _waiters: LineWaiter[] = []
  private _buf: Buffer = Buffer.allocUnsafe(0)
  private _start = 0
  private _end = 0
  private _ended = false
  private _closed = false
  private _error: Error | null = null

  private readonly _onData: (chunk: unknown) => void
  private readonly _onEnd: () => void
  private readonly _onError: (error: Error) => void
  private readonly _onClose: () => void

  constructor(stream: Readable) {
    this._stream = stream
    if (stream.errored !== null) {
      this._error = stream.errored
    }
    if (stream.readableEnded || stream.destroyed) {
      this._ended = true
    }

    this._onData = (chunk: unknown): void => {
      this._appendChunk(toBuffer(chunk))
      this._flushWaiters()
    }
    this._onEnd = (): void => {
      this._ended = true
      this._flushWaiters()
    }
    this._onError = (error: Error): void => {
      if (this._error === null) {
        this._error = error
      }
      this._flushWaiters()
    }
    this._onClose = (): void => {
      this._ended = true
      this._flushWaiters()
    }

    this._stream.on('data', this._onData)
    this._stream.on('end', this._onEnd)
    this._stream.on('error', this._onError)
    this._stream.on('close', this._onClose)
    this._stream.pause()
  }

  readLine(maxBytes?: number, signal?: AbortSignal): Promise<string | null> {
    if (signal?.aborted) {
      return Promise.reject(toAbortError(signal))
    }
    if (this._waiters.length === 0) {
      const immediate = this._tryRead(maxBytes)
      if (immediate.kind === 'line') {
        return Promise.resolve(immediate.value)
      }
      if (immediate.kind === 'eof') {
        return Promise.resolve(null)
      }
      if (immediate.kind === 'error') {
        return Promise.reject(immediate.error)
      }
    }
    return this._enqueueWaiter(maxBytes, signal)
  }

  tryReadBufferedLineWithPrefix(
    prefix: string,
    maxBytes?: number,
  ): string | null {
    if (this._waiters.length > 0 || this._error !== null || this._closed) {
      return null
    }
    const unread = this._end - this._start
    if (unread < prefix.length) {
      return null
    }
    const relNl = this._buf.subarray(this._start, this._end).indexOf(LF_BYTE)
    if (relNl === -1) {
      return null
    }
    const nlPos = this._start + relNl
    const hasCr = relNl > 0 && this._buf[nlPos - 1] === CR_BYTE
    const lineEnd = hasCr ? nlPos - 1 : nlPos
    const lineLen = lineEnd - this._start
    if (lineLen < prefix.length) {
      return null
    }
    if (maxBytes !== undefined && lineLen > maxBytes) {
      return null
    }
    for (let i = 0; i < prefix.length; i++) {
      if (this._buf[this._start + i] !== prefix.charCodeAt(i)) {
        return null
      }
    }
    const value = this._buf.toString('utf8', this._start, lineEnd)
    this._consume(nlPos + 1)
    return value
  }

  close(): void {
    if (this._closed) {
      return
    }
    this._closed = true
    this._stream.off('data', this._onData)
    this._stream.off('end', this._onEnd)
    this._stream.off('error', this._onError)
    this._stream.off('close', this._onClose)
    try {
      this._stream.pause()
    } catch {
      // Ignore pause errors on destroyed streams.
    }
    this._buf = Buffer.allocUnsafe(0)
    this._start = 0
    this._end = 0
    while (this._waiters.length > 0) {
      const waiter = this._waiters.shift()
      if (waiter === undefined || waiter.settled) {
        continue
      }
      waiter.settled = true
      waiter.cleanupAbort()
      waiter.resolve(null)
    }
  }

  private _appendChunk(chunk: Buffer): void {
    const chunkLen = chunk.length
    if (chunkLen === 0 || this._closed) {
      return
    }
    const unread = this._end - this._start
    if (unread === 0) {
      this._start = 0
      this._end = 0
    }
    if (this._buf.length - this._end < chunkLen) {
      this._ensureCapacity(unread, chunkLen)
    }
    chunk.copy(this._buf, this._end)
    this._end += chunkLen
  }

  private _ensureCapacity(unread: number, extra: number): void {
    const needed = unread + extra
    if (needed <= this._buf.length) {
      if (unread > 0) {
        this._buf.copy(this._buf, 0, this._start, this._end)
      }
      this._start = 0
      this._end = unread
      return
    }
    let nextCap = Math.max(this._buf.length * 2, DEFAULT_BUFFER_CAPACITY)
    while (nextCap < needed) {
      nextCap *= 2
    }
    const nextBuf = Buffer.allocUnsafe(nextCap)
    if (unread > 0) {
      this._buf.copy(nextBuf, 0, this._start, this._end)
    }
    this._buf = nextBuf
    this._start = 0
    this._end = unread
  }

  private _consume(nextStart: number): void {
    this._start = nextStart
    if (this._start >= this._end) {
      this._start = 0
      this._end = 0
      if (this._buf.length > MAX_RETAINED_BUFFER_CAPACITY) {
        this._buf = Buffer.allocUnsafe(DEFAULT_BUFFER_CAPACITY)
      }
    }
  }

  private _exceedsMaxWithoutNewline(unread: number, maxBytes: number): boolean {
    if (unread <= maxBytes) {
      return false
    }
    return !(unread === maxBytes + 1 && this._buf[this._end - 1] === CR_BYTE)
  }

  private _extractLine(
    lineEnd: number,
    nextStart: number,
    maxBytes: number | undefined,
  ): TryReadResult {
    const lineLen = lineEnd - this._start
    if (maxBytes !== undefined && lineLen > maxBytes) {
      return {
        kind: 'error',
        error: new Error(`Line exceeds maximum length of ${maxBytes} bytes`),
      }
    }
    const value = this._buf.toString('utf8', this._start, lineEnd)
    this._consume(nextStart)
    return { kind: 'line', value }
  }

  private _tryRead(maxBytes: number | undefined): TryReadResult {
    const unread = this._end - this._start
    if (unread > 0) {
      const relNl = this._buf.subarray(this._start, this._end).indexOf(LF_BYTE)
      if (relNl !== -1) {
        const nlPos = this._start + relNl
        const hasCr = relNl > 0 && this._buf[nlPos - 1] === CR_BYTE
        return this._extractLine(hasCr ? nlPos - 1 : nlPos, nlPos + 1, maxBytes)
      }
      if (
        maxBytes !== undefined &&
        this._exceedsMaxWithoutNewline(unread, maxBytes)
      ) {
        return {
          kind: 'error',
          error: new Error(`Line exceeds maximum length of ${maxBytes} bytes`),
        }
      }
    }
    if (this._error !== null) {
      return { kind: 'error', error: this._error }
    }
    if (this._closed) {
      return { kind: 'eof' }
    }
    if (this._ended) {
      if (unread > 0) {
        const hasCr = this._buf[this._end - 1] === CR_BYTE
        return this._extractLine(
          hasCr ? this._end - 1 : this._end,
          this._end,
          maxBytes,
        )
      }
      return { kind: 'eof' }
    }
    return { kind: 'pending' }
  }

  private _enqueueWaiter(
    maxBytes: number | undefined,
    signal: AbortSignal | undefined,
  ): Promise<string | null> {
    return new Promise<string | null>((resolve, reject) => {
      let onAbort: (() => void) | null = null
      const waiter: LineWaiter = {
        maxBytes,
        resolve,
        reject,
        cleanupAbort: () => {
          if (signal !== undefined && onAbort !== null) {
            signal.removeEventListener('abort', onAbort)
            onAbort = null
          }
        },
        settled: false,
      }
      if (signal !== undefined) {
        onAbort = (): void => {
          if (waiter.settled) {
            return
          }
          waiter.settled = true
          waiter.cleanupAbort()
          const idx = this._waiters.indexOf(waiter)
          if (idx >= 0) {
            this._waiters.splice(idx, 1)
          }
          this._maybePause()
          reject(toAbortError(signal))
        }
        signal.addEventListener('abort', onAbort, { once: true })
      }
      this._waiters.push(waiter)
      if (!this._ended && !this._closed) {
        this._stream.resume()
      }
    })
  }

  private _flushWaiters(): void {
    while (this._waiters.length > 0) {
      const waiter = this._waiters[0]
      if (waiter === undefined) {
        break
      }
      if (waiter.settled) {
        this._waiters.shift()
        continue
      }
      const result = this._tryRead(waiter.maxBytes)
      if (result.kind === 'pending') {
        break
      }
      this._waiters.shift()
      waiter.settled = true
      waiter.cleanupAbort()
      if (result.kind === 'line') {
        waiter.resolve(result.value)
      } else if (result.kind === 'eof') {
        waiter.resolve(null)
      } else {
        waiter.reject(result.error)
      }
    }
    this._maybePause()
  }

  private _maybePause(): void {
    if (this._waiters.length === 0 && !this._ended && !this._closed) {
      this._stream.pause()
    }
  }
}

export interface TokenizerModelInfo {
  readonly vocabSize: number
  readonly eogIds: ReadonlySet<number>
  readonly eosId: number | null
  readonly eotId: number | null
  readonly endoftextId: number | null
  readonly endoftextText: string | null
  readonly thinkStartId: number | null
  readonly endThinkId: number | null
  readonly architecture: string | null
}

function parseOptionalTokenId(
  value: unknown,
  vocabSize: number,
): number | null {
  return typeof value === 'number' &&
    Number.isSafeInteger(value) &&
    value >= 0 &&
    value < vocabSize
    ? value
    : null
}

function parseOptionalNonEmptyString(
  value: unknown,
  trim = false,
): string | null {
  if (typeof value !== 'string') {
    return null
  }
  const normalized = trim ? value.trim() : value
  return normalized.length > 0 ? normalized : null
}

export function parseTokenizerModelInfo(
  raw: Record<string, unknown>,
): TokenizerModelInfo | null {
  const vocabSize = raw['vocab_size']
  if (
    typeof vocabSize !== 'number' ||
    !Number.isSafeInteger(vocabSize) ||
    vocabSize <= 0
  ) {
    return null
  }
  const eogIds = new Set<number>()
  const rawEogIds = raw['eog_ids']
  if (Array.isArray(rawEogIds)) {
    for (const entry of rawEogIds) {
      const parsed = parseOptionalTokenId(entry, vocabSize)
      if (parsed !== null) {
        eogIds.add(parsed)
      }
    }
  }
  return {
    vocabSize,
    eogIds,
    eosId: parseOptionalTokenId(raw['eos_id'], vocabSize),
    eotId: parseOptionalTokenId(raw['eot_id'], vocabSize),
    endoftextId: parseOptionalTokenId(raw['endoftext_id'], vocabSize),
    endoftextText: parseOptionalNonEmptyString(raw['endoftext_text']),
    thinkStartId: parseOptionalTokenId(raw['think_start_id'], vocabSize),
    endThinkId: parseOptionalTokenId(raw['end_think_id'], vocabSize),
    architecture: parseOptionalNonEmptyString(raw['architecture'], true),
  }
}

export type TokenizerFn = (
  op: string,
  payload: Record<string, unknown>,
) => Promise<Record<string, unknown>> | Record<string, unknown>

export interface TokenizerClient {
  readonly modelInfo?: TokenizerModelInfo | null
  readonly samplerIpcSock?: string | null
  request(payload: Record<string, unknown>): Promise<Record<string, unknown>>
  applyTemplate?(
    payload: Record<string, unknown>,
  ): Promise<Record<string, unknown>>
  sampleFast(): Promise<number>
  sampleSpecFast(): Promise<number[]>
  close(): Promise<void> | void
}

export interface TokenizerSocketConnectOptions {
  maxResponseBytes?: number
  connectTimeoutMs?: number
}

export interface TokenizerChildProcess {
  readonly stdin: Writable | null
  readonly stdout: Readable | null
  readonly exitCode: number | null
  readonly signalCode: NodeJS.Signals | null
  readonly killed: boolean
  kill(signal?: NodeJS.Signals | number): boolean
  on(event: 'error', listener: (error: Error) => void): unknown
  on(
    event: 'exit',
    listener: (code: number | null, signal: NodeJS.Signals | null) => void,
  ): unknown
  once(
    event: 'exit',
    listener: (code: number | null, signal: NodeJS.Signals | null) => void,
  ): unknown
  off(
    event: 'exit',
    listener: (code: number | null, signal: NodeJS.Signals | null) => void,
  ): unknown
}

export type TokenizerSpawnImpl = (
  command: string,
  args: readonly string[],
  options: SpawnOptions,
) => TokenizerChildProcess

export interface TokenizerSpawnOptions {
  spawnImpl?: TokenizerSpawnImpl
  maxResponseBytes?: number
  closeTimeoutMs?: number
  stdioStderr?: 'inherit' | 'ignore' | 'pipe'
  samplerIpcSock?: string | null | undefined
  vocabCachePath?: string | null | undefined
}

function buildTokenizerArgs(
  model: string,
  samplerIpcSock: string | null | undefined,
  vocabCachePath: string | null | undefined,
): string[] {
  const args: string[] = ['--model', model]
  if (typeof samplerIpcSock === 'string' && samplerIpcSock.length > 0) {
    args.push('--sampler-ipc-sock', samplerIpcSock)
  }
  if (typeof vocabCachePath === 'string' && vocabCachePath.length > 0) {
    args.push('--vocab-cache', vocabCachePath)
  }
  return args
}

function spawnChildProcess(
  executable: string,
  model: string,
  options?: TokenizerSpawnOptions,
): {
  readonly child: TokenizerChildProcess
  readonly stdin: Writable
  readonly stdout: Readable
  readonly maxResponseBytes: number
  readonly closeTimeoutMs: number
} {
  const spawnFn = options?.spawnImpl ?? spawn
  const maxResponseBytes = options?.maxResponseBytes ?? MAX_RESPONSE_BYTES
  const closeTimeoutMs = options?.closeTimeoutMs ?? DEFAULT_CLOSE_TIMEOUT_MS
  const stderrMode = options?.stdioStderr ?? 'inherit'
  const args = buildTokenizerArgs(
    model,
    options?.samplerIpcSock,
    options?.vocabCachePath,
  )

  let child: TokenizerChildProcess
  try {
    child = spawnFn(executable, args, {
      stdio: ['pipe', 'pipe', stderrMode],
    })
  } catch (error: unknown) {
    throw new Error('Could not start the pinned model tokenizer', {
      cause: error,
    })
  }

  if (child.stdin === null || child.stdout === null) {
    try {
      child.kill('SIGKILL')
    } catch {
      // Ignore cleanup errors.
    }
    throw new Error('Could not start the pinned model tokenizer')
  }

  return {
    child,
    stdin: child.stdin,
    stdout: child.stdout,
    maxResponseBytes,
    closeTimeoutMs,
  }
}

export class TokenizerProcess implements TokenizerClient {
  private readonly _child: TokenizerChildProcess
  private readonly _stdin: Writable
  private readonly _stdout: Readable
  private readonly _reader: LineReader
  private readonly _lock: AsyncLock
  private readonly _maxResponseBytes: number
  private readonly _closeTimeoutMs: number
  private _exited: boolean
  private _closed = false
  private _closePromise: Promise<void> | null = null
  private _modelInfo: TokenizerModelInfo | null = null

  private constructor(
    child: TokenizerChildProcess,
    stdin: Writable,
    stdout: Readable,
    maxResponseBytes: number,
    closeTimeoutMs: number,
  ) {
    this._child = child
    this._stdin = stdin
    this._stdout = stdout
    this._reader = new LineReader(stdout)
    this._lock = new AsyncLock()
    this._maxResponseBytes = maxResponseBytes
    this._closeTimeoutMs = closeTimeoutMs
    this._exited = child.exitCode !== null || child.signalCode !== null

    stdin.on('error', () => {})
    child.on('error', () => {
      this._exited = true
    })
    child.on('exit', () => {
      this._exited = true
    })
  }

  get modelInfo(): TokenizerModelInfo | null {
    return this._modelInfo
  }

  static async spawn(
    executable: string,
    model: string,
    options?: TokenizerSpawnOptions,
  ): Promise<TokenizerProcess> {
    const { child, stdin, stdout, maxResponseBytes, closeTimeoutMs } =
      spawnChildProcess(executable, model, options)
    const instance = new TokenizerProcess(
      child,
      stdin,
      stdout,
      maxResponseBytes,
      closeTimeoutMs,
    )
    try {
      const ready = await instance.request({ op: 'ready' })
      if (ready['ready'] !== true) {
        throw new Error('tokenizer did not report ready')
      }
      instance._modelInfo = parseTokenizerModelInfo(ready)
      return instance
    } catch (error: unknown) {
      await instance.close()
      if (
        typeof options?.vocabCachePath === 'string' &&
        options.vocabCachePath.length > 0
      ) {
        return TokenizerProcess.spawn(executable, model, {
          ...options,
          vocabCachePath: null,
        })
      }
      throw new Error('Could not start the pinned model tokenizer', {
        cause: error,
      })
    }
  }

  async queryModelInfo(): Promise<TokenizerModelInfo | null> {
    const response = await this.request({ op: 'model-info' })
    const parsed = parseTokenizerModelInfo(response)
    if (parsed !== null) {
      this._modelInfo = parsed
    }
    return parsed
  }

  request(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this._withLock(async () => {
      let wireLine: string
      try {
        const serialized = JSON.stringify(payload)
        if (serialized === undefined) {
          throw new Error('unserializable request payload')
        }
        wireLine = `${serialized}\n`
      } catch {
        throw new AdapterError(
          'Tokenizer process returned an invalid response',
          502,
          'tokenizer_error',
        )
      }
      const line = await this._sendAndReadLine(wireLine)
      return this._parseJsonResponse(line)
    })
  }

  applyTemplate(
    payload: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    return this.request({ op: 'apply-template', ...payload })
  }

  sampleFast(): Promise<number> {
    return this._withLock(async () => {
      const line = await this._sendAndReadLine('S\n')
      try {
        return parseDecimalInteger(line.trim())
      } catch {
        throw new AdapterError(
          'Tokenizer process returned an invalid response',
          502,
          'tokenizer_error',
        )
      }
    })
  }

  sampleSpecFast(): Promise<number[]> {
    return this._withLock(async () => {
      const line = await this._sendAndReadLine('P\n')
      const trimmed = line.trim()
      if (trimmed.length === 0) {
        return []
      }
      try {
        const parts = trimmed.split(',')
        const tokens: number[] = []
        for (const part of parts) {
          tokens.push(parseDecimalInteger(part))
        }
        return tokens
      } catch {
        throw new AdapterError(
          'Tokenizer process returned an invalid response',
          502,
          'tokenizer_error',
        )
      }
    })
  }

  close(): Promise<void> {
    if (this._closePromise !== null) {
      return this._closePromise
    }
    this._closed = true
    this._closePromise = this._closeInternal()
    return this._closePromise
  }

  private async _withLock<T>(fn: () => Promise<T>): Promise<T> {
    await this._lock.acquire()
    try {
      return await fn()
    } finally {
      this._lock.release()
    }
  }

  private _hasExited(): boolean {
    return (
      this._exited ||
      this._child.exitCode !== null ||
      this._child.signalCode !== null
    )
  }

  private _isUnavailable(): boolean {
    return this._closed || this._hasExited()
  }

  private async _sendAndReadLine(wireLine: string): Promise<string> {
    if (this._isUnavailable()) {
      throw new AdapterError('Tokenizer process exited', 502, 'tokenizer_error')
    }
    try {
      await writeToStdin(this._stdin, wireLine)
      const line = await this._reader.readLine(this._maxResponseBytes)
      if (line === null) {
        throw new Error('missing response')
      }
      return line
    } catch (error: unknown) {
      if (error instanceof AdapterError) {
        throw error
      }
      if (this._isUnavailable()) {
        throw new AdapterError(
          'Tokenizer process exited',
          502,
          'tokenizer_error',
        )
      }
      throw new AdapterError(
        'Tokenizer process returned an invalid response',
        502,
        'tokenizer_error',
      )
    }
  }

  private _parseJsonResponse(line: string): Record<string, unknown> {
    let value: unknown
    try {
      value = JSON.parse(line)
    } catch {
      throw new AdapterError(
        'Tokenizer process returned an invalid response',
        502,
        'tokenizer_error',
      )
    }
    if (
      !isRecord(value) ||
      Object.hasOwn(value, 'error') ||
      value['ok'] === false ||
      (typeof value['status'] === 'string' && value['status'] !== 'ok')
    ) {
      throw new AdapterError(
        'Tokenizer process returned an invalid response',
        502,
        'tokenizer_error',
      )
    }
    return value
  }

  private async _closeInternal(): Promise<void> {
    this._reader.close()
    try {
      if (!this._stdin.destroyed) {
        this._stdin.end()
      }
    } catch {
      // Ignore close errors on an already broken pipe.
    }
    await this._terminateChild()
    this._destroyPipes()
  }

  private async _terminateChild(): Promise<void> {
    if (this._hasExited()) {
      return
    }
    const termWait = this._waitForExit(this._closeTimeoutMs)
    try {
      this._child.kill('SIGTERM')
    } catch {
      // Child may have already exited.
    }
    const exitedGracefully = await termWait
    if (exitedGracefully || this._hasExited()) {
      return
    }
    const killWait = this._waitForExit(
      Math.min(this._closeTimeoutMs, SIGKILL_WAIT_TIMEOUT_MS),
    )
    try {
      this._child.kill('SIGKILL')
    } catch {
      // Child may have already exited.
    }
    await killWait
  }

  private _waitForExit(timeoutMs: number): Promise<boolean> {
    if (this._hasExited()) {
      return Promise.resolve(true)
    }
    return new Promise<boolean>(resolve => {
      let settled = false
      const onExit = (): void => {
        if (settled) {
          return
        }
        settled = true
        clearTimeout(timer)
        this._child.off('exit', onExit)
        resolve(true)
      }
      const timer = setTimeout(() => {
        if (settled) {
          return
        }
        settled = true
        this._child.off('exit', onExit)
        resolve(false)
      }, timeoutMs)
      this._child.once('exit', onExit)
    })
  }

  private _destroyPipes(): void {
    try {
      if (!this._stdin.destroyed) {
        this._stdin.destroy()
      }
    } catch {
      // Ignore pipe cleanup errors.
    }
    try {
      if (!this._stdout.destroyed) {
        this._stdout.destroy()
      }
    } catch {
      // Ignore pipe cleanup errors.
    }
  }
}

const DEFAULT_SOCKET_CONNECT_TIMEOUT_MS = 2000

function connectUnixSocket(
  sockPath: string,
  timeoutMs: number,
): Promise<Socket> {
  return new Promise<Socket>((resolve, reject) => {
    const socket = createConnection({ path: sockPath })
    let settled = false
    const cleanup = (): void => {
      clearTimeout(timer)
      socket.off('connect', onConnect)
      socket.off('error', onError)
    }
    const onConnect = (): void => {
      if (settled) {
        return
      }
      settled = true
      cleanup()
      resolve(socket)
    }
    const onError = (error: Error): void => {
      if (settled) {
        return
      }
      settled = true
      cleanup()
      try {
        socket.destroy()
      } catch {}
      reject(error)
    }
    const timer = setTimeout(() => {
      if (settled) {
        return
      }
      settled = true
      cleanup()
      try {
        socket.destroy()
      } catch {}
      reject(new Error(`Timed out connecting to tokenizer socket: ${sockPath}`))
    }, timeoutMs)
    socket.once('connect', onConnect)
    socket.once('error', onError)
  })
}

export class TokenizerSocketClient implements TokenizerClient {
  private readonly _socket: Socket
  private readonly _reader: LineReader
  private readonly _lock: AsyncLock
  private readonly _maxResponseBytes: number
  private _closed = false
  private _disconnected = false
  private _closePromise: Promise<void> | null = null
  private _modelInfo: TokenizerModelInfo | null = null
  private _samplerIpcSock: string | null = null

  private constructor(socket: Socket, maxResponseBytes: number) {
    this._socket = socket
    this._reader = new LineReader(socket)
    this._lock = new AsyncLock()
    this._maxResponseBytes = maxResponseBytes

    socket.on('error', () => {
      this._disconnected = true
    })
    socket.on('close', () => {
      this._disconnected = true
    })
  }

  get modelInfo(): TokenizerModelInfo | null {
    return this._modelInfo
  }

  get samplerIpcSock(): string | null {
    return this._samplerIpcSock
  }

  static async connect(
    sockPath: string,
    options?: TokenizerSocketConnectOptions,
  ): Promise<TokenizerSocketClient> {
    const maxResponseBytes = options?.maxResponseBytes ?? MAX_RESPONSE_BYTES
    const connectTimeoutMs =
      options?.connectTimeoutMs ?? DEFAULT_SOCKET_CONNECT_TIMEOUT_MS
    const socket = await connectUnixSocket(sockPath, connectTimeoutMs)
    const instance = new TokenizerSocketClient(socket, maxResponseBytes)
    let readyTimer: ReturnType<typeof setTimeout> | undefined
    try {
      const ready = await new Promise<Record<string, unknown>>(
        (resolve, reject) => {
          readyTimer = setTimeout(() => {
            socket.destroy()
            reject(
              new Error(
                `Timed out waiting for tokenizer sidecar ready handshake (${String(connectTimeoutMs)} ms)`,
              ),
            )
          }, connectTimeoutMs)
          readyTimer.unref?.()
          instance.request({ op: 'ready' }).then(resolve, reject)
        },
      )
      if (ready['ready'] !== true) {
        throw new Error('tokenizer sidecar did not report ready')
      }
      instance._modelInfo = parseTokenizerModelInfo(ready)
      const rawIpc = ready['sampler_ipc_sock']
      instance._samplerIpcSock =
        typeof rawIpc === 'string' && rawIpc.trim().length > 0
          ? rawIpc.trim()
          : null
      return instance
    } catch (error: unknown) {
      await instance.close()
      throw new Error('Could not attach to tokenizer sidecar socket', {
        cause: error,
      })
    } finally {
      if (readyTimer !== undefined) {
        clearTimeout(readyTimer)
      }
    }
  }

  async queryModelInfo(): Promise<TokenizerModelInfo | null> {
    const response = await this.request({ op: 'model-info' })
    const parsed = parseTokenizerModelInfo(response)
    if (parsed !== null) {
      this._modelInfo = parsed
    }
    return parsed
  }

  request(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this._withLock(async () => {
      let wireLine: string
      try {
        const serialized = JSON.stringify(payload)
        if (serialized === undefined) {
          throw new Error('unserializable request payload')
        }
        wireLine = `${serialized}\n`
      } catch {
        throw new AdapterError(
          'Tokenizer process returned an invalid response',
          502,
          'tokenizer_error',
        )
      }
      const line = await this._sendAndReadLine(wireLine)
      return this._parseJsonResponse(line)
    })
  }

  applyTemplate(
    payload: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    return this.request({ op: 'apply-template', ...payload })
  }

  sampleFast(): Promise<number> {
    return this._withLock(async () => {
      const line = await this._sendAndReadLine('S\n')
      try {
        return parseDecimalInteger(line.trim())
      } catch {
        throw new AdapterError(
          'Tokenizer process returned an invalid response',
          502,
          'tokenizer_error',
        )
      }
    })
  }

  sampleSpecFast(): Promise<number[]> {
    return this._withLock(async () => {
      const line = await this._sendAndReadLine('P\n')
      const trimmed = line.trim()
      if (trimmed.length === 0) {
        return []
      }
      try {
        const parts = trimmed.split(',')
        const tokens: number[] = []
        for (const part of parts) {
          tokens.push(parseDecimalInteger(part))
        }
        return tokens
      } catch {
        throw new AdapterError(
          'Tokenizer process returned an invalid response',
          502,
          'tokenizer_error',
        )
      }
    })
  }

  close(): Promise<void> {
    if (this._closePromise !== null) {
      return this._closePromise
    }
    this._closed = true
    this._closePromise = new Promise<void>(resolve => {
      this._reader.close()
      if (this._socket.destroyed) {
        resolve()
        return
      }
      let settled = false
      const finish = (): void => {
        if (settled) {
          return
        }
        settled = true
        clearTimeout(timer)
        resolve()
      }
      const timer = setTimeout(() => {
        try {
          this._socket.destroy()
        } catch {}
        finish()
      }, 250)
      this._socket.once('close', finish)
      try {
        this._socket.end()
        this._socket.destroy()
      } catch {
        finish()
      }
    })
    return this._closePromise
  }

  private async _withLock<T>(fn: () => Promise<T>): Promise<T> {
    await this._lock.acquire()
    try {
      return await fn()
    } finally {
      this._lock.release()
    }
  }

  private _isUnavailable(): boolean {
    return this._closed || this._disconnected || this._socket.destroyed
  }

  private async _sendAndReadLine(wireLine: string): Promise<string> {
    if (this._isUnavailable()) {
      throw new AdapterError('Tokenizer process exited', 502, 'tokenizer_error')
    }
    try {
      await writeToStdin(this._socket, wireLine)
      const line = await this._reader.readLine(this._maxResponseBytes)
      if (line === null) {
        throw new Error('missing response')
      }
      return line
    } catch (error: unknown) {
      if (error instanceof AdapterError) {
        throw error
      }
      if (this._isUnavailable()) {
        throw new AdapterError(
          'Tokenizer process exited',
          502,
          'tokenizer_error',
        )
      }
      throw new AdapterError(
        'Tokenizer process returned an invalid response',
        502,
        'tokenizer_error',
      )
    }
  }

  private _parseJsonResponse(line: string): Record<string, unknown> {
    let value: unknown
    try {
      value = JSON.parse(line)
    } catch {
      throw new AdapterError(
        'Tokenizer process returned an invalid response',
        502,
        'tokenizer_error',
      )
    }
    if (
      !isRecord(value) ||
      Object.hasOwn(value, 'error') ||
      value['ok'] === false ||
      (typeof value['status'] === 'string' && value['status'] !== 'ok')
    ) {
      throw new AdapterError(
        'Tokenizer process returned an invalid response',
        502,
        'tokenizer_error',
      )
    }
    return value
  }
}
