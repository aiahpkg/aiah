/**
 * @file Download and verify pinned GGUF ranges with HTTP/1.1 keep-alive
 *   pooling.
 */

import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  closeSync,
  mkdirSync,
  openSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
  writeSync,
  writevSync,
} from 'node:fs'
import type { FileHandle } from 'node:fs/promises'
import { open, realpath, truncate } from 'node:fs/promises'
import http from 'node:http'
import type { IncomingMessage } from 'node:http'
import https from 'node:https'
import { availableParallelism } from 'node:os'
import {
  basename,
  dirname,
  isAbsolute,
  join,
  relative,
  resolve,
} from 'node:path'
import { performance } from 'node:perf_hooks'
import type { Readable } from 'node:stream'
import { fileURLToPath } from 'node:url'
import { parseArgs, promisify } from 'node:util'
import {
  Worker,
  isMainThread,
  parentPort,
  threadId,
  workerData,
} from 'node:worker_threads'

import { handleDryRunFlag, isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Download and SHA-256 verify pinned GGUF weight ranges with HTTP keep-alive pooling.',
  help: 'Usage: node scripts/smolmaxxing/download-model.mts [--pin FILE] [--workers N] [--dry-run] [--json] <output-file>',
  category: 'metal',
  tags: ['smolmaxxing', 'download', 'model', 'gguf', 'pin'],
  json: 'native',
  passthroughArgs: true,
  mutates: true,
}

const execFileAsync = promisify(execFile)

export const MIB = 1024 * 1024
export const COPY_BUFFER_SIZE = 1024 * 1024
export const COALESCE_BUFFER_SIZE = 512 * 1024
// Keep each pwritev(2) batch well below POSIX IOV_MAX (1024 on Linux/macOS).
const MAX_WRITEV_IOVS = 256
export const RANGE_SIZE = 32 * MIB
const TAIL_SINGLE_RANGES = 16
const DEFAULT_HEDGE_DELAY_MS = 400
export const WORKERS = 16
export const SEED_LIMIT = 8
export const SEED_BYTES = SEED_LIMIT * RANGE_SIZE
export const SHARED_MEMORY = '/dev/shm'
export const SHA256 = /^[0-9a-f]{64}$/
export const MAX_ATTEMPTS = 3
export const MAX_REDIRECTS = 5
export const REQUEST_TIMEOUT = 20
export const RETRYABLE_HTTP: ReadonlySet<number> = new Set([408, 425, 429])
export const REDIRECT_HTTP: ReadonlySet<number> = new Set([
  301, 302, 303, 307, 308,
])

const RANGE_LAYOUT_RE = /^ranges ([1-9][0-9]*) ([1-9][0-9]*)$/
const NUMERIC_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/

export class TransientRangeError extends Error {
  readonly retryAfter: number | null

  constructor(
    message: string,
    retryAfter: number | null = null,
    options?: ErrorOptions,
  ) {
    super(message, options)
    this.name = 'TransientRangeError'
    this.retryAfter = retryAfter
  }
}

export class PermanentRangeError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options)
    this.name = 'PermanentRangeError'
  }
}

export class DownloadCancelled extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options)
    this.name = 'DownloadCancelled'
  }
}

export class Model {
  readonly repo: string
  readonly revision: string
  readonly filename: string
  readonly digest: string
  readonly size: number
  readonly baseUrl: string | undefined

  constructor(
    repo: string,
    revision: string,
    filename: string,
    digest: string,
    size: number,
    baseUrl?: string,
  ) {
    this.repo = repo
    this.revision = revision
    this.filename = filename
    this.digest = digest
    this.size = size
    this.baseUrl = baseUrl
  }

  get url(): string {
    const rawBase =
      this.baseUrl ??
      process.env['AIAH_HF_BASE_URL'] ??
      'https://huggingface.co'
    const base = rawBase.replace(/\/+$/, '')
    return `${base}/${this.repo}/resolve/${this.revision}/${this.filename}`
  }
}

export class Pin {
  readonly model: Model
  readonly workers: number
  readonly bounds: ReadonlyArray<readonly [number, number]>
  readonly digests: readonly string[]

  constructor(
    model: Model,
    workers: number,
    bounds: ReadonlyArray<readonly [number, number]>,
    digests: readonly string[],
  ) {
    this.model = model
    this.workers = workers
    this.bounds = bounds
    this.digests = digests
  }
}

export interface KeepAlivePoolOptions {
  timeoutMs?: number
  maxSockets?: number
}

export interface PoolResponse {
  finalUrl: string
  response: IncomingMessage
}

function isAbortError(error: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) {
    return true
  }
  return error instanceof Error && error.name === 'AbortError'
}

function parseHttpUrl(rawUrl: string): URL {
  let parsed: URL
  try {
    parsed = new URL(rawUrl)
  } catch {
    throw new PermanentRangeError(`invalid URL: ${rawUrl}`)
  }
  const scheme = parsed.protocol.slice(0, -1).toLowerCase()
  if (scheme !== 'http' && scheme !== 'https') {
    throw new PermanentRangeError(`unsupported URL scheme: ${scheme}`)
  }
  if (!parsed.hostname) {
    throw new PermanentRangeError(`invalid URL: ${rawUrl}`)
  }
  return parsed
}

async function drainResponse(response: IncomingMessage): Promise<void> {
  if (response.destroyed || response.closed) {
    return
  }
  await new Promise<void>(resolvePromise => {
    const done = () => resolvePromise()
    response.once('close', done)
    response.once('error', done)
    response.resume()
  })
}

export class KeepAlivePool {
  readonly timeoutMs: number
  private readonly httpAgent: http.Agent
  private readonly httpsAgent: https.Agent

  constructor(options: KeepAlivePoolOptions = {}) {
    this.timeoutMs = options.timeoutMs ?? REQUEST_TIMEOUT * 1000
    const maxSockets = options.maxSockets ?? 64
    this.httpAgent = new http.Agent({
      keepAlive: true,
      maxSockets,
      keepAliveMsecs: 30_000,
    })
    this.httpsAgent = new https.Agent({
      keepAlive: true,
      maxSockets,
      keepAliveMsecs: 30_000,
      ALPNProtocols: ['http/1.1'],
    })
  }

  private sendOnce(
    parsed: URL,
    method: string,
    headers: Record<string, string>,
    signal?: AbortSignal,
  ): Promise<{ response: IncomingMessage; reusedSocket: boolean }> {
    return new Promise((resolvePromise, rejectPromise) => {
      if (signal?.aborted) {
        rejectPromise(new DownloadCancelled('range download cancelled'))
        return
      }
      const isHttps = parsed.protocol === 'https:'
      const reqOptions: https.RequestOptions = {
        method,
        agent: isHttps ? this.httpsAgent : this.httpAgent,
        headers,
        timeout: this.timeoutMs,
      }
      if (signal) {
        reqOptions.signal = signal
      }
      const req = isHttps
        ? https.request(parsed, reqOptions)
        : http.request(parsed, reqOptions)

      let settled = false
      const settle = (fn: () => void) => {
        if (!settled) {
          settled = true
          fn()
        }
      }

      req.once('response', response => {
        settle(() => {
          resolvePromise({ response, reusedSocket: req.reusedSocket })
        })
      })
      req.once('timeout', () => {
        req.destroy(new TransientRangeError('network request timed out'))
      })
      req.once('error', error => {
        settle(() => {
          if (isAbortError(error, signal)) {
            rejectPromise(
              new DownloadCancelled('range download cancelled', {
                cause: error,
              }),
            )
            return
          }
          const wrapped =
            error instanceof TransientRangeError
              ? error
              : new TransientRangeError('network request failed', null, {
                  cause: error,
                })
          Object.assign(wrapped, { _reusedSocket: req.reusedSocket })
          rejectPromise(wrapped)
        })
      })
      req.end()
    })
  }

  private async sendWithStaleRetry(
    parsed: URL,
    method: string,
    headers: Record<string, string>,
    signal?: AbortSignal,
  ): Promise<IncomingMessage> {
    try {
      const { response } = await this.sendOnce(parsed, method, headers, signal)
      return response
    } catch (error) {
      if (error instanceof DownloadCancelled) {
        throw error
      }
      const reused =
        error instanceof Error &&
        (error as Error & { _reusedSocket?: boolean })._reusedSocket === true
      if (!reused) {
        throw error
      }
      const { response } = await this.sendOnce(parsed, method, headers, signal)
      return response
    }
  }

  async request(
    method: string,
    url: string,
    headers?: Record<string, string>,
    signal?: AbortSignal,
    options?: { stopOnCrossHostRedirect?: boolean },
  ): Promise<PoolResponse> {
    let curUrl = url
    const reqHeaders: Record<string, string> = {
      Connection: 'keep-alive',
      ...headers,
    }
    for (let redirect = 0; redirect <= MAX_REDIRECTS; redirect++) {
      const parsed = parseHttpUrl(curUrl)
      const response = await this.sendWithStaleRetry(
        parsed,
        method,
        reqHeaders,
        signal,
      )
      const status = response.statusCode ?? 0
      if (REDIRECT_HTTP.has(status)) {
        const rawLocation = response.headers['location']
        const location = Array.isArray(rawLocation)
          ? rawLocation[0]
          : rawLocation
        await drainResponse(response)
        if (!location) {
          throw new PermanentRangeError(
            `redirect without Location: HTTP ${status}`,
          )
        }
        const nextUrl = new URL(location, curUrl)
        const nextScheme = nextUrl.protocol.slice(0, -1).toLowerCase()
        // When resolving a signed CDN redirect (e.g. huggingface.co -> cas-bridge.xethub.hf.co),
        // stop immediately instead of paying a second throwaway TCP+TLS+HEAD RTT to the CDN host.
        // Same-host multi-hop redirects continue normally, and range GETs still follow redirects.
        if (
          options?.stopOnCrossHostRedirect &&
          (nextScheme === 'http' || nextScheme === 'https') &&
          nextUrl.host !== parsed.host
        ) {
          return { finalUrl: nextUrl.toString(), response }
        }
        curUrl = nextUrl.toString()
        continue
      }
      return { finalUrl: curUrl, response }
    }
    throw new PermanentRangeError('too many HTTP redirects')
  }

  closeAll(): void {
    this.httpAgent.destroy()
    this.httpsAgent.destroy()
  }
}

function splitLines(text: string): string[] {
  if (text.length === 0) {
    return []
  }
  return text.replace(/\r?\n$/, '').split(/\r?\n/)
}

function parsePinLayout(
  size: number,
  lines: string[],
): { workers: number; bounds: Array<readonly [number, number]> } {
  const firstLine = lines[0]
  const match = firstLine ? RANGE_LAYOUT_RE.exec(firstLine) : null
  if (!match) {
    const bounds: Array<readonly [number, number]> = [0, 1, 2].map(i => [
      Math.floor((size * i) / 3),
      Math.floor((size * (i + 1)) / 3),
    ])
    return { workers: 3, bounds }
  }
  const span = Number(match[1])
  const workers = Number(match[2])
  lines.shift()
  if (Math.ceil(size / span) > lines.length) {
    throw new Error('invalid GGUF range count')
  }
  const bounds: Array<readonly [number, number]> = []
  for (let start = 0; start < size; start += span) {
    bounds.push([start, Math.min(start + span, size)])
  }
  return { workers, bounds }
}

function validateRangeLengthsAndSeeds(
  digests: readonly string[],
  bounds: ReadonlyArray<readonly [number, number]>,
  seeds: ReadonlySet<string>,
): void {
  const lengths = new Map<string, number>()
  for (let i = 0; i < digests.length; i++) {
    const digest = digests[i]!
    const [start, stop] = bounds[i]!
    const length = stop - start
    const existing = lengths.get(digest)
    if (existing !== undefined && existing !== length) {
      throw new Error('a range hash must have a consistent size')
    }
    lengths.set(digest, length)
  }
  let seedBytes = 0
  for (const seed of seeds) {
    seedBytes += lengths.get(seed) ?? 0
  }
  if (seedBytes > SEED_BYTES) {
    throw new Error('baked GGUF ranges exceed the byte budget')
  }
}

export function readPin(pinPath: string, baseUrl?: string): Pin {
  const allLines = splitLines(readFileSync(pinPath, 'utf8'))
  if (allLines.length < 5) {
    throw new Error('invalid GGUF range manifest')
  }
  const [repo, revision, filename, checksum, lengthStr, ...lines] = allLines
  if (!/^\d+$/.test(lengthStr!)) {
    throw new Error('invalid GGUF range manifest')
  }
  const size = Number(lengthStr)
  if (!Number.isSafeInteger(size)) {
    throw new Error('invalid GGUF range manifest')
  }
  const model = new Model(repo!, revision!, filename!, checksum!, size, baseUrl)
  const { workers, bounds } = parsePinLayout(model.size, lines)
  let seeds = new Set<string>()
  if (lines[0]?.startsWith('seed ')) {
    seeds = new Set(lines.shift()!.trim().split(/\s+/).slice(1))
  }
  const digestSet = new Set(lines)
  const seedsValid = [...seeds].every(seed => digestSet.has(seed))
  const digestsValid = [checksum!, ...lines].every(d => SHA256.test(d))
  if (
    model.size < 3 ||
    workers < 1 ||
    workers > 32 ||
    lines.length !== bounds.length ||
    !digestsValid ||
    !seedsValid ||
    seeds.size > SEED_LIMIT
  ) {
    throw new Error('invalid GGUF range manifest')
  }
  validateRangeLengthsAndSeeds(lines, bounds, seeds)
  return new Pin(model, workers, bounds, lines)
}

export function retryAfterSeconds(
  value: string | string[] | undefined,
): number | null {
  const raw = Array.isArray(value) ? value[0] : value
  if (!raw) {
    return null
  }
  const trimmed = raw.trim()
  if (NUMERIC_RE.test(trimmed)) {
    const num = Number(trimmed)
    if (Number.isFinite(num)) {
      return Math.min(30, Math.max(0, num))
    }
  }
  const timestamp = Date.parse(trimmed)
  if (Number.isFinite(timestamp)) {
    const delay = (timestamp - Date.now()) / 1000
    return Math.min(30, Math.max(0, delay))
  }
  return null
}

export async function resolveDownloadUrl(
  url: string,
  pool?: KeepAlivePool,
  signal?: AbortSignal,
): Promise<string> {
  const ownPool = pool === undefined
  const activePool = ownPool ? new KeepAlivePool() : pool
  try {
    const { finalUrl, response } = await activePool.request(
      'HEAD',
      url,
      undefined,
      signal,
      { stopOnCrossHostRedirect: true },
    )
    await drainResponse(response)
    if (
      finalUrl &&
      (finalUrl.startsWith('https://') || finalUrl.startsWith('http://'))
    ) {
      return finalUrl
    }
  } catch {
    // Fall back to the original URL on HEAD errors.
  } finally {
    if (ownPool) {
      activePool.closeAll()
    }
  }
  return url
}

export interface RangeSegment {
  offset: number
  length: number
  expected: string | null
}

export interface MemoryRangeSink {
  buf: Buffer
  baseOffset: number
}

export interface CopySegmentsOptions {
  cancel?: AbortSignal
  network?: boolean
  copyBufferSize?: number
  timeoutMs?: number
  onSegmentVerified?: (segmentIndex: number) => void
  onProgress?: (bytesWritten: number) => void
  memorySink?: MemoryRangeSink
}

interface CopySegmentHooks {
  cancel?: AbortSignal
  onSegmentVerified?: (segmentIndex: number) => void
  onProgress?: (bytesWritten: number) => void
  memorySink?: MemoryRangeSink
}

function writeFullSync(fd: number, chunk: Buffer, position: number): void {
  let written = 0
  while (written < chunk.length) {
    const bytesWritten = writeSync(
      fd,
      chunk,
      written,
      chunk.length - written,
      position + written,
    )
    if (bytesWritten <= 0) {
      throw new Error('incomplete local GGUF write')
    }
    written += bytesWritten
  }
}

function writeSinkChunk(
  sink: MemoryRangeSink,
  chunk: Buffer,
  position: number,
): void {
  const destOffset = position - sink.baseOffset
  if (destOffset < 0 || destOffset + chunk.length > sink.buf.length) {
    throw new PermanentRangeError('GGUF range returned too many bytes')
  }
  chunk.copy(sink.buf, destOffset)
}

function writeSinkChunks(
  sink: MemoryRangeSink,
  chunks: readonly Buffer[],
  position: number,
): void {
  let offset = position
  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i]!
    writeSinkChunk(sink, chunk, offset)
    offset += chunk.length
  }
}

async function writeFull(
  fh: FileHandle,
  chunk: Buffer,
  position: number,
): Promise<void> {
  let written = 0
  while (written < chunk.length) {
    const { bytesWritten } = await fh.write(
      chunk,
      written,
      chunk.length - written,
      position + written,
    )
    if (bytesWritten <= 0) {
      throw new Error('incomplete local GGUF write')
    }
    written += bytesWritten
  }
}

interface SegmentCursor {
  index: number
  pos: number
  remaining: number
  totalWritten: number
  hash: ReturnType<typeof createHash>
}

function advanceSegmentCursor(
  segments: readonly RangeSegment[],
  cursor: SegmentCursor,
  take: number,
  hooks?: CopySegmentHooks,
): void {
  cursor.pos += take
  cursor.remaining -= take
  cursor.totalWritten += take
  hooks?.onProgress?.(cursor.totalWritten)
  if (cursor.remaining === 0) {
    if (hooks?.cancel?.aborted) {
      throw new DownloadCancelled('range download cancelled')
    }
    const verifiedIndex = cursor.index
    const seg = segments[verifiedIndex]!
    if (seg.expected !== null && cursor.hash.digest('hex') !== seg.expected) {
      throw new PermanentRangeError('GGUF range failed verification')
    }
    hooks?.onSegmentVerified?.(verifiedIndex)
    cursor.index++
    const next = segments[cursor.index]
    if (next) {
      cursor.pos = next.offset
      cursor.remaining = next.length
      cursor.hash = createHash('sha256')
    }
  }
}

function writevFullSync(
  fd: number,
  chunks: readonly Buffer[],
  totalLen: number,
  position: number,
): void {
  if (chunks.length === 1) {
    writeFullSync(fd, chunks[0]!, position)
    return
  }
  let written = 0
  let chunkIdx = 0
  let chunkOff = 0
  while (written < totalLen) {
    let views: readonly Buffer[]
    if (chunkIdx === 0 && chunkOff === 0) {
      views = chunks
    } else if (chunkOff === 0) {
      views = chunks.slice(chunkIdx)
    } else {
      views = [
        chunks[chunkIdx]!.subarray(chunkOff),
        ...chunks.slice(chunkIdx + 1),
      ]
    }
    const bytesWritten = writevSync(fd, views, position + written)
    if (bytesWritten <= 0) {
      throw new Error('incomplete local GGUF write')
    }
    written += bytesWritten
    if (written < totalLen) {
      let rem = bytesWritten
      while (rem > 0 && chunkIdx < chunks.length) {
        const avail = chunks[chunkIdx]!.length - chunkOff
        if (rem < avail) {
          chunkOff += rem
          rem = 0
        } else {
          rem -= avail
          chunkIdx++
          chunkOff = 0
        }
      }
    }
  }
}

async function writevFull(
  fh: FileHandle,
  chunks: readonly Buffer[],
  totalLen: number,
  position: number,
): Promise<void> {
  if (chunks.length === 1) {
    await writeFull(fh, chunks[0]!, position)
    return
  }
  let written = 0
  let chunkIdx = 0
  let chunkOff = 0
  while (written < totalLen) {
    let views: readonly Buffer[]
    if (chunkIdx === 0 && chunkOff === 0) {
      views = chunks
    } else if (chunkOff === 0) {
      views = chunks.slice(chunkIdx)
    } else {
      views = [
        chunks[chunkIdx]!.subarray(chunkOff),
        ...chunks.slice(chunkIdx + 1),
      ]
    }
    const { bytesWritten } = await fh.writev(views, position + written)
    if (bytesWritten <= 0) {
      throw new Error('incomplete local GGUF write')
    }
    written += bytesWritten
    if (written < totalLen) {
      let rem = bytesWritten
      while (rem > 0 && chunkIdx < chunks.length) {
        const avail = chunks[chunkIdx]!.length - chunkOff
        if (rem < avail) {
          chunkOff += rem
          rem = 0
        } else {
          rem -= avail
          chunkIdx++
          chunkOff = 0
        }
      }
    }
  }
}

interface SegmentStage {
  chunks: Buffer[]
  len: number
  cap: number
}

function clearStage(stage: SegmentStage): void {
  stage.len = 0
  stage.chunks.length = 0
}

function flushStageSync(
  fd: number,
  segments: readonly RangeSegment[],
  cursor: SegmentCursor,
  stage: SegmentStage,
  hooks?: CopySegmentHooks,
): void {
  const totalLen = stage.len
  if (totalLen === 0) {
    return
  }
  const { chunks } = stage
  stage.len = 0
  if (hooks?.cancel?.aborted) {
    chunks.length = 0
    throw new DownloadCancelled('range download cancelled')
  }
  try {
    if (hooks?.memorySink) {
      writeSinkChunks(hooks.memorySink, chunks, cursor.pos)
    } else {
      writevFullSync(fd, chunks, totalLen, cursor.pos)
    }
    for (let i = 0; i < chunks.length; i++) {
      cursor.hash.update(chunks[i]!)
    }
  } finally {
    chunks.length = 0
  }
  advanceSegmentCursor(segments, cursor, totalLen, hooks)
}

async function flushStage(
  fh: FileHandle,
  segments: readonly RangeSegment[],
  cursor: SegmentCursor,
  stage: SegmentStage,
  hooks?: CopySegmentHooks,
): Promise<void> {
  const totalLen = stage.len
  if (totalLen === 0) {
    return
  }
  const { chunks } = stage
  stage.len = 0
  if (hooks?.cancel?.aborted) {
    chunks.length = 0
    throw new DownloadCancelled('range download cancelled')
  }
  try {
    await writevFull(fh, chunks, totalLen, cursor.pos)
    for (let i = 0; i < chunks.length; i++) {
      cursor.hash.update(chunks[i]!)
    }
  } finally {
    chunks.length = 0
  }
  advanceSegmentCursor(segments, cursor, totalLen, hooks)
}

function sliceChunk(chunk: Buffer, offset: number, take: number): Buffer {
  return offset === 0 && take === chunk.length
    ? chunk
    : chunk.subarray(offset, offset + take)
}

function writeDirectSync(
  fd: number,
  slice: Buffer,
  pos: number,
  hooks?: CopySegmentHooks,
): void {
  if (hooks?.memorySink) {
    writeSinkChunk(hooks.memorySink, slice, pos)
  } else {
    writeFullSync(fd, slice, pos)
  }
}

function buildCopySegmentHooks(options: CopySegmentsOptions): CopySegmentHooks {
  const hooks: CopySegmentHooks = {}
  if (options.cancel !== undefined) {
    hooks.cancel = options.cancel
  }
  if (options.onSegmentVerified !== undefined) {
    hooks.onSegmentVerified = options.onSegmentVerified
  }
  if (options.onProgress !== undefined) {
    hooks.onProgress = options.onProgress
  }
  if (options.memorySink !== undefined) {
    hooks.memorySink = options.memorySink
  }
  return hooks
}

function consumeChunkSync(
  chunk: Buffer,
  fd: number,
  segments: readonly RangeSegment[],
  cursor: SegmentCursor,
  stage: SegmentStage,
  hooks?: CopySegmentHooks,
): void {
  let offsetInChunk = 0
  while (offsetInChunk < chunk.length) {
    if (hooks?.cancel?.aborted) {
      clearStage(stage)
      throw new DownloadCancelled('range download cancelled')
    }
    if (cursor.index >= segments.length) {
      clearStage(stage)
      throw new PermanentRangeError('GGUF range returned too many bytes')
    }
    const segRemaining = cursor.remaining - stage.len
    const availInChunk = chunk.length - offsetInChunk
    if (
      stage.len === 0 &&
      (availInChunk >= stage.cap || availInChunk >= segRemaining)
    ) {
      const take = Math.min(segRemaining, availInChunk, stage.cap)
      const slice = sliceChunk(chunk, offsetInChunk, take)
      writeDirectSync(fd, slice, cursor.pos, hooks)
      cursor.hash.update(slice)
      advanceSegmentCursor(segments, cursor, take, hooks)
      offsetInChunk += take
      continue
    }
    const take = Math.min(segRemaining, availInChunk, stage.cap - stage.len)
    stage.chunks.push(sliceChunk(chunk, offsetInChunk, take))
    stage.len += take
    offsetInChunk += take
    if (
      stage.len === stage.cap ||
      stage.len === cursor.remaining ||
      stage.chunks.length >= MAX_WRITEV_IOVS
    ) {
      flushStageSync(fd, segments, cursor, stage, hooks)
    }
  }
}

async function consumeChunk(
  chunk: Buffer,
  fh: FileHandle,
  segments: readonly RangeSegment[],
  cursor: SegmentCursor,
  stage: SegmentStage,
  hooks?: CopySegmentHooks,
): Promise<void> {
  let offsetInChunk = 0
  while (offsetInChunk < chunk.length) {
    if (hooks?.cancel?.aborted) {
      clearStage(stage)
      throw new DownloadCancelled('range download cancelled')
    }
    if (cursor.index >= segments.length) {
      clearStage(stage)
      throw new PermanentRangeError('GGUF range returned too many bytes')
    }
    const segRemaining = cursor.remaining - stage.len
    const availInChunk = chunk.length - offsetInChunk
    if (
      stage.len === 0 &&
      (availInChunk >= stage.cap || availInChunk >= segRemaining)
    ) {
      const take = Math.min(segRemaining, availInChunk, stage.cap)
      const slice = sliceChunk(chunk, offsetInChunk, take)
      await writeFull(fh, slice, cursor.pos)
      cursor.hash.update(slice)
      advanceSegmentCursor(segments, cursor, take, hooks)
      offsetInChunk += take
      continue
    }
    const take = Math.min(segRemaining, availInChunk, stage.cap - stage.len)
    stage.chunks.push(sliceChunk(chunk, offsetInChunk, take))
    stage.len += take
    offsetInChunk += take
    if (
      stage.len === stage.cap ||
      stage.len === cursor.remaining ||
      stage.chunks.length >= MAX_WRITEV_IOVS
    ) {
      await flushStage(fh, segments, cursor, stage, hooks)
    }
  }
}

function mapCopyError(
  error: unknown,
  network: boolean,
  cancel?: AbortSignal,
): unknown {
  if (error instanceof DownloadCancelled || cancel?.aborted) {
    return new DownloadCancelled('range download cancelled', { cause: error })
  }
  if (error instanceof PermanentRangeError) {
    return error
  }
  if (network) {
    return new TransientRangeError('network read failed', null, {
      cause: error,
    })
  }
  return error
}

async function drainStreamToSegments(
  stream: Readable,
  fh: FileHandle | number,
  segments: readonly RangeSegment[],
  cursor: SegmentCursor,
  copyBufferSize: number,
  network: boolean,
  hooks?: CopySegmentHooks,
): Promise<void> {
  const flushCap = Math.max(1, Math.min(COALESCE_BUFFER_SIZE, copyBufferSize))
  const stage: SegmentStage = {
    chunks: [],
    len: 0,
    cap: flushCap,
  }
  let writeError: unknown
  let hasWriteError = false
  try {
    for await (const rawChunk of stream) {
      const chunk = Buffer.isBuffer(rawChunk)
        ? rawChunk
        : Buffer.from(rawChunk as Uint8Array)
      try {
        if (typeof fh === 'number') {
          consumeChunkSync(chunk, fh, segments, cursor, stage, hooks)
        } else {
          await consumeChunk(chunk, fh, segments, cursor, stage, hooks)
        }
      } catch (error) {
        clearStage(stage)
        writeError = error
        hasWriteError = true
        stream.destroy()
        throw error
      }
    }
    if (stage.len > 0) {
      try {
        if (typeof fh === 'number') {
          flushStageSync(fh, segments, cursor, stage, hooks)
        } else {
          await flushStage(fh, segments, cursor, stage, hooks)
        }
      } catch (error) {
        clearStage(stage)
        writeError = error
        hasWriteError = true
        throw error
      }
    }
  } catch (error) {
    clearStage(stage)
    if (hasWriteError) {
      throw writeError
    }
    throw mapCopyError(error, network, hooks?.cancel)
  }
}

export async function copySegments(
  stream: Readable,
  fh: FileHandle | number,
  segments: readonly RangeSegment[],
  options: CopySegmentsOptions = {},
): Promise<void> {
  const { cancel, network = false, copyBufferSize = COPY_BUFFER_SIZE } = options
  const first = segments[0]
  if (!first) {
    return
  }
  const cursor: SegmentCursor = {
    index: 0,
    pos: first.offset,
    remaining: first.length,
    totalWritten: 0,
    hash: createHash('sha256'),
  }
  const hooks = buildCopySegmentHooks(options)
  const onAbort = () => {
    stream.destroy(new DownloadCancelled('range download cancelled'))
  }
  if (cancel?.aborted) {
    onAbort()
    throw new DownloadCancelled('range download cancelled')
  }
  cancel?.addEventListener('abort', onAbort, { once: true })
  try {
    await drainStreamToSegments(
      stream,
      fh,
      segments,
      cursor,
      copyBufferSize,
      network,
      hooks,
    )
  } finally {
    cancel?.removeEventListener('abort', onAbort)
  }
  if (cancel?.aborted) {
    throw new DownloadCancelled('range download cancelled')
  }
  if (cursor.index < segments.length) {
    throw network
      ? new TransientRangeError('incomplete GGUF range')
      : new Error('incomplete GGUF range')
  }
}

export async function copyRange(
  stream: Readable,
  fh: FileHandle | number,
  offset: number,
  length: number,
  expected: string | null,
  options: CopySegmentsOptions = {},
): Promise<void> {
  await copySegments(stream, fh, [{ offset, length, expected }], options)
}

export async function sleepAbortable(
  ms: number,
  signal?: AbortSignal,
): Promise<void> {
  if (ms <= 0) {
    if (signal?.aborted) {
      throw new DownloadCancelled('range download cancelled')
    }
    return
  }
  await new Promise<void>((resolvePromise, rejectPromise) => {
    if (signal?.aborted) {
      rejectPromise(new DownloadCancelled('range download cancelled'))
      return
    }
    const onAbort = () => {
      clearTimeout(timer)
      rejectPromise(new DownloadCancelled('range download cancelled'))
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolvePromise()
    }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

export interface FetchRangeOptions {
  cancel?: AbortSignal
  parts?: readonly RangeSegment[]
  directUrl?: string
  fh?: FileHandle | number
  pool?: KeepAlivePool
  maxAttempts?: number
  timeoutMs?: number
  copyBufferSize?: number
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>
  onSegmentVerified?: (segmentIndex: number) => void
  onProgress?: (bytesWritten: number) => void
  memorySink?: MemoryRangeSink
}

function validateRangeResponse(
  response: IncomingMessage,
  start: number,
  end: number,
  modelSize: number,
): void {
  const status = response.statusCode ?? 0
  if (status !== 206) {
    const retryAfter = retryAfterSeconds(response.headers['retry-after'])
    response.destroy()
    if (RETRYABLE_HTTP.has(status) || (status >= 500 && status < 600)) {
      throw new TransientRangeError(`transient HTTP ${status}`, retryAfter)
    }
    throw new PermanentRangeError(`permanent HTTP ${status}`)
  }
  const expectedHeader = `bytes ${start}-${end}/${modelSize}`
  if (response.headers['content-range'] !== expectedHeader) {
    response.destroy()
    throw new PermanentRangeError('unexpected GGUF Content-Range')
  }
}

async function streamRangeToTarget(
  response: IncomingMessage,
  target: string,
  segments: readonly RangeSegment[],
  options: FetchRangeOptions,
): Promise<void> {
  let localFd: number | undefined
  try {
    options.onProgress?.(0)
    const activeFh =
      options.memorySink !== undefined
        ? -1
        : (options.fh ?? (localFd = openSync(target, 'r+')))
    const copyOptions: CopySegmentsOptions = { network: true }
    if (options.cancel) {
      copyOptions.cancel = options.cancel
    }
    if (options.copyBufferSize !== undefined) {
      copyOptions.copyBufferSize = options.copyBufferSize
    }
    if (options.onSegmentVerified !== undefined) {
      copyOptions.onSegmentVerified = options.onSegmentVerified
    }
    if (options.onProgress !== undefined) {
      copyOptions.onProgress = options.onProgress
    }
    if (options.memorySink !== undefined) {
      copyOptions.memorySink = options.memorySink
    }
    await copySegments(response, activeFh, segments, copyOptions)
  } catch (error) {
    response.destroy()
    throw error
  } finally {
    if (localFd !== undefined) {
      closeSync(localFd)
    }
  }
}

function buildRangeRequestUrl(
  baseUrl: string,
  modelUrl: string,
  start: number,
  end: number,
  attempt: number,
): string {
  if (baseUrl !== modelUrl) {
    return baseUrl
  }
  const suffix = attempt ? `&retry=${attempt}` : ''
  const sep = baseUrl.includes('?') ? '&' : '?'
  return `${baseUrl}${sep}range=${start}-${end}${suffix}`
}

function computeRetryDelayMs(
  error: TransientRangeError,
  attempt: number,
): number {
  const delaySec =
    error.retryAfter ?? (0.8 + Math.random() * 0.4) * Math.min(8, 2 ** attempt)
  return delaySec * 1000
}

function createOwnedPool(timeoutMs?: number): KeepAlivePool {
  const poolOptions: KeepAlivePoolOptions = {}
  if (timeoutMs !== undefined) {
    poolOptions.timeoutMs = timeoutMs
  }
  return new KeepAlivePool(poolOptions)
}

export async function fetchRange(
  model: Model,
  bounds: readonly [number, number],
  target: string,
  offset: number,
  expected: string | null,
  options: FetchRangeOptions = {},
): Promise<number> {
  const [start, stop] = bounds
  const end = stop - 1
  const baseUrl = options.directUrl || model.url
  const maxAttempts = options.maxAttempts ?? MAX_ATTEMPTS
  const sleepFn = options.sleep ?? sleepAbortable
  const ownPool = options.pool === undefined
  const activePool = ownPool
    ? createOwnedPool(options.timeoutMs)
    : options.pool!
  const segments: readonly RangeSegment[] = options.parts ?? [
    { offset, length: stop - start, expected },
  ]

  try {
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      if (options.cancel?.aborted) {
        throw new DownloadCancelled('range download cancelled')
      }
      const requestUrl = buildRangeRequestUrl(
        baseUrl,
        model.url,
        start,
        end,
        attempt,
      )
      try {
        const { response } = await activePool.request(
          'GET',
          requestUrl,
          { Range: `bytes=${start}-${end}` },
          options.cancel,
        )
        validateRangeResponse(response, start, end, model.size)
        await streamRangeToTarget(response, target, segments, options)
        return attempt
      } catch (error) {
        if (!(error instanceof TransientRangeError)) {
          throw error
        }
        console.log(
          `Model range ${start}-${end}: attempt=${attempt + 1} error=${error.name}`,
        )
        if (attempt + 1 === maxAttempts) {
          throw error
        }
        await sleepFn(computeRetryDelayMs(error, attempt), options.cancel)
      }
    }
    throw new TransientRangeError('range retries exhausted')
  } finally {
    if (ownPool) {
      activePool.closeAll()
    }
  }
}

export interface AllocateOptions {
  sharedMemory?: string
  reserveDisk?: (targetPath: string, size: number) => Promise<boolean> | boolean
}

async function isUnderDirectory(
  targetPath: string,
  directory: string,
): Promise<boolean> {
  let resolvedTarget: string
  let resolvedDir: string
  try {
    resolvedTarget = await realpath(targetPath)
  } catch {
    resolvedTarget = resolve(targetPath)
  }
  try {
    resolvedDir = await realpath(directory)
  } catch {
    resolvedDir = resolve(directory)
  }
  const rel = relative(resolvedDir, resolvedTarget)
  return rel !== '' && !rel.startsWith('..') && !isAbsolute(rel)
}

async function defaultReserveDisk(
  targetPath: string,
  size: number,
): Promise<boolean> {
  if (process.platform !== 'linux' || size <= 0) {
    return false
  }
  try {
    await execFileAsync('fallocate', ['-l', String(size), targetPath])
    return true
  } catch {
    return false
  }
}

export async function allocate(
  target: string,
  size: number,
  options: AllocateOptions = {},
): Promise<void> {
  const sharedMemory = options.sharedMemory ?? SHARED_MEMORY
  const fh = await open(target, 'w')
  try {
    const onSharedMemory = await isUnderDirectory(target, sharedMemory)
    // On runner shared memory (/dev/shm), skip fallocate/pre-zeroing and use
    // ftruncate only so range writes fault 2 MiB hugepages lazily as bytes arrive.
    if (onSharedMemory) {
      await fh.truncate(size)
      return
    }
  } finally {
    await fh.close()
  }

  const reserve = options.reserveDisk ?? defaultReserveDisk
  const reserved = await reserve(target, size)
  if (!reserved) {
    await truncate(target, size)
  }
}

export async function runBoundedJobs<T, R>(
  items: readonly T[],
  worker: (item: T, signal: AbortSignal) => Promise<R>,
  workers: number,
  abortController = new AbortController(),
): Promise<R[]> {
  const results = Array.from<R>({ length: items.length })
  let nextIndex = 0
  let hasError = false
  let firstError: unknown

  const runWorker = async () => {
    while (!hasError && !abortController.signal.aborted) {
      const idx = nextIndex++
      if (idx >= items.length) {
        return
      }
      try {
        results[idx] = await worker(items[idx]!, abortController.signal)
      } catch (error) {
        if (!hasError) {
          hasError = true
          firstError = error
          abortController.abort()
        }
        return
      }
    }
  }

  const concurrency = Math.min(workers, items.length)
  await Promise.all(Array.from({ length: concurrency }, runWorker))
  if (hasError) {
    throw firstError
  }
  return results
}

export function parseAlsoArg(spec: string): readonly [string, string] {
  const sepIndex = spec.lastIndexOf(':')
  if (sepIndex <= 0 || sepIndex === spec.length - 1) {
    throw new Error(`invalid --also target (expected OUT:PIN): ${spec}`)
  }
  return [spec.slice(0, sepIndex), spec.slice(sepIndex + 1)]
}

function touchAtomicallySync(readyPath: string): void {
  const tmpPath = join(
    dirname(readyPath),
    `.range0-ready.${process.pid}.${threadId}.${Date.now()}.tmp`,
  )
  writeFileSync(tmpPath, Buffer.alloc(0))
  try {
    renameSync(tmpPath, readyPath)
  } catch (error) {
    rmSync(tmpPath, { force: true })
    throw error
  }
}

export const STREAM_PROGRESS_MAGIC = 0x53_54_52_4d
export const STREAM_PROGRESS_BYTES = 32
export const STREAM_PROGRESS_PAGE_BYTES = 4096
export const STREAM_PROGRESS_STATE = Object.freeze({
  DISABLED: 0,
  STREAMING: 1,
  COMPLETE: 2,
  ERROR: 3,
})

export function encodeStreamProgress(
  state: number,
  verifiedEnd: number,
  totalBytes: number,
  waitCycles = 0,
): Uint8Array {
  const buf = new Uint8Array(STREAM_PROGRESS_BYTES)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  view.setUint32(0, STREAM_PROGRESS_MAGIC, true)
  view.setUint32(4, state >>> 0, true)
  view.setBigUint64(8, BigInt(Math.max(0, Math.trunc(verifiedEnd))), true)
  view.setBigUint64(16, BigInt(Math.max(0, Math.trunc(totalBytes))), true)
  view.setBigUint64(24, BigInt(Math.max(0, Math.trunc(waitCycles))), true)
  return buf
}

type Range = readonly [number, number]

export class ContiguousRangeWatermark {
  private readonly _bounds: readonly Range[]
  private readonly _done: Uint8Array
  private _nextIndex = 0
  private _verifiedBytes = 0

  constructor(bounds: readonly Range[]) {
    this._bounds = bounds
    this._done = new Uint8Array(bounds.length)
  }

  get verifiedBytes(): number {
    return this._verifiedBytes
  }

  get isComplete(): boolean {
    return this._nextIndex >= this._bounds.length
  }

  markRangeDone(index: number): number {
    if (index < 0 || index >= this._bounds.length) {
      return this._verifiedBytes
    }
    if (this._done[index] === 0) {
      this._done[index] = 1
      while (
        this._nextIndex < this._bounds.length &&
        this._done[this._nextIndex] === 1
      ) {
        this._verifiedBytes = this._bounds[this._nextIndex]![1]
        this._nextIndex += 1
      }
    }
    return this._verifiedBytes
  }
}

export interface DownloadOptions {
  groupRanges?: number
  also?: ReadonlyArray<readonly [string, string]>
  range0Ready?: string
  progressFile?: string
  workers?: number
  workerThreads?: number
  baseUrl?: string
  sharedMemory?: string
  copyBufferSize?: number
  timeoutMs?: number
  maxAttempts?: number
  hedgeDelayMs?: number
  beforeAllocate?: () => Promise<void>
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>
}

export interface RangeJob {
  targetIdx: number
  first: number
  count: number
}

const WORKER_DATA_KIND = 'aiah-download-model-worker' as const
const SHARED_NEXT_JOB = 0
const SHARED_ABORT = 1
const SHARED_RETRIES = 2
const SHARED_RANGE0_NOTIFIED = 3
const SHARED_COMPLETED = 4
const SHARED_HEADER_INTS = 5

const JOB_STRIDE = 5
const JOB_STATE = 0
const JOB_START_MS = 1
const JOB_BYTES_DONE = 2
const JOB_ORIG_ACTIVE = 3
const JOB_ACTIVE_COUNT = 4

const JOB_IN_FLIGHT = 1
const JOB_HEDGED = 2
const JOB_DONE = 3

interface SerializedTargetSpec {
  outPath: string
  repo: string
  revision: string
  filename: string
  digest: string
  size: number
  baseUrl: string | undefined
  bounds: ReadonlyArray<readonly [number, number]>
  digests: readonly string[]
}

interface DownloadWorkerData {
  kind: typeof WORKER_DATA_KIND
  sharedBuffer: SharedArrayBuffer
  epochMs: number
  specs: readonly SerializedTargetSpec[]
  jobs: readonly RangeJob[]
  perWorkerConcurrency: number
  totalWorkers: number
  hedgeDelayMs: number
  range0Ready: string | undefined
  trackProgress: boolean
  copyBufferSize: number | undefined
  timeoutMs: number | undefined
  maxAttempts: number | undefined
}

interface SerializedWorkerError {
  name: string
  message: string
  retryAfter: number | null
  code?: string
}

type MainToWorkerMessage =
  | { type: 'start'; directUrls: readonly string[] }
  | { type: 'abort' }
  | { type: 'job-done'; jobIdx: number }

type WorkerToMainMessage =
  | { type: 'error'; error: SerializedWorkerError }
  | { type: 'job-done'; jobIdx: number }
  | { type: 'job-verified'; jobIdx: number }
  | { type: 'worker-done' }

function isDownloadWorkerData(value: unknown): value is DownloadWorkerData {
  return (
    typeof value === 'object' &&
    value !== null &&
    'kind' in value &&
    (value as { kind?: unknown }).kind === WORKER_DATA_KIND
  )
}

function isWorkerErrorMessage(
  value: unknown,
): value is { type: 'error'; error: SerializedWorkerError } {
  return (
    typeof value === 'object' &&
    value !== null &&
    (value as { type?: unknown }).type === 'error' &&
    'error' in value
  )
}

function isJobDoneMessage(
  value: unknown,
): value is { type: 'job-done'; jobIdx: number } {
  return (
    typeof value === 'object' &&
    value !== null &&
    (value as { type?: unknown }).type === 'job-done' &&
    typeof (value as { jobIdx?: unknown }).jobIdx === 'number'
  )
}

function isJobVerifiedMessage(
  value: unknown,
): value is { type: 'job-verified'; jobIdx: number } {
  return (
    typeof value === 'object' &&
    value !== null &&
    (value as { type?: unknown }).type === 'job-verified' &&
    typeof (value as { jobIdx?: unknown }).jobIdx === 'number'
  )
}

function isWorkerDoneMessage(value: unknown): value is { type: 'worker-done' } {
  return (
    typeof value === 'object' &&
    value !== null &&
    (value as { type?: unknown }).type === 'worker-done'
  )
}

function isStartMessage(
  value: unknown,
): value is { type: 'start'; directUrls: readonly string[] } {
  return (
    typeof value === 'object' &&
    value !== null &&
    (value as { type?: unknown }).type === 'start' &&
    Array.isArray((value as { directUrls?: unknown }).directUrls)
  )
}

function isAbortMessage(value: unknown): value is { type: 'abort' } {
  return (
    typeof value === 'object' &&
    value !== null &&
    (value as { type?: unknown }).type === 'abort'
  )
}

function serializeWorkerError(error: unknown): SerializedWorkerError {
  if (error instanceof TransientRangeError) {
    return {
      name: 'TransientRangeError',
      message: error.message,
      retryAfter: error.retryAfter,
    }
  }
  if (error instanceof PermanentRangeError) {
    return {
      name: 'PermanentRangeError',
      message: error.message,
      retryAfter: null,
    }
  }
  if (error instanceof DownloadCancelled) {
    return {
      name: 'DownloadCancelled',
      message: error.message,
      retryAfter: null,
    }
  }
  if (error instanceof Error) {
    const serialized: SerializedWorkerError = {
      name: error.name,
      message: error.message,
      retryAfter: null,
    }
    const errCode = (error as NodeJS.ErrnoException).code
    if (typeof errCode === 'string') {
      serialized.code = errCode
    }
    return serialized
  }
  return {
    name: 'Error',
    message: String(error),
    retryAfter: null,
  }
}

function deserializeWorkerError(serialized: SerializedWorkerError): Error {
  if (serialized.name === 'PermanentRangeError') {
    return new PermanentRangeError(serialized.message)
  }
  if (serialized.name === 'TransientRangeError') {
    return new TransientRangeError(serialized.message, serialized.retryAfter)
  }
  if (serialized.name === 'DownloadCancelled') {
    return new DownloadCancelled(serialized.message)
  }
  const err = new Error(serialized.message)
  err.name = serialized.name
  if (serialized.code !== undefined) {
    Object.assign(err, { code: serialized.code })
  }
  return err
}

function resolveWorkerCount(primaryPin: Pin, explicitWorkers?: number): number {
  const override =
    explicitWorkers !== undefined
      ? String(explicitWorkers)
      : process.env['AIAH_DOWNLOAD_WORKERS'] || 'pin'
  const workers = override === 'pin' ? primaryPin.workers : Number(override)
  if (!Number.isInteger(workers) || workers < 1 || workers > 32) {
    throw new Error('download worker count must be between 1 and 32')
  }
  return workers
}

function resolveWorkerThreadCount(
  explicitThreads: number | undefined,
  totalBytes: number,
  workers: number,
  jobCount: number,
  hasCustomSleep: boolean,
): number {
  if (explicitThreads !== undefined) {
    if (
      !Number.isInteger(explicitThreads) ||
      explicitThreads < 1 ||
      explicitThreads > 32
    ) {
      throw new Error('download worker thread count must be between 1 and 32')
    }
    return Math.min(explicitThreads, Math.max(1, jobCount))
  }
  if (totalBytes >= 16 * MIB && !hasCustomSleep) {
    return Math.max(1, Math.min(4, availableParallelism(), workers, jobCount))
  }
  return 1
}

export function buildRangeJobs(
  specs: ReadonlyArray<readonly [string, Pin]>,
  groupRanges: number,
  workers = TAIL_SINGLE_RANGES,
): RangeJob[] {
  // Queue Range 0 of the primary model FIRST so header/metadata is ready earliest.
  // Under --group-ranges 2 with >tailSingleRanges ranges, leave the final wave of
  // ranges as single 32 MiB jobs so every socket stays busy on the tail wave.
  const tailSingleRanges = Math.max(TAIL_SINGLE_RANGES, workers)
  const jobs: RangeJob[] = []
  for (let targetIdx = 0; targetIdx < specs.length; targetIdx++) {
    const total = specs[targetIdx]![1].bounds.length
    if (groupRanges === 2 && total > tailSingleRanges) {
      const pairedEnd = total - tailSingleRanges
      for (let first = 0; first < pairedEnd; first += 2) {
        jobs.push({
          targetIdx,
          first,
          count: Math.min(2, pairedEnd - first),
        })
      }
      for (let first = pairedEnd; first < total; first++) {
        jobs.push({ targetIdx, first, count: 1 })
      }
    } else {
      for (let first = 0; first < total; first += groupRanges) {
        jobs.push({
          targetIdx,
          first,
          count: Math.min(groupRanges, total - first),
        })
      }
    }
  }
  return jobs
}

function buildJobParts(
  bounds: ReadonlyArray<readonly [number, number]>,
  digests: readonly string[],
  first: number,
  count: number,
): { parts: RangeSegment[]; start: number; stop: number } {
  const sliceBounds = bounds.slice(first, first + count)
  const parts: RangeSegment[] = sliceBounds.map(([s, e], offsetIdx) => ({
    offset: s,
    length: e - s,
    expected: digests[first + offsetIdx]!,
  }))
  const start = parts[0]!.offset
  const lastPart = parts.at(-1)!
  return { parts, start, stop: lastPart.offset + lastPart.length }
}

function buildFetchRangeOptions(
  parts: readonly RangeSegment[],
  directUrl: string,
  fd: number,
  pool: KeepAlivePool,
  signal: AbortSignal,
  extra: {
    copyBufferSize: number | undefined
    timeoutMs: number | undefined
    maxAttempts: number | undefined
    sleep?: ((ms: number, signal?: AbortSignal) => Promise<void>) | undefined
    onSegmentVerified?: ((segmentIndex: number) => void) | undefined
    onProgress?: ((bytesWritten: number) => void) | undefined
    memorySink?: MemoryRangeSink | undefined
  },
): FetchRangeOptions {
  const fetchOpts: FetchRangeOptions = {
    cancel: signal,
    parts,
    directUrl,
    fh: fd,
    pool,
  }
  if (extra.copyBufferSize !== undefined) {
    fetchOpts.copyBufferSize = extra.copyBufferSize
  }
  if (extra.timeoutMs !== undefined) {
    fetchOpts.timeoutMs = extra.timeoutMs
  }
  if (extra.maxAttempts !== undefined) {
    fetchOpts.maxAttempts = extra.maxAttempts
  }
  if (extra.sleep !== undefined) {
    fetchOpts.sleep = extra.sleep
  }
  if (extra.onSegmentVerified !== undefined) {
    fetchOpts.onSegmentVerified = extra.onSegmentVerified
  }
  if (extra.onProgress !== undefined) {
    fetchOpts.onProgress = extra.onProgress
  }
  if (extra.memorySink !== undefined) {
    fetchOpts.memorySink = extra.memorySink
  }
  return fetchOpts
}

function serializeSpecs(
  specs: ReadonlyArray<readonly [string, Pin]>,
): SerializedTargetSpec[] {
  return specs.map(([outPath, specPin]) => ({
    outPath,
    repo: specPin.model.repo,
    revision: specPin.model.revision,
    filename: specPin.model.filename,
    digest: specPin.model.digest,
    size: specPin.model.size,
    baseUrl: specPin.model.baseUrl,
    bounds: specPin.bounds,
    digests: specPin.digests,
  }))
}

function createSharedStateBuffer(jobCount: number): SharedArrayBuffer {
  return new SharedArrayBuffer((SHARED_HEADER_INTS + jobCount * JOB_STRIDE) * 4)
}

function jobBaseOffset(jobIdx: number): number {
  return SHARED_HEADER_INTS + jobIdx * JOB_STRIDE
}

function computeJobSizes(
  specs: readonly SerializedTargetSpec[],
  jobs: readonly RangeJob[],
): number[] {
  return jobs.map(job => {
    const bounds = specs[job.targetIdx]!.bounds
    const start = bounds[job.first]![0]
    const stop = bounds[job.first + job.count - 1]![1]
    return stop - start
  })
}

class JobAbortRegistry {
  private readonly controllers = new Map<number, Set<AbortController>>()

  register(
    jobIdx: number,
    globalSignal: AbortSignal,
  ): { ac: AbortController; dispose: () => void } {
    const ac = new AbortController()
    const onGlobalAbort = () => ac.abort()
    if (globalSignal.aborted) {
      ac.abort()
    } else {
      globalSignal.addEventListener('abort', onGlobalAbort, { once: true })
    }
    let set = this.controllers.get(jobIdx)
    if (!set) {
      set = new Set()
      this.controllers.set(jobIdx, set)
    }
    set.add(ac)
    return {
      ac,
      dispose: () => {
        globalSignal.removeEventListener('abort', onGlobalAbort)
        const current = this.controllers.get(jobIdx)
        if (current) {
          current.delete(ac)
          if (current.size === 0) {
            this.controllers.delete(jobIdx)
          }
        }
      },
    }
  }

  abortJob(jobIdx: number): void {
    const set = this.controllers.get(jobIdx)
    if (!set) {
      return
    }
    for (const ac of set) {
      ac.abort()
    }
  }
}

interface PullerRuntime {
  shared: Int32Array
  epochMs: number
  specs: readonly SerializedTargetSpec[]
  jobs: readonly RangeJob[]
  jobSizes: readonly number[]
  directUrls: readonly string[]
  models: readonly Model[]
  fds: readonly number[]
  connPool: KeepAlivePool
  globalSignal: AbortSignal
  aborts: JobAbortRegistry
  concurrency: number
  totalWorkers: number
  hedgeDelayMs: number
  range0Ready: string | undefined
  copyBufferSize: number | undefined
  timeoutMs: number | undefined
  maxAttempts: number | undefined
  sleep?: ((ms: number, signal?: AbortSignal) => Promise<void>) | undefined
  notifyJobDone: (jobIdx: number) => void
  notifyJobVerified: (jobIdx: number) => void
  reportFatalError: (error: unknown) => void
}

function nowElapsedMs(epochMs: number): number {
  return Math.max(0, Math.trunc(Date.now() - epochMs))
}

function maybeNotifyRange0(rt: PullerRuntime, signal: AbortSignal): void {
  if (
    rt.range0Ready &&
    !signal.aborted &&
    Atomics.load(rt.shared, SHARED_ABORT) === 0 &&
    Atomics.compareExchange(rt.shared, SHARED_RANGE0_NOTIFIED, 0, 1) === 0
  ) {
    touchAtomicallySync(rt.range0Ready)
  }
}

function handleAttemptError(
  rt: PullerRuntime,
  base: number,
  error: unknown,
): void {
  if (Atomics.load(rt.shared, base + JOB_STATE) === JOB_DONE) {
    return
  }
  if (
    error instanceof DownloadCancelled &&
    (rt.globalSignal.aborted || Atomics.load(rt.shared, SHARED_ABORT) !== 0)
  ) {
    return
  }
  if (error instanceof TransientRangeError) {
    const prevActive = Atomics.sub(rt.shared, base + JOB_ACTIVE_COUNT, 1)
    if (
      prevActive > 1 &&
      Atomics.load(rt.shared, base + JOB_STATE) !== JOB_DONE
    ) {
      return
    }
  }
  rt.reportFatalError(error)
}

async function executeOriginalAttempt(
  rt: PullerRuntime,
  idx: number,
): Promise<void> {
  const base = jobBaseOffset(idx)
  const job = rt.jobs[idx]!
  const spec = rt.specs[job.targetIdx]!
  const { parts, start, stop } = buildJobParts(
    spec.bounds,
    spec.digests,
    job.first,
    job.count,
  )
  const isRange0Job =
    job.targetIdx === 0 && job.first === 0 && Boolean(rt.range0Ready)
  Atomics.store(rt.shared, base + JOB_START_MS, nowElapsedMs(rt.epochMs))
  Atomics.store(rt.shared, base + JOB_BYTES_DONE, 0)
  Atomics.store(rt.shared, base + JOB_ORIG_ACTIVE, 1)
  Atomics.store(rt.shared, base + JOB_ACTIVE_COUNT, 1)
  Atomics.store(rt.shared, base + JOB_STATE, JOB_IN_FLIGHT)

  const { ac, dispose } = rt.aborts.register(idx, rt.globalSignal)
  let range0Touched = false
  const touchRange0 = () => {
    if (!range0Touched) {
      range0Touched = true
      maybeNotifyRange0(rt, ac.signal)
    }
  }
  try {
    const fetchOpts = buildFetchRangeOptions(
      parts,
      rt.directUrls[job.targetIdx]!,
      rt.fds[job.targetIdx]!,
      rt.connPool,
      ac.signal,
      {
        copyBufferSize: rt.copyBufferSize,
        timeoutMs: rt.timeoutMs,
        maxAttempts: rt.maxAttempts,
        sleep: rt.sleep,
        onProgress: bytesWritten => {
          Atomics.store(rt.shared, base + JOB_BYTES_DONE, bytesWritten)
        },
        onSegmentVerified: isRange0Job
          ? segmentIndex => {
              if (segmentIndex === 0) {
                touchRange0()
              }
            }
          : undefined,
      },
    )
    const retries = await fetchRange(
      rt.models[job.targetIdx]!,
      [start, stop],
      spec.outPath,
      start,
      null,
      fetchOpts,
    )
    const prev = Atomics.exchange(rt.shared, base + JOB_STATE, JOB_DONE)
    if (prev !== JOB_DONE) {
      if (isRange0Job && !range0Touched) {
        touchRange0()
      }
      Atomics.add(rt.shared, SHARED_COMPLETED, 1)
      if (prev === JOB_HEDGED) {
        rt.notifyJobDone(idx)
      }
      rt.notifyJobVerified(idx)
    }
    if (retries > 0) {
      Atomics.add(rt.shared, SHARED_RETRIES, retries)
    }
  } catch (error) {
    handleAttemptError(rt, base, error)
  } finally {
    dispose()
    Atomics.store(rt.shared, base + JOB_ORIG_ACTIVE, 0)
  }
}

async function waitForOriginalDrain(
  rt: PullerRuntime,
  base: number,
): Promise<boolean> {
  while (Atomics.load(rt.shared, base + JOB_ORIG_ACTIVE) !== 0) {
    if (
      rt.globalSignal.aborted ||
      Atomics.load(rt.shared, SHARED_ABORT) !== 0
    ) {
      return false
    }
    try {
      await sleepAbortable(2, rt.globalSignal)
    } catch {
      return false
    }
  }
  return true
}

async function executeHedgedAttempt(
  rt: PullerRuntime,
  idx: number,
): Promise<void> {
  const base = jobBaseOffset(idx)
  const job = rt.jobs[idx]!
  const spec = rt.specs[job.targetIdx]!
  const { parts, start, stop } = buildJobParts(
    spec.bounds,
    spec.digests,
    job.first,
    job.count,
  )
  const isRange0Job =
    job.targetIdx === 0 && job.first === 0 && Boolean(rt.range0Ready)
  const memorySink: MemoryRangeSink = {
    buf: Buffer.allocUnsafe(stop - start),
    baseOffset: start,
  }
  const { ac, dispose } = rt.aborts.register(idx, rt.globalSignal)
  try {
    if (Atomics.load(rt.shared, base + JOB_STATE) === JOB_DONE) {
      return
    }
    const fetchOpts = buildFetchRangeOptions(
      parts,
      rt.directUrls[job.targetIdx]!,
      -1,
      rt.connPool,
      ac.signal,
      {
        copyBufferSize: rt.copyBufferSize,
        timeoutMs: rt.timeoutMs,
        maxAttempts: rt.maxAttempts,
        sleep: rt.sleep,
        memorySink,
      },
    )
    const retries = await fetchRange(
      rt.models[job.targetIdx]!,
      [start, stop],
      spec.outPath,
      start,
      null,
      fetchOpts,
    )
    if (
      Atomics.compareExchange(
        rt.shared,
        base + JOB_STATE,
        JOB_HEDGED,
        JOB_DONE,
      ) === JOB_HEDGED
    ) {
      rt.notifyJobDone(idx)
      const drained = await waitForOriginalDrain(rt, base)
      if (!drained) {
        return
      }
      writeFullSync(rt.fds[job.targetIdx]!, memorySink.buf, start)
      rt.notifyJobVerified(idx)
      if (isRange0Job) {
        maybeNotifyRange0(rt, rt.globalSignal)
      }
      Atomics.add(rt.shared, SHARED_COMPLETED, 1)
      if (retries > 0) {
        Atomics.add(rt.shared, SHARED_RETRIES, retries)
      }
    }
  } catch (error) {
    handleAttemptError(rt, base, error)
  } finally {
    dispose()
  }
}

function evaluateStragglerJob(
  elapsed: number,
  done: number,
  jobSize: number,
  hedgeDelayMs: number,
): { eligible: boolean; waitMs: number } {
  if (done * 5 >= jobSize * 4) {
    return { eligible: false, waitMs: hedgeDelayMs }
  }
  if (elapsed < hedgeDelayMs) {
    return { eligible: false, waitMs: hedgeDelayMs - elapsed }
  }
  const projectedRemainingMs =
    done <= 0 ? Number.POSITIVE_INFINITY : ((jobSize - done) / done) * elapsed
  if (projectedRemainingMs > hedgeDelayMs) {
    return { eligible: true, waitMs: 0 }
  }
  const remainingBytes = jobSize - done
  const stallCrossMs = Math.ceil(
    (hedgeDelayMs * done) / remainingBytes - elapsed,
  )
  return { eligible: false, waitMs: Math.max(5, stallCrossMs) }
}

function findStragglerCandidate(
  shared: Int32Array,
  jobSizes: readonly number[],
  nowMs: number,
  hedgeDelayMs: number,
): { candidateIdx: number; earliestWaitMs: number; hasInFlight: boolean } {
  let candidateIdx = -1
  let oldestElapsed = -1
  let earliestWaitMs = hedgeDelayMs
  let hasInFlight = false
  for (let j = 0; j < jobSizes.length; j++) {
    const base = jobBaseOffset(j)
    if (Atomics.load(shared, base + JOB_STATE) !== JOB_IN_FLIGHT) {
      continue
    }
    hasInFlight = true
    const elapsed = nowMs - Atomics.load(shared, base + JOB_START_MS)
    const done = Atomics.load(shared, base + JOB_BYTES_DONE)
    const verdict = evaluateStragglerJob(
      elapsed,
      done,
      jobSizes[j]!,
      hedgeDelayMs,
    )
    if (verdict.eligible) {
      if (elapsed > oldestElapsed) {
        oldestElapsed = elapsed
        candidateIdx = j
      }
    } else if (verdict.waitMs < earliestWaitMs) {
      earliestWaitMs = verdict.waitMs
    }
  }
  return { candidateIdx, earliestWaitMs, hasInFlight }
}

async function runTailHedgeLoop(rt: PullerRuntime): Promise<void> {
  if (rt.hedgeDelayMs <= 0 || rt.totalWorkers <= 1) {
    return
  }
  while (
    !rt.globalSignal.aborted &&
    Atomics.load(rt.shared, SHARED_ABORT) === 0 &&
    Atomics.load(rt.shared, SHARED_COMPLETED) < rt.jobs.length
  ) {
    const { candidateIdx, earliestWaitMs, hasInFlight } =
      findStragglerCandidate(
        rt.shared,
        rt.jobSizes,
        nowElapsedMs(rt.epochMs),
        rt.hedgeDelayMs,
      )
    if (candidateIdx >= 0) {
      const base = jobBaseOffset(candidateIdx)
      Atomics.add(rt.shared, base + JOB_ACTIVE_COUNT, 1)
      if (
        Atomics.compareExchange(
          rt.shared,
          base + JOB_STATE,
          JOB_IN_FLIGHT,
          JOB_HEDGED,
        ) === JOB_IN_FLIGHT
      ) {
        await executeHedgedAttempt(rt, candidateIdx)
      } else {
        Atomics.sub(rt.shared, base + JOB_ACTIVE_COUNT, 1)
      }
      continue
    }
    if (!hasInFlight) {
      return
    }
    const waitMs = Math.min(50, Math.max(5, earliestWaitMs))
    try {
      await sleepAbortable(waitMs, rt.globalSignal)
    } catch {
      return
    }
  }
}

async function runPullerGroup(rt: PullerRuntime): Promise<void> {
  const runPuller = async (): Promise<void> => {
    while (
      !rt.globalSignal.aborted &&
      Atomics.load(rt.shared, SHARED_ABORT) === 0
    ) {
      const idx = Atomics.add(rt.shared, SHARED_NEXT_JOB, 1)
      if (idx >= rt.jobs.length) {
        await runTailHedgeLoop(rt)
        return
      }
      await executeOriginalAttempt(rt, idx)
    }
  }
  const activePullers = Math.min(rt.concurrency, Math.max(1, rt.jobs.length))
  await Promise.all(Array.from({ length: activePullers }, runPuller))
}

async function runDownloadWorker(data: DownloadWorkerData): Promise<void> {
  const shared = new Int32Array(data.sharedBuffer)
  const abortController = new AbortController()
  const aborts = new JobAbortRegistry()
  let resolveStart!: (urls: readonly string[] | null) => void
  let startSettled = false
  const startPromise = new Promise<readonly string[] | null>(resolvePromise => {
    resolveStart = urls => {
      if (!startSettled) {
        startSettled = true
        resolvePromise(urls)
      }
    }
  })
  const onMessage = (msg: unknown) => {
    if (isStartMessage(msg)) {
      resolveStart(msg.directUrls)
    } else if (isAbortMessage(msg)) {
      abortController.abort()
      resolveStart(null)
    } else if (isJobDoneMessage(msg)) {
      aborts.abortJob(msg.jobIdx)
    }
  }
  parentPort?.on('message', onMessage)

  const poolOptions: KeepAlivePoolOptions = {
    maxSockets: data.perWorkerConcurrency * 2,
  }
  if (data.timeoutMs !== undefined) {
    poolOptions.timeoutMs = data.timeoutMs
  }
  const connPool = new KeepAlivePool(poolOptions)
  const fds: number[] = []
  let reportedError = false

  const reportFatalError = (error: unknown): void => {
    const alreadyAborted =
      abortController.signal.aborted || Atomics.load(shared, SHARED_ABORT) !== 0
    if (error instanceof DownloadCancelled && alreadyAborted) {
      return
    }
    Atomics.store(shared, SHARED_ABORT, 1)
    abortController.abort()
    if (!reportedError) {
      reportedError = true
      const msg: WorkerToMainMessage = {
        type: 'error',
        error: serializeWorkerError(error),
      }
      // oxlint-disable-next-line unicorn/require-post-message-target-origin -- node:worker_threads parentPort has no targetOrigin
      parentPort?.postMessage(msg)
    }
  }

  try {
    if (Atomics.load(shared, SHARED_ABORT) !== 0) {
      return
    }
    const directUrls = await startPromise
    if (directUrls === null || Atomics.load(shared, SHARED_ABORT) !== 0) {
      return
    }
    const models = data.specs.map(
      spec =>
        new Model(
          spec.repo,
          spec.revision,
          spec.filename,
          spec.digest,
          spec.size,
          spec.baseUrl,
        ),
    )
    for (const spec of data.specs) {
      fds.push(openSync(spec.outPath, 'r+'))
    }
    await runPullerGroup({
      shared,
      epochMs: data.epochMs,
      specs: data.specs,
      jobs: data.jobs,
      jobSizes: computeJobSizes(data.specs, data.jobs),
      directUrls,
      models,
      fds,
      connPool,
      globalSignal: abortController.signal,
      aborts,
      concurrency: data.perWorkerConcurrency,
      totalWorkers: data.totalWorkers,
      hedgeDelayMs: data.hedgeDelayMs,
      range0Ready: data.range0Ready,
      copyBufferSize: data.copyBufferSize,
      timeoutMs: data.timeoutMs,
      maxAttempts: data.maxAttempts,
      notifyJobDone: jobIdx => {
        aborts.abortJob(jobIdx)
        const msg: WorkerToMainMessage = { type: 'job-done', jobIdx }
        // oxlint-disable-next-line unicorn/require-post-message-target-origin -- node:worker_threads parentPort has no targetOrigin
        parentPort?.postMessage(msg)
      },
      notifyJobVerified: jobIdx => {
        if (!data.trackProgress) {
          return
        }
        const msg: WorkerToMainMessage = { type: 'job-verified', jobIdx }
        // oxlint-disable-next-line unicorn/require-post-message-target-origin -- node:worker_threads parentPort has no targetOrigin
        parentPort?.postMessage(msg)
      },
      reportFatalError,
    })
  } catch (error) {
    reportFatalError(error)
  } finally {
    connPool.closeAll()
    for (const fd of fds) {
      closeSync(fd)
    }
    try {
      const doneMsg: WorkerToMainMessage = { type: 'worker-done' }
      // oxlint-disable-next-line unicorn/require-post-message-target-origin -- node:worker_threads parentPort has no targetOrigin
      parentPort?.postMessage(doneMsg)
    } catch {
      // Parent port may already be closed.
    }
    parentPort?.off('message', onMessage)
    parentPort?.unref()
  }
}

async function allocateSpecs(
  specs: ReadonlyArray<readonly [string, Pin]>,
  allocOptions: AllocateOptions,
  beforeAllocate?: () => Promise<void>,
): Promise<void> {
  if (beforeAllocate !== undefined) {
    await beforeAllocate()
  }
  await Promise.all(
    specs.map(([outPath, specPin]) =>
      allocate(outPath, specPin.model.size, allocOptions),
    ),
  )
}

function detachAndTerminateWorkers(workers: readonly Worker[]): void {
  for (const worker of workers) {
    worker.removeAllListeners('message')
    worker.removeAllListeners('error')
    worker.removeAllListeners('exit')
    worker.on('error', () => undefined)
    worker.unref()
    void worker.terminate().catch(() => undefined)
  }
}

async function runSingleThreadDownload(
  specs: ReadonlyArray<readonly [string, Pin]>,
  jobs: readonly RangeJob[],
  workers: number,
  options: DownloadOptions,
  allocOptions: AllocateOptions,
): Promise<number> {
  const fds: number[] = []
  const poolOptions: KeepAlivePoolOptions = {
    maxSockets: Math.max(workers * 2, 32),
  }
  if (options.timeoutMs !== undefined) {
    poolOptions.timeoutMs = options.timeoutMs
  }
  const connPool = new KeepAlivePool(poolOptions)
  try {
    const [, directUrls] = await Promise.all([
      allocateSpecs(specs, allocOptions, options.beforeAllocate),
      Promise.all(
        specs.map(([, specPin]) =>
          resolveDownloadUrl(specPin.model.url, connPool),
        ),
      ),
    ])
    for (const [outPath] of specs) {
      fds.push(openSync(outPath, 'r+'))
    }
    const serializedSpecs = serializeSpecs(specs)
    const shared = new Int32Array(createSharedStateBuffer(jobs.length))
    const abortController = new AbortController()
    const aborts = new JobAbortRegistry()
    const progressTracker = createStreamProgressTracker(
      options.progressFile,
      serializedSpecs[0]?.size ?? 0,
      serializedSpecs[0]?.bounds,
      jobs,
    )
    let firstError: unknown
    let hasError = false
    let completed = false

    try {
      await runPullerGroup({
        shared,
        epochMs: Date.now(),
        specs: serializedSpecs,
        jobs,
        jobSizes: computeJobSizes(serializedSpecs, jobs),
        directUrls,
        models: specs.map(([, specPin]) => specPin.model),
        fds,
        connPool,
        globalSignal: abortController.signal,
        aborts,
        concurrency: workers,
        totalWorkers: workers,
        hedgeDelayMs: options.hedgeDelayMs ?? DEFAULT_HEDGE_DELAY_MS,
        range0Ready: options.range0Ready,
        copyBufferSize: options.copyBufferSize,
        timeoutMs: options.timeoutMs,
        maxAttempts: options.maxAttempts,
        sleep: options.sleep,
        notifyJobDone: jobIdx => {
          aborts.abortJob(jobIdx)
        },
        notifyJobVerified: jobIdx => {
          progressTracker.onJobCompleted(jobIdx)
        },
        reportFatalError: error => {
          if (!hasError) {
            hasError = true
            firstError = error
            Atomics.store(shared, SHARED_ABORT, 1)
            abortController.abort()
          }
        },
      })
      if (!hasError) {
        completed = true
      }
    } finally {
      progressTracker.finalize(!completed)
    }
    if (hasError) {
      throw firstError
    }
    return Atomics.load(shared, SHARED_RETRIES)
  } finally {
    connPool.closeAll()
    for (const fd of fds) {
      closeSync(fd)
    }
  }
}

interface StreamProgressTracker {
  onJobCompleted: (jobIdx: number) => void
  finalize: (failed: boolean) => void
}

function createStreamProgressTracker(
  progressFilePath: string | undefined,
  primarySize: number,
  primaryBounds: readonly Range[] | undefined,
  jobs: readonly RangeJob[],
): StreamProgressTracker {
  if (!progressFilePath || !primaryBounds) {
    return { onJobCompleted: () => {}, finalize: () => {} }
  }
  mkdirSync(dirname(progressFilePath), { recursive: true })
  const tmpPath = `${progressFilePath}.tmp.${process.pid}.${Math.random().toString(36).slice(2)}`
  const fd = openSync(tmpPath, 'w+')
  const initialPage = Buffer.alloc(STREAM_PROGRESS_PAGE_BYTES)
  initialPage.set(
    encodeStreamProgress(STREAM_PROGRESS_STATE.STREAMING, 0, primarySize),
    0,
  )
  try {
    writeSync(fd, initialPage, 0, initialPage.byteLength, 0)
    renameSync(tmpPath, progressFilePath)
  } catch (error) {
    closeSync(fd)
    throw error
  }
  const writeHeader = (state: number, verifiedEnd: number) => {
    const header = encodeStreamProgress(state, verifiedEnd, primarySize)
    writeSync(fd, header, 0, header.byteLength, 0)
  }
  const watermark = new ContiguousRangeWatermark(primaryBounds)
  let lastBytes = 0
  return {
    onJobCompleted: jobIdx => {
      const job = jobs[jobIdx]
      if (job === undefined || job.targetIdx !== 0) {
        return
      }
      for (let r = job.first; r < job.first + job.count; r++) {
        watermark.markRangeDone(r)
      }
      if (watermark.verifiedBytes > lastBytes) {
        lastBytes = watermark.verifiedBytes
        writeHeader(STREAM_PROGRESS_STATE.STREAMING, lastBytes)
      }
    },
    finalize: failed => {
      try {
        writeHeader(
          failed ? STREAM_PROGRESS_STATE.ERROR : STREAM_PROGRESS_STATE.COMPLETE,
          failed ? lastBytes : primarySize,
        )
      } finally {
        closeSync(fd)
      }
    },
  }
}

async function awaitAndFinalizeThreadedDownload(
  donePromises: ReadonlyArray<Promise<void>>,
  spawned: readonly Worker[],
  progressTracker: StreamProgressTracker,
  hasError: () => boolean,
): Promise<void> {
  let finalized = false
  try {
    await Promise.all(donePromises)
    detachAndTerminateWorkers(spawned)
    finalized = true
    progressTracker.finalize(hasError())
  } finally {
    if (!finalized) {
      detachAndTerminateWorkers(spawned)
      progressTracker.finalize(true)
    }
  }
}

async function runThreadedDownload(
  specs: ReadonlyArray<readonly [string, Pin]>,
  jobs: readonly RangeJob[],
  workers: number,
  numThreads: number,
  options: DownloadOptions,
  allocOptions: AllocateOptions,
): Promise<number> {
  const baseConcurrency = Math.floor(workers / numThreads)
  const remainder = workers % numThreads
  const mainConcurrency = Math.max(1, baseConcurrency + (remainder > 0 ? 1 : 0))
  const mainPoolOptions: KeepAlivePoolOptions = {
    maxSockets: Math.max(mainConcurrency * 2, specs.length * 2, 4),
  }
  if (options.timeoutMs !== undefined) {
    mainPoolOptions.timeoutMs = options.timeoutMs
  }
  const mainConnPool = new KeepAlivePool(mainPoolOptions)
  const mainFds: number[] = []
  const mainAbortController = new AbortController()
  const mainAborts = new JobAbortRegistry()

  // Overlap target allocation, HEAD redirect resolution (on the main thread's
  // reusable pool), and V8 isolate boot for the remaining (numThreads - 1) workers.
  const prepPromise = Promise.all([
    allocateSpecs(specs, allocOptions, options.beforeAllocate),
    Promise.all(
      specs.map(([, specPin]) =>
        resolveDownloadUrl(specPin.model.url, mainConnPool),
      ),
    ),
  ])
  prepPromise.catch(() => undefined)
  const sharedBuffer = createSharedStateBuffer(jobs.length)
  const shared = new Int32Array(sharedBuffer)
  const epochMs = Date.now()
  const serializedSpecs = serializeSpecs(specs)
  const hedgeDelayMs = options.hedgeDelayMs ?? DEFAULT_HEDGE_DELAY_MS

  const workerUrl = new URL(import.meta.url)
  const spawned: Worker[] = []
  let firstError: Error | undefined
  const progressTracker = createStreamProgressTracker(
    options.progressFile,
    serializedSpecs[0]?.size ?? 0,
    serializedSpecs[0]?.bounds,
    jobs,
  )

  let abortBroadcast = false

  const broadcastToWorkers = (
    msg: MainToWorkerMessage,
    excludeWorker?: Worker,
  ): void => {
    for (const worker of spawned) {
      if (worker === excludeWorker) {
        continue
      }
      try {
        // oxlint-disable-next-line unicorn/require-post-message-target-origin -- node:worker_threads Worker has no targetOrigin
        worker.postMessage(msg)
      } catch {
        // Worker may have already exited.
      }
    }
  }

  const triggerAbort = (error: Error): void => {
    if (!firstError) {
      firstError = error
    }
    if (abortBroadcast) {
      return
    }
    abortBroadcast = true
    Atomics.store(shared, SHARED_ABORT, 1)
    mainAbortController.abort()
    broadcastToWorkers({ type: 'abort' })
  }

  const donePromises: Array<Promise<void>> = []
  try {
    for (let i = 1; i < numThreads; i++) {
      const workerConcurrency = Math.max(
        1,
        baseConcurrency + (i < remainder ? 1 : 0),
      )
      const workerDataPayload: DownloadWorkerData = {
        kind: WORKER_DATA_KIND,
        sharedBuffer,
        epochMs,
        specs: serializedSpecs,
        jobs,
        perWorkerConcurrency: workerConcurrency,
        totalWorkers: workers,
        hedgeDelayMs,
        range0Ready: options.range0Ready,
        trackProgress: Boolean(options.progressFile),
        copyBufferSize: options.copyBufferSize,
        timeoutMs: options.timeoutMs,
        maxAttempts: options.maxAttempts,
      }
      const worker = new Worker(workerUrl, { workerData: workerDataPayload })
      spawned.push(worker)
      donePromises.push(
        new Promise<void>(resolveDone => {
          let settled = false
          const settle = () => {
            if (!settled) {
              settled = true
              resolveDone()
            }
          }
          worker.on('message', (msg: unknown) => {
            if (isWorkerErrorMessage(msg)) {
              triggerAbort(deserializeWorkerError(msg.error))
            } else if (isJobDoneMessage(msg)) {
              mainAborts.abortJob(msg.jobIdx)
              broadcastToWorkers(
                { type: 'job-done', jobIdx: msg.jobIdx },
                worker,
              )
            } else if (isJobVerifiedMessage(msg)) {
              progressTracker.onJobCompleted(msg.jobIdx)
            } else if (isWorkerDoneMessage(msg)) {
              settle()
            }
          })
          worker.once('error', error => {
            triggerAbort(
              error instanceof Error ? error : new Error(String(error)),
            )
            settle()
          })
          worker.once('exit', code => {
            if (!settled && code !== 0) {
              triggerAbort(
                new Error(`download worker exited with code ${code}`),
              )
            }
            settle()
          })
        }),
      )
    }
    const [, directUrls] = await prepPromise
    if (!abortBroadcast) {
      broadcastToWorkers({ type: 'start', directUrls })
      for (const spec of serializedSpecs) {
        mainFds.push(openSync(spec.outPath, 'r+'))
      }
      await runPullerGroup({
        shared,
        epochMs,
        specs: serializedSpecs,
        jobs,
        jobSizes: computeJobSizes(serializedSpecs, jobs),
        directUrls,
        models: specs.map(([, specPin]) => specPin.model),
        fds: mainFds,
        connPool: mainConnPool,
        globalSignal: mainAbortController.signal,
        aborts: mainAborts,
        concurrency: mainConcurrency,
        totalWorkers: workers,
        hedgeDelayMs,
        range0Ready: options.range0Ready,
        copyBufferSize: options.copyBufferSize,
        timeoutMs: options.timeoutMs,
        maxAttempts: options.maxAttempts,
        notifyJobDone: jobIdx => {
          mainAborts.abortJob(jobIdx)
          broadcastToWorkers({ type: 'job-done', jobIdx })
        },
        notifyJobVerified: jobIdx => {
          progressTracker.onJobCompleted(jobIdx)
        },
        reportFatalError: error => {
          triggerAbort(
            error instanceof Error ? error : new Error(String(error)),
          )
        },
      })
    }
  } catch (error) {
    triggerAbort(error instanceof Error ? error : new Error(String(error)))
  } finally {
    mainConnPool.closeAll()
    for (const fd of mainFds) {
      closeSync(fd)
    }
  }

  await awaitAndFinalizeThreadedDownload(
    donePromises,
    spawned,
    progressTracker,
    () => Boolean(firstError),
  )
  if (firstError) {
    throw firstError
  }
  return Atomics.load(shared, SHARED_RETRIES)
}

export async function download(
  pinPath: string,
  targetPath: string,
  options: DownloadOptions = {},
): Promise<void> {
  const groupRanges = options.groupRanges ?? 1
  if (!Number.isInteger(groupRanges) || groupRanges < 1 || groupRanges > 8) {
    throw new Error('group size must be between 1 and 8')
  }
  const specs: Array<readonly [string, Pin]> = [
    [targetPath, readPin(pinPath, options.baseUrl)],
  ]
  for (const [extraTarget, extraPin] of options.also ?? []) {
    specs.push([extraTarget, readPin(extraPin, options.baseUrl)])
  }

  const workers = resolveWorkerCount(specs[0]![1], options.workers)
  const started = performance.now()
  const allocOptions: AllocateOptions = {}
  if (options.sharedMemory !== undefined) {
    allocOptions.sharedMemory = options.sharedMemory
  }

  const totalBytes = specs.reduce((acc, [, p]) => acc + p.model.size, 0)
  const jobs = buildRangeJobs(specs, groupRanges, workers)
  const numThreads = resolveWorkerThreadCount(
    options.workerThreads,
    totalBytes,
    workers,
    jobs.length,
    options.sleep !== undefined,
  )

  const totalRetries =
    numThreads > 1
      ? await runThreadedDownload(
          specs,
          jobs,
          workers,
          numThreads,
          options,
          allocOptions,
        )
      : await runSingleThreadDownload(
          specs,
          jobs,
          workers,
          options,
          allocOptions,
        )

  const totalRanges = specs.reduce((acc, [, p]) => acc + p.bounds.length, 0)
  const elapsedMs = Math.round(performance.now() - started)
  console.log(
    `Model download: bytes=${totalBytes} ranges=${totalRanges} workers=${workers} ` +
      `threads=${numThreads} ` +
      `http_ranges=${jobs.length} ` +
      `retries=${totalRetries} ` +
      `transfer_verify_ms=${elapsedMs}`,
  )
}

const USAGE = `Usage: download-model.mts [options] <target>

Download and verify pinned GGUF ranges.

Options:
  --pin <path>               Path to model.pin (default: ./model.pin)
  --group-ranges <N>         Number of consecutive ranges per HTTP request (1-8, default: 1)
  --also <OUT_PATH:PIN_PATH> Additional OUT_PATH:PIN_PATH target to download in the shared worker pool
  --range0-ready <path>      Touch this file as soon as Range 0 of the primary model is written and verified
  --progress-file <path>     Write 32-byte contiguous verified-prefix progress header for streaming KVMs
  --workers <N>              Override concurrent worker count (1-32, default: AIAH_DOWNLOAD_WORKERS or pin)
  -h, --help                 Show this help message
`

function parseIntegerFlag(name: string, raw: string): number {
  if (!/^-?\d+$/.test(raw)) {
    throw new Error(`invalid integer for --${name}: ${raw}`)
  }
  return Number(raw)
}

export async function main(
  argv: string[] = process.argv.slice(2),
): Promise<void> {
  const { values, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    options: {
      pin: { type: 'string' },
      'group-ranges': { type: 'string' },
      also: { type: 'string', multiple: true },
      'range0-ready': { type: 'string' },
      'progress-file': { type: 'string' },
      workers: { type: 'string' },
      help: { type: 'boolean', short: 'h' },
    },
  })

  if (values.help) {
    process.stdout.write(USAGE)
    return
  }

  if (positionals.length !== 1) {
    process.stderr.write(USAGE)
    process.exitCode = 2
    return
  }

  const defaultPin = fileURLToPath(new URL('./model.pin', import.meta.url))
  const pinPath = values.pin ?? defaultPin
  const groupRanges =
    values['group-ranges'] !== undefined
      ? parseIntegerFlag('group-ranges', values['group-ranges'])
      : 1
  const also = (values.also ?? []).map(parseAlsoArg)
  const downloadOpts: DownloadOptions = { groupRanges, also }
  if (values['range0-ready'] !== undefined) {
    downloadOpts.range0Ready = values['range0-ready']
  }
  if (values['progress-file'] !== undefined) {
    downloadOpts.progressFile = values['progress-file']
  }
  if (values.workers !== undefined) {
    downloadOpts.workers = parseIntegerFlag('workers', values.workers)
  }
  await download(pinPath, positionals[0]!, downloadOpts)
}

if (!isMainThread && isDownloadWorkerData(workerData)) {
  await runDownloadWorker(workerData)
} else if (
  isMainThread &&
  basename(fileURLToPath(import.meta.url)) === 'download-model.mts' &&
  isMainModule(import.meta.url)
) {
  await runMain(() => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return 0
    }
    return main()
  }, SCRIPT_META)
}
