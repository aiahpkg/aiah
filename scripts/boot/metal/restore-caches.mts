import { execFile } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import type { FileHandle } from 'node:fs/promises'
import { open, rm } from 'node:fs/promises'
import http from 'node:http'
import type { IncomingMessage } from 'node:http'
import https from 'node:https'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

import {
  CACHE_DOWNLOAD_TIMEOUT_MS,
  buildGetCacheEntryDownloadUrlRequest,
  cacheArchiveFileName,
  cacheModeSkipReason,
  cacheTwirpPost,
  cacheVersion,
  createCacheScratchDirectory,
  detectCompressionMethod,
  extractCacheArchive,
  isCacheMissResponse,
  readCacheServiceConfig,
  readGetCacheEntryDownloadUrlResponse,
  removeArchiveQuietly,
  resolveCacheMode,
  restoreCache,
  validateCacheKeySet,
  validateCachePaths,
} from '../../../.vowen/scripts/cache/client.mts'

const execFileAsync = promisify(execFile)

// Matches prepare.sh's post_sig pipeline byte-for-byte so unchanged prefix
// caches skip redundant re-uploads during the save phase.
const DIR_SIGNATURE_SCRIPT =
  "find \"$1\" -type f -printf '%P %s %T@\\n' 2>/dev/null | sort | sha256sum | awk '{print $1}'"

export const PARALLEL_DOWNLOAD_MIN_BYTES = 8 * 1024 * 1024
export const PARALLEL_DOWNLOAD_CONCURRENCY = 8
const COALESCE_FLUSH_BYTES = 512 * 1024
const MAX_WRITEV_IOVS = 256
const MAX_REDIRECTS = 5
const RANGE_RETRIES = 2
const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308])

export interface RestoreCacheJob {
  readonly key: string
  readonly paths: string[]
  readonly restoreKeys: string[]
  readonly ensureDir: boolean
  readonly hitFile: string | null
  readonly sigFile: string | null
  readonly readyFile: string | null
  readonly parallelDownload?: boolean
}

export type RestoreCacheFn = (
  paths: string[],
  primaryKey: string,
  restoreKeys?: string[],
) => Promise<string | undefined>

export interface RestoreCacheJobResult {
  readonly key: string
  readonly matchedKey: string | undefined
  readonly exactHit: boolean
}

export interface ParallelRangeDownloadOptions {
  readonly concurrency?: number
  readonly minBytes?: number
  readonly timeoutMs?: number
}

export interface ParallelRangeDownloadResult {
  readonly parallel: boolean
  readonly bytes: number
}

interface HttpAgents {
  readonly httpAgent: http.Agent
  readonly httpsAgent: https.Agent
}

interface OpenedHttpStream {
  readonly finalUrl: string
  readonly response: IncomingMessage
}

function parseContentRange(
  header: string | undefined,
):
  | { readonly start: number; readonly end: number; readonly total: number }
  | undefined {
  if (!header) {
    return undefined
  }
  const match = /^bytes\s+(\d+)-(\d+)\/(\d+)$/i.exec(header.trim())
  if (!match) {
    return undefined
  }
  const start = Number(match[1])
  const end = Number(match[2])
  const total = Number(match[3])
  if (
    !Number.isSafeInteger(start) ||
    !Number.isSafeInteger(end) ||
    !Number.isSafeInteger(total) ||
    start < 0 ||
    end < start ||
    end >= total
  ) {
    return undefined
  }
  return { start, end, total }
}

async function drainIncoming(response: IncomingMessage): Promise<void> {
  if (response.destroyed || response.readableEnded) {
    return
  }
  await new Promise<void>(resolveDrain => {
    const done = () => resolveDrain()
    response.once('end', done)
    response.once('close', done)
    response.once('error', done)
    response.resume()
  })
}

async function writeBuffersAt(
  fh: FileHandle,
  buffers: Buffer[],
  startPosition: number,
): Promise<void> {
  let pending = buffers
  let pos = startPosition
  while (pending.length > 0) {
    const { bytesWritten } = await fh.writev(pending, pos)
    if (bytesWritten <= 0) {
      throw new Error('Short write while writing cache archive')
    }
    pos += bytesWritten
    let remaining = bytesWritten
    let idx = 0
    while (idx < pending.length && remaining >= pending[idx]!.length) {
      remaining -= pending[idx]!.length
      idx += 1
    }
    if (idx >= pending.length) {
      break
    }
    if (remaining > 0) {
      pending = [pending[idx]!.subarray(remaining), ...pending.slice(idx + 1)]
    } else {
      pending = pending.slice(idx)
    }
  }
}

function openSingleHttpRequest(
  rawUrl: string,
  headers: Record<string, string>,
  agents: HttpAgents,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<IncomingMessage> {
  return new Promise<IncomingMessage>((resolveReq, rejectReq) => {
    if (signal?.aborted) {
      rejectReq(new Error('Download aborted'))
      return
    }
    let parsed: URL
    try {
      parsed = new URL(rawUrl)
    } catch {
      rejectReq(new Error(`Invalid download URL: ${rawUrl}`))
      return
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      rejectReq(new Error(`Unsupported URL protocol: ${parsed.protocol}`))
      return
    }
    const transport = parsed.protocol === 'https:' ? https : http
    const agent =
      parsed.protocol === 'https:' ? agents.httpsAgent : agents.httpAgent
    let settled = false
    const finish = (fn: () => void) => {
      if (settled) {
        return
      }
      settled = true
      signal?.removeEventListener('abort', onAbort)
      fn()
    }
    const req = transport.request(
      parsed,
      { method: 'GET', headers, agent, timeout: timeoutMs },
      res => {
        finish(() => resolveReq(res))
      },
    )
    const onAbort = () => {
      req.destroy(new Error('Download aborted'))
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    req.on('timeout', () => {
      req.destroy(new Error(`HTTP request timed out after ${timeoutMs} ms`))
    })
    req.on('error', err => {
      finish(() => rejectReq(err))
    })
    req.end()
  })
}

async function openHttpStream(
  rawUrl: string,
  headers: Record<string, string>,
  agents: HttpAgents,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<OpenedHttpStream> {
  let currentUrl = rawUrl
  const reqHeaders: Record<string, string> = { ...headers }
  for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
    const response = await openSingleHttpRequest(
      currentUrl,
      reqHeaders,
      agents,
      timeoutMs,
      signal,
    )
    const status = response.statusCode ?? 0
    const location = response.headers.location
    if (REDIRECT_STATUSES.has(status) && location) {
      const prevOrigin = new URL(currentUrl).origin
      const nextUrl = new URL(location, currentUrl).href
      await drainIncoming(response)
      if (new URL(nextUrl).origin !== prevOrigin) {
        delete reqHeaders['Authorization']
        delete reqHeaders['authorization']
      }
      currentUrl = nextUrl
      continue
    }
    return { finalUrl: currentUrl, response }
  }
  throw new Error(`Too many redirects while fetching ${rawUrl}`)
}

async function streamIncomingToHandle(
  response: IncomingMessage,
  fh: FileHandle,
  startOffset: number,
  expectedBytes: number | undefined,
  signal?: AbortSignal,
): Promise<number> {
  const onAbort = () => {
    response.destroy(new Error('Download aborted'))
  }
  signal?.addEventListener('abort', onAbort, { once: true })
  let buffered: Buffer[] = []
  let bufferedBytes = 0
  let writePos = startOffset
  let totalRead = 0
  const flush = async (): Promise<void> => {
    if (buffered.length === 0) {
      return
    }
    const batch = buffered
    const batchLen = bufferedBytes
    buffered = []
    bufferedBytes = 0
    await writeBuffersAt(fh, batch, writePos)
    writePos += batchLen
  }
  try {
    for await (const rawChunk of response) {
      const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk)
      if (chunk.length === 0) {
        continue
      }
      totalRead += chunk.length
      if (expectedBytes !== undefined && totalRead > expectedBytes) {
        response.destroy()
        throw new Error(
          `Range response exceeded expected length (${totalRead} > ${expectedBytes})`,
        )
      }
      buffered.push(chunk)
      bufferedBytes += chunk.length
      if (
        bufferedBytes >= COALESCE_FLUSH_BYTES ||
        buffered.length >= MAX_WRITEV_IOVS
      ) {
        await flush()
      }
    }
    await flush()
  } finally {
    signal?.removeEventListener('abort', onAbort)
  }
  if (expectedBytes !== undefined && totalRead !== expectedBytes) {
    throw new Error(
      `Truncated response body: got ${totalRead} bytes, expected ${expectedBytes}`,
    )
  }
  return totalRead
}

async function downloadSingleStream(
  url: string,
  fh: FileHandle,
  agents: HttpAgents,
  timeoutMs: number,
): Promise<number> {
  let lastError: unknown
  for (let attempt = 0; attempt <= 1; attempt += 1) {
    try {
      if (attempt > 0) {
        await fh.truncate(0)
      }
      const { response } = await openHttpStream(url, {}, agents, timeoutMs)
      const status = response.statusCode ?? 0
      if (status < 200 || status >= 300) {
        await drainIncoming(response)
        throw new Error(`Cache archive download failed: HTTP ${status}`)
      }
      const parsedLength = parseOptionalContentLength(
        response.headers['content-length'],
      )
      return await streamIncomingToHandle(response, fh, 0, parsedLength)
    } catch (error: unknown) {
      lastError = error
      if (attempt < 1) {
        await new Promise(resolveWait => setTimeout(resolveWait, 250))
      }
    }
  }
  throw lastError
}

function isNonRetryableRangeStatus(status: number): boolean {
  return status >= 400 && status < 500 && status !== 408 && status !== 429
}

function isNonRetryableRangeError(error: unknown): boolean {
  return (
    error instanceof Error &&
    (error.message.includes('Mismatched Content-Range') ||
      /got HTTP 4(?:0[0-79]|1\d|2[0-8])/.test(error.message))
  )
}

async function fetchOneRangeAttempt(
  url: string,
  fh: FileHandle,
  start: number,
  end: number,
  totalBytes: number,
  agents: HttpAgents,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<void> {
  const { response } = await openHttpStream(
    url,
    { Range: `bytes=${start}-${end}` },
    agents,
    timeoutMs,
    signal,
  )
  const status = response.statusCode ?? 0
  if (status !== 206) {
    await drainIncoming(response)
    throw new Error(
      `Expected HTTP 206 for range ${start}-${end}, got HTTP ${status}`,
    )
  }
  const range = parseContentRange(response.headers['content-range'])
  if (
    range !== undefined &&
    (range.start !== start || range.end !== end || range.total !== totalBytes)
  ) {
    await drainIncoming(response)
    throw new Error(
      `Mismatched Content-Range for ${start}-${end}/${totalBytes}: ${response.headers['content-range']}`,
    )
  }
  await streamIncomingToHandle(response, fh, start, end - start + 1, signal)
}

async function downloadOneRange(
  url: string,
  fh: FileHandle,
  start: number,
  end: number,
  totalBytes: number,
  agents: HttpAgents,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<void> {
  let lastError: unknown
  for (let attempt = 0; attempt <= RANGE_RETRIES; attempt += 1) {
    try {
      await fetchOneRangeAttempt(
        url,
        fh,
        start,
        end,
        totalBytes,
        agents,
        timeoutMs,
        signal,
      )
      return
    } catch (error: unknown) {
      if (signal.aborted || isNonRetryableRangeError(error)) {
        throw error
      }
      lastError = error
      if (attempt < RANGE_RETRIES) {
        await new Promise(resolveWait =>
          setTimeout(resolveWait, 250 * (attempt + 1)),
        )
      }
    }
  }
  throw lastError
}

function parseOptionalContentLength(
  rawLength: string | undefined,
): number | undefined {
  return rawLength !== undefined && /^\d+$/.test(rawLength.trim())
    ? Number(rawLength.trim())
    : undefined
}

async function downloadAllRangesParallel(
  finalUrl: string,
  fh: FileHandle,
  totalBytes: number,
  concurrency: number,
  agents: HttpAgents,
  timeoutMs: number,
): Promise<ParallelRangeDownloadResult> {
  const numRanges = Math.min(concurrency, totalBytes)
  const sliceSize = Math.ceil(totalBytes / numRanges)
  const bounds: Array<readonly [number, number]> = []
  for (let start = 0; start < totalBytes; start += sliceSize) {
    bounds.push([start, Math.min(totalBytes - 1, start + sliceSize - 1)])
  }
  const controller = new AbortController()
  await fh.truncate(totalBytes)
  await Promise.all(
    bounds.map(([start, end]) =>
      downloadOneRange(
        finalUrl,
        fh,
        start,
        end,
        totalBytes,
        agents,
        timeoutMs,
        controller.signal,
      ).catch((error: unknown) => {
        controller.abort()
        throw error
      }),
    ),
  )
  return { parallel: true, bytes: totalBytes }
}

async function handleProbeResponse(
  probe: OpenedHttpStream,
  fh: FileHandle,
  concurrency: number,
  minBytes: number,
  agents: HttpAgents,
  timeoutMs: number,
): Promise<ParallelRangeDownloadResult> {
  const status = probe.response.statusCode ?? 0
  if (status === 200) {
    const expectedLength = parseOptionalContentLength(
      probe.response.headers['content-length'],
    )
    const bytes = await streamIncomingToHandle(
      probe.response,
      fh,
      0,
      expectedLength,
    )
    return { parallel: false, bytes }
  }
  if (status === 206) {
    const range = parseContentRange(probe.response.headers['content-range'])
    await drainIncoming(probe.response)
    if (range !== undefined && range.total >= minBytes && concurrency > 1) {
      return downloadAllRangesParallel(
        probe.finalUrl,
        fh,
        range.total,
        concurrency,
        agents,
        timeoutMs,
      )
    }
    const bytes = await downloadSingleStream(
      probe.finalUrl,
      fh,
      agents,
      timeoutMs,
    )
    return { parallel: false, bytes }
  }
  await drainIncoming(probe.response)
  if (status === 416) {
    const bytes = await downloadSingleStream(
      probe.finalUrl,
      fh,
      agents,
      timeoutMs,
    )
    return { parallel: false, bytes }
  }
  if (isNonRetryableRangeStatus(status)) {
    throw new Error(`Cache archive probe failed: HTTP ${status}`)
  }
  throw new Error(`Cache archive probe failed: HTTP ${status}`)
}

export async function downloadArchiveWithParallelRanges(
  url: string,
  destPath: string,
  options: ParallelRangeDownloadOptions = {},
): Promise<ParallelRangeDownloadResult> {
  const concurrency = Math.max(
    1,
    options.concurrency ?? PARALLEL_DOWNLOAD_CONCURRENCY,
  )
  const minBytes = options.minBytes ?? PARALLEL_DOWNLOAD_MIN_BYTES
  const timeoutMs = options.timeoutMs ?? CACHE_DOWNLOAD_TIMEOUT_MS
  const agents: HttpAgents = {
    httpAgent: new http.Agent({ keepAlive: true, maxSockets: concurrency }),
    httpsAgent: new https.Agent({ keepAlive: true, maxSockets: concurrency }),
  }

  let fh: FileHandle | undefined
  try {
    fh = await open(destPath, 'w', 0o600)
    const probe = await openHttpStream(
      url,
      { Range: 'bytes=0-0' },
      agents,
      timeoutMs,
    )
    return await handleProbeResponse(
      probe,
      fh,
      concurrency,
      minBytes,
      agents,
      timeoutMs,
    )
  } catch (error: unknown) {
    if (fh !== undefined) {
      await fh.close().catch(() => undefined)
      fh = undefined
    }
    await rm(destPath, { force: true }).catch(() => undefined)
    throw error
  } finally {
    if (fh !== undefined) {
      await fh.close()
    }
    agents.httpAgent.destroy()
    agents.httpsAgent.destroy()
  }
}

export async function restoreCacheParallel(
  paths: string[],
  primaryKey: string,
  restoreKeys?: string[] | undefined,
  options?: ParallelRangeDownloadOptions,
): Promise<string | undefined> {
  if (!resolveCacheMode('restore').allowed) {
    return undefined
  }
  validateCachePaths(paths)
  const keys = [primaryKey, ...(restoreKeys ?? [])]
  validateCacheKeySet(keys)
  const config = readCacheServiceConfig()
  const compressionMethod = await detectCompressionMethod()
  const version = cacheVersion(paths, { compressionMethod })
  let responseJson: unknown
  try {
    responseJson = await cacheTwirpPost(
      config,
      'GetCacheEntryDownloadURL',
      buildGetCacheEntryDownloadUrlRequest(
        primaryKey,
        restoreKeys ?? [],
        version,
      ),
    )
  } catch (error: unknown) {
    if (isCacheMissResponse(error)) {
      return undefined
    }
    throw error
  }
  const entry = readGetCacheEntryDownloadUrlResponse(responseJson)
  if (!entry.ok || !entry.signedDownloadUrl) {
    return undefined
  }
  const archivePath = join(
    createCacheScratchDirectory(),
    cacheArchiveFileName(compressionMethod),
  )
  try {
    await downloadArchiveWithParallelRanges(
      entry.signedDownloadUrl,
      archivePath,
      options,
    )
    await extractCacheArchive(archivePath, compressionMethod, paths)
  } finally {
    removeArchiveQuietly(archivePath)
  }
  return entry.matchedKey
}

function takeFlagValue(
  argv: readonly string[],
  index: number,
  flag: string,
): string {
  const value = argv[index + 1]
  if (value === undefined) {
    throw new Error(`Missing value for ${flag}`)
  }
  return value
}

export function parseRestoreCacheJobs(
  argv: readonly string[],
): RestoreCacheJob[] {
  const jobs: RestoreCacheJob[] = []
  let current: {
    key: string
    paths: string[]
    restoreKeys: string[]
    ensureDir: boolean
    hitFile: string | null
    sigFile: string | null
    readyFile: string | null
    parallelDownload: boolean
  } | null = null

  const flush = (): void => {
    if (current === null) {
      return
    }
    if (current.key.length === 0 || current.paths.length === 0) {
      throw new Error('Each --job requires at least --key and --path')
    }
    jobs.push(current)
    current = null
  }

  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i]!
    if (token === '--job') {
      flush()
      current = {
        key: '',
        paths: [],
        restoreKeys: [],
        ensureDir: false,
        hitFile: null,
        sigFile: null,
        readyFile: null,
        parallelDownload: false,
      }
      continue
    }
    if (current === null) {
      throw new Error(`Unexpected argument before --job: ${token}`)
    }
    switch (token) {
      case '--key': {
        current.key = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      case '--restore-key': {
        current.restoreKeys.push(takeFlagValue(argv, i, token))
        i += 1
        break
      }
      case '--path': {
        current.paths.push(takeFlagValue(argv, i, token))
        i += 1
        break
      }
      case '--ensure-dir': {
        current.ensureDir = true
        break
      }
      case '--parallel-download': {
        current.parallelDownload = true
        break
      }
      case '--hit-file': {
        current.hitFile = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      case '--sig-file': {
        current.sigFile = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      case '--ready-file': {
        current.readyFile = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      default: {
        throw new Error(`Unknown restore-caches flag: ${token}`)
      }
    }
  }
  flush()
  return jobs
}

async function computeDirSignature(dirPath: string): Promise<string> {
  if (!existsSync(dirPath)) {
    return ''
  }
  try {
    const { stdout } = await execFileAsync(
      'sh',
      ['-c', DIR_SIGNATURE_SCRIPT, '_', dirPath],
      { encoding: 'utf8' },
    )
    return stdout.trim()
  } catch {
    return ''
  }
}

function isExactKeyMatch(
  primaryKey: string,
  matchedKey: string | undefined,
): boolean {
  return (
    matchedKey !== undefined &&
    matchedKey.toLowerCase() === primaryKey.toLowerCase()
  )
}

async function finalizeRestoreCacheJob(
  job: RestoreCacheJob,
  exactHit: boolean,
): Promise<void> {
  if (job.ensureDir) {
    for (const targetPath of job.paths) {
      mkdirSync(targetPath, { recursive: true })
    }
  }
  if (job.hitFile !== null) {
    writeFileSync(job.hitFile, `${exactHit ? 'true' : 'false'}\n`, 'utf8')
  }
  // Signal readiness before computing the directory signature so consumers
  // (e.g. serve.mts prefix-cache hydration) start immediately without waiting
  // for `find | sort | sha256sum`; callers wait on this process before reading
  // sigFile.
  if (job.readyFile !== null) {
    writeFileSync(job.readyFile, '', 'utf8')
  }
  if (job.sigFile !== null && job.paths.length > 0) {
    const sig = await computeDirSignature(job.paths[0]!)
    if (sig.length > 0) {
      writeFileSync(job.sigFile, `${sig}\n`, 'utf8')
    }
  }
}

export async function runRestoreCacheJob(
  job: RestoreCacheJob,
  restoreFn?: RestoreCacheFn,
  log: (line: string) => void = line => {
    process.stdout.write(`${line}\n`)
  },
): Promise<RestoreCacheJobResult> {
  const effectiveRestoreFn: RestoreCacheFn =
    restoreFn ?? (job.parallelDownload ? restoreCacheParallel : restoreCache)
  let matchedKey: string | undefined
  const modeSkipReason = cacheModeSkipReason('restore')
  if (modeSkipReason) {
    log(`Cache restore skipped for key '${job.key}' — ${modeSkipReason}.`)
  } else {
    try {
      matchedKey = await effectiveRestoreFn([...job.paths], job.key, [
        ...job.restoreKeys,
      ])
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : String(error)
      log(`⚠️ cache restore skipped for key '${job.key}' — ${msg}`)
    }
  }

  const exactHit = isExactKeyMatch(job.key, matchedKey)
  if (matchedKey !== undefined) {
    log(
      `Cache restored from key: ${matchedKey}${exactHit ? '' : ' (restore-key prefix match)'}`,
    )
  } else if (!modeSkipReason) {
    log(`Cache not found for key: ${job.key}`)
  }

  await finalizeRestoreCacheJob(job, exactHit)
  return { key: job.key, matchedKey, exactHit }
}

export function runRestoreCacheJobs(
  jobs: readonly RestoreCacheJob[],
  restoreFn?: RestoreCacheFn,
  log?: (line: string) => void,
): Promise<RestoreCacheJobResult[]> {
  return Promise.all(jobs.map(job => runRestoreCacheJob(job, restoreFn, log)))
}

if (
  process.argv[1] !== undefined &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  const jobs = parseRestoreCacheJobs(process.argv.slice(2))
  await runRestoreCacheJobs(jobs)
}
