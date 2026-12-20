import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Stage, pull, or launch the freestanding bare-metal guest kernel VM for inference.',
  help: 'Usage: node scripts/boot/metal/guest.mts <prepare|run> <guest-dir> [options]',
  category: 'metal',
  tags: ['metal', 'guest', 'kvm', 'qemu', 'vm', 'inference'],
  passthroughArgs: true,
  mutates: false,
}

import { execFile, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  accessSync,
  closeSync,
  constants,
  existsSync,
  lstatSync,
  openSync,
  writeSync,
} from 'node:fs'
import type { FileHandle } from 'node:fs/promises'
import {
  chmod,
  copyFile,
  mkdir,
  mkdtemp,
  open,
  readFile,
  rename,
  rm,
  symlink,
  writeFile,
} from 'node:fs/promises'
import http from 'node:http'
import type { IncomingMessage } from 'node:http'
import https from 'node:https'
import { basename, dirname, join, resolve } from 'node:path'
import { availableParallelism, tmpdir } from 'node:os'
import { promisify } from 'node:util'
import { fileURLToPath } from 'node:url'
import { gunzipSync } from 'node:zlib'
import { download } from '../../smolmaxxing/download-model.mts'
import {
  activeMtpQuant,
  cacheMapBytes,
  context as defaultContext,
  hasValidMtpBin,
  identity,
  lowRamBytes,
  lowRamLimit,
  mappedBytes,
  maxContext,
  modelBase,
  modelBytes,
  modelDigest,
  type ParsedGuestPin,
  ramSize,
  readQuantPinMetadata,
  resolveQwen35QuantPinPath,
  stageFamilyGuest,
  stageGuest,
  stageMtp,
  tailRamBytes,
  tokenBase,
  verifyWeightPinCoupling,
  vocab,
  waitForReadyFile,
} from './stage.mts'
import {
  applyQwen35QuantProfile,
  resolveModelFamilyProfile,
  resolveQwen35QuantProfile,
  type Qwen35QuantProfile,
} from './serve/model-profile.mts'
import type { PhaseCyclesSummary } from './serve/roofline-report.mts'
const execute = promisify(execFile)
const SELF_FILE = fileURLToPath(import.meta.url)
const SELF_DIR = dirname(SELF_FILE)
const source = existsSync(join(SELF_DIR, 'guest.pin'))
  ? SELF_DIR
  : resolve(SELF_DIR, '..', 'scripts', 'boot', 'metal')
export class PinIntegrityError extends Error {}

function sha256Hex(data: Buffer): string {
  return createHash('sha256').update(data).digest('hex')
}

function normalizeTarPath(raw: string): string {
  let p = raw.replaceAll('\\', '/')
  while (p.startsWith('./') || p.startsWith('/')) {
    p = p.startsWith('./') ? p.slice(2) : p.slice(1)
  }
  return p
}

function readTarString(buf: Buffer, start: number, len: number): string {
  const slice = buf.subarray(start, start + len)
  const nul = slice.indexOf(0)
  return (nul >= 0 ? slice.subarray(0, nul) : slice).toString('utf8')
}

function parseTarSize(buf: Buffer, start: number, len: number): number {
  const slice = buf.subarray(start, start + len)
  if (slice[0] === 0x80) {
    let val = 0n
    for (let i = 1; i < slice.length; i++) {
      val = (val << 8n) | BigInt(slice[i]!)
    }
    return Number(val)
  }
  const text = readTarString(buf, start, len).trim()
  return text ? Number.parseInt(text, 8) : 0
}

function parsePaxPath(data: Buffer): string | undefined {
  const text = data.toString('utf8')
  let idx = 0
  while (idx < text.length) {
    const sp = text.indexOf(' ', idx)
    if (sp < 0) {
      break
    }
    const recLen = Number.parseInt(text.slice(idx, sp), 10)
    if (!Number.isFinite(recLen) || recLen <= 0) {
      break
    }
    const rec = text.slice(sp + 1, idx + recLen)
    idx += recLen
    if (rec.startsWith('path=')) {
      return rec.slice(5).replace(/\n$/, '')
    }
  }
  return undefined
}

function isAllZeroBytes(buf: Buffer): boolean {
  for (let i = 0; i < buf.length; i++) {
    if (buf[i] !== 0) {
      return false
    }
  }
  return true
}

function resolveTarEntryName(
  hdr: Buffer,
  nextPaxPath: string | undefined,
  nextLongPath: string | undefined,
): string {
  if (nextPaxPath !== undefined) {
    return nextPaxPath
  }
  if (nextLongPath !== undefined) {
    return nextLongPath
  }
  const rawName = readTarString(hdr, 0, 100)
  const rawPrefix = readTarString(hdr, 345, 155)
  return rawPrefix ? `${rawPrefix}/${rawName}` : rawName
}

function extractTarTargets(
  rawLayer: Buffer,
  wantedPaths: ReadonlySet<string>,
): Map<string, Buffer> {
  const tarBuf =
    rawLayer.length >= 2 && rawLayer[0] === 0x1f && rawLayer[1] === 0x8b
      ? gunzipSync(rawLayer)
      : rawLayer
  const found = new Map<string, Buffer>()
  let offset = 0
  let nextPaxPath: string | undefined
  let nextLongPath: string | undefined
  while (offset + 512 <= tarBuf.length) {
    const hdr = tarBuf.subarray(offset, offset + 512)
    if (isAllZeroBytes(hdr)) {
      break
    }
    const size = parseTarSize(hdr, 124, 12)
    const typeFlag = String.fromCharCode(hdr[156]!)
    const dataStart = offset + 512
    const dataEnd = dataStart + size
    if (dataEnd > tarBuf.length) {
      throw new Error('Truncated tar layer entry')
    }
    const nextOffset = dataStart + Math.ceil(size / 512) * 512
    if (typeFlag === 'x') {
      nextPaxPath = parsePaxPath(tarBuf.subarray(dataStart, dataEnd))
    } else if (typeFlag === 'L') {
      nextLongPath = tarBuf
        .subarray(dataStart, dataEnd)
        .toString('utf8')
        .replace(/\0+$/, '')
    } else if (typeFlag !== 'g') {
      const entryName = resolveTarEntryName(hdr, nextPaxPath, nextLongPath)
      nextPaxPath = undefined
      nextLongPath = undefined
      if (typeFlag === '0' || typeFlag === '\0') {
        const normalized = normalizeTarPath(entryName)
        if (wantedPaths.has(normalized)) {
          found.set(normalized, tarBuf.subarray(dataStart, dataEnd))
        }
      }
    }
    offset = nextOffset
  }
  return found
}

export interface OciDescriptor {
  digest: string
  mediaType?: string
  size?: number
  platform?: { os?: string; architecture?: string }
}

interface OciManifest {
  layers?: OciDescriptor[]
  manifests?: OciDescriptor[]
}

async function fetchGhcrToken(repo: string): Promise<string> {
  const tokenUrl = `https://ghcr.io/token?service=ghcr.io&scope=${encodeURIComponent(`repository:${repo}:pull`)}`
  const ghcrToken = process.env.AIAH_GHCR_TOKEN
  const actor = process.env.GITHUB_ACTOR || 'token'
  const tryFetch = async (authHeader?: string) => {
    const res = await fetch(tokenUrl, {
      headers: authHeader ? { Authorization: authHeader } : undefined,
      signal: AbortSignal.timeout(30_000),
    })
    if (!res.ok) {
      return null
    }
    const body = (await res.json()) as { token?: string; access_token?: string }
    return body.token ?? body.access_token ?? null
  }
  if (ghcrToken) {
    const basic =
      'Basic ' + Buffer.from(`${actor}:${ghcrToken}`).toString('base64')
    const authed = await tryFetch(basic)
    if (authed) {
      return authed
    }
  }
  const anon = await tryFetch()
  if (!anon) {
    throw new Error(`Failed to obtain GHCR pull token for ${repo}`)
  }
  return anon
}

async function fetchGhcrManifest(
  repo: string,
  digest: string,
  bearer: string,
): Promise<OciManifest> {
  const res = await fetch(`https://ghcr.io/v2/${repo}/manifests/${digest}`, {
    headers: {
      Authorization: `Bearer ${bearer}`,
      Accept: [
        'application/vnd.oci.image.manifest.v1+json',
        'application/vnd.docker.distribution.manifest.v2+json',
        'application/vnd.oci.image.index.v1+json',
        'application/vnd.docker.distribution.manifest.list.v2+json',
      ].join(', '),
    },
    signal: AbortSignal.timeout(30_000),
  })
  if (!res.ok) {
    throw new Error(`GHCR manifest fetch failed: HTTP ${res.status}`)
  }
  const raw = Buffer.from(await res.arrayBuffer())
  if (`sha256:${sha256Hex(raw)}` !== digest) {
    throw new PinIntegrityError(`GHCR manifest digest mismatch for ${digest}`)
  }
  const parsed = JSON.parse(raw.toString('utf8')) as OciManifest
  if (Array.isArray(parsed.manifests) && !Array.isArray(parsed.layers)) {
    const match = parsed.manifests.find(
      m => m.platform?.os === 'linux' && m.platform?.architecture === 'amd64',
    )
    if (!match?.digest) {
      throw new Error('GHCR manifest index has no linux/amd64 entry')
    }
    return fetchGhcrManifest(repo, match.digest, bearer)
  }
  return parsed
}

export interface GuestArtifact {
  imagePath: string
  name: string
  expected: string
  verify: 'sha256' | 'text'
}

function verifyArtifactContent(artifact: GuestArtifact, content: Buffer) {
  if (artifact.verify === 'text') {
    const actual = content.toString('utf8').trim()
    if (actual !== artifact.expected) {
      throw new PinIntegrityError(
        `${artifact.name} content (${actual}) differs from guest.pin (${artifact.expected})`,
      )
    }
    return
  }
  if (sha256Hex(content) !== artifact.expected) {
    throw new PinIntegrityError(artifact.name + ' differs from guest.pin')
  }
}

async function fetchGhcrBlob(
  repo: string,
  digest: string,
  bearer: string,
  blobBaseUrl?: string,
): Promise<Buffer> {
  const url = blobBaseUrl
    ? `${blobBaseUrl}/${digest}`
    : `https://ghcr.io/v2/${repo}/blobs/${digest}`
  const res = await fetch(url, {
    headers: { Authorization: `Bearer ${bearer}` },
    signal: AbortSignal.timeout(120_000),
  })
  if (!res.ok) {
    throw new Error(`GHCR blob fetch failed (${digest}): HTTP ${res.status}`)
  }
  const raw = Buffer.from(await res.arrayBuffer())
  if (`sha256:${sha256Hex(raw)}` !== digest) {
    throw new PinIntegrityError(`GHCR blob digest mismatch for ${digest}`)
  }
  return raw
}

const DIRECT_OCI_LAYER_HINTS: Record<string, number> = {
  'aiah-metal.elf': 0,
  'mtp.pin.sha256': 0,
  'usr/local/bin/aiah-metal-tokenizer': 1,
  'mtp.bin': 2,
}

const STREAM_STAGE_BYTES = 512 * 1024
const LAYER_MAX_REDIRECTS = 5
const LAYER_RANGE_RETRIES = 2
const LAYER_HEDGE_DELAY_MS = 400
const LAYER_REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308])
export const LAYER_RANGE_CONCURRENCY = 8
export const LAYER_RANGE_CHUNK_BYTES = 4 * 1024 * 1024
export const LAYER_RANGE_MIN_BYTES = 4 * 1024 * 1024
const OCI_TAR_MEDIA_TYPE = 'application/vnd.oci.image.layer.v1.tar'

export interface StreamSingleFileLayerOptions {
  readonly blobUrl?: string
  readonly concurrency?: number
  readonly minParallelBytes?: number
  readonly chunkSize?: number
  readonly hedgeDelayMs?: number
  readonly timeoutMs?: number
  readonly beforeWrite?: () => Promise<void>
}

interface LayerHttpAgents {
  readonly httpAgent: http.Agent
  readonly httpsAgent: https.Agent
}

interface LayerOpenedStream {
  readonly finalUrl: string
  readonly sendAuth: boolean
  readonly response: IncomingMessage
}

function parseLayerContentRange(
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

async function drainLayerResponse(response: IncomingMessage): Promise<void> {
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

async function writeLayerBuffersAt(
  fh: FileHandle,
  buffers: Buffer[],
  startPosition: number,
): Promise<void> {
  let pending = buffers
  let pos = startPosition
  while (pending.length > 0) {
    const { bytesWritten } = await fh.writev(pending, pos)
    if (bytesWritten <= 0) {
      throw new Error('Short write while streaming GHCR layer artifact')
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

function openLayerSingleRequest(
  rawUrl: string,
  headers: Record<string, string>,
  agents: LayerHttpAgents,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<IncomingMessage> {
  return new Promise<IncomingMessage>((resolveReq, rejectReq) => {
    if (signal?.aborted) {
      rejectReq(new Error('GHCR blob download aborted'))
      return
    }
    const parsed = new URL(rawUrl)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      rejectReq(new Error(`Unsupported GHCR blob protocol: ${parsed.protocol}`))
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
      req.destroy(new Error('GHCR blob download aborted'))
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    req.on('timeout', () => {
      req.destroy(
        new Error(`GHCR blob request timed out after ${timeoutMs} ms`),
      )
    })
    req.on('error', err => {
      finish(() => rejectReq(err))
    })
    req.end()
  })
}

async function openLayerHttpStream(
  rawUrl: string,
  bearer: string,
  extraHeaders: Record<string, string>,
  agents: LayerHttpAgents,
  timeoutMs: number,
  allowAuth: boolean,
  signal?: AbortSignal,
): Promise<LayerOpenedStream> {
  let currentUrl = rawUrl
  let sendAuth = allowAuth && bearer.length > 0
  for (let hop = 0; hop <= LAYER_MAX_REDIRECTS; hop += 1) {
    const reqHeaders: Record<string, string> = {
      ...extraHeaders,
      ...(sendAuth ? { Authorization: `Bearer ${bearer}` } : {}),
    }
    const response = await openLayerSingleRequest(
      currentUrl,
      reqHeaders,
      agents,
      timeoutMs,
      signal,
    )
    const status = response.statusCode ?? 0
    const location = response.headers.location
    if (LAYER_REDIRECT_STATUSES.has(status) && location) {
      const prevOrigin = new URL(currentUrl).origin
      const nextUrl = new URL(location, currentUrl).href
      await drainLayerResponse(response)
      if (new URL(nextUrl).origin !== prevOrigin) {
        sendAuth = false
      }
      currentUrl = nextUrl
      continue
    }
    return { finalUrl: currentUrl, sendAuth, response }
  }
  throw new Error(`Too many redirects while fetching GHCR blob ${rawUrl}`)
}

function writeAllFdSync(fd: number, buf: Buffer): void {
  let written = 0
  while (written < buf.length) {
    const n = writeSync(fd, buf, written, buf.length - written)
    if (n <= 0) {
      throw new Error('Short write while streaming GHCR layer artifact')
    }
    written += n
  }
}

function verifySingleFileUstarHeader(
  hdr: Buffer,
  expectedTarPath: string,
): number {
  if (hdr[0] === 0x1f && hdr[1] === 0x8b) {
    throw new Error('Unexpected gzip stream in uncompressed tar layer')
  }
  const storedText = readTarString(hdr, 148, 8).trim()
  const storedSum = Number.parseInt(storedText, 8)
  let sum = 0
  for (let i = 0; i < 512; i++) {
    sum += i >= 148 && i < 156 ? 0x20 : hdr[i]!
  }
  if (!Number.isFinite(storedSum) || sum !== storedSum) {
    throw new Error('Invalid ustar header checksum in GHCR tar layer')
  }
  const typeFlag = String.fromCharCode(hdr[156]!)
  if (typeFlag !== '0' && typeFlag !== '\0') {
    throw new Error(`Unexpected tar entry typeFlag ${JSON.stringify(typeFlag)}`)
  }
  const entryName = resolveTarEntryName(hdr, undefined, undefined)
  if (normalizeTarPath(entryName) !== expectedTarPath) {
    throw new Error(
      `Unexpected tar entry ${entryName} (expected ${expectedTarPath})`,
    )
  }
  const fileSize = parseTarSize(hdr, 124, 12)
  if (!Number.isSafeInteger(fileSize) || fileSize <= 0) {
    throw new Error(`Invalid tar entry size: ${fileSize}`)
  }
  return fileSize
}

interface TarPayloadWriter {
  fd: number
  stageBuf: Buffer
  stageLen: number
  fileHash: ReturnType<typeof createHash>
}

function flushTarPayloadWriter(writer: TarPayloadWriter): void {
  if (writer.stageLen === 0) {
    return
  }
  const view = writer.stageBuf.subarray(0, writer.stageLen)
  writer.stageLen = 0
  writeAllFdSync(writer.fd, view)
  writer.fileHash.update(view)
}

function writeTarPayloadSlice(
  writer: TarPayloadWriter,
  chunk: Buffer,
  startOff: number,
  length: number,
): void {
  let off = startOff
  let rem = length
  const cap = writer.stageBuf.length
  while (rem > 0) {
    if (writer.stageLen === 0 && rem >= cap) {
      const direct = chunk.subarray(off, off + cap)
      writeAllFdSync(writer.fd, direct)
      writer.fileHash.update(direct)
      off += cap
      rem -= cap
    } else {
      const copyLen = Math.min(rem, cap - writer.stageLen)
      chunk.copy(writer.stageBuf, writer.stageLen, off, off + copyLen)
      writer.stageLen += copyLen
      off += copyLen
      rem -= copyLen
      if (writer.stageLen === cap) {
        flushTarPayloadWriter(writer)
      }
    }
  }
}

function verifyStreamedTarOutcome(
  layer: OciDescriptor,
  artifact: GuestArtifact,
  fileSize: number,
  payloadWritten: number,
  totalReceived: number,
  trailingNonZero: boolean,
  fileHash: ReturnType<typeof createHash>,
  layerHash: ReturnType<typeof createHash>,
): void {
  if (fileSize < 0 || payloadWritten !== fileSize) {
    throw new Error(`Truncated GHCR tar layer (${layer.digest})`)
  }
  const expectedTarBytes = 512 + Math.ceil(fileSize / 512) * 512 + 1024
  if (
    trailingNonZero ||
    totalReceived !== expectedTarBytes ||
    (layer.size !== undefined && totalReceived !== layer.size)
  ) {
    throw new Error(`Invalid GHCR tar layer framing (${layer.digest})`)
  }
  if (fileHash.digest('hex') !== artifact.expected) {
    throw new PinIntegrityError(artifact.name + ' differs from guest.pin')
  }
  if (
    layer.digest.startsWith('sha256:') &&
    `sha256:${layerHash.digest('hex')}` !== layer.digest
  ) {
    throw new PinIntegrityError(`GHCR blob digest mismatch for ${layer.digest}`)
  }
}

interface StreamedTarState {
  expectedTarPath: string
  partPath: string
  headerBuf: Buffer
  headerLen: number
  fileSize: number
  payloadWritten: number
  totalReceived: number
  trailingNonZero: boolean
  fileHash: ReturnType<typeof createHash>
  layerHash: ReturnType<typeof createHash>
  writer: TarPayloadWriter | undefined
}

function processStreamedTarChunk(state: StreamedTarState, chunk: Buffer): void {
  state.layerHash.update(chunk)
  state.totalReceived += chunk.length
  let off = 0
  if (state.fileSize < 0) {
    const need = Math.min(512 - state.headerLen, chunk.length)
    chunk.copy(state.headerBuf, state.headerLen, 0, need)
    state.headerLen += need
    off = need
    if (state.headerLen === 512) {
      state.fileSize = verifySingleFileUstarHeader(
        state.headerBuf,
        state.expectedTarPath,
      )
      state.writer = {
        fd: openSync(state.partPath, 'w', 0o644),
        stageBuf: Buffer.allocUnsafe(STREAM_STAGE_BYTES),
        stageLen: 0,
        fileHash: state.fileHash,
      }
    }
  }
  if (
    state.writer &&
    state.payloadWritten < state.fileSize &&
    off < chunk.length
  ) {
    const take = Math.min(
      state.fileSize - state.payloadWritten,
      chunk.length - off,
    )
    writeTarPayloadSlice(state.writer, chunk, off, take)
    off += take
    state.payloadWritten += take
  }
  if (
    state.fileSize >= 0 &&
    state.payloadWritten === state.fileSize &&
    off < chunk.length &&
    !isAllZeroBytes(chunk.subarray(off))
  ) {
    state.trailingNonZero = true
  }
}

async function finishSingleStreamTar(
  response: IncomingMessage,
  layer: OciDescriptor,
  artifact: GuestArtifact,
  partPath: string,
  finalPath: string,
): Promise<void> {
  const state: StreamedTarState = {
    expectedTarPath: normalizeTarPath(artifact.imagePath),
    partPath,
    headerBuf: Buffer.alloc(512),
    headerLen: 0,
    fileSize: -1,
    payloadWritten: 0,
    totalReceived: 0,
    trailingNonZero: false,
    fileHash: createHash('sha256'),
    layerHash: createHash('sha256'),
    writer: undefined,
  }
  let committed = false
  try {
    for await (const rawChunk of response) {
      const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk)
      processStreamedTarChunk(state, chunk)
    }
    if (state.writer) {
      flushTarPayloadWriter(state.writer)
    }
    verifyStreamedTarOutcome(
      layer,
      artifact,
      state.fileSize,
      state.payloadWritten,
      state.totalReceived,
      state.trailingNonZero,
      state.fileHash,
      state.layerHash,
    )
    closeSync(state.writer!.fd)
    state.writer = undefined
    await rename(partPath, finalPath)
    committed = true
  } finally {
    if (state.writer !== undefined) {
      closeSync(state.writer.fd)
    }
    if (!committed) {
      await rm(partPath, { force: true })
    }
  }
}

interface LayerRangeSlice {
  readonly httpStart: number
  readonly httpEnd: number
  readonly payloadStart: number
  readonly payloadEnd: number
}

interface LayerRangeChunkResult {
  readonly payloadChunks: Buffer[]
  readonly tailChunks: Buffer[]
}

interface LayerChunkState {
  readonly slice: LayerRangeSlice
  state: 'queued' | 'in_flight' | 'hedged' | 'done'
  startedAt: number
  bytesDone: number
  activeAttempts: number
  origController: AbortController | undefined
  hedgeController: AbortController | undefined
}

function isNonRetryableLayerRangeError(error: unknown): boolean {
  return (
    error instanceof Error &&
    (error.message.includes('Mismatched GHCR Content-Range') ||
      /got HTTP 4(?:0[0-79]|1\d|2[0-8])/.test(error.message))
  )
}

function linkLayerAbort(
  parent: AbortSignal,
  child: AbortController,
): () => void {
  if (parent.aborted) {
    child.abort()
    return () => undefined
  }
  const onAbort = () => child.abort()
  parent.addEventListener('abort', onAbort, { once: true })
  return () => parent.removeEventListener('abort', onAbort)
}

function sleepLayerAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) {
    return Promise.resolve()
  }
  return new Promise<void>(resolveWait => {
    const onAbort = () => {
      clearTimeout(timer)
      resolveWait()
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolveWait()
    }, ms)
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

function buildLayerRangeSlices(
  fileSize: number,
  expectedTarBytes: number,
  concurrency: number,
  chunkSize: number | undefined,
): LayerRangeSlice[] {
  const effectiveChunkSize =
    chunkSize !== undefined
      ? Math.max(1, chunkSize)
      : Math.max(
          1,
          Math.min(LAYER_RANGE_CHUNK_BYTES, Math.ceil(fileSize / concurrency)),
        )
  const slices: LayerRangeSlice[] = []
  for (let offset = 0; offset < fileSize; offset += effectiveChunkSize) {
    const payloadStart = 512 + offset
    const payloadEnd = Math.min(
      512 + fileSize - 1,
      payloadStart + effectiveChunkSize - 1,
    )
    const isLast = payloadEnd === 512 + fileSize - 1
    slices.push({
      httpStart: payloadStart,
      httpEnd: isLast ? expectedTarBytes - 1 : payloadEnd,
      payloadStart,
      payloadEnd,
    })
  }
  return slices
}

async function consumeLayerRangeToMemory(
  response: IncomingMessage,
  slice: LayerRangeSlice,
  signal: AbortSignal,
  onProgress: (bytes: number) => void,
): Promise<LayerRangeChunkResult> {
  const expectedHttpBytes = slice.httpEnd - slice.httpStart + 1
  const payloadEndExclusive = slice.payloadEnd + 1
  const payloadChunks: Buffer[] = []
  const tailChunks: Buffer[] = []
  const onAbort = () => {
    response.destroy(new Error('GHCR blob download aborted'))
  }
  signal.addEventListener('abort', onAbort, { once: true })
  let streamPos = slice.httpStart
  let received = 0
  try {
    for await (const rawChunk of response) {
      const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk)
      if (chunk.length === 0) {
        continue
      }
      received += chunk.length
      if (received > expectedHttpBytes) {
        response.destroy()
        throw new Error(
          `GHCR range exceeded expected bytes (${received} > ${expectedHttpBytes})`,
        )
      }
      onProgress(received)
      if (streamPos < payloadEndExclusive) {
        const payloadTake = Math.min(
          chunk.length,
          payloadEndExclusive - streamPos,
        )
        payloadChunks.push(
          payloadTake === chunk.length ? chunk : chunk.subarray(0, payloadTake),
        )
        if (payloadTake < chunk.length) {
          tailChunks.push(chunk.subarray(payloadTake))
        }
      } else {
        tailChunks.push(chunk)
      }
      streamPos += chunk.length
    }
  } finally {
    signal.removeEventListener('abort', onAbort)
  }
  if (received !== expectedHttpBytes) {
    throw new Error(
      `Truncated GHCR layer range ${slice.httpStart}-${slice.httpEnd}: got ${received}/${expectedHttpBytes}`,
    )
  }
  return { payloadChunks, tailChunks }
}

async function fetchLayerRangeAttempt(
  directUrl: string,
  bearer: string,
  sendAuth: boolean,
  slice: LayerRangeSlice,
  totalBlobBytes: number,
  agents: LayerHttpAgents,
  timeoutMs: number,
  signal: AbortSignal,
  onProgress: (bytes: number) => void,
): Promise<LayerRangeChunkResult> {
  const { response } = await openLayerHttpStream(
    directUrl,
    bearer,
    { Range: `bytes=${slice.httpStart}-${slice.httpEnd}` },
    agents,
    timeoutMs,
    sendAuth,
    signal,
  )
  const status = response.statusCode ?? 0
  if (status !== 206) {
    await drainLayerResponse(response)
    throw new Error(
      `Expected HTTP 206 for GHCR layer range ${slice.httpStart}-${slice.httpEnd}, got HTTP ${status}`,
    )
  }
  const range = parseLayerContentRange(response.headers['content-range'])
  if (
    range !== undefined &&
    (range.start !== slice.httpStart ||
      range.end !== slice.httpEnd ||
      range.total !== totalBlobBytes)
  ) {
    await drainLayerResponse(response)
    throw new Error(
      `Mismatched GHCR Content-Range for ${slice.httpStart}-${slice.httpEnd}/${totalBlobBytes}: ${response.headers['content-range']}`,
    )
  }
  return consumeLayerRangeToMemory(response, slice, signal, onProgress)
}

async function downloadLayerRangeSlice(
  directUrl: string,
  bearer: string,
  sendAuth: boolean,
  slice: LayerRangeSlice,
  totalBlobBytes: number,
  agents: LayerHttpAgents,
  timeoutMs: number,
  signal: AbortSignal,
  onProgress: (bytes: number) => void,
): Promise<LayerRangeChunkResult> {
  let lastError: unknown
  for (let attempt = 0; attempt <= LAYER_RANGE_RETRIES; attempt += 1) {
    try {
      onProgress(0)
      return await fetchLayerRangeAttempt(
        directUrl,
        bearer,
        sendAuth,
        slice,
        totalBlobBytes,
        agents,
        timeoutMs,
        signal,
        onProgress,
      )
    } catch (error: unknown) {
      if (signal.aborted || isNonRetryableLayerRangeError(error)) {
        throw error
      }
      lastError = error
      if (attempt < LAYER_RANGE_RETRIES) {
        await new Promise(resolveWait =>
          setTimeout(resolveWait, 250 * (attempt + 1)),
        )
      }
    }
  }
  throw lastError
}

function findLayerStraggler(
  chunks: readonly LayerChunkState[],
  nowMs: number,
  hedgeDelayMs: number,
): { candidateIdx: number; earliestWaitMs: number; hasInFlight: boolean } {
  let candidateIdx = -1
  let oldestElapsed = -1
  let earliestWaitMs = hedgeDelayMs
  let hasInFlight = false
  for (let i = 0; i < chunks.length; i += 1) {
    const chunk = chunks[i]!
    if (chunk.state !== 'in_flight') {
      continue
    }
    hasInFlight = true
    const totalLen = chunk.slice.httpEnd - chunk.slice.httpStart + 1
    if (chunk.bytesDone * 5 >= totalLen * 4) {
      continue
    }
    const elapsed = nowMs - chunk.startedAt
    if (elapsed >= hedgeDelayMs) {
      if (elapsed > oldestElapsed) {
        oldestElapsed = elapsed
        candidateIdx = i
      }
    } else {
      earliestWaitMs = Math.min(earliestWaitMs, hedgeDelayMs - elapsed)
    }
  }
  return { candidateIdx, earliestWaitMs, hasInFlight }
}

interface HedgedLayerDownloadParams {
  readonly directUrl: string
  readonly bearer: string
  readonly sendAuth: boolean
  readonly slices: readonly LayerRangeSlice[]
  readonly totalBlobBytes: number
  readonly concurrency: number
  readonly hedgeDelayMs: number
  readonly agents: LayerHttpAgents
  readonly timeoutMs: number
  readonly onChunkComplete: (
    idx: number,
    result: LayerRangeChunkResult,
  ) => Promise<void>
}

async function runHedgedLayerWorkStealing(
  params: HedgedLayerDownloadParams,
): Promise<void> {
  const chunks: LayerChunkState[] = params.slices.map(slice => ({
    slice,
    state: 'queued',
    startedAt: 0,
    bytesDone: 0,
    activeAttempts: 0,
    origController: undefined,
    hedgeController: undefined,
  }))
  const globalController = new AbortController()
  let nextIdx = 0
  let completedCount = 0
  let firstError: unknown
  let hasError = false

  const failAll = (error: unknown) => {
    if (!hasError) {
      hasError = true
      firstError = error
      globalController.abort()
    }
  }

  const runAttempt = async (idx: number, isHedge: boolean): Promise<void> => {
    const chunk = chunks[idx]!
    const attemptController = new AbortController()
    const unlink = linkLayerAbort(globalController.signal, attemptController)
    if (isHedge) {
      chunk.hedgeController = attemptController
    } else {
      chunk.origController = attemptController
    }
    try {
      const result = await downloadLayerRangeSlice(
        params.directUrl,
        params.bearer,
        params.sendAuth,
        chunk.slice,
        params.totalBlobBytes,
        params.agents,
        params.timeoutMs,
        attemptController.signal,
        isHedge
          ? () => undefined
          : bytes => {
              chunk.bytesDone = bytes
            },
      )
      if (chunk.state === 'done' || globalController.signal.aborted) {
        return
      }
      chunk.state = 'done'
      completedCount += 1
      if (isHedge) {
        chunk.origController?.abort()
      } else {
        chunk.hedgeController?.abort()
      }
      await params.onChunkComplete(idx, result)
    } catch (error: unknown) {
      chunk.activeAttempts -= 1
      if (
        chunk.state === 'done' ||
        globalController.signal.aborted ||
        chunk.activeAttempts > 0
      ) {
        return
      }
      failAll(error)
    } finally {
      unlink()
    }
  }

  const workerLoop = async (): Promise<void> => {
    while (!globalController.signal.aborted && completedCount < chunks.length) {
      if (params.hedgeDelayMs > 0) {
        const straggler = findLayerStraggler(
          chunks,
          Date.now(),
          params.hedgeDelayMs,
        )
        if (straggler.candidateIdx >= 0) {
          const target = chunks[straggler.candidateIdx]!
          target.state = 'hedged'
          target.activeAttempts += 1
          await runAttempt(straggler.candidateIdx, true)
          continue
        }
      }
      if (nextIdx < chunks.length) {
        const idx = nextIdx
        nextIdx += 1
        const chunk = chunks[idx]!
        chunk.state = 'in_flight'
        chunk.startedAt = Date.now()
        chunk.bytesDone = 0
        chunk.activeAttempts = 1
        await runAttempt(idx, false)
        continue
      }
      if (params.hedgeDelayMs <= 0) {
        return
      }
      const waitCheck = findLayerStraggler(
        chunks,
        Date.now(),
        params.hedgeDelayMs,
      )
      if (!waitCheck.hasInFlight) {
        return
      }
      await sleepLayerAbortable(
        Math.min(25, Math.max(5, waitCheck.earliestWaitMs)),
        globalController.signal,
      )
    }
  }

  try {
    await Promise.all(Array.from({ length: params.concurrency }, workerLoop))
    if (hasError) {
      throw firstError
    }
  } finally {
    globalController.abort()
    for (const chunk of chunks) {
      chunk.origController?.abort()
      chunk.hedgeController?.abort()
    }
  }
}

async function downloadParallelSingleFileLayer(
  directUrl: string,
  bearer: string,
  sendAuth: boolean,
  layer: OciDescriptor,
  artifact: GuestArtifact,
  headerBuf: Buffer,
  fileSize: number,
  expectedTarBytes: number,
  partPath: string,
  finalPath: string,
  concurrency: number,
  chunkSize: number | undefined,
  hedgeDelayMs: number,
  agents: LayerHttpAgents,
  timeoutMs: number,
  beforeWrite?: () => Promise<void>,
): Promise<void> {
  const slices = buildLayerRangeSlices(
    fileSize,
    expectedTarBytes,
    concurrency,
    chunkSize,
  )
  await beforeWrite?.()
  let fh: FileHandle | undefined = await open(partPath, 'w+', 0o644)
  let committed = false
  // When artifact.expected (mtpSha256 from guest.pin) is pinned and both ustar
  // header + trailing zero blocks are verified, single-pass in-memory fileHash
  // eliminates both the tmpfs re-read and redundant layerHash SHA-256.
  const verifyFileHash = artifact.expected.length > 0
  const fileHash = verifyFileHash ? createHash('sha256') : undefined
  const layerHash = verifyFileHash ? undefined : createHash('sha256')
  layerHash?.update(headerBuf)
  const pendingHashChunks: Array<Buffer[] | undefined> = Array.from(
    { length: slices.length },
    () => undefined,
  )
  let nextHashIdx = 0
  let lastTailChunks: Buffer[] = []

  const advanceFrontierHash = () => {
    while (
      nextHashIdx < slices.length &&
      pendingHashChunks[nextHashIdx] !== undefined
    ) {
      const bufs = pendingHashChunks[nextHashIdx]!
      pendingHashChunks[nextHashIdx] = undefined
      for (const buf of bufs) {
        fileHash?.update(buf)
        layerHash?.update(buf)
      }
      nextHashIdx += 1
    }
  }

  try {
    await fh.truncate(fileSize)
    await runHedgedLayerWorkStealing({
      directUrl,
      bearer,
      sendAuth,
      slices,
      totalBlobBytes: expectedTarBytes,
      concurrency,
      hedgeDelayMs,
      agents,
      timeoutMs,
      onChunkComplete: async (idx, result) => {
        if (idx === slices.length - 1) {
          lastTailChunks = result.tailChunks
        }
        pendingHashChunks[idx] = result.payloadChunks
        advanceFrontierHash()
        await writeLayerBuffersAt(
          fh!,
          result.payloadChunks,
          slices[idx]!.payloadStart - 512,
        )
      },
    })
    advanceFrontierHash()
    const tailBuf = Buffer.concat(lastTailChunks)
    const expectedTailBytes = expectedTarBytes - (512 + fileSize)
    if (tailBuf.length !== expectedTailBytes || !isAllZeroBytes(tailBuf)) {
      throw new Error(`Invalid GHCR tar layer framing (${layer.digest})`)
    }
    if (fileHash !== undefined) {
      if (fileHash.digest('hex') !== artifact.expected) {
        throw new PinIntegrityError(artifact.name + ' differs from guest.pin')
      }
    } else if (layerHash !== undefined) {
      layerHash.update(tailBuf)
      if (
        layer.digest.startsWith('sha256:') &&
        `sha256:${layerHash.digest('hex')}` !== layer.digest
      ) {
        throw new PinIntegrityError(
          `GHCR blob digest mismatch for ${layer.digest}`,
        )
      }
    }
    await fh.close()
    fh = undefined
    await rename(partPath, finalPath)
    committed = true
  } finally {
    if (fh !== undefined) {
      await fh.close()
    }
    if (!committed) {
      await rm(partPath, { force: true })
    }
  }
}

async function readExactProbeBuffer(
  response: IncomingMessage,
  maxBytes: number,
): Promise<Buffer> {
  const chunks: Buffer[] = []
  let total = 0
  for await (const rawChunk of response) {
    const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk)
    total += chunk.length
    if (total > maxBytes) {
      response.destroy()
      throw new Error(`GHCR header probe exceeded ${maxBytes} bytes`)
    }
    chunks.push(chunk)
  }
  return Buffer.concat(chunks, total)
}

async function handleSingleFileLayer206Probe(
  probe: LayerOpenedStream,
  bearer: string,
  layer: OciDescriptor,
  artifact: GuestArtifact,
  partPath: string,
  finalPath: string,
  concurrency: number,
  minParallelBytes: number,
  chunkSize: number | undefined,
  hedgeDelayMs: number,
  agents: LayerHttpAgents,
  timeoutMs: number,
  beforeWrite?: () => Promise<void>,
): Promise<void> {
  const range = parseLayerContentRange(probe.response.headers['content-range'])
  const headerBuf = await readExactProbeBuffer(probe.response, 512)
  if (
    range !== undefined &&
    range.start === 0 &&
    range.end === 511 &&
    headerBuf.length === 512
  ) {
    const fileSize = verifySingleFileUstarHeader(
      headerBuf,
      normalizeTarPath(artifact.imagePath),
    )
    const expectedTarBytes = 512 + Math.ceil(fileSize / 512) * 512 + 1024
    if (
      range.total !== expectedTarBytes ||
      (layer.size !== undefined && range.total !== layer.size)
    ) {
      throw new Error(`Invalid GHCR tar layer framing (${layer.digest})`)
    }
    if (fileSize >= minParallelBytes && concurrency > 1) {
      await downloadParallelSingleFileLayer(
        probe.finalUrl,
        bearer,
        probe.sendAuth,
        layer,
        artifact,
        headerBuf,
        fileSize,
        expectedTarBytes,
        partPath,
        finalPath,
        concurrency,
        chunkSize,
        hedgeDelayMs,
        agents,
        timeoutMs,
        beforeWrite,
      )
      return
    }
  }
  const fallback = await openLayerHttpStream(
    probe.finalUrl,
    bearer,
    {},
    agents,
    timeoutMs,
    probe.sendAuth,
  )
  const fallbackStatus = fallback.response.statusCode ?? 0
  if (fallbackStatus < 200 || fallbackStatus >= 300) {
    await drainLayerResponse(fallback.response)
    throw new Error(
      `GHCR blob fetch failed (${layer.digest}): HTTP ${fallbackStatus}`,
    )
  }
  await beforeWrite?.()
  await finishSingleStreamTar(
    fallback.response,
    layer,
    artifact,
    partPath,
    finalPath,
  )
}

export async function streamUncompressedSingleFileLayer(
  repo: string,
  layer: OciDescriptor,
  bearer: string,
  artifact: GuestArtifact,
  output: string,
  options: StreamSingleFileLayerOptions = {},
): Promise<void> {
  const blobUrl =
    options.blobUrl ?? `https://ghcr.io/v2/${repo}/blobs/${layer.digest}`
  const concurrency = Math.max(
    1,
    options.concurrency ?? LAYER_RANGE_CONCURRENCY,
  )
  const minParallelBytes = options.minParallelBytes ?? LAYER_RANGE_MIN_BYTES
  const hedgeDelayMs = options.hedgeDelayMs ?? LAYER_HEDGE_DELAY_MS
  const timeoutMs = options.timeoutMs ?? 120_000
  const partPath = join(output, `.${artifact.name}.part`)
  const finalPath = join(output, artifact.name)
  const maxSockets = concurrency * 2
  const agents: LayerHttpAgents = {
    httpAgent: new http.Agent({ keepAlive: true, maxSockets }),
    httpsAgent: new https.Agent({ keepAlive: true, maxSockets }),
  }

  try {
    const probe = await openLayerHttpStream(
      blobUrl,
      bearer,
      { Range: 'bytes=0-511' },
      agents,
      timeoutMs,
      true,
    )
    const status = probe.response.statusCode ?? 0
    if (status === 200) {
      await options.beforeWrite?.()
      await finishSingleStreamTar(
        probe.response,
        layer,
        artifact,
        partPath,
        finalPath,
      )
      return
    }
    if (status === 206) {
      await handleSingleFileLayer206Probe(
        probe,
        bearer,
        layer,
        artifact,
        partPath,
        finalPath,
        concurrency,
        minParallelBytes,
        options.chunkSize,
        hedgeDelayMs,
        agents,
        timeoutMs,
        options.beforeWrite,
      )
      return
    }
    await drainLayerResponse(probe.response)
    throw new Error(`GHCR blob fetch failed (${layer.digest}): HTTP ${status}`)
  } finally {
    agents.httpAgent.destroy()
    agents.httpsAgent.destroy()
  }
}

export interface GhcrPullSession {
  repo: string
  bearer: string
  layers: readonly OciDescriptor[]
}

export interface PullSessionOptions {
  readonly blobBaseUrl?: string
  readonly guestCacheDir?: string
  readonly tokenizerReadyFile?: string
  readonly exportedToCache?: Set<string>
  readonly beforeWrite?: () => Promise<void>
  readonly singleFileLayerOptions?: StreamSingleFileLayerOptions
}

async function touchFileAtomically(filePath: string): Promise<void> {
  await mkdir(dirname(filePath), { recursive: true })
  const tmpPath = join(
    dirname(filePath),
    `.${basename(filePath)}.${process.pid}.${Date.now()}.tmp`,
  )
  await writeFile(tmpPath, Buffer.alloc(0))
  try {
    await rename(tmpPath, filePath)
  } catch (error) {
    await rm(tmpPath, { force: true }).catch(() => undefined)
    throw error
  }
}

async function writeFileAtomically(
  destPath: string,
  content: Buffer,
  mode: number,
): Promise<void> {
  await mkdir(dirname(destPath), { recursive: true })
  const tmpPath = join(
    dirname(destPath),
    `.${basename(destPath)}.${process.pid}.${Date.now()}.tmp`,
  )
  await writeFile(tmpPath, content, { mode })
  try {
    await chmod(tmpPath, mode)
    await rename(tmpPath, destPath)
  } catch (error) {
    await rm(tmpPath, { force: true }).catch(() => undefined)
    throw error
  }
}

async function copyFileAtomically(
  sourcePath: string,
  destPath: string,
  mode?: number,
): Promise<void> {
  await mkdir(dirname(destPath), { recursive: true })
  const tmpPath = join(
    dirname(destPath),
    `.${basename(destPath)}.${process.pid}.${Date.now()}.tmp`,
  )
  await copyFile(sourcePath, tmpPath)
  try {
    if (mode !== undefined) {
      await chmod(tmpPath, mode)
    }
    await rename(tmpPath, destPath)
  } catch (error) {
    await rm(tmpPath, { force: true }).catch(() => undefined)
    throw error
  }
}

async function commitExtractedArtifact(
  artifact: GuestArtifact,
  content: Buffer,
  output: string,
  options: PullSessionOptions,
): Promise<void> {
  verifyArtifactContent(artifact, content)
  const isTokenizer = artifact.name === 'aiah-metal-tokenizer'
  const fileMode = isTokenizer ? 0o755 : 0o644
  // Export Layer 1 tokenizer into guestCacheDir and signal AIAH_METAL_TOK_READY_FILE
  // immediately as soon as Layer 1 completes, without waiting on Layer 2 mtp.bin.
  if (isTokenizer && options.guestCacheDir) {
    await writeFileAtomically(
      join(options.guestCacheDir, artifact.name),
      content,
      0o755,
    )
    options.exportedToCache?.add(artifact.name)
    if (options.tokenizerReadyFile) {
      await touchFileAtomically(options.tokenizerReadyFile)
    }
  }
  await options.beforeWrite?.()
  const outPath = join(output, artifact.name)
  await writeFile(outPath, content, { mode: fileMode })
  if (fileMode === 0o755) {
    await chmod(outPath, fileMode)
  }
  if (isTokenizer && !options.guestCacheDir && options.tokenizerReadyFile) {
    await touchFileAtomically(options.tokenizerReadyFile)
  }
}

async function openGhcrPullSession(image: string): Promise<GhcrPullSession> {
  const match = /^ghcr\.io\/([\w./-]+)@(sha256:[a-f0-9]{64})$/.exec(image)
  if (!match) {
    throw new Error(`Unsupported GHCR image reference: ${image}`)
  }
  const [, repo, manifestDigest] = match
  const bearer = await fetchGhcrToken(repo!)
  const manifest = await fetchGhcrManifest(repo!, manifestDigest!, bearer)
  const layers = manifest.layers ?? []
  if (!layers.length) {
    throw new Error('GHCR manifest contains no layers')
  }
  return { repo: repo!, bearer, layers }
}

function selectPrimaryLayerIndices(
  remainingKeys: Iterable<string>,
  layerCount: number,
): number[] {
  const allIndices = Array.from({ length: layerCount }, (_, idx) => idx)
  const hintedIndices = new Set<number>()
  let hasAny = false
  for (const pathKey of remainingKeys) {
    hasAny = true
    const hinted = DIRECT_OCI_LAYER_HINTS[pathKey]
    if (hinted === undefined || hinted >= layerCount) {
      return allIndices
    }
    hintedIndices.add(hinted)
  }
  return hasAny ? [...hintedIndices].toSorted((a, b) => a - b) : allIndices
}

function findSingleStreamableArtifact(
  idx: number,
  layer: OciDescriptor,
  remaining: ReadonlyMap<string, GuestArtifact>,
): GuestArtifact | undefined {
  if (layer.mediaType !== OCI_TAR_MEDIA_TYPE) {
    return undefined
  }
  let matched: GuestArtifact | undefined
  for (const [pathKey, artifact] of remaining) {
    if (DIRECT_OCI_LAYER_HINTS[pathKey] !== idx) {
      continue
    }
    if (matched || artifact.verify !== 'sha256') {
      return undefined
    }
    matched = artifact
  }
  return matched
}

export async function pullArtifactsFromSession(
  session: GhcrPullSession,
  output: string,
  missing: readonly GuestArtifact[],
  options: PullSessionOptions = {},
): Promise<void> {
  if (missing.length === 0) {
    return
  }
  const { repo, bearer, layers } = session
  const remaining = new Map<string, GuestArtifact>()
  for (const artifact of missing) {
    remaining.set(normalizeTarPath(artifact.imagePath), artifact)
  }

  const inspectLayers = async (indices: number[]) => {
    const wantedSnapshot = new Set(remaining.keys())
    await Promise.all(
      indices.map(async idx => {
        const layer = layers[idx]
        if (!layer?.digest) {
          throw new Error(`Missing digest on layer ${idx}`)
        }
        const directArtifact = findSingleStreamableArtifact(
          idx,
          layer,
          remaining,
        )
        if (directArtifact) {
          const blobUrl = options.blobBaseUrl
            ? `${options.blobBaseUrl}/${layer.digest}`
            : undefined
          await streamUncompressedSingleFileLayer(
            repo,
            layer,
            bearer,
            directArtifact,
            output,
            {
              ...options.singleFileLayerOptions,
              ...(blobUrl !== undefined ? { blobUrl } : {}),
              ...(options.beforeWrite !== undefined
                ? { beforeWrite: options.beforeWrite }
                : {}),
            },
          )
          remaining.delete(normalizeTarPath(directArtifact.imagePath))
          return
        }
        const blob = await fetchGhcrBlob(
          repo,
          layer.digest,
          bearer,
          options.blobBaseUrl,
        )
        const entries = extractTarTargets(blob, wantedSnapshot)
        await Promise.all(
          [...entries].map(async ([pathKey, content]) => {
            const artifact = remaining.get(pathKey)
            if (!artifact) {
              return
            }
            remaining.delete(pathKey)
            await commitExtractedArtifact(artifact, content, output, options)
          }),
        )
      }),
    )
  }

  // Pull ONLY the needed layer(s):
  //   Layer 0 (~90 KB, gzip): aiah-metal.elf, mtp.pin.sha256
  //   Layer 1 (~3 MB, gzip): usr/local/bin/aiah-metal-tokenizer
  //   Layer 2 (~98.98 MB, uncompressed tar): mtp.bin (streamed in single pass)
  const primaryIndices = selectPrimaryLayerIndices(
    remaining.keys(),
    layers.length,
  )
  await inspectLayers(primaryIndices)
  if (remaining.size > 0) {
    const primarySet = new Set(primaryIndices)
    const fallbackIndices = layers
      .map((_, idx) => idx)
      .filter(idx => !primarySet.has(idx))
    if (fallbackIndices.length) {
      await inspectLayers(fallbackIndices)
    }
  }
  if (remaining.size > 0) {
    throw new Error(
      `GHCR image missing expected artifact(s): ${[...remaining.keys()].join(', ')}`,
    )
  }
}

async function pullGuestDocker(
  image: string,
  output: string,
  missing: readonly GuestArtifact[],
) {
  if (process.env.AIAH_GHCR_TOKEN && process.env.GITHUB_ACTOR) {
    await new Promise<void>((resolveLogin, rejectLogin) => {
      const login = spawn(
        'docker',
        [
          'login',
          'ghcr.io',
          '-u',
          process.env.GITHUB_ACTOR!,
          '--password-stdin',
        ],
        { stdio: ['pipe', 'ignore', 'inherit'] },
      )
      login.on('error', rejectLogin)
      login.on('exit', code =>
        code === 0
          ? resolveLogin()
          : rejectLogin(
              new Error(`docker login failed with exit code ${code}`),
            ),
      )
      login.stdin.end(process.env.AIAH_GHCR_TOKEN + '\n')
    })
  }
  const { stdout } = await execute('docker', [
    'create',
    '--platform',
    'linux/amd64',
    image,
    '/aiah-metal.elf',
  ])
  const container = stdout.trim()
  try {
    await Promise.all(
      missing.map(async artifact => {
        const path = join(output, artifact.name)
        await execute('docker', [
          'cp',
          container + ':' + artifact.imagePath,
          path,
        ])
        verifyArtifactContent(artifact, await readFile(path))
      }),
    )
  } finally {
    await execute('docker', ['rm', container])
  }
}

async function resolveCachedArtifacts(
  cacheable: readonly GuestArtifact[],
  output: string,
  guestCacheDir: string,
  guestCacheReadyFile: string | undefined,
  tokenizerOnlyCache: boolean,
  tokenizerReadyFile: string | undefined,
  beforeWrite?: () => Promise<void>,
): Promise<{ missingCacheable: GuestArtifact[]; cachedNames: Set<string> }> {
  if (guestCacheReadyFile) {
    await waitForReadyFile(guestCacheReadyFile)
  }
  const cachedNames = new Set<string>()
  const missingCacheable: GuestArtifact[] = []
  await Promise.all(
    cacheable.map(async artifact => {
      try {
        const cachedPath = join(guestCacheDir, artifact.name)
        const content = await readFile(cachedPath)
        verifyArtifactContent(artifact, content)
        if (artifact.name === 'aiah-metal-tokenizer') {
          await chmod(cachedPath, 0o755)
          if (tokenizerReadyFile) {
            await touchFileAtomically(tokenizerReadyFile)
          }
        }
        await beforeWrite?.()
        if (tokenizerOnlyCache && artifact.name === 'aiah-metal-tokenizer') {
          await symlink(cachedPath, join(output, artifact.name))
        } else {
          await copyFile(cachedPath, join(output, artifact.name))
        }
        cachedNames.add(artifact.name)
        return
      } catch {
        // Cache miss for this artifact.
      }
      missingCacheable.push(artifact)
    }),
  )
  return { missingCacheable, cachedNames }
}

function shouldPullMtpFromOci(parsedPin: ParsedGuestPin): boolean {
  return (
    Boolean(parsedPin.mtpSha256 && parsedPin.mtpPinSha256) &&
    process.env.AIAH_METAL_DISABLE_DRAFT !== 'true' &&
    activeMtpQuant.isProductionDefault
  )
}

function buildGuestArtifacts(parsedPin: ParsedGuestPin): GuestArtifact[] {
  const pullMtpFromOci = shouldPullMtpFromOci(parsedPin)
  return [
    {
      imagePath: '/aiah-metal.elf',
      name: 'aiah-metal.elf',
      expected: parsedPin.kernel,
      verify: 'sha256',
    },
    {
      imagePath: '/usr/local/bin/aiah-metal-tokenizer',
      name: 'aiah-metal-tokenizer',
      expected: parsedPin.tokenizer,
      verify: 'sha256',
    },
    ...(pullMtpFromOci
      ? [
          {
            imagePath: '/mtp.bin',
            name: 'mtp.bin',
            expected: parsedPin.mtpSha256!,
            verify: 'sha256' as const,
          },
          {
            imagePath: '/mtp.pin.sha256',
            name: 'mtp.pin.sha256',
            expected: parsedPin.mtpPinSha256!,
            verify: 'text' as const,
          },
        ]
      : []),
  ]
}

async function pullWithDirectOciOrFallback(
  image: string,
  output: string,
  uncacheable: readonly GuestArtifact[],
  cachePromise: Promise<{
    missingCacheable: GuestArtifact[]
    cachedNames: Set<string>
  }>,
  pullOptions: PullSessionOptions,
): Promise<{ missingCacheable: GuestArtifact[]; cachedNames: Set<string> }> {
  let sessionPromise: Promise<GhcrPullSession> | undefined
  const getSession = () => {
    if (!sessionPromise) {
      sessionPromise = openGhcrPullSession(image)
    }
    return sessionPromise
  }
  // Start GHCR token + manifest + Layer 0 & Layer 2 immediately at t=0
  // without blocking on guestCacheReadyFile or waitForWeightsMount().
  const uncacheablePull =
    uncacheable.length > 0
      ? getSession().then(s =>
          pullArtifactsFromSession(s, output, uncacheable, pullOptions),
        )
      : Promise.resolve()
  const cacheablePull = cachePromise.then(async res => {
    if (res.missingCacheable.length > 0) {
      const s = await getSession()
      await pullArtifactsFromSession(
        s,
        output,
        res.missingCacheable,
        pullOptions,
      )
    }
    return res
  })
  try {
    const [uncacheableRes, cacheableRes] = await Promise.allSettled([
      uncacheablePull,
      cacheablePull,
    ])
    if (uncacheableRes.status === 'rejected') {
      throw uncacheableRes.reason
    }
    if (cacheableRes.status === 'rejected') {
      throw cacheableRes.reason
    }
    return cacheableRes.value
  } catch (error) {
    if (error instanceof PinIntegrityError) {
      throw error
    }
    console.error(
      `Direct GHCR OCI fetch failed (${error instanceof Error ? error.message : String(error)}); falling back to docker`,
    )
    const resolved = await cachePromise
    const missing = [...uncacheable, ...resolved.missingCacheable]
    if (missing.length > 0) {
      await pullOptions.beforeWrite?.()
      await pullGuestDocker(image, output, missing)
    }
    return resolved
  }
}

async function populateGuestCache(
  guestCacheDir: string,
  output: string,
  missingCacheable: readonly GuestArtifact[],
  cachedNames: ReadonlySet<string>,
  exportedNames: ReadonlySet<string>,
  tokenizerReadyFile: string | undefined,
): Promise<void> {
  await mkdir(guestCacheDir, { recursive: true })
  await Promise.all(
    missingCacheable.map(async artifact => {
      if (cachedNames.has(artifact.name) || exportedNames.has(artifact.name)) {
        return
      }
      const isTokenizer = artifact.name === 'aiah-metal-tokenizer'
      await copyFileAtomically(
        join(output, artifact.name),
        join(guestCacheDir, artifact.name),
        isTokenizer ? 0o755 : undefined,
      )
      if (isTokenizer && tokenizerReadyFile) {
        await touchFileAtomically(tokenizerReadyFile)
      }
    }),
  )
}

async function pullGuest(
  output: string,
  preverifiedPin?: ParsedGuestPin,
  beforeWrite?: () => Promise<void>,
) {
  const parsedPin =
    preverifiedPin ??
    verifyWeightPinCoupling(await readFile(join(source, 'guest.pin'), 'utf8'))
  const artifacts = buildGuestArtifacts(parsedPin)
  const guestCacheDir = process.env.AIAH_METAL_GUEST_CACHE_DIR
  const guestCacheReadyFile = process.env.AIAH_METAL_GUEST_CACHE_READY_FILE
  const tokenizerReadyFile = process.env.AIAH_METAL_TOK_READY_FILE
  const tokenizerOnlyCache =
    process.env.AIAH_METAL_CACHE_TOKENIZER_ONLY === 'true'
  const isCacheable = (name: string) =>
    Boolean(guestCacheDir) &&
    (tokenizerOnlyCache
      ? name === 'aiah-metal-tokenizer'
      : name !== 'mtp.bin' && name !== 'mtp.pin.sha256')
  const cacheable = artifacts.filter(a => isCacheable(a.name))
  const uncacheable = artifacts.filter(a => !isCacheable(a.name))
  const exportedToCache = new Set<string>()
  const pullOptions: PullSessionOptions = {
    ...(guestCacheDir !== undefined ? { guestCacheDir } : {}),
    ...(tokenizerReadyFile !== undefined ? { tokenizerReadyFile } : {}),
    exportedToCache,
    ...(beforeWrite !== undefined ? { beforeWrite } : {}),
  }

  const cachePromise =
    guestCacheDir && cacheable.length > 0
      ? resolveCachedArtifacts(
          cacheable,
          output,
          guestCacheDir,
          guestCacheReadyFile,
          tokenizerOnlyCache,
          tokenizerReadyFile,
          beforeWrite,
        )
      : Promise.resolve({
          missingCacheable: cacheable,
          cachedNames: new Set<string>(),
        })

  let resolved: { missingCacheable: GuestArtifact[]; cachedNames: Set<string> }
  if (process.env.AIAH_USE_DOCKER_PULL === 'true') {
    resolved = await cachePromise
    const missing = [...uncacheable, ...resolved.missingCacheable]
    if (missing.length === 0) {
      return
    }
    await beforeWrite?.()
    await pullGuestDocker(parsedPin.image, output, missing)
  } else {
    resolved = await pullWithDirectOciOrFallback(
      parsedPin.image,
      output,
      uncacheable,
      cachePromise,
      pullOptions,
    )
  }
  if (guestCacheDir && resolved.missingCacheable.length > 0) {
    await populateGuestCache(
      guestCacheDir,
      output,
      resolved.missingCacheable,
      resolved.cachedNames,
      exportedToCache,
      tokenizerReadyFile,
    )
  }
}
export const SAMPLER_PHASE_CYCLES_OFFSET = 128
export const SAMPLER_PHASE_CYCLES_BYTES = 64
export const SAMPLER_DIFF_TRIE_OFFSET = 131_072
export const SAMPLER_DIFF_TRIE_MAX_BYTES = 32_768
const DIFF_TRIE_HEADER_BYTES = 16

export interface KvmFeatureOptions {
  readonly snapshotCowPath?: string | undefined
  readonly snapshotSavePath?: string | undefined
  readonly repackTile4?: boolean | undefined
  readonly repackInPlace?: boolean | undefined
  readonly repackCachePath?: string | undefined
  readonly env?: NodeJS.ProcessEnv | undefined
}

export interface ShmPhaseCyclesReading extends PhaseCyclesSummary {
  readonly prefill: number
  readonly specVerify: number
  readonly mtpDraft: number
  readonly lmHead: number
  readonly sampler: number
  readonly diffTrieHits: number
  readonly diffTrieDrafted: number
  readonly reserved: number
  readonly phaseCycles: PhaseCyclesSummary
}

function appendRepackStorageArgs(
  args: string[],
  options: KvmFeatureOptions,
  env: NodeJS.ProcessEnv,
): void {
  const repackCachePath = (
    options.repackCachePath ?? env['AIAH_METAL_REPACK_CACHE']
  )?.trim()
  if (repackCachePath) {
    args.push('--repack-cache', repackCachePath)
    return
  }
  if (options.repackInPlace ?? env['AIAH_METAL_REPACK_IN_PLACE'] === '1') {
    args.push('--repack-in-place')
  }
}

export function buildKvmFeatureArgs(options: KvmFeatureOptions = {}): string[] {
  const env = options.env ?? process.env
  const snapshotCowPath = (
    options.snapshotCowPath ?? env['AIAH_METAL_SNAPSHOT_COW']
  )?.trim()
  const snapshotSavePath = (
    options.snapshotSavePath ?? env['AIAH_METAL_SNAPSHOT_SAVE']
  )?.trim()
  const repackTile4 =
    options.repackTile4 ?? env['AIAH_METAL_REPACK_TILE4'] === '1'
  const args: string[] = []
  if (snapshotCowPath) {
    args.push('--snapshot-cow', snapshotCowPath)
  }
  if (snapshotSavePath) {
    args.push('--snapshot-save', snapshotSavePath)
  }
  if (repackTile4) {
    args.push('--repack-tile4')
  }
  appendRepackStorageArgs(args, options, env)
  return args
}

export function writeDiffTrieToShm(
  shmView: Uint8Array,
  syncOffset: number,
  trieBuf: Uint8Array,
): void {
  if (!Number.isInteger(syncOffset) || syncOffset < 0) {
    throw new RangeError(
      `syncOffset must be a non-negative integer, got ${String(syncOffset)}`,
    )
  }
  if (trieBuf.byteLength > SAMPLER_DIFF_TRIE_MAX_BYTES) {
    throw new RangeError(
      `Diff-trie buffer (${String(trieBuf.byteLength)} B) exceeds ${String(SAMPLER_DIFF_TRIE_MAX_BYTES)} B limit`,
    )
  }
  const base = syncOffset + SAMPLER_DIFF_TRIE_OFFSET
  const requiredBytes = Math.max(DIFF_TRIE_HEADER_BYTES, trieBuf.byteLength)
  if (base + requiredBytes > shmView.byteLength) {
    throw new RangeError(
      `SHM view (${String(shmView.byteLength)} B) too small for diff-trie write at offset ${String(base)}`,
    )
  }
  if (trieBuf.byteLength === 0) {
    shmView.fill(0, base, base + DIFF_TRIE_HEADER_BYTES)
    return
  }
  shmView.set(trieBuf, base)
}

export function readPhaseCyclesFromShm(
  shmView: Uint8Array,
  syncOffset: number,
): ShmPhaseCyclesReading {
  if (!Number.isInteger(syncOffset) || syncOffset < 0) {
    throw new RangeError(
      `syncOffset must be a non-negative integer, got ${String(syncOffset)}`,
    )
  }
  const base = syncOffset + SAMPLER_PHASE_CYCLES_OFFSET
  if (base + SAMPLER_PHASE_CYCLES_BYTES > shmView.byteLength) {
    throw new RangeError(
      `SHM view (${String(shmView.byteLength)} B) too small for phase cycles at offset ${String(base)}`,
    )
  }
  const view = new DataView(
    shmView.buffer,
    shmView.byteOffset + base,
    SAMPLER_PHASE_CYCLES_BYTES,
  )
  const prefill = Number(view.getBigUint64(0, true))
  const specVerify = Number(view.getBigUint64(8, true))
  const mtpDraft = Number(view.getBigUint64(16, true))
  const lmHead = Number(view.getBigUint64(24, true))
  const sampler = Number(view.getBigUint64(32, true))
  const diffTrieHits = Number(view.getBigUint64(40, true))
  const diffTrieDrafted = Number(view.getBigUint64(48, true))
  const reserved = Number(view.getBigUint64(56, true))
  const phaseCycles: PhaseCyclesSummary = {
    prefill,
    specVerify,
    mtpDraft,
    lmHead,
    sampler,
  }
  return {
    ...phaseCycles,
    prefill,
    specVerify,
    mtpDraft,
    lmHead,
    sampler,
    diffTrieHits,
    diffTrieDrafted,
    reserved,
    phaseCycles,
  }
}

export const SAMPLER_MULTIREQ_OFFSET = 98_304
export const SAMPLER_MULTIREQ_PACKET_BYTES = 344
export const MULTIREQ_PERSISTENT_SENTINEL = 0x4d_52_51_31
export const MULTIREQ_PACKET_VERSION = 1
export const MULTIREQ_MAX_REQS = 4
export const MULTIREQ_MAX_TOKENS = 32
export const MULTIREQ_MAX_DIRECT_TOKENS = 64
export const MULTIREQ_MAX_DIRECT_PER_REQ = 16
export const MULTIREQ_MAX_PREFILL_TOKENS = 96
export const MULTIREQ_PREFILL_EXT_OFFSET = 352
export const MULTIREQ_ARGMAX_EXT_OFFSET = 768
export const MULTIREQ_DRAFT_FLAG_MTP = 0x00_01_00_00
export const MULTIREQ_TOK_COUNT_MASK = 0x00_00_ff_ff
export const MULTIREQ_TOK_FLAG_SKIP_LM = 0x00_02_00_00
export const MULTIREQ_TOK_FLAG_LM_LAST_ONLY = 0x00_04_00_00
export const MULTIREQ_TOK_FLAG_DIRECT_COMMIT = 0x00_08_00_00
export const MULTIREQ_AUTOCOMMIT_EXT_OFFSET = 640
export const MULTIREQ_AUTOCOMMIT_EXT_BYTES = 96
export const MULTIREQ_AUTOCOMMIT_MAGIC = 0x41_43_4d_31
export const MULTIREQ_AUTOCOMMIT_DONE_MAGIC = 0x41_43_44_31
export const MULTIREQ_REASONING_INACTIVE = 0xff_ff_ff_ff
export const MULTIREQ_MAX_STOP_TOKENS = 8
export const MULTIREQ_OP_RESET_SLOT = 1
export const MULTIREQ_OP_RUN_LOCKSTEP = 2
export const MULTIREQ_OP_RUN_LOCKSTEP_SPEC = 3
export const MULTIREQ_OP_COMMIT_SPEC = 4
export const MULTIREQ_OP_SNAPSHOT_DN_SLOT = 5
export const MULTIREQ_OP_PREFILL_SHARED = 6
export const MULTIREQ_OP_DRAFT_MTP_BATCH = 7
export const MULTIREQ_OP_RESTORE_SHARED_SLOT0 = 8
export const MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP = 9
export const MULTIREQ_STATUS_IDLE = 0
export const MULTIREQ_STATUS_PENDING = 1
export const MULTIREQ_STATUS_DONE = 2
export const MULTIREQ_STATUS_ERROR = 3

const MULTIREQ_OFF_MAGIC = 0
const MULTIREQ_OFF_VERSION = 4
const MULTIREQ_OFF_OP = 8
const MULTIREQ_OFF_STATUS = 12
const MULTIREQ_OFF_N_REQS = 16
const MULTIREQ_OFF_SHARED_PREFIX_LEN = 20
const MULTIREQ_OFF_TOTAL_TOKENS = 24
const MULTIREQ_OFF_NAN_MASK = 28
const MULTIREQ_OFF_SLOT_IDS = 32
const MULTIREQ_OFF_BASE_POSITIONS = 48
const MULTIREQ_OFF_TOKEN_COUNTS = 64
const MULTIREQ_OFF_TOKENS = 80
const MULTIREQ_OFF_ARGMAX_OUT = 208
const MULTIREQ_OFF_WAVE_CYCLES = 336

export interface MultiReqAutoCommitConfig {
  readonly endThinkTok: number
  readonly stopTokens: readonly number[]
  readonly reasoningRem: readonly number[]
  readonly remainingBudget: readonly number[]
}

export interface MultiReqWaveInput {
  readonly op: number
  readonly status?: number | undefined
  readonly nReqs?: number | undefined
  readonly sharedPrefixLen?: number | undefined
  readonly totalTokens?: number | undefined
  readonly nanMask?: number | undefined
  readonly slotIds: readonly number[]
  readonly basePositions?: readonly number[] | undefined
  readonly tokenCounts?: readonly number[] | undefined
  readonly tokens?: readonly number[] | undefined
  readonly argmaxOut?: readonly number[] | undefined
  readonly waveCycles?: bigint | number | undefined
  readonly autoCommit?: MultiReqAutoCommitConfig | undefined
}

export interface MultiReqWaveOutput {
  readonly magic: number
  readonly version: number
  readonly op: number
  readonly status: number
  readonly nReqs: number
  readonly sharedPrefixLen: number
  readonly totalTokens: number
  readonly nanMask: number
  readonly slotIds: readonly number[]
  readonly basePositions: readonly number[]
  readonly tokenCounts: readonly number[]
  readonly tokens: readonly number[]
  readonly argmaxOut: readonly number[]
  readonly waveCycles: number
  readonly autoCommitted?: boolean | undefined
  readonly autoAcceptCounts?: readonly number[] | undefined
}

function writeU32Slice(
  view: DataView,
  byteOffset: number,
  values: readonly number[] | undefined,
  maxLen: number,
  fieldName: string,
): void {
  if (values === undefined) {
    return
  }
  if (values.length > maxLen) {
    throw new RangeError(
      `${fieldName} length (${String(values.length)}) exceeds max ${String(maxLen)}`,
    )
  }
  for (let i = 0; i < values.length; i++) {
    view.setUint32(byteOffset + i * 4, values[i]! >>> 0, true)
  }
}

function readU32Slice(
  view: DataView,
  byteOffset: number,
  count: number,
): number[] {
  const out: number[] = []
  for (let i = 0; i < count; i++) {
    out.push(view.getUint32(byteOffset + i * 4, true))
  }
  return out
}

function toWaveCyclesBigInt(value: bigint | number | undefined): bigint {
  if (value === undefined) {
    return 0n
  }
  if (typeof value === 'bigint') {
    if (value < 0n) {
      throw new RangeError(
        `waveCycles must be non-negative, got ${String(value)}`,
      )
    }
    return value
  }
  if (!Number.isFinite(value) || value < 0) {
    throw new RangeError(
      `waveCycles must be non-negative, got ${String(value)}`,
    )
  }
  return BigInt(Math.trunc(value))
}

export function encodeMultiReqPrefillExt(
  tokens: readonly number[] | undefined,
): Uint8Array {
  if (tokens === undefined || tokens.length <= MULTIREQ_MAX_TOKENS) {
    return new Uint8Array(0)
  }
  if (tokens.length > MULTIREQ_MAX_PREFILL_TOKENS) {
    throw new RangeError(
      `prefill tokens length (${String(tokens.length)}) exceeds max ${String(MULTIREQ_MAX_PREFILL_TOKENS)}`,
    )
  }
  const extraCount = tokens.length - MULTIREQ_MAX_TOKENS
  const buf = new Uint8Array(extraCount * 4)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  for (let i = 0; i < extraCount; i++) {
    view.setUint32(i * 4, tokens[MULTIREQ_MAX_TOKENS + i]! >>> 0, true)
  }
  return buf
}

export function encodeMultiReqArgmaxExt(
  argmaxOut: readonly number[] | undefined,
): Uint8Array {
  if (argmaxOut === undefined || argmaxOut.length <= MULTIREQ_MAX_TOKENS) {
    return new Uint8Array(0)
  }
  if (argmaxOut.length > MULTIREQ_MAX_DIRECT_TOKENS) {
    throw new RangeError(
      `argmaxOut length (${String(argmaxOut.length)}) exceeds max ${String(MULTIREQ_MAX_DIRECT_TOKENS)}`,
    )
  }
  const extraCount = argmaxOut.length - MULTIREQ_MAX_TOKENS
  const buf = new Uint8Array(extraCount * 4)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  for (let i = 0; i < extraCount; i++) {
    view.setUint32(i * 4, argmaxOut[MULTIREQ_MAX_TOKENS + i]! >>> 0, true)
  }
  return buf
}

function isDirectCommitSpecPacket(packet: MultiReqWaveInput): boolean {
  return (
    packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC &&
    packet.tokenCounts !== undefined &&
    packet.tokenCounts.length > 0 &&
    packet.tokenCounts.every(
      cnt => (cnt & MULTIREQ_TOK_FLAG_DIRECT_COMMIT) !== 0,
    )
  )
}

function validateMultiReqPacketBounds(
  packet: MultiReqWaveInput,
  nReqs: number,
  totalTokens: number,
): void {
  const maxTokensAllowed =
    packet.op === MULTIREQ_OP_PREFILL_SHARED
      ? MULTIREQ_MAX_PREFILL_TOKENS
      : isDirectCommitSpecPacket(packet)
        ? MULTIREQ_MAX_DIRECT_TOKENS
        : MULTIREQ_MAX_TOKENS
  if (!Number.isInteger(nReqs) || nReqs < 1 || nReqs > MULTIREQ_MAX_REQS) {
    throw new RangeError(
      `nReqs must be an integer in 1..${String(MULTIREQ_MAX_REQS)}, got ${String(nReqs)}`,
    )
  }
  if (
    !Number.isInteger(totalTokens) ||
    totalTokens < 0 ||
    totalTokens > maxTokensAllowed
  ) {
    throw new RangeError(
      `totalTokens must be an integer in 0..${String(maxTokensAllowed)}, got ${String(totalTokens)}`,
    )
  }
  if (packet.tokens !== undefined && packet.tokens.length > maxTokensAllowed) {
    throw new RangeError(
      `tokens length (${String(packet.tokens.length)}) exceeds max ${String(maxTokensAllowed)}`,
    )
  }
  const maxArgmaxAllowed = isDirectCommitSpecPacket(packet)
    ? MULTIREQ_MAX_DIRECT_TOKENS
    : MULTIREQ_MAX_TOKENS
  if (
    packet.argmaxOut !== undefined &&
    packet.argmaxOut.length > maxArgmaxAllowed
  ) {
    throw new RangeError(
      `argmaxOut length (${String(packet.argmaxOut.length)}) exceeds max ${String(maxArgmaxAllowed)}`,
    )
  }
}

export function encodeMultiReqPacket(packet: MultiReqWaveInput): Uint8Array {
  const nReqs = packet.nReqs ?? packet.slotIds.length
  const totalTokens = packet.totalTokens ?? packet.tokens?.length ?? 0
  validateMultiReqPacketBounds(packet, nReqs, totalTokens)
  const buf = new Uint8Array(SAMPLER_MULTIREQ_PACKET_BYTES)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  view.setUint32(MULTIREQ_OFF_MAGIC, MULTIREQ_PERSISTENT_SENTINEL >>> 0, true)
  view.setUint32(MULTIREQ_OFF_VERSION, MULTIREQ_PACKET_VERSION, true)
  view.setUint32(MULTIREQ_OFF_OP, packet.op >>> 0, true)
  view.setUint32(
    MULTIREQ_OFF_STATUS,
    (packet.status ?? MULTIREQ_STATUS_PENDING) >>> 0,
    true,
  )
  view.setUint32(MULTIREQ_OFF_N_REQS, nReqs >>> 0, true)
  view.setUint32(
    MULTIREQ_OFF_SHARED_PREFIX_LEN,
    (packet.sharedPrefixLen ?? 0) >>> 0,
    true,
  )
  view.setUint32(MULTIREQ_OFF_TOTAL_TOKENS, totalTokens >>> 0, true)
  view.setUint32(MULTIREQ_OFF_NAN_MASK, (packet.nanMask ?? 0) >>> 0, true)
  writeU32Slice(
    view,
    MULTIREQ_OFF_SLOT_IDS,
    packet.slotIds,
    MULTIREQ_MAX_REQS,
    'slotIds',
  )
  writeU32Slice(
    view,
    MULTIREQ_OFF_BASE_POSITIONS,
    packet.basePositions,
    MULTIREQ_MAX_REQS,
    'basePositions',
  )
  writeU32Slice(
    view,
    MULTIREQ_OFF_TOKEN_COUNTS,
    packet.tokenCounts,
    MULTIREQ_MAX_REQS,
    'tokenCounts',
  )
  const inlineTokens =
    packet.tokens !== undefined && packet.tokens.length > MULTIREQ_MAX_TOKENS
      ? packet.tokens.slice(0, MULTIREQ_MAX_TOKENS)
      : packet.tokens
  writeU32Slice(
    view,
    MULTIREQ_OFF_TOKENS,
    inlineTokens,
    MULTIREQ_MAX_TOKENS,
    'tokens',
  )
  const inlineArgmax =
    packet.argmaxOut !== undefined &&
    packet.argmaxOut.length > MULTIREQ_MAX_TOKENS
      ? packet.argmaxOut.slice(0, MULTIREQ_MAX_TOKENS)
      : packet.argmaxOut
  writeU32Slice(
    view,
    MULTIREQ_OFF_ARGMAX_OUT,
    inlineArgmax,
    MULTIREQ_MAX_TOKENS,
    'argmaxOut',
  )
  view.setBigUint64(
    MULTIREQ_OFF_WAVE_CYCLES,
    toWaveCyclesBigInt(packet.waveCycles),
    true,
  )
  return buf
}

export function decodeMultiReqPacket(buf: Uint8Array): MultiReqWaveOutput {
  if (buf.byteLength < SAMPLER_MULTIREQ_PACKET_BYTES) {
    throw new RangeError(
      `MultiReq packet buffer (${String(buf.byteLength)} B) smaller than ${String(SAMPLER_MULTIREQ_PACKET_BYTES)} B`,
    )
  }
  const view = new DataView(
    buf.buffer,
    buf.byteOffset,
    SAMPLER_MULTIREQ_PACKET_BYTES,
  )
  const magic = view.getUint32(MULTIREQ_OFF_MAGIC, true)
  const version = view.getUint32(MULTIREQ_OFF_VERSION, true)
  const op = view.getUint32(MULTIREQ_OFF_OP, true)
  const status = view.getUint32(MULTIREQ_OFF_STATUS, true)
  const nReqs = view.getUint32(MULTIREQ_OFF_N_REQS, true)
  const sharedPrefixLen = view.getUint32(MULTIREQ_OFF_SHARED_PREFIX_LEN, true)
  const totalTokens = view.getUint32(MULTIREQ_OFF_TOTAL_TOKENS, true)
  const nanMask = view.getUint32(MULTIREQ_OFF_NAN_MASK, true)
  const reqCount = Math.min(nReqs, MULTIREQ_MAX_REQS)
  const tokCount = Math.min(totalTokens, MULTIREQ_MAX_TOKENS)
  return {
    magic,
    version,
    op,
    status,
    nReqs,
    sharedPrefixLen,
    totalTokens,
    nanMask,
    slotIds: readU32Slice(view, MULTIREQ_OFF_SLOT_IDS, reqCount),
    basePositions: readU32Slice(view, MULTIREQ_OFF_BASE_POSITIONS, reqCount),
    tokenCounts: readU32Slice(view, MULTIREQ_OFF_TOKEN_COUNTS, reqCount),
    tokens: readU32Slice(view, MULTIREQ_OFF_TOKENS, tokCount),
    argmaxOut: readU32Slice(view, MULTIREQ_OFF_ARGMAX_OUT, tokCount),
    waveCycles: Number(view.getBigUint64(MULTIREQ_OFF_WAVE_CYCLES, true)),
  }
}

export function encodeMultiReqAutoCommitExt(
  cfg: MultiReqAutoCommitConfig,
): Uint8Array {
  if (cfg.stopTokens.length > MULTIREQ_MAX_STOP_TOKENS) {
    throw new RangeError(
      `autoCommit.stopTokens length (${String(cfg.stopTokens.length)}) exceeds max ${String(MULTIREQ_MAX_STOP_TOKENS)}`,
    )
  }
  const buf = new Uint8Array(MULTIREQ_AUTOCOMMIT_EXT_BYTES)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  view.setUint32(0, MULTIREQ_AUTOCOMMIT_MAGIC >>> 0, true)
  view.setUint32(4, 0, true)
  view.setUint32(8, cfg.endThinkTok >>> 0, true)
  view.setUint32(12, cfg.stopTokens.length >>> 0, true)
  for (let i = 0; i < MULTIREQ_MAX_REQS; i++) {
    const rr = cfg.reasoningRem[i]
    view.setUint32(
      16 + i * 4,
      (rr === undefined ? MULTIREQ_REASONING_INACTIVE : rr) >>> 0,
      true,
    )
    const rb = cfg.remainingBudget[i]
    view.setUint32(32 + i * 4, (rb === undefined ? 0 : rb) >>> 0, true)
  }
  for (let i = 0; i < cfg.stopTokens.length; i++) {
    view.setUint32(48 + i * 4, cfg.stopTokens[i]! >>> 0, true)
  }
  return buf
}

export function decodeMultiReqAutoCommitExt(
  buf: Uint8Array,
  reqCount: number,
): {
  readonly magic: number
  readonly autoCommitted: boolean
  readonly acceptCountsOut: readonly number[]
} {
  if (buf.byteLength < MULTIREQ_AUTOCOMMIT_EXT_BYTES) {
    throw new RangeError(
      `MultiReq autoCommit buffer (${String(buf.byteLength)} B) smaller than ${String(MULTIREQ_AUTOCOMMIT_EXT_BYTES)} B`,
    )
  }
  const view = new DataView(
    buf.buffer,
    buf.byteOffset,
    MULTIREQ_AUTOCOMMIT_EXT_BYTES,
  )
  const magic = view.getUint32(0, true)
  const autoCommitted = magic === MULTIREQ_AUTOCOMMIT_DONE_MAGIC
  const count = Math.min(Math.max(0, reqCount), MULTIREQ_MAX_REQS)
  return {
    magic,
    autoCommitted,
    acceptCountsOut: autoCommitted ? readU32Slice(view, 80, count) : [],
  }
}

function writeMultiReqExtsToShm(
  shmView: Uint8Array,
  base: number,
  packet: MultiReqWaveInput,
): void {
  const directSpec = isDirectCommitSpecPacket(packet)
  if (
    (packet.op === MULTIREQ_OP_PREFILL_SHARED || directSpec) &&
    packet.tokens !== undefined &&
    packet.tokens.length > MULTIREQ_MAX_TOKENS
  ) {
    const ext = encodeMultiReqPrefillExt(packet.tokens)
    const extEnd = base + MULTIREQ_PREFILL_EXT_OFFSET + ext.byteLength
    if (extEnd > shmView.byteLength) {
      throw new RangeError(
        `SHM view (${String(shmView.byteLength)} B) too small for multi-req prefill ext at offset ${String(base + MULTIREQ_PREFILL_EXT_OFFSET)}`,
      )
    }
    shmView.set(ext, base + MULTIREQ_PREFILL_EXT_OFFSET)
  }
  if (
    directSpec &&
    packet.argmaxOut !== undefined &&
    packet.argmaxOut.length > MULTIREQ_MAX_TOKENS
  ) {
    const argmaxExt = encodeMultiReqArgmaxExt(packet.argmaxOut)
    const argmaxExtEnd =
      base + MULTIREQ_ARGMAX_EXT_OFFSET + argmaxExt.byteLength
    if (argmaxExtEnd > shmView.byteLength) {
      throw new RangeError(
        `SHM view (${String(shmView.byteLength)} B) too small for multi-req argmax ext at offset ${String(base + MULTIREQ_ARGMAX_EXT_OFFSET)}`,
      )
    }
    shmView.set(argmaxExt, base + MULTIREQ_ARGMAX_EXT_OFFSET)
  }
}

export function writeMultiReqPacketToShm(
  shmView: Uint8Array,
  syncOffset: number,
  packet: MultiReqWaveInput,
): void {
  if (!Number.isInteger(syncOffset) || syncOffset < 0) {
    throw new RangeError(
      `syncOffset must be a non-negative integer, got ${String(syncOffset)}`,
    )
  }
  const base = syncOffset + SAMPLER_MULTIREQ_OFFSET
  if (base + SAMPLER_MULTIREQ_PACKET_BYTES > shmView.byteLength) {
    throw new RangeError(
      `SHM view (${String(shmView.byteLength)} B) too small for multi-req packet at offset ${String(base)}`,
    )
  }
  const encoded = encodeMultiReqPacket(packet)
  writeMultiReqExtsToShm(shmView, base, packet)
  if (packet.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP) {
    const acBase = base + MULTIREQ_AUTOCOMMIT_EXT_OFFSET
    if (packet.autoCommit !== undefined) {
      const acBuf = encodeMultiReqAutoCommitExt(packet.autoCommit)
      if (acBase + acBuf.byteLength > shmView.byteLength) {
        throw new RangeError(
          `SHM view (${String(shmView.byteLength)} B) too small for multi-req autoCommit ext at offset ${String(acBase)}`,
        )
      }
      shmView.set(acBuf, acBase)
    } else if (acBase + 4 <= shmView.byteLength) {
      shmView[acBase] = 0
      shmView[acBase + 1] = 0
      shmView[acBase + 2] = 0
      shmView[acBase + 3] = 0
    }
  }
  shmView.set(encoded, base)
}

export function readMultiReqPacketFromShm(
  shmView: Uint8Array,
  syncOffset: number,
): MultiReqWaveOutput {
  if (!Number.isInteger(syncOffset) || syncOffset < 0) {
    throw new RangeError(
      `syncOffset must be a non-negative integer, got ${String(syncOffset)}`,
    )
  }
  const base = syncOffset + SAMPLER_MULTIREQ_OFFSET
  if (base + SAMPLER_MULTIREQ_PACKET_BYTES > shmView.byteLength) {
    throw new RangeError(
      `SHM view (${String(shmView.byteLength)} B) too small for multi-req packet at offset ${String(base)}`,
    )
  }
  const decoded = decodeMultiReqPacket(
    shmView.subarray(base, base + SAMPLER_MULTIREQ_PACKET_BYTES),
  )
  if (
    decoded.op === MULTIREQ_OP_PREFILL_SHARED &&
    decoded.totalTokens > MULTIREQ_MAX_TOKENS
  ) {
    const extraCount =
      Math.min(decoded.totalTokens, MULTIREQ_MAX_PREFILL_TOKENS) -
      MULTIREQ_MAX_TOKENS
    const extBase = base + MULTIREQ_PREFILL_EXT_OFFSET
    const extBytes = extraCount * 4
    if (extBase + extBytes <= shmView.byteLength) {
      const extView = new DataView(
        shmView.buffer,
        shmView.byteOffset + extBase,
        extBytes,
      )
      return {
        ...decoded,
        tokens: [...decoded.tokens, ...readU32Slice(extView, 0, extraCount)],
      }
    }
  }
  if (
    decoded.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC &&
    decoded.totalTokens > MULTIREQ_MAX_TOKENS
  ) {
    const extraCount =
      Math.min(decoded.totalTokens, MULTIREQ_MAX_DIRECT_TOKENS) -
      MULTIREQ_MAX_TOKENS
    const extBytes = extraCount * 4
    let tokens = decoded.tokens
    let argmaxOut = decoded.argmaxOut
    const tokExtBase = base + MULTIREQ_PREFILL_EXT_OFFSET
    if (tokExtBase + extBytes <= shmView.byteLength) {
      const tokView = new DataView(
        shmView.buffer,
        shmView.byteOffset + tokExtBase,
        extBytes,
      )
      tokens = [...tokens, ...readU32Slice(tokView, 0, extraCount)]
    }
    const argmaxExtBase = base + MULTIREQ_ARGMAX_EXT_OFFSET
    if (
      decoded.status === MULTIREQ_STATUS_DONE &&
      argmaxExtBase + extBytes <= shmView.byteLength
    ) {
      const argmaxView = new DataView(
        shmView.buffer,
        shmView.byteOffset + argmaxExtBase,
        extBytes,
      )
      argmaxOut = [...argmaxOut, ...readU32Slice(argmaxView, 0, extraCount)]
    }
    return {
      ...decoded,
      tokens,
      argmaxOut,
    }
  }
  if (decoded.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP) {
    const acBase = base + MULTIREQ_AUTOCOMMIT_EXT_OFFSET
    if (acBase + MULTIREQ_AUTOCOMMIT_EXT_BYTES <= shmView.byteLength) {
      const ext = decodeMultiReqAutoCommitExt(
        shmView.subarray(acBase, acBase + MULTIREQ_AUTOCOMMIT_EXT_BYTES),
        decoded.nReqs,
      )
      if (ext.autoCommitted) {
        return {
          ...decoded,
          autoCommitted: true,
          autoAcceptCounts: ext.acceptCountsOut,
        }
      }
    }
  }
  return decoded
}

interface GuestRunEnv {
  readonly context: number
  readonly requestedVcpus: number
  readonly highRamPath: string | undefined
  readonly samplerPath: string | undefined
  readonly reuseTokens: number
  readonly saveTokens: number
  readonly checkpointStride: number | undefined
  readonly kvmFeatures: KvmFeatureOptions
}

function validateSparseRamFile(
  filePath: string,
  expectedSize: number,
  errorMessage: string,
): void {
  const stat = lstatSync(filePath, { bigint: true })
  if (
    !stat.isFile() ||
    stat.size !== BigInt(expectedSize) ||
    (stat.mode & 0o777n) !== 0o600n ||
    stat.blocks * 512n >= BigInt(expectedSize) ||
    filePath.includes(',')
  ) {
    throw new Error(errorMessage)
  }
  accessSync(filePath, constants.R_OK | constants.W_OK)
}

function parseContextEnv(): number {
  const configured = process.env.AIAH_CONTEXT
  const context = configured === undefined ? defaultContext : Number(configured)
  if (!Number.isInteger(context) || context < 1 || context > maxContext) {
    throw new Error(`AIAH_CONTEXT must be an integer from 1 to ${maxContext}`)
  }
  return context
}

function parseVcpusEnv(): number {
  const requestedVcpus = Number(process.env.AIAH_METAL_VCPUS ?? 4)
  if (
    !Number.isInteger(requestedVcpus) ||
    requestedVcpus < 1 ||
    requestedVcpus > 4
  ) {
    throw new Error('AIAH_METAL_VCPUS must be an integer from 1 to 4')
  }
  return requestedVcpus
}

function parseCheckpointStrideEnv(): number | undefined {
  const configuredStride = process.env.AIAH_METAL_CHECKPOINT_STRIDE
  if (configuredStride === undefined || configuredStride === '') {
    return undefined
  }
  const checkpointStride = Number(configuredStride)
  if (
    !Number.isInteger(checkpointStride) ||
    checkpointStride < 64 ||
    checkpointStride % 64 !== 0
  ) {
    throw new Error(
      'AIAH_METAL_CHECKPOINT_STRIDE must be a multiple of 64 and at least 64',
    )
  }
  return checkpointStride
}

function parseGuestRunEnv(): GuestRunEnv {
  const context = parseContextEnv()
  const requestedVcpus = parseVcpusEnv()
  const checkpointStride = parseCheckpointStrideEnv()
  const reuseTokens = Number(process.env.AIAH_METAL_REUSE_TOKENS ?? 0)
  const saveTokens = Number(process.env.AIAH_METAL_SAVE_TOKENS ?? 0)
  validateCheckpointRange(reuseTokens, saveTokens, context)
  const highRamPath = process.env.AIAH_METAL_HIGH_RAM_FILE
  if ((reuseTokens || saveTokens) && highRamPath === undefined) {
    throw new Error('Metal cache checkpoints require AIAH_METAL_HIGH_RAM_FILE')
  }
  if (highRamPath !== undefined) {
    validateSparseRamFile(
      highRamPath,
      cacheMapBytes,
      'AIAH_METAL_HIGH_RAM_FILE must be a private sparse cache-RAM backing file',
    )
  }
  const configuredSamplerPath = process.env.AIAH_METAL_SAMPLER_FILE
  const samplerPath =
    configuredSamplerPath === undefined
      ? undefined
      : resolve(configuredSamplerPath)
  if (samplerPath !== undefined) {
    validateSparseRamFile(
      samplerPath,
      lowRamBytes,
      'AIAH_METAL_SAMPLER_FILE must be a private sparse 64 MiB regular file',
    )
  }
  return {
    context,
    requestedVcpus,
    highRamPath,
    samplerPath,
    reuseTokens,
    saveTokens,
    checkpointStride,
    kvmFeatures: {
      snapshotCowPath: process.env.AIAH_METAL_SNAPSHOT_COW,
      snapshotSavePath: process.env.AIAH_METAL_SNAPSHOT_SAVE,
      repackTile4: process.env.AIAH_METAL_REPACK_TILE4 === '1',
      repackInPlace: process.env.AIAH_METAL_REPACK_IN_PLACE === '1',
      repackCachePath: process.env.AIAH_METAL_REPACK_CACHE,
      env: process.env,
    },
  }
}

function validateCheckpointRange(
  reuseTokens: number,
  saveTokens: number,
  context: number,
): void {
  const validIntegers =
    Number.isInteger(reuseTokens) && Number.isInteger(saveTokens)
  const validBounds =
    reuseTokens >= 0 &&
    saveTokens >= 0 &&
    reuseTokens <= context &&
    saveTokens <= context &&
    reuseTokens <= saveTokens
  const validAlign = reuseTokens % 64 === 0 && saveTokens % 64 === 0
  if (!validIntegers || !validBounds || !validAlign) {
    throw new Error(
      'Metal cache checkpoints must be ordered multiples of 64 within AIAH_CONTEXT',
    )
  }
}

async function resolveGuestTokensText(
  input: string,
  count: string,
  option: string | undefined,
  extra: readonly string[],
  context: number,
): Promise<string> {
  let tokenLine = input
  if (input === '--tokens-stdin') {
    tokenLine = ''
    for await (const chunk of process.stdin) {
      tokenLine += chunk.toString()
      if (tokenLine.length > context * 8) {
        throw new Error('Token input exceeds the context limit')
      }
    }
  }
  const tokensText = tokenLine.trim()
  const tokens = tokensText.split(',')
  const validCount = /^\d{1,6}$/.test(count) && Number(count) >= 1
  const validTokens =
    tokensText.length > 0 &&
    tokens.every(t => /^\d{1,6}$/.test(t) && Number(t) < vocab)
  if (
    extra.length > 0 ||
    (option !== undefined && option !== '--ignore-eos') ||
    !validTokens ||
    !validCount ||
    tokens.length + Number(count) - 1 > context ||
    tokens.length > context
  ) {
    throw new Error(
      `Expected comma-separated vocabulary token IDs and up to ${context} total input and decoding positions`,
    )
  }
  return tokensText
}

function detectHostKvm(): {
  readonly kvm: boolean
  readonly kvmBin: string | undefined
} {
  let kvm = false
  if (process.platform === 'linux' && process.arch === 'x64') {
    try {
      accessSync('/dev/kvm', constants.R_OK | constants.W_OK)
      kvm = true
    } catch {
      /* Software emulation is available for local conformance tests. */
    }
  }
  if (process.env.AIAH_REQUIRE_KVM === 'true' && !kvm) {
    throw new Error('KVM is required for this run')
  }
  const configuredKvmBin = process.env.AIAH_METAL_KVM_BIN
  let kvmBin: string | undefined
  if (configuredKvmBin) {
    try {
      accessSync(configuredKvmBin, constants.X_OK)
      kvmBin = configuredKvmBin
    } catch {
      /* Fall back to QEMU when the native KVM binary is unavailable. */
    }
  }
  return { kvm, kvmBin }
}

function buildNativeKvmArgs(
  tokensFile: string,
  cmdline: string,
  vcpus: number,
  samplerPath: string | undefined,
  highRamPath: string | undefined,
  kvmFeatures?: KvmFeatureOptions,
  actualModelBytes: number = modelBytes,
): string[] {
  const kvmMappedBytes = Math.ceil(actualModelBytes / 4096) * 4096
  const kvmRamSize = lowRamLimit + kvmMappedBytes
  return [
    '--kernel',
    'aiah-metal.elf',
    '--tokens',
    tokensFile,
    '--token-base',
    String(tokenBase),
    '--model-fd',
    '3',
    '--model-base',
    String(modelBase),
    '--mapped-bytes',
    String(kvmMappedBytes),
    '--ram-size',
    String(kvmRamSize),
    ...(samplerPath === undefined ? [] : ['--sampler-file', samplerPath]),
    ...(highRamPath === undefined ? [] : ['--high-ram-file', highRamPath]),
    ...(kvmFeatures === undefined ? [] : buildKvmFeatureArgs(kvmFeatures)),
    '--vcpus',
    String(vcpus),
    '--cmdline',
    cmdline,
  ]
}

function buildQemuVmArgs(
  tokensFile: string,
  cmdline: string,
  kvm: boolean,
  vcpus: number,
  samplerPath: string | undefined,
  highRamPath: string | undefined,
): string[] {
  const alignSuffix = kvm ? ',align=2097152' : ''
  return [
    '-nodefaults',
    '-machine',
    'pc,max-ram-below-4g=2G,accel=' + (kvm ? 'kvm' : 'tcg'),
    '-cpu',
    kvm ? 'host' : 'max',
    '-smp',
    String(vcpus),
    '-m',
    `${ramSize / 1024 ** 2}M`,
    '-object',
    samplerPath === undefined
      ? 'memory-backend-ram,id=low,size=' + lowRamBytes
      : `memory-backend-file,id=low,size=${lowRamBytes},mem-path=${samplerPath},share=on`,
    '-object',
    highRamPath === undefined
      ? 'memory-backend-ram,id=cache,size=' + cacheMapBytes
      : `memory-backend-file,id=cache,size=${cacheMapBytes},mem-path=${highRamPath},share=on${alignSuffix}`,
    '-object',
    `memory-backend-file,id=weights,size=${mappedBytes},mem-path=/dev/fd/3,readonly=on,rom=off,share=off${alignSuffix}`,
    ...(tailRamBytes > 0
      ? ['-object', 'memory-backend-ram,id=tail,size=' + tailRamBytes]
      : []),
    '-numa',
    `node,nodeid=0,memdev=low,cpus=0-${vcpus - 1}`,
    '-numa',
    'node,nodeid=1,memdev=cache',
    '-numa',
    'node,nodeid=2,memdev=weights',
    ...(tailRamBytes > 0 ? ['-numa', 'node,nodeid=3,memdev=tail'] : []),
    ...(modelBytes === mappedBytes
      ? []
      : [
          '-device',
          'loader,file=tail.bin,addr=' +
            (modelBase + mappedBytes) +
            ',force-raw=on',
        ]),
    '-device',
    'loader,file=' + tokensFile + ',addr=' + tokenBase + ',force-raw=on',
    '-kernel',
    'aiah-metal.elf',
    '-append',
    cmdline,
    '-display',
    'none',
    '-serial',
    'stdio',
    '-monitor',
    'none',
    '-nic',
    'none',
    '-no-reboot',
    '-device',
    'isa-debug-exit,iobase=0xf4,iosize=4',
  ]
}

async function runGuestFetchMtp(dir: string): Promise<void> {
  const verifiedPin = verifyWeightPinCoupling(
    await readFile(join(source, 'guest.pin'), 'utf8'),
  )
  if (!verifiedPin.mtpSha256 || !verifiedPin.mtpPinSha256) {
    throw new Error(
      'guest.pin does not pin pre-packed mtp.bin (requires 6-field pin)',
    )
  }
  await mkdir(dir, { recursive: true, mode: 0o700 })
  const session = await openGhcrPullSession(verifiedPin.image)
  await pullArtifactsFromSession(session, dir, [
    {
      imagePath: '/mtp.bin',
      name: 'mtp.bin',
      expected: verifiedPin.mtpSha256,
      verify: 'sha256',
    },
    {
      imagePath: '/mtp.pin.sha256',
      name: 'mtp.pin.sha256',
      expected: verifiedPin.mtpPinSha256,
      verify: 'text',
    },
  ])
  if (!(await hasValidMtpBin(join(dir, 'mtp.bin')))) {
    throw new Error(
      `Fetched GHCR Layer 2 mtp.bin does not match active MTP quant profile (${activeMtpQuant.id})`,
    )
  }
}

interface ResolvedHfGguf {
  readonly repo: string
  readonly revision: string
  readonly path: string
  readonly size: number
  readonly url: string
}

export async function resolveQwen35QuantGguf(
  quantProfile: Qwen35QuantProfile,
  fetchImpl: typeof fetch = fetch,
): Promise<ResolvedHfGguf> {
  const revisions = [quantProfile.hfRevision, 'main']
  for (const revision of revisions) {
    try {
      const res = await fetchImpl(
        `https://huggingface.co/api/models/${quantProfile.hfRepo}/tree/${revision}`,
        { signal: AbortSignal.timeout(20_000) },
      )
      if (!res.ok) {
        continue
      }
      const entries = (await res.json()) as Array<{
        type?: string
        path?: string
        size?: number
      }>
      if (!Array.isArray(entries)) {
        continue
      }
      const files = entries.filter(
        e =>
          e &&
          e.type === 'file' &&
          typeof e.path === 'string' &&
          !e.path.includes('/') &&
          typeof e.size === 'number' &&
          e.size > 0,
      )
      const exact = files.find(
        f => f.path!.toLowerCase() === quantProfile.ggufFilename.toLowerCase(),
      )
      const matched =
        exact ?? files.find(f => quantProfile.ggufFilenamePattern.test(f.path!))
      if (matched) {
        return {
          repo: quantProfile.hfRepo,
          revision,
          path: matched.path!,
          size: matched.size!,
          url: `https://huggingface.co/${quantProfile.hfRepo}/resolve/${revision}/${encodeURIComponent(matched.path!)}`,
        }
      }
    } catch {
      // Fall back to next revision candidate.
    }
  }
  throw new Error(
    `Could not resolve ${quantProfile.label} GGUF (${quantProfile.ggufFilename}) from ${quantProfile.hfRepo}`,
  )
}

async function fetchQuantRangeChunk(
  originUrl: string,
  directUrl: string,
  start: number,
  end: number,
  fetchImpl: typeof fetch,
): Promise<Buffer> {
  const expectedLen = end - start + 1
  let activeUrl = directUrl
  for (let attempt = 0; attempt < 4; attempt++) {
    try {
      const res = await fetchImpl(activeUrl, {
        headers: { Range: `bytes=${start}-${end}`, Connection: 'keep-alive' },
        signal: AbortSignal.timeout(60_000),
      })
      if (
        (res.status === 400 || res.status === 403) &&
        activeUrl !== originUrl
      ) {
        await res.body?.cancel()
        activeUrl = originUrl
        continue
      }
      if (res.status !== 206) {
        await res.body?.cancel()
        throw new Error(`Quant GGUF range fetch HTTP ${res.status}`)
      }
      const data = Buffer.from(await res.arrayBuffer())
      if (data.length !== expectedLen) {
        throw new Error(
          `Short quant GGUF chunk ${data.length} != ${expectedLen}`,
        )
      }
      return data
    } catch (error) {
      if (attempt === 3) {
        throw error
      }
      await new Promise(resolveDelay =>
        setTimeout(resolveDelay, 500 * 2 ** attempt),
      )
    }
  }
  throw new Error('Quant GGUF range fetch exhausted retries')
}

export async function downloadQwen35QuantGguf(
  quantProfile: Qwen35QuantProfile,
  outPath: string,
  options: {
    readonly workers?: number | undefined
    readonly range0ReadyFile?: string | undefined
    readonly beforeAllocate?: (() => Promise<void>) | undefined
    readonly fetchImpl?: typeof fetch | undefined
  } = {},
): Promise<ResolvedHfGguf> {
  const fetchImpl = options.fetchImpl ?? fetch
  const resolved = await resolveQwen35QuantGguf(quantProfile, fetchImpl)
  let directUrl = resolved.url
  try {
    const head = await fetchImpl(resolved.url, {
      method: 'HEAD',
      redirect: 'follow',
      signal: AbortSignal.timeout(20_000),
    })
    if (head.ok && head.url && /^https?:\/\//.test(head.url)) {
      directUrl = head.url
    }
  } catch {
    // Fall back to origin URL on HEAD errors.
  }
  await options.beforeAllocate?.()
  const chunkSize = 32 * 1024 * 1024
  const jobs: Array<{ readonly start: number; readonly end: number }> = []
  for (let off = 0; off < resolved.size; off += chunkSize) {
    jobs.push({
      start: off,
      end: Math.min(resolved.size - 1, off + chunkSize - 1),
    })
  }
  const tmpPath = `${outPath}.part`
  const fh = await open(tmpPath, 'w+', 0o600)
  try {
    await fh.truncate(resolved.size)
    let nextIdx = 0
    const workerCount = Math.min(options.workers ?? 16, jobs.length)
    await Promise.all(
      Array.from({ length: workerCount }, async () => {
        for (;;) {
          const idx = nextIdx++
          if (idx >= jobs.length) {
            return
          }
          const job = jobs[idx]!
          const buf = await fetchQuantRangeChunk(
            resolved.url,
            directUrl,
            job.start,
            job.end,
            fetchImpl,
          )
          let written = 0
          while (written < buf.length) {
            const { bytesWritten } = await fh.write(
              buf,
              written,
              buf.length - written,
              job.start + written,
            )
            if (bytesWritten <= 0) {
              throw new Error('Short write staging quant GGUF')
            }
            written += bytesWritten
          }
        }
      }),
    )
    await fh.close()
    await rename(tmpPath, outPath)
    if (options.range0ReadyFile) {
      await touchFileAtomically(options.range0ReadyFile)
    }
    return resolved
  } catch (error) {
    await fh.close().catch(() => {})
    await rm(tmpPath, { force: true }).catch(() => {})
    throw error
  }
}

export async function downloadOrFetchQuantGguf(
  quantProfile: Qwen35QuantProfile,
  outPath: string,
  options: {
    readonly workers?: number | undefined
    readonly range0ReadyFile?: string | undefined
    readonly beforeAllocate?: (() => Promise<void>) | undefined
    readonly fetchImpl?: typeof fetch | undefined
    readonly smolmaxxingDir?: string | undefined
    readonly downloadPinImpl?: typeof download | undefined
  } = {},
): Promise<{ readonly source: 'pin' | 'hf'; readonly pinPath: string | null }> {
  const pinPath = resolveQwen35QuantPinPath(
    quantProfile.id,
    options.smolmaxxingDir,
  )
  if (pinPath !== null) {
    const pinMeta = readQuantPinMetadata(pinPath)
    if (!quantProfile.ggufFilenamePattern.test(pinMeta.filename)) {
      throw new Error(
        `Quant pin ${pinPath} targets "${pinMeta.filename}", which does not match quant profile ${quantProfile.id} (${quantProfile.ggufFilename}).`,
      )
    }
    const runDownload = options.downloadPinImpl ?? download
    await runDownload(pinPath, outPath, {
      groupRanges: 2,
      ...(options.beforeAllocate !== undefined
        ? { beforeAllocate: options.beforeAllocate }
        : {}),
      ...(options.workers !== undefined ? { workers: options.workers } : {}),
      ...(options.range0ReadyFile !== undefined
        ? { range0Ready: options.range0ReadyFile }
        : {}),
      ...(process.env['AIAH_METAL_STREAM_PROGRESS_FILE']
        ? { progressFile: process.env['AIAH_METAL_STREAM_PROGRESS_FILE'] }
        : {}),
    })
    return { source: 'pin', pinPath }
  }
  await downloadQwen35QuantGguf(quantProfile, outPath, options)
  return { source: 'hf', pinPath: null }
}

async function writeQuantGuestReadyFiles(
  dir: string,
  quantProfile: Qwen35QuantProfile,
  guestReadyFile: string,
): Promise<void> {
  const pinPath = resolveQwen35QuantPinPath(quantProfile.id)
  const pinMeta = pinPath !== null ? readQuantPinMetadata(pinPath) : null
  if (pinMeta !== null) {
    const profile = applyQwen35QuantProfile(
      resolveModelFamilyProfile('qwen35'),
      quantProfile.id,
    )
    const shaTmp = join(dir, `model.sha256.tmp.${process.pid}`)
    await writeFile(shaTmp, `${pinMeta.digest}\n`, { mode: 0o644 })
    await rename(shaTmp, join(dir, 'model.sha256'))
    const famTmp = join(dir, `model-family.json.tmp.${process.pid}`)
    await writeFile(
      famTmp,
      JSON.stringify({
        family: profile.id,
        displayName: profile.displayName,
        prefixCacheAbi: profile.prefixCacheAbi,
        modelSha256: pinMeta.digest,
        modelBytes: pinMeta.size,
        quantProfile: quantProfile.id,
      }),
      { mode: 0o644 },
    )
    await rename(famTmp, join(dir, 'model-family.json'))
  }
  await mkdir(dirname(guestReadyFile), { recursive: true })
  const readyTmp = `${guestReadyFile}.tmp.${process.pid}`
  await writeFile(readyTmp, '1\n', { mode: 0o600 })
  await rename(readyTmp, guestReadyFile)
}

function buildQuantStageOptions(
  quantId: string,
  downloadResult: {
    readonly source: 'pin' | 'hf'
    readonly pinPath: string | null
  } | null,
): {
  readonly quantProfile: string
  readonly verifiedSha256?: string
  readonly verifiedBytes?: number
} {
  if (downloadResult?.source === 'pin' && downloadResult.pinPath !== null) {
    const pinMeta = readQuantPinMetadata(downloadResult.pinPath)
    return {
      quantProfile: quantId,
      verifiedSha256: pinMeta.digest,
      verifiedBytes: pinMeta.size,
    }
  }
  return { quantProfile: quantId }
}

async function runGuestFetchQuant(
  dir: string,
  quantId: string,
  localModelPath?: string,
): Promise<void> {
  const quantProfile = resolveQwen35QuantProfile(quantId)
  const verifiedPin = verifyWeightPinCoupling(
    await readFile(join(source, 'guest.pin'), 'utf8'),
  )
  const weightsReadyFile = process.env['AIAH_METAL_WEIGHTS_READY_FILE']
  const dirReady = (async () => {
    if (weightsReadyFile) {
      await waitForReadyFile(weightsReadyFile, 60_000, 5)
    }
    await mkdir(dir, { recursive: true, mode: 0o700 })
  })()
  const waitForDir = () => dirReady
  const modelOutPath = localModelPath
    ? resolve(localModelPath)
    : join(dir, 'model.gguf')
  const pullTask = pullGuest(dir, verifiedPin, waitForDir)
  const tasks: Array<Promise<unknown>> = [pullTask]
  let downloadTask: Promise<{
    readonly source: 'pin' | 'hf'
    readonly pinPath: string | null
  }> | null = null
  if (!localModelPath) {
    const rawWorkers = Number(process.env['AIAH_DOWNLOAD_WORKERS'] ?? 16)
    const workers =
      Number.isInteger(rawWorkers) && rawWorkers > 0 ? rawWorkers : 16
    downloadTask = downloadOrFetchQuantGguf(quantProfile, modelOutPath, {
      workers,
      range0ReadyFile: process.env['AIAH_METAL_RANGE0_READY_FILE'],
      beforeAllocate: waitForDir,
    })
    tasks.push(downloadTask)
  }
  const mtpTask =
    process.env.AIAH_METAL_DISABLE_DRAFT !== 'true' &&
    !shouldPullMtpFromOci(verifiedPin)
      ? stageMtp(dir, undefined, waitForDir)
      : null
  if (mtpTask !== null) {
    tasks.push(mtpTask)
  }
  const guestReadyFile = process.env['AIAH_METAL_GUEST_READY_FILE']
  if (guestReadyFile) {
    const readyDeps =
      mtpTask !== null ? [dirReady, pullTask, mtpTask] : [dirReady, pullTask]
    tasks.push(
      Promise.all(readyDeps).then(() =>
        writeQuantGuestReadyFiles(dir, quantProfile, guestReadyFile),
      ),
    )
  }
  for (const result of await Promise.allSettled(tasks)) {
    if (result.status === 'rejected') {
      throw result.reason
    }
  }
  const downloadResult = downloadTask !== null ? await downloadTask : null
  await stageFamilyGuest(
    dir,
    modelOutPath,
    'qwen35',
    undefined,
    buildQuantStageOptions(quantProfile.id, downloadResult),
  )
}

async function resolveSavedModelDescriptor(
  dir: string,
): Promise<{ readonly modelPath: string; readonly identity: string }> {
  let activeDigest = modelDigest
  try {
    const sha = (await readFile(join(dir, 'model.sha256'), 'utf8')).trim()
    if (/^[a-f0-9]{64}$/.test(sha)) {
      activeDigest = sha
    }
  } catch {
    // Fall back to pinned model.pin digest.
  }
  const descriptor = join(dir, `${activeDigest}.json`)
  return JSON.parse(await readFile(descriptor, 'utf8')) as {
    readonly modelPath: string
    readonly identity: string
  }
}

async function openModelFdForRun(
  modelPath: string,
  repackInPlace: boolean,
  repackCachePath: string | undefined,
): Promise<FileHandle> {
  if (repackInPlace && !repackCachePath) {
    try {
      return await open(modelPath, 'r+')
    } catch {
      return open(modelPath, 'r')
    }
  }
  return open(modelPath, 'r')
}

async function runGuestVm(
  dir: string,
  input: string,
  count: string,
  option: string | undefined,
  extra: readonly string[],
): Promise<void> {
  const env = parseGuestRunEnv()
  const tokensText = await resolveGuestTokensText(
    input,
    count,
    option,
    extra,
    env.context,
  )
  const { kvm, kvmBin } = detectHostKvm()
  const vcpus = kvm
    ? Math.min(env.requestedVcpus, availableParallelism(), 4)
    : 1
  const saved = await resolveSavedModelDescriptor(dir)
  const file = await openModelFdForRun(
    saved.modelPath,
    Boolean(env.kvmFeatures.repackInPlace),
    env.kvmFeatures.repackCachePath,
  )
  const tokenDir = await mkdtemp(join(tmpdir(), 'aiah-metal-'))
  try {
    const fileStat = await file.stat({ bigint: true })
    if (identity(fileStat) !== saved.identity) {
      throw new Error('The prepared model changed. Prepare the guest again.')
    }
    const actualModelBytes = Number(fileStat.size)
    const tokensFile = join(tokenDir, 'tokens.bin')
    await writeFile(tokensFile, Buffer.from(tokensText + '\0'), { mode: 0o600 })
    const cmdline =
      'tokens= count=' +
      count +
      ' ignore_eos=' +
      Number(option === '--ignore-eos') +
      ' context=' +
      env.context +
      ' sampler=' +
      Number(env.samplerPath !== undefined) +
      ' vcpus=' +
      vcpus +
      ' reuse=' +
      env.reuseTokens +
      ' save=' +
      env.saveTokens +
      (env.checkpointStride !== undefined
        ? ' stride=' + env.checkpointStride
        : '') +
      (process.env.AIAH_METAL_MOE_SELF_SPEC === '1' ||
      process.env.AIAH_METAL_MOE_SELF_SPEC?.toLowerCase() === 'true'
        ? ' moe_self_spec=1'
        : '')
    const useNativeKvm =
      kvm && kvmBin !== undefined && process.env.AIAH_METAL_VMM !== 'qemu'
    const vmArgs = useNativeKvm
      ? buildNativeKvmArgs(
          tokensFile,
          cmdline,
          vcpus,
          env.samplerPath,
          env.highRamPath,
          env.kvmFeatures,
          actualModelBytes,
        )
      : buildQemuVmArgs(
          tokensFile,
          cmdline,
          kvm,
          vcpus,
          env.samplerPath,
          env.highRamPath,
        )
    const vm = spawn(useNativeKvm ? kvmBin : 'qemu-system-x86_64', vmArgs, {
      cwd: dir,
      stdio: ['ignore', 'inherit', 'inherit', file.fd],
    })
    const forwardSignal = (signal: NodeJS.Signals) => vm.kill(signal)
    process.once('SIGINT', forwardSignal)
    process.once('SIGTERM', forwardSignal)
    try {
      const [code, signal] = await new Promise<
        [number | null, NodeJS.Signals | null]
      >((resolveExit, reject) => {
        vm.once('error', reject)
        vm.once('close', (exitCode, exitSignal) =>
          resolveExit([exitCode, exitSignal]),
        )
      })
      if (code !== 33) {
        throw new Error('Aiah metal guest failed: ' + (signal ?? code))
      }
    } finally {
      process.removeListener('SIGINT', forwardSignal)
      process.removeListener('SIGTERM', forwardSignal)
    }
  } finally {
    await file.close()
    await rm(tokenDir, { recursive: true, force: true })
  }
}

function parseFetchQuantArgs(args: readonly string[]): {
  readonly quant: string
  readonly modelPath?: string | undefined
} {
  let quant = process.env['AIAH_METAL_QUANT_PROFILE'] ?? ''
  let modelPath: string | undefined
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!
    if (arg === '--quant') {
      quant = args[++i] ?? ''
    } else if (arg === '--model') {
      modelPath = args[++i] ?? ''
    } else {
      throw new Error(`Unknown fetch-quant option: ${arg}`)
    }
  }
  if (!quant) {
    throw new Error('fetch-quant requires --quant q5_k_m|q4_k_m|q6_k')
  }
  return { quant, modelPath }
}

async function main(): Promise<void> {
  const [mode, directory, input, count = '1', option, ...extra] =
    process.argv.slice(2)
  if (
    !directory ||
    !['fetch', 'fetch-mtp', 'fetch-quant', 'prepare', 'run'].includes(
      mode ?? '',
    ) ||
    (mode === 'fetch' || mode === 'fetch-mtp'
      ? input !== undefined
      : mode !== 'fetch-quant' && !input)
  ) {
    throw new Error(
      'guest.mts fetch NEW_DIRECTORY | fetch-mtp OUTPUT_DIR | fetch-quant NEW_DIRECTORY --quant q5_k_m|q4_k_m [--model LOCAL.gguf] | prepare NEW_DIRECTORY PINNED.gguf | run DIRECTORY TOKEN_IDS|--tokens-stdin [OUTPUT_COUNT [--ignore-eos]]',
    )
  }
  const dir = resolve(directory)
  if (mode === 'fetch-mtp') {
    await runGuestFetchMtp(dir)
    return
  }
  if (mode === 'fetch-quant') {
    const parsed = parseFetchQuantArgs(process.argv.slice(4))
    await runGuestFetchQuant(dir, parsed.quant, parsed.modelPath)
    return
  }
  if (mode === 'fetch' || mode === 'prepare') {
    const verifiedPin = verifyWeightPinCoupling(
      await readFile(join(source, 'guest.pin'), 'utf8'),
    )
    const skipMtpDownload = shouldPullMtpFromOci(verifiedPin)
    await stageGuest(
      dir,
      input,
      (outDir, waitForDir) => pullGuest(outDir, verifiedPin, waitForDir),
      {
        skipMtpDownload,
        overlapProvisionWithMount: true,
      },
    )
    return
  }
  await runGuestVm(dir, input!, count, option, extra)
}

if (basename(SELF_FILE) === 'guest.mts' && isMainModule(import.meta.url)) {
  await runMain(() => main(), SCRIPT_META)
}
