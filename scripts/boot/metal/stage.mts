import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import type { BigIntStats } from 'node:fs'
import { constants, existsSync } from 'node:fs'
import {
  access,
  copyFile,
  mkdir,
  mkdtemp,
  open,
  readFile,
  realpath,
  rename,
  rm,
  writeFile,
} from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { promisify } from 'node:util'
import { fileURLToPath } from 'node:url'

import { download, readPin } from '../../smolmaxxing/download-model.mts'
import {
  applyQwen35MtpQuantProfile,
  applyQwen35QuantProfile,
  resolveModelFamilyProfile,
  resolveQwen35MtpQuantProfile,
  resolveQwen35QuantPinFilename,
  resolveQwen35QuantProfile,
  type ModelFamilyId,
  type Qwen35MtpQuantProfile,
} from './serve/model-profile.mts'

export function guestPinFileForFamily(family: ModelFamilyId): string {
  return family === 'qwen35' ? 'guest.pin' : `guest-${family}.pin`
}

export interface QuantPinMetadata {
  readonly repo: string
  readonly revision: string
  readonly filename: string
  readonly digest: string
  readonly size: number
  readonly rangeSize: number
  readonly workers: number
  readonly rangeCount: number
}

/**
 * Resolves the verified range-pin path for a Qwen3.5 quant profile
 * (`model.pin`, `model.q5_k_m.pin`, or `model.q4_k_m.pin`) if that pin file
 * exists on disk; returns `null` when an opt-in profile has not yet been
 * pinned locally (allowing `guest.mts fetch-quant` to fall back to HF API
 * resolution).
 */
export function resolveQwen35QuantPinPath(
  quant?: string | null,
  smolmaxxingDir?: string,
): string | null {
  const pinFilename = resolveQwen35QuantPinFilename(quant)
  const pinPath =
    smolmaxxingDir !== undefined
      ? join(smolmaxxingDir, pinFilename)
      : fileURLToPath(
          new URL(`../../smolmaxxing/${pinFilename}`, METAL_DIR_URL),
        )
  return existsSync(pinPath) ? pinPath : null
}

/**
 * Reads and validates a range-verified model pin file (`model.pin`,
 * `model.q5_k_m.pin`, or `model.q4_k_m.pin`) via `download-model.mts`.
 */
export function readQuantPinMetadata(pinPath: string): QuantPinMetadata {
  const parsed = readPin(pinPath)
  const firstRange = parsed.bounds[0]
  return {
    repo: parsed.model.repo,
    revision: parsed.model.revision,
    filename: parsed.model.filename,
    digest: parsed.model.digest,
    size: parsed.model.size,
    rangeSize:
      firstRange !== undefined
        ? firstRange[1] - firstRange[0]
        : parsed.model.size,
    workers: parsed.workers,
    rangeCount: parsed.digests.length,
  }
}

const execute = promisify(execFile)
export const activeMtpQuant: Qwen35MtpQuantProfile =
  resolveQwen35MtpQuantProfile(process.env['AIAH_METAL_MTP_QUANT'])
export const activeProfile = applyQwen35MtpQuantProfile(
  resolveModelFamilyProfile(process.env['AIAH_METAL_MODEL_FAMILY']),
  process.env['AIAH_METAL_MTP_QUANT'],
)
export const context = activeProfile.context
export const maxContext = activeProfile.context
export const lowRamBytes = 64 * 1024 ** 2
export const lowRamLimit = 2048 * 1024 ** 2
export const cacheMapBytes = lowRamLimit - lowRamBytes
export const tokenBase = 62 * 1024 ** 2
export const samplerLogitsBase = 56 * 1024 ** 2
export const samplerSyncBase = 57 * 1024 ** 2
export const vocab = activeProfile.vocabSize
export const modelBase = 4 * 1024 * 1024 * 1024
export const modelMaxBytes = activeProfile.modelWindowBytes
export const draftModelBase = activeProfile.draftModelBase
export const draftCacheBase = activeProfile.draftCacheBase
export const mtpMagic = 0x31_50_54_4d // "MTP1"
export const mtpVersion = 1
export const mtpHeaderBytes = 4096
export const mtpQuantId = activeMtpQuant.id
export const mtpPackFlag = activeMtpQuant.packFlag
export const mtpWeightType = activeProfile.mtp?.weightType ?? 14 // GGML_TYPE_Q6_K
export const mtpQ6kMask = activeProfile.mtp?.q6kMask ?? 0 // uniform Q6_K default; 0x1f for --q4k-ffn
export const mtpExpectedBytes = activeProfile.mtp?.expectedBinBytes ?? 0

export interface MtpShardSpec {
  filename: string
  start: number
  end: number
  bytes: number
  sha256: string
}

export interface MtpPinSpec {
  repo: string
  commit: string
  shards: readonly [MtpShardSpec, MtpShardSpec]
}

export function parseMtpPin(raw: string): MtpPinSpec {
  const lines = raw
    .split('\n')
    .map(l => l.trim())
    .filter(Boolean)
  if (lines.length !== 4) {
    throw new Error('Invalid mtp.pin: expected repo, commit, and 2 shard lines')
  }
  const repo = lines[0]!
  const commit = lines[1]!
  if (!/^[\w.-]+\/[\w.-]+$/.test(repo) || !/^[0-9a-f]{40}$/.test(commit)) {
    throw new Error('Invalid mtp.pin repo or commit')
  }
  const parseShard = (line: string): MtpShardSpec => {
    const parts = line.split(/\s+/)
    if (parts.length !== 5) {
      throw new Error(`Invalid mtp.pin shard entry: ${line}`)
    }
    const [filename, startStr, endStr, bytesStr, sha256] = parts
    const start = Number(startStr)
    const end = Number(endStr)
    const bytes = Number(bytesStr)
    if (
      !filename ||
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      !Number.isSafeInteger(bytes) ||
      start < 0 ||
      end < start ||
      end - start + 1 !== bytes ||
      !/^[0-9a-f]{64}$/.test(sha256!)
    ) {
      throw new Error(`Invalid mtp.pin shard bounds or digest: ${line}`)
    }
    return { filename, start, end, bytes, sha256: sha256! }
  }
  return {
    repo,
    commit,
    shards: [parseShard(lines[2]!), parseShard(lines[3]!)],
  }
}

const METAL_DIR_URL = existsSync(
  fileURLToPath(new URL('./guest.pin', import.meta.url)),
)
  ? new URL('.', import.meta.url)
  : new URL('../scripts/boot/metal/', import.meta.url)

const pin = (
  await readFile(new URL('../../smolmaxxing/model.pin', METAL_DIR_URL), 'utf8')
).split('\n')
export const modelBytes = Number(pin[4])

const mtpPinUrl = new URL('../../smolmaxxing/mtp.pin', METAL_DIR_URL)
let mtpPin: MtpPinSpec | undefined
let mtpPinSha256 = ''
try {
  const mtpPinRaw = await readFile(mtpPinUrl)
  mtpPinSha256 = createHash('sha256').update(mtpPinRaw).digest('hex')
  mtpPin = parseMtpPin(mtpPinRaw.toString('utf8'))
} catch {
  mtpPin = undefined
  mtpPinSha256 = ''
}
export { mtpPinSha256 }
export const mtpBytes =
  activeProfile.mtp !== null && mtpPin ? mtpExpectedBytes : 0
export const draftBytes = mtpBytes
export const draftDigest = ''

// A PC NUMA memory range ends on an 8 MiB boundary. Only its tail needs a copy.
const alignment = 8 * 1024 ** 2
export const mappedBytes = Math.floor(modelBytes / alignment) * alignment
export const tailRamBytes = modelBytes === mappedBytes ? 0 : alignment
export const ramSize = lowRamLimit + mappedBytes + tailRamBytes
export function identity(stat: BigIntStats) {
  return [stat.dev, stat.ino, stat.size, stat.mtimeNs, stat.ctimeNs].join(',')
}
export const modelDigest = pin[3]

export class PinCouplingError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'PinCouplingError'
  }
}

export interface ParsedGuestPin {
  image: string
  kernel: string
  model: string
  tokenizer: string
  mtpSha256?: string
  mtpPinSha256?: string
}

export interface VerifyWeightPinCouplingOptions {
  expectedModelDigest?: string
  expectedMtpPinSha256?: string
}

const SHA256_RE = /^[a-f0-9]{64}$/
const GHCR_PIN_RE = /^ghcr\.io\/[\w./-]+@sha256:[a-f0-9]{64}$/

function parseGuestPinFields(pinLine: string): ParsedGuestPin {
  const parts = pinLine.trim().split(/\s+/).filter(Boolean)
  if (parts.length !== 4 && parts.length !== 6) {
    throw new PinCouplingError(
      `Invalid scripts/boot/metal/guest.pin: expected 4 or 6 whitespace-separated fields, got ${parts.length}`,
    )
  }
  const [image, kernel, model, tokenizer, mtpSha256, guestMtpPinSha256] = parts
  const digests = parts.slice(1)
  if (!GHCR_PIN_RE.test(image!) || !digests.every(d => SHA256_RE.test(d))) {
    throw new PinCouplingError(
      'Invalid scripts/boot/metal/guest.pin field format',
    )
  }
  return {
    image: image!,
    kernel: kernel!,
    model: model!,
    tokenizer: tokenizer!,
    ...(parts.length === 6
      ? { mtpSha256: mtpSha256!, mtpPinSha256: guestMtpPinSha256! }
      : {}),
  }
}

export function verifyWeightPinCoupling(
  pinLine: string,
  opts: VerifyWeightPinCouplingOptions = {},
): ParsedGuestPin {
  const parsed = parseGuestPinFields(pinLine)
  const expectedModel = opts.expectedModelDigest ?? modelDigest
  if (parsed.model !== expectedModel) {
    throw new PinCouplingError(
      `scripts/smolmaxxing/model.pin changed (got ${expectedModel ?? '<missing>'}, guest.pin expects ${parsed.model}) — run publish-metal and update scripts/boot/metal/guest.pin`,
    )
  }
  if (parsed.mtpPinSha256 !== undefined) {
    const expectedMtpPin = opts.expectedMtpPinSha256 ?? mtpPinSha256
    if (!expectedMtpPin || parsed.mtpPinSha256 !== expectedMtpPin) {
      throw new PinCouplingError(
        `scripts/smolmaxxing/mtp.pin changed (got ${expectedMtpPin || '<missing>'}, guest.pin expects ${parsed.mtpPinSha256}) — run publish-metal and update scripts/boot/metal/guest.pin before using GHCR Layer 2 mtp.bin`,
      )
    }
  }
  return parsed
}

export async function waitForReadyFile(
  path: string,
  timeoutMs = 60_000,
  pollMs = 25,
) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      await access(path)
      return
    } catch {
      await new Promise(resolve => setTimeout(resolve, pollMs))
    }
  }
}

export interface ExpectedMtpHeader {
  readonly weightType: number
  readonly q6kMask: number
  readonly expectedBinBytes: number
}

export async function hasValidMtpBin(
  mtpPath: string,
  expected: ExpectedMtpHeader = {
    weightType: mtpWeightType,
    q6kMask: mtpQ6kMask,
    expectedBinBytes: mtpExpectedBytes,
  },
): Promise<boolean> {
  if (expected.expectedBinBytes <= 0) {
    return false
  }
  try {
    const fh = await open(mtpPath, 'r')
    try {
      const st = await fh.stat({ bigint: true })
      if (!st.isFile() || st.size !== BigInt(expected.expectedBinBytes)) {
        return false
      }
      const hdr = Buffer.allocUnsafe(48)
      const { bytesRead } = await fh.read(hdr, 0, hdr.length, 0)
      if (bytesRead !== hdr.length) {
        return false
      }
      const magic = hdr.readUInt32LE(0)
      const version = hdr.readUInt32LE(4)
      const weightType = hdr.readUInt32LE(32)
      const q6kMask = hdr.readUInt32LE(36)
      const totalBytes = hdr.readBigUInt64LE(40)
      return (
        magic === mtpMagic &&
        version === mtpVersion &&
        weightType === expected.weightType &&
        q6kMask === expected.q6kMask &&
        totalBytes === st.size
      )
    } finally {
      await fh.close()
    }
  } catch {
    return false
  }
}

const MTP_CHUNK_BYTES = 32 * 1024 * 1024
const MTP_FETCH_CONCURRENCY = 8
const MTP_MAX_ATTEMPTS = 3
const RETRYABLE_HTTP = new Set([408, 425, 429])

async function resolveShardUrl(url: string): Promise<string> {
  try {
    const res = await fetch(url, {
      method: 'HEAD',
      redirect: 'follow',
      signal: AbortSignal.timeout(20_000),
    })
    if (res.ok && res.url && /^https?:\/\//.test(res.url)) {
      return res.url
    }
  } catch {
    // Fall back to original URL on HEAD errors.
  }
  return url
}

type MtpChunkAttemptResult =
  | { kind: 'ok'; buf: Buffer }
  | { kind: 'fallback' }
  | { kind: 'retry'; error: Error }

async function tryFetchMtpRange(
  url: string,
  absStart: number,
  absEnd: number,
  expectedLen: number,
  expectedPrefix: string,
  canFallback: boolean,
): Promise<MtpChunkAttemptResult> {
  const res = await fetch(url, {
    headers: {
      Range: `bytes=${absStart}-${absEnd}`,
      Connection: 'keep-alive',
    },
    signal: AbortSignal.timeout(30_000),
  })
  if ((res.status === 400 || res.status === 403) && canFallback) {
    await res.body?.cancel()
    return { kind: 'fallback' }
  }
  if (res.status !== 206) {
    await res.body?.cancel()
    const retryable =
      RETRYABLE_HTTP.has(res.status) || (res.status >= 500 && res.status < 600)
    const error = new Error(`MTP range fetch HTTP ${res.status}`)
    if (!retryable) {
      throw error
    }
    return { kind: 'retry', error }
  }
  const contentRange = res.headers.get('content-range') ?? ''
  if (!contentRange.startsWith(expectedPrefix)) {
    await res.body?.cancel()
    throw new Error(
      `Unexpected MTP Content-Range: ${contentRange} (expected ${expectedPrefix}*)`,
    )
  }
  const buf = Buffer.from(await res.arrayBuffer())
  if (buf.length !== expectedLen) {
    return {
      kind: 'retry',
      error: new Error(
        `Short MTP range read: got ${buf.length}, expected ${expectedLen}`,
      ),
    }
  }
  return { kind: 'ok', buf }
}

function isFatalMtpFetchError(error: unknown): boolean {
  return (
    error instanceof Error &&
    (error.message.startsWith('MTP range fetch HTTP ') ||
      error.message.startsWith('Unexpected MTP Content-Range:'))
  )
}

async function fetchMtpChunk(
  originUrl: string,
  directUrl: string,
  absStart: number,
  absEnd: number,
): Promise<Buffer> {
  const expectedLen = absEnd - absStart + 1
  const expectedPrefix = `bytes ${absStart}-${absEnd}/`
  let activeUrl = directUrl
  let lastError: unknown
  for (let attempt = 0; attempt < MTP_MAX_ATTEMPTS; attempt++) {
    try {
      const result = await tryFetchMtpRange(
        activeUrl,
        absStart,
        absEnd,
        expectedLen,
        expectedPrefix,
        activeUrl !== originUrl,
      )
      if (result.kind === 'ok') {
        return result.buf
      }
      if (result.kind === 'fallback') {
        // Signed redirect URL may be method-scoped or expired; retry via origin.
        activeUrl = originUrl
        continue
      }
      lastError = result.error
    } catch (error) {
      if (isFatalMtpFetchError(error)) {
        throw error
      }
      lastError = error
    }
    if (attempt + 1 < MTP_MAX_ATTEMPTS) {
      await new Promise(r => setTimeout(r, 500 * 2 ** attempt))
    }
  }
  throw lastError instanceof Error
    ? lastError
    : new Error('MTP range fetch failed')
}

async function sha256File(filePath: string): Promise<string> {
  const hash = createHash('sha256')
  const fh = await open(filePath, 'r')
  try {
    for await (const chunk of fh.createReadStream({
      autoClose: false,
      highWaterMark: 4 * 1024 * 1024,
    })) {
      hash.update(chunk as Buffer)
    }
  } finally {
    await fh.close()
  }
  return hash.digest('hex')
}

async function isExecutable(filePath: string): Promise<boolean> {
  try {
    await access(filePath, constants.X_OK)
    return true
  } catch {
    return false
  }
}

async function resolveMtpPackBin(): Promise<{
  bin: string
  cleanupDir?: string
}> {
  const readyFile = process.env.AIAH_METAL_MTP_PACK_READY_FILE
  if (readyFile) {
    await waitForReadyFile(readyFile)
  }
  const explicit = process.env.AIAH_METAL_MTP_PACK_BIN
  if (explicit && (await isExecutable(explicit))) {
    return { bin: explicit }
  }
  const kvmBin = process.env.AIAH_METAL_KVM_BIN
  if (kvmBin) {
    const sibling = join(dirname(kvmBin), 'aiah-mtp-pack')
    if (await isExecutable(sibling)) {
      return { bin: sibling }
    }
  }
  // Compile on the fly into os.tmpdir() (outside noexec tmpfs) as a fallback.
  const srcPath = fileURLToPath(new URL('./build/mtp-pack.c', METAL_DIR_URL))
  const buildDir = await mkdtemp(join(tmpdir(), 'aiah-mtp-pack-'))
  const binPath = join(buildDir, 'aiah-mtp-pack')
  try {
    let compiler = 'cc'
    try {
      await execute('gcc', ['--version'])
      compiler = 'gcc'
    } catch {
      compiler = 'cc'
    }
    await execute(compiler, [
      '-O3',
      '-fno-math-errno',
      '-fno-trapping-math',
      '-Wall',
      '-Wextra',
      '-Werror',
      '-pthread',
      srcPath,
      '-o',
      binPath,
      '-lm',
    ])
    return { bin: binPath, cleanupDir: buildDir }
  } catch (error) {
    await rm(buildDir, { recursive: true, force: true })
    throw error
  }
}

export async function stageMtp(
  dir: string,
  spec: MtpPinSpec = mtpPin!,
  beforeWrite?: () => Promise<void>,
  mtpQuant: Qwen35MtpQuantProfile = activeMtpQuant,
): Promise<void> {
  const mtpPath = join(dir, 'mtp.bin')
  const startedMs = Date.now()
  const shardPaths = [
    join(dir, '.mtp-shard-1.bin'),
    join(dir, '.mtp-shard-2.bin'),
  ] as const
  const mtpTmpPath = join(dir, '.mtp.bin.tmp')
  const originUrls = spec.shards.map(
    s =>
      `https://huggingface.co/${spec.repo}/resolve/${spec.commit}/${s.filename}`,
  )
  const [directUrls] = await Promise.all([
    Promise.all(originUrls.map(resolveShardUrl)),
    beforeWrite?.() ?? Promise.resolve(),
  ])
  if (await hasValidMtpBin(mtpPath, mtpQuant)) {
    return
  }

  interface ChunkJob {
    shardIdx: 0 | 1
    absStart: number
    absEnd: number
    localOffset: number
  }
  const jobs: ChunkJob[] = []
  for (let si = 0; si < 2; si++) {
    const shard = spec.shards[si as 0 | 1]
    for (let off = 0; off < shard.bytes; off += MTP_CHUNK_BYTES) {
      const len = Math.min(MTP_CHUNK_BYTES, shard.bytes - off)
      jobs.push({
        shardIdx: si as 0 | 1,
        absStart: shard.start + off,
        absEnd: shard.start + off + len - 1,
        localOffset: off,
      })
    }
  }

  let cleanupDir: string | undefined
  try {
    const fhs = await Promise.all([
      open(shardPaths[0], 'w+', 0o600),
      open(shardPaths[1], 'w+', 0o600),
    ])
    try {
      await Promise.all([
        fhs[0].truncate(spec.shards[0].bytes),
        fhs[1].truncate(spec.shards[1].bytes),
      ])
      let nextJob = 0
      const workerCount = Math.min(MTP_FETCH_CONCURRENCY, jobs.length)
      const workers = Array.from({ length: workerCount }, async () => {
        for (;;) {
          const idx = nextJob++
          if (idx >= jobs.length) {
            return
          }
          const job = jobs[idx]!
          const buf = await fetchMtpChunk(
            originUrls[job.shardIdx]!,
            directUrls[job.shardIdx]!,
            job.absStart,
            job.absEnd,
          )
          let written = 0
          while (written < buf.length) {
            const { bytesWritten } = await fhs[job.shardIdx].write(
              buf,
              written,
              buf.length - written,
              job.localOffset + written,
            )
            if (bytesWritten <= 0) {
              throw new Error('Short write staging MTP shard slice')
            }
            written += bytesWritten
          }
        }
      })
      await Promise.all(workers)
    } finally {
      await Promise.all(fhs.map(fh => fh.close()))
    }

    const downloadMs = Date.now() - startedMs
    const digests = await Promise.all([
      sha256File(shardPaths[0]),
      sha256File(shardPaths[1]),
    ])
    for (let si = 0; si < 2; si++) {
      if (digests[si] !== spec.shards[si as 0 | 1].sha256) {
        throw new Error(
          `MTP shard ${si + 1} SHA-256 mismatch: got ${digests[si]}, expected ${spec.shards[si as 0 | 1].sha256}`,
        )
      }
    }

    const packStartMs = Date.now()
    const resolved = await resolveMtpPackBin()
    cleanupDir = resolved.cleanupDir
    await execute(resolved.bin, [
      mtpQuant.packFlag,
      shardPaths[0],
      shardPaths[1],
      mtpTmpPath,
    ])
    await rename(mtpTmpPath, mtpPath)
    if (!(await hasValidMtpBin(mtpPath, mtpQuant))) {
      throw new Error('Packed mtp.bin failed header/size verification')
    }
    const packMs = Date.now() - packStartMs
    console.log(
      `MTP draft staged: quant=${mtpQuant.id} bytes=${mtpQuant.expectedBinBytes} chunks=${jobs.length} download_ms=${downloadMs} pack_ms=${packMs}`,
    )
  } finally {
    await Promise.all([
      rm(shardPaths[0], { force: true }),
      rm(shardPaths[1], { force: true }),
      rm(mtpTmpPath, { force: true }),
      ...(cleanupDir ? [rm(cleanupDir, { recursive: true, force: true })] : []),
    ])
  }
}

export interface StageGuestOptions {
  skipMtpDownload?: boolean
  overlapProvisionWithMount?: boolean
}

function isMtpEnabled(options?: StageGuestOptions): boolean {
  if (options?.skipMtpDownload || activeProfile.mtp === null || !mtpPin) {
    return false
  }
  return process.env.AIAH_METAL_DISABLE_DRAFT !== 'true'
}

async function waitForWeightsMount(): Promise<void> {
  const weightsReadyFile = process.env['AIAH_METAL_WEIGHTS_READY_FILE']
  if (weightsReadyFile) {
    await waitForReadyFile(weightsReadyFile, 60_000, 5)
  }
}

export function assertModelSizeWithinWindow(
  bytes = modelBytes,
  maxBytes = modelMaxBytes,
  displayName = activeProfile.displayName,
): void {
  if (bytes > maxBytes) {
    throw new Error(
      `Pinned model size (${bytes} bytes) exceeds ${displayName} guest window (${maxBytes} bytes)`,
    )
  }
}

async function tryUsePrepackedMtp(
  dir: string,
  beforeWrite?: () => Promise<void>,
): Promise<boolean> {
  const prepackedPath = process.env['AIAH_METAL_PREPACKED_MTP_BIN']
  if (!prepackedPath) {
    return false
  }
  const readyFile = process.env['AIAH_METAL_PREPACKED_MTP_READY_FILE']
  if (readyFile) {
    await waitForReadyFile(readyFile)
  }
  try {
    const parsedPin = verifyWeightPinCoupling(
      await readFile(new URL('./guest.pin', METAL_DIR_URL), 'utf8'),
    )
    if (!parsedPin.mtpSha256 || !parsedPin.mtpPinSha256) {
      return false
    }
    if (!(await hasValidMtpBin(prepackedPath))) {
      return false
    }
    if ((await sha256File(prepackedPath)) !== parsedPin.mtpSha256) {
      return false
    }
    await beforeWrite?.()
    const targetPath = join(dir, 'mtp.bin')
    try {
      await rename(prepackedPath, targetPath)
    } catch (error: unknown) {
      if ((error as NodeJS.ErrnoException | undefined)?.code !== 'EXDEV') {
        throw error
      }
      await copyFile(prepackedPath, targetPath)
      await rm(prepackedPath, { force: true })
    }
    return true
  } catch {
    return false
  }
}

function resolveStageDownloadWorkers(): number | undefined {
  const rawWorkers = process.env.AIAH_DOWNLOAD_WORKERS
  if (rawWorkers === undefined || rawWorkers === '') {
    return 16
  }
  return rawWorkers === 'pin' ? undefined : Number(rawWorkers)
}

async function writeFileAtomic(
  targetPath: string,
  content: string,
  mode: number,
): Promise<void> {
  const tmpPath = `${targetPath}.tmp.${process.pid}.${Math.random().toString(36).slice(2)}`
  await writeFile(tmpPath, content, { mode })
  await rename(tmpPath, targetPath)
}

async function touchReadyFileAtomic(readyPath: string): Promise<void> {
  await mkdir(dirname(readyPath), { recursive: true })
  await writeFileAtomic(readyPath, '1\n', 0o600)
}

function scheduleGuestReadySignal(
  deps: ReadonlyArray<Promise<unknown>>,
  guestReadyFile: string | undefined,
): Promise<unknown> | null {
  if (!guestReadyFile) {
    return null
  }
  return Promise.all(deps).then(() => touchReadyFileAtomic(guestReadyFile))
}

function scheduleStageMtpTask(
  dir: string,
  needMtp: boolean,
  waitForDir: () => Promise<void>,
): Promise<unknown> | null {
  if (!needMtp || !mtpPin) {
    return null
  }
  return tryUsePrepackedMtp(dir, waitForDir).then(reused => {
    if (!reused) {
      return stageMtp(dir, mtpPin, waitForDir)
    }
  })
}

export async function stageGuest(
  dir: string,
  input: string | undefined,
  provision: (dir: string, waitForDir?: () => Promise<void>) => Promise<void>,
  options?: StageGuestOptions,
) {
  // The guest graph specializes pinned model shapes and quantizations when a digest is pinned.
  if (
    activeProfile.pinnedModelDigest !== null &&
    modelDigest !== activeProfile.pinnedModelDigest
  ) {
    throw new Error(
      `Revalidate the bare-metal ${activeProfile.displayName} graph against the new model`,
    )
  }
  assertModelSizeWithinWindow()
  let dirCreated = false
  const dirReadyPromise = waitForWeightsMount().then(async () => {
    await mkdir(dir, { mode: 0o700 })
    dirCreated = true
  })
  dirReadyPromise.catch(() => undefined)
  const waitForDir = () => dirReadyPromise

  try {
    const modelPathPromise = input
      ? realpath(input)
      : Promise.resolve(join(dir, 'model.gguf'))
    const readyFile = process.env.AIAH_METAL_PROVISION_READY_FILE
    const runProvision = async () => {
      if (readyFile) {
        await waitForReadyFile(readyFile)
      }
      if (options?.overlapProvisionWithMount) {
        await provision(dir, waitForDir)
      } else {
        await waitForDir()
        await provision(dir)
      }
    }
    const pinPath = fileURLToPath(
      new URL('../../smolmaxxing/model.pin', METAL_DIR_URL),
    )
    const provisionTask = runProvision()
    const tasks: Array<Promise<unknown>> = [dirReadyPromise, provisionTask]
    const needPrimary = !input
    const needMtp = isMtpEnabled(options)
    const workers = resolveStageDownloadWorkers()
    const range0Ready = process.env.AIAH_METAL_RANGE0_READY_FILE
    const progressFile = process.env.AIAH_METAL_STREAM_PROGRESS_FILE
    const guestReadyFile = process.env.AIAH_METAL_GUEST_READY_FILE
    if (needPrimary) {
      tasks.push(
        download(pinPath, join(dir, 'model.gguf'), {
          groupRanges: 2,
          beforeAllocate: waitForDir,
          ...(workers !== undefined ? { workers } : {}),
          ...(range0Ready ? { range0Ready } : {}),
          ...(progressFile ? { progressFile } : {}),
        }),
      )
    }
    const mtpTask = scheduleStageMtpTask(dir, needMtp, waitForDir)
    if (mtpTask !== null) {
      tasks.push(mtpTask)
    }
    const readyDeps =
      mtpTask !== null
        ? [dirReadyPromise, provisionTask, mtpTask]
        : [dirReadyPromise, provisionTask]
    const guestReadyTask = scheduleGuestReadySignal(readyDeps, guestReadyFile)
    if (guestReadyTask !== null) {
      tasks.push(guestReadyTask)
    }
    const modelPath = await modelPathPromise
    for (const result of await Promise.allSettled(tasks)) {
      if (result.status === 'rejected') {
        throw result.reason
      }
    }
    await bindModel(dir, modelPath, Boolean(input))
  } catch (error) {
    if (dirCreated) {
      await rm(dir, { recursive: true, force: true })
    }
    throw error
  }
}

function shouldWriteTail(): boolean {
  return (
    process.env['AIAH_METAL_VMM'] === 'qemu' ||
    process.env['AIAH_METAL_SKIP_TAIL'] === 'false'
  )
}

async function readModelTailAndHash(
  file: Awaited<ReturnType<typeof open>>,
  verifyFile: boolean,
  needTail: boolean,
): Promise<{ readonly digest: string | undefined; readonly tail: Buffer[] }> {
  const hash = verifyFile ? createHash('sha256') : undefined
  const tail: Buffer[] = []
  if (hash !== undefined || needTail) {
    let offset = hash ? 0 : mappedBytes
    for await (const chunk of file.createReadStream({
      autoClose: false,
      start: offset,
      highWaterMark: 1024 ** 2,
    })) {
      hash?.update(chunk)
      if (needTail && offset + chunk.length > mappedBytes) {
        tail.push(chunk.subarray(Math.max(0, mappedBytes - offset)))
      }
      offset += chunk.length
    }
  }
  return { digest: hash?.digest('hex'), tail }
}

async function bindModel(dir: string, modelPath: string, verifyFile: boolean) {
  const file = await open(modelPath, 'r')
  try {
    const before = await file.stat({ bigint: true })
    if (before.size !== BigInt(modelBytes)) {
      throw new Error('Pinned model size differs')
    }
    const needTail = shouldWriteTail()
    // Fresh downloads already verified every pinned range before returning.
    const { digest, tail } = await readModelTailAndHash(
      file,
      verifyFile,
      needTail,
    )
    if (
      (digest !== undefined && digest !== pin[3]) ||
      identity(await file.stat({ bigint: true })) !== identity(before)
    ) {
      throw new Error('Pinned model verification failed')
    }
    if (needTail && tail.length) {
      await writeFile(join(dir, 'tail.bin'), Buffer.concat(tail), {
        mode: 0o600,
      })
    }
    await writeFile(
      join(dir, modelDigest + '.json'),
      JSON.stringify({ modelPath, identity: identity(before) }),
      { mode: 0o600 },
    )
  } finally {
    await file.close()
  }
}

export interface StagedFamilyGuest {
  readonly dir: string
  readonly family: ModelFamilyId
  readonly modelPath: string
  readonly modelSha256: string
  readonly modelBytes: number
  readonly prefixCacheAbi: string
  readonly quantProfile?: string | undefined
}

export interface StageFamilyGuestOptions {
  readonly quantProfile?: string | null | undefined
  readonly verifiedSha256?: string | undefined
  readonly verifiedBytes?: number | undefined
}

async function resolveFamilyModelSha256(
  file: Awaited<ReturnType<typeof open>>,
  actualBytes: number,
  options?: StageFamilyGuestOptions,
): Promise<string> {
  if (
    options?.verifiedSha256 !== undefined &&
    /^[a-f0-9]{64}$/.test(options.verifiedSha256) &&
    (options.verifiedBytes === undefined ||
      actualBytes === options.verifiedBytes)
  ) {
    return options.verifiedSha256
  }
  const hash = createHash('sha256')
  for await (const chunk of file.createReadStream({
    autoClose: false,
    start: 0,
    highWaterMark: 1024 ** 2,
  })) {
    hash.update(chunk)
  }
  return hash.digest('hex')
}

/**
 * Stages a persistent bare-metal guest directory for any supported model family
 * (`qwen35`, `gemma4`, or `moe`) against a local verified GGUF file without
 * hardcoding Qwen3.5's `model.pin` size or digest. Writes `model.sha256`,
 * `<modelSha256>.json`, and `model-family.json` so `serve.mts` boots with full
 * prefix cache and deterministic `X-Aiah-Proof` receipts.
 */
export async function stageFamilyGuest(
  dir: string,
  modelPathInput: string,
  family: ModelFamilyId,
  provision?: (dir: string, family: ModelFamilyId) => Promise<void>,
  options?: StageFamilyGuestOptions,
): Promise<StagedFamilyGuest> {
  const baseProfile = resolveModelFamilyProfile(family)
  const rawQuant =
    options?.quantProfile ?? process.env['AIAH_METAL_QUANT_PROFILE']
  const profile = applyQwen35QuantProfile(baseProfile, rawQuant)
  const quantProfile =
    profile.id === 'qwen35' ? resolveQwen35QuantProfile(rawQuant).id : undefined
  const resolvedModelPath = await realpath(modelPathInput)
  const file = await open(resolvedModelPath, 'r')
  try {
    const before = await file.stat({ bigint: true })
    const actualBytes = Number(before.size)
    assertModelSizeWithinWindow(
      actualBytes,
      profile.modelWindowBytes,
      profile.displayName,
    )
    const modelSha256 = await resolveFamilyModelSha256(
      file,
      actualBytes,
      options,
    )
    if (identity(await file.stat({ bigint: true })) !== identity(before)) {
      throw new Error('Model file changed during staging')
    }
    await mkdir(dir, { recursive: true, mode: 0o700 })
    if (provision !== undefined) {
      await provision(dir, profile.id)
    }
    await Promise.all([
      writeFileAtomic(join(dir, 'model.sha256'), `${modelSha256}\n`, 0o644),
      writeFileAtomic(
        join(dir, `${modelSha256}.json`),
        JSON.stringify({
          modelPath: resolvedModelPath,
          identity: identity(before),
          family: profile.id,
          modelBytes: actualBytes,
          ...(quantProfile !== undefined ? { quantProfile } : {}),
        }),
        0o600,
      ),
      writeFileAtomic(
        join(dir, 'model-family.json'),
        JSON.stringify({
          family: profile.id,
          displayName: profile.displayName,
          prefixCacheAbi: profile.prefixCacheAbi,
          modelSha256,
          modelBytes: actualBytes,
          ...(quantProfile !== undefined ? { quantProfile } : {}),
        }),
        0o644,
      ),
    ])
    return {
      dir,
      family: profile.id,
      modelPath: resolvedModelPath,
      modelSha256,
      modelBytes: actualBytes,
      prefixCacheAbi: profile.prefixCacheAbi,
      ...(quantProfile !== undefined ? { quantProfile } : {}),
    }
  } finally {
    await file.close()
  }
}
