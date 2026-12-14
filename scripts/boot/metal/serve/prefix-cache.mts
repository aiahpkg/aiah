import { randomBytes } from 'node:crypto'
import {
  closeSync,
  fchmodSync,
  fstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  read as fsRead,
  readFileSync,
  readSync,
  renameSync,
  statSync,
  unlinkSync,
  writeSync,
} from 'node:fs'
import {
  mkdir,
  open as fsOpen,
  readdir,
  rename,
  unlink,
} from 'node:fs/promises'
import type { FileHandle } from 'node:fs/promises'
import { join } from 'node:path'

import {
  cacheCapacity,
  mtpRamSlotSlices,
  mtpSlot0Slices,
  PAGE_BYTES,
  PERSISTENT_RAM_SLOT_LIMIT,
  preadExactSync,
  profileRamSlotStorageOffset,
  profileTotalCacheBytes,
  pwriteAllSync,
  QWEN35_PROFILE,
  tokenLcp,
  tokensEqualPrefix,
  validateMtpBinFile,
} from './constants.mts'
import type { ModelFamilyProfile } from './constants.mts'
import { AdapterError, PrefixCacheMachine, PrefixCacheState } from './state.mts'
import type {
  ModelIdentity,
  PendingPrefix,
  PrefixCacheEntry,
} from './state.mts'

const STREAM_CHUNK_BYTES = 4 * 1024 * 1024
const SHUFFLE_BLOCK_BYTES = 65_536
const FIRST_PERSIST_MIN_TOKENS = 64

export type ShuffleStride = 0 | 2 | 4
export type PrefixCacheEncoding = 'shuffle-v1'
export type ByteRange = readonly [
  offset: number,
  length: number,
  shuffle?: ShuffleStride,
]

export type StatModelIdentity = readonly [
  dev: bigint,
  ino: bigint,
  size: bigint,
  mtimeNs: bigint,
  ctimeNs: bigint,
]

export interface CacheSliceSpec {
  readonly size: number
  readonly segments: readonly ByteRange[]
}

export interface WarmGuestSyncBridge {
  isWarmAlive(): boolean
  syncFileIn(
    filePath: string,
    slices: readonly ByteRange[],
    checkpoint?: number,
  ): Promise<boolean> | boolean
  syncFileOut?(
    filePath: string,
    slices: readonly ByteRange[],
  ): Promise<boolean> | boolean
  syncInBatch(slices: readonly ByteRange[]): Promise<boolean> | boolean
  syncOutBatch(slices: readonly ByteRange[]): Promise<boolean> | boolean
  syncDraftInSlices(
    filePath: string,
    slices: readonly ByteRange[],
  ): Promise<boolean> | boolean
  syncDraftOutSlices(
    filePath: string,
    slices: readonly ByteRange[],
  ): Promise<boolean> | boolean
}

export interface PrefixCachePlan {
  readonly reuseCheckpoint: number
  readonly saveCheckpoint: number
  readonly reuseSlot: number
  readonly saveRamSlot: number
  readonly saveCheckpoint2: number
  readonly saveRamSlot2: number
  readonly staticRamSlot: number
  readonly skipSlot0Save: boolean
  readonly skipSlot0: boolean
}

export interface RamSlotEntry {
  checkpoint: number
  tokens: number[]
  lastUsed: number
  static?: boolean
}

export interface RamSlotHit {
  readonly slotId: number
  readonly checkpoint: number
}

export interface PersistedRamSlotRecord {
  checkpoint: number
  tokens: number[]
  order: number
  encoding?: PrefixCacheEncoding
  mtpFile?: string
  mtpBytes?: number
  mtpTokens?: number
  lastTokens?: number[] | null
  allowPromotion?: boolean
}

export interface DeferredPrefixBin {
  readonly binPath: string
  readonly checkpoint: number
  readonly encoding?: PrefixCacheEncoding
}

export interface DeferredRamSlotBin {
  readonly slotId: number
  readonly binPath: string
  readonly checkpoint: number
  readonly encoding?: PrefixCacheEncoding
}

export interface DeferredMtpBin {
  readonly binPath: string
  readonly checkpoint: number
}

export interface DeferredMtpSlotBin {
  readonly slotId: number
  readonly binPath: string
  readonly checkpoint: number
}

export interface PersistentPrefixMeta {
  abi: string
  context: number
  model_size: number
  checkpoint: number
  tokens: number[]
  encoding?: PrefixCacheEncoding
  mtp_file?: string
  mtp_bytes?: number
  mtp_tokens?: number
  last_tokens?: number[]
  ramSlots?: PersistentRamSlotMetaEntry[]
}

export interface PersistentRamSlotMetaEntry {
  slot: number
  checkpoint: number
  tokens: number[]
  encoding?: PrefixCacheEncoding
  mtp_file?: string
  mtp_bytes?: number
  mtp_tokens?: number
  last_tokens?: number[]
}

export interface PersistentRamSlotsMeta {
  abi: string
  context: number
  model_size: number
  slots: PersistentRamSlotMetaEntry[]
}

export interface PersistJob {
  readonly kind: 'slot0' | 'ram_slot'
  readonly slotId?: number
  readonly promise: Promise<boolean>
}

export interface PrefixCacheManagerOptions {
  context: number
  profile?: ModelFamilyProfile
  vocabSize?: number
  modelPath?: string | null
  prefixCacheDir?: string | null
  prefixSlotsCacheDir?: string | null
  highRamFd?: number | null
  highRamPath?: string | null
  highRamBytes?: number
  checkpointMarkerOffset?: number | null
  prefixModelIdentity?: ModelIdentity
  prefixCacheEnabled?: boolean
  asyncPersist?: boolean
  streamingWeights?: boolean
  ramPrefixMaxTokens?: number
  canUseWarmGuest?: () => boolean
  isMtpActive?: () => boolean
  warmBridge?: WarmGuestSyncBridge | null
}

interface ParsedSlot0Meta {
  readonly checkpoint: number
  readonly tokens: number[]
  readonly persistentLastTokens: number[] | null
  readonly encoding: PrefixCacheEncoding | undefined
  readonly mtpFile: unknown
  readonly mtpBytes: unknown
  readonly mtpTokens: unknown
  readonly inlineRamSlots: unknown[] | null
}

interface ParsedRamSlotItem {
  readonly slotId: number
  readonly checkpoint: number
  readonly tokens: number[]
  readonly lastTokens: number[] | null
  readonly encoding: PrefixCacheEncoding | undefined
  readonly mtpFile: unknown
  readonly mtpBytes: unknown
  readonly mtpTokens: unknown
}

interface StagedMtpResult {
  readonly tmpPath: string | null
  readonly bytes: number
  readonly binTmpPath?: string | null
}

interface ReuseSelection {
  readonly reuse: number
  readonly reuseSlot: number
}

interface SaveTargetDecision {
  readonly save: number
  readonly persistNextCommit: boolean
}

export function getModelIdentity(modelPath: string): StatModelIdentity {
  const st = statSync(modelPath, { bigint: true })
  return [st.dev, st.ino, st.size, st.mtimeNs, st.ctimeNs]
}

export function modelIdentityEquals(
  a: ModelIdentity | null,
  b: ModelIdentity | null,
): boolean {
  if (a === b) {
    return true
  }
  if (a === null || b === null) {
    return false
  }
  if (typeof a === 'string' || typeof b === 'string') {
    return a === b
  }
  if (a.length !== b.length) {
    return false
  }
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      return false
    }
  }
  return true
}

export function modelSizeFromIdentity(identity: ModelIdentity): number | null {
  if (identity === null || typeof identity === 'string') {
    return null
  }
  const raw = identity[2]
  if (typeof raw === 'bigint') {
    const asNumber = Number(raw)
    return Number.isSafeInteger(asNumber) && asNumber >= 0 ? asNumber : null
  }
  if (typeof raw === 'number') {
    return Number.isSafeInteger(raw) && raw >= 0 ? raw : null
  }
  return null
}

export function computePrefixCacheEnabled(
  context: number,
  modelSize: number,
  profile: ModelFamilyProfile = QWEN35_PROFILE,
): boolean {
  return profileTotalCacheBytes(context, profile) <= cacheCapacity(modelSize)
}

export function shuffleBuffer64k(
  buf: Uint8Array,
  stride: ShuffleStride,
): Buffer {
  const len = buf.byteLength
  const out = Buffer.allocUnsafe(len)
  if (stride !== 2 && stride !== 4) {
    out.set(buf)
    return out
  }
  for (let start = 0; start < len; start += SHUFFLE_BLOCK_BYTES) {
    const n = Math.min(SHUFFLE_BLOCK_BYTES, len - start)
    const elems = Math.floor(n / stride)
    if (stride === 4) {
      const p0 = start
      const p1 = start + elems
      const p2 = start + 2 * elems
      const p3 = start + 3 * elems
      for (let i = 0; i < elems; i++) {
        const s = start + 4 * i
        out[p0 + i] = buf[s]!
        out[p1 + i] = buf[s + 1]!
        out[p2 + i] = buf[s + 2]!
        out[p3 + i] = buf[s + 3]!
      }
    } else {
      const p0 = start
      const p1 = start + elems
      for (let i = 0; i < elems; i++) {
        const s = start + 2 * i
        out[p0 + i] = buf[s]!
        out[p1 + i] = buf[s + 1]!
      }
    }
    for (let t = elems * stride; t < n; t++) {
      out[start + t] = buf[start + t]!
    }
  }
  return out
}

export function unshuffleBuffer64k(
  buf: Uint8Array,
  stride: ShuffleStride,
): Buffer {
  const len = buf.byteLength
  const out = Buffer.allocUnsafe(len)
  if (stride !== 2 && stride !== 4) {
    out.set(buf)
    return out
  }
  for (let start = 0; start < len; start += SHUFFLE_BLOCK_BYTES) {
    const n = Math.min(SHUFFLE_BLOCK_BYTES, len - start)
    const elems = Math.floor(n / stride)
    if (stride === 4) {
      const p0 = start
      const p1 = start + elems
      const p2 = start + 2 * elems
      const p3 = start + 3 * elems
      for (let i = 0; i < elems; i++) {
        const d = start + 4 * i
        out[d] = buf[p0 + i]!
        out[d + 1] = buf[p1 + i]!
        out[d + 2] = buf[p2 + i]!
        out[d + 3] = buf[p3 + i]!
      }
    } else {
      const p0 = start
      const p1 = start + elems
      for (let i = 0; i < elems; i++) {
        const d = start + 2 * i
        out[d] = buf[p0 + i]!
        out[d + 1] = buf[p1 + i]!
      }
    }
    for (let t = elems * stride; t < n; t++) {
      out[start + t] = buf[start + t]!
    }
  }
  return out
}

function formatSyncFileSliceLine(slice: ByteRange): string {
  const [offset, length, shuffle] = slice
  return shuffle === 2 || shuffle === 4
    ? `${offset} ${length} ${shuffle}`
    : `${offset} ${length}`
}

function stripSliceShuffle(slices: readonly ByteRange[]): ByteRange[] {
  return slices.map(([offset, length]) => [offset, length])
}

export function formatSyncFileInCmd(
  checkpoint: number,
  filePath: string,
  slices: readonly ByteRange[],
): string {
  const lines: string[] = [`sync-file-in ${checkpoint} ${filePath}`]
  for (const slice of slices) {
    lines.push(formatSyncFileSliceLine(slice))
  }
  lines.push('end')
  return `${lines.join('\n')}\n`
}

export function formatSyncFileOutCmd(
  filePath: string,
  slices: readonly ByteRange[],
): string {
  const lines: string[] = [`sync-file-out ${filePath}`]
  for (const slice of slices) {
    lines.push(formatSyncFileSliceLine(slice))
  }
  lines.push('end')
  return `${lines.join('\n')}\n`
}

export function formatSyncInBatchCmd(slices: readonly ByteRange[]): string {
  const lines: string[] = ['sync-in-batch']
  for (const [offset, length] of slices) {
    lines.push(`${offset} ${length}`)
  }
  lines.push('end')
  return `${lines.join('\n')}\n`
}

export function formatSyncOutBatchCmd(slices: readonly ByteRange[]): string {
  const lines: string[] = ['sync-out-batch']
  for (const [offset, length] of slices) {
    lines.push(`${offset} ${length}`)
  }
  lines.push('end')
  return `${lines.join('\n')}\n`
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function isValidTokenId(value: unknown, vocabSize: number): value is number {
  return (
    typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= 0 &&
    value < vocabSize
  )
}

function isValidTokenList(
  value: unknown,
  vocabSize: number,
): value is number[] {
  if (!Array.isArray(value)) {
    return false
  }
  for (const token of value) {
    if (!isValidTokenId(token, vocabSize)) {
      return false
    }
  }
  return true
}

function alignCheckpointDown(value: number, checkpointTokens: number): number {
  return Math.floor(value / checkpointTokens) * checkpointTokens
}

function sumSliceSizes(slices: readonly CacheSliceSpec[]): number {
  let total = 0
  for (const slice of slices) {
    total += slice.size
  }
  return total
}

function sumByteRanges(ranges: readonly ByteRange[]): number {
  let total = 0
  for (const [, length] of ranges) {
    total += length
  }
  return total
}

function flattenSliceSegments(slices: readonly CacheSliceSpec[]): ByteRange[] {
  const ranges: ByteRange[] = []
  for (const slice of slices) {
    for (const seg of slice.segments) {
      ranges.push(seg)
    }
  }
  return ranges
}

function makeTempPath(dir: string, prefix: string): string {
  return join(dir, `${prefix}${randomBytes(6).toString('hex')}`)
}

function formatErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function safeUnlinkSync(filePath: string | null): void {
  if (filePath === null) {
    return
  }
  try {
    unlinkSync(filePath)
  } catch {}
}

async function safeUnlinkAsync(filePath: string | null): Promise<void> {
  if (filePath === null) {
    return
  }
  try {
    await unlink(filePath)
  } catch {}
}

function readRegularJsonSync(filePath: string): unknown {
  const fd = openSync(filePath, 'r')
  try {
    if (!fstatSync(fd).isFile()) {
      return undefined
    }
    const text = readFileSync(fd, 'utf8')
    return JSON.parse(text) as unknown
  } finally {
    try {
      closeSync(fd)
    } catch {}
  }
}

function readSequentialExactSync(
  fd: number,
  length: number,
  buf: Buffer,
  eofMessage: string,
): Buffer {
  let received = 0
  while (received < length) {
    const count = readSync(fd, buf, received, length - received, null)
    if (count === 0) {
      throw new Error(eofMessage)
    }
    received += count
  }
  return length === buf.byteLength ? buf : buf.subarray(0, length)
}

function copyBinFdToHighRamSync(
  binFd: number,
  highRamFd: number,
  slices: readonly CacheSliceSpec[],
  eofMessage: string,
  shuffled = false,
): void {
  const chunkBuf = Buffer.allocUnsafe(STREAM_CHUNK_BYTES)
  for (const slice of slices) {
    for (const [fdOffset, chunkLen, shuffle] of slice.segments) {
      const stride: ShuffleStride =
        shuffled && (shuffle === 2 || shuffle === 4) ? shuffle : 0
      let remaining = chunkLen
      let pos = fdOffset
      while (remaining > 0) {
        const step = Math.min(remaining, STREAM_CHUNK_BYTES)
        const view = readSequentialExactSync(binFd, step, chunkBuf, eofMessage)
        const out = stride > 0 ? unshuffleBuffer64k(view, stride) : view
        pwriteAllSync(highRamFd, out, pos)
        remaining -= step
        pos += step
      }
    }
  }
}

function writeCheckpointMarkerSync(
  highRamFd: number,
  markerOffset: number,
  checkpoint: number,
): void {
  const marker = Buffer.allocUnsafe(4)
  marker.writeUInt32LE(checkpoint, 0)
  pwriteAllSync(highRamFd, marker, markerOffset)
}

function writeAllSequentialSync(fd: number, data: Uint8Array): void {
  let written = 0
  while (written < data.byteLength) {
    const count = writeSync(fd, data, written, data.byteLength - written)
    if (count <= 0) {
      throw new Error('Short write to prefix cache file')
    }
    written += count
  }
}

function streamSlicesToTempBinSync(
  dir: string,
  prefix: string,
  highRamFd: number,
  slices: readonly CacheSliceSpec[],
  shuffled = false,
): string {
  const tmpPath = makeTempPath(dir, prefix)
  let fd: number | null = openSync(tmpPath, 'wx', 0o600)
  try {
    fchmodSync(fd, 0o600)
    for (const slice of slices) {
      for (const [fdOffset, chunkLen, shuffle] of slice.segments) {
        const stride: ShuffleStride =
          shuffled && (shuffle === 2 || shuffle === 4) ? shuffle : 0
        let remaining = chunkLen
        let pos = fdOffset
        while (remaining > 0) {
          const step = Math.min(remaining, STREAM_CHUNK_BYTES)
          const raw = preadExactSync(highRamFd, step, pos)
          const data = stride > 0 ? shuffleBuffer64k(raw, stride) : raw
          writeAllSequentialSync(fd, data)
          remaining -= step
          pos += step
        }
      }
    }
    closeSync(fd)
    fd = null
    return tmpPath
  } catch (error) {
    if (fd !== null) {
      try {
        closeSync(fd)
      } catch {}
    }
    safeUnlinkSync(tmpPath)
    throw error
  }
}

function writeJsonAtomicSync(
  dir: string,
  prefix: string,
  destPath: string,
  payload: unknown,
): void {
  const tmpPath = makeTempPath(dir, prefix)
  let fd: number | null = null
  try {
    fd = openSync(tmpPath, 'wx', 0o600)
    fchmodSync(fd, 0o600)
    const encoded = Buffer.from(JSON.stringify(payload), 'utf8')
    writeAllSequentialSync(fd, encoded)
    closeSync(fd)
    fd = null
    renameSync(tmpPath, destPath)
  } catch (error) {
    if (fd !== null) {
      try {
        closeSync(fd)
      } catch {}
    }
    safeUnlinkSync(tmpPath)
    throw error
  }
}

function preadChunkAsync(
  fd: number,
  buf: Buffer,
  length: number,
  offset: number,
): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    let received = 0
    const step = (): void => {
      fsRead(
        fd,
        buf,
        received,
        length - received,
        offset + received,
        (err, bytesRead) => {
          if (err !== null) {
            reject(err)
            return
          }
          if (bytesRead === 0) {
            reject(new Error('Unexpected EOF reading high RAM backing file'))
            return
          }
          received += bytesRead
          if (received < length) {
            step()
            return
          }
          resolve(length === buf.byteLength ? buf : buf.subarray(0, length))
        },
      )
    }
    step()
  })
}

async function writeAllHandleAsync(
  handle: FileHandle,
  data: Uint8Array,
): Promise<void> {
  let written = 0
  while (written < data.byteLength) {
    const { bytesWritten } = await handle.write(
      data,
      written,
      data.byteLength - written,
    )
    if (bytesWritten <= 0) {
      throw new Error('Short write to prefix cache file')
    }
    written += bytesWritten
  }
}

async function streamSlicesToTempBinAsync(
  dir: string,
  prefix: string,
  highRamFd: number,
  slices: readonly CacheSliceSpec[],
  shuffled = false,
): Promise<string> {
  const tmpPath = makeTempPath(dir, prefix)
  const handle = await fsOpen(tmpPath, 'wx', 0o600)
  const chunkBuf = Buffer.allocUnsafe(STREAM_CHUNK_BYTES)
  try {
    await handle.chmod(0o600)
    for (const slice of slices) {
      for (const [fdOffset, chunkLen, shuffle] of slice.segments) {
        const stride: ShuffleStride =
          shuffled && (shuffle === 2 || shuffle === 4) ? shuffle : 0
        let remaining = chunkLen
        let pos = fdOffset
        while (remaining > 0) {
          const step = Math.min(remaining, STREAM_CHUNK_BYTES)
          const raw = await preadChunkAsync(highRamFd, chunkBuf, step, pos)
          const data = stride > 0 ? shuffleBuffer64k(raw, stride) : raw
          await writeAllHandleAsync(handle, data)
          remaining -= step
          pos += step
        }
      }
    }
    await handle.close()
    return tmpPath
  } catch (error) {
    try {
      await handle.close()
    } catch {}
    await safeUnlinkAsync(tmpPath)
    throw error
  }
}

async function writeJsonAtomicAsync(
  dir: string,
  prefix: string,
  destPath: string,
  payload: unknown,
): Promise<void> {
  const tmpPath = makeTempPath(dir, prefix)
  let handle: FileHandle | null = null
  try {
    handle = await fsOpen(tmpPath, 'wx', 0o600)
    await handle.chmod(0o600)
    const encoded = Buffer.from(JSON.stringify(payload), 'utf8')
    await writeAllHandleAsync(handle, encoded)
    await handle.close()
    handle = null
    await rename(tmpPath, destPath)
  } catch (error) {
    if (handle !== null) {
      try {
        await handle.close()
      } catch {}
    }
    await safeUnlinkAsync(tmpPath)
    throw error
  }
}

function collectActiveSlotFileSets(slotsPayload: PersistentRamSlotsMeta): {
  activeSlotFiles: Set<string>
  activeMtpFiles: Set<string>
} {
  const activeSlotFiles = new Set<string>()
  const activeMtpFiles = new Set<string>()
  for (const slot of slotsPayload.slots) {
    activeSlotFiles.add(`prefix-slot-${slot.slot}.bin`)
    if (typeof slot.mtp_file === 'string') {
      activeMtpFiles.add(slot.mtp_file)
    }
  }
  return { activeSlotFiles, activeMtpFiles }
}

function isStaleSlotBinName(
  name: string,
  activeSlotFiles: ReadonlySet<string>,
  activeMtpFiles: ReadonlySet<string>,
): boolean {
  if (!name.endsWith('.bin')) {
    return false
  }
  if (name.startsWith('prefix-slot-') && !activeSlotFiles.has(name)) {
    return true
  }
  return name.startsWith('mtp-slot-') && !activeMtpFiles.has(name)
}

function cleanupStaleSlotBinsSync(
  dir: string,
  activeSlotFiles: ReadonlySet<string>,
  activeMtpFiles: ReadonlySet<string>,
  evictedSlots: readonly number[],
): void {
  for (const oldSlot of evictedSlots) {
    safeUnlinkSync(join(dir, `prefix-slot-${oldSlot}.bin`))
    safeUnlinkSync(join(dir, `mtp-slot-${oldSlot}.bin`))
  }
  try {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (
        entry.isFile() &&
        isStaleSlotBinName(entry.name, activeSlotFiles, activeMtpFiles)
      ) {
        safeUnlinkSync(join(dir, entry.name))
      }
    }
  } catch {}
}

async function cleanupStaleSlotBinsAsync(
  dir: string,
  activeSlotFiles: ReadonlySet<string>,
  activeMtpFiles: ReadonlySet<string>,
  evictedSlots: readonly number[],
): Promise<void> {
  for (const oldSlot of evictedSlots) {
    await safeUnlinkAsync(join(dir, `prefix-slot-${oldSlot}.bin`))
    await safeUnlinkAsync(join(dir, `mtp-slot-${oldSlot}.bin`))
  }
  try {
    const entries = await readdir(dir, { withFileTypes: true })
    for (const entry of entries) {
      if (
        entry.isFile() &&
        isStaleSlotBinName(entry.name, activeSlotFiles, activeMtpFiles)
      ) {
        await safeUnlinkAsync(join(dir, entry.name))
      }
    }
  } catch {}
}

async function stageBinViaSyncFileOut(
  cacheDir: string,
  tmpPrefix: string,
  slices: readonly CacheSliceSpec[],
  syncFileOut: NonNullable<WarmGuestSyncBridge['syncFileOut']>,
): Promise<string | null> {
  let tmpPath: string | null = null
  try {
    mkdirSync(cacheDir, { recursive: true, mode: 0o700 })
    tmpPath = makeTempPath(cacheDir, tmpPrefix)
    const fd = openSync(tmpPath, 'wx', 0o600)
    try {
      fchmodSync(fd, 0o600)
    } finally {
      closeSync(fd)
    }
    const ok = await syncFileOut(tmpPath, flattenSliceSegments(slices))
    if (ok) {
      return tmpPath
    }
  } catch {}
  safeUnlinkSync(tmpPath)
  return null
}

export function writePersistentFilesSync(
  prefixCacheDir: string,
  highRamFd: number,
  slices: readonly CacheSliceSpec[],
  payload: PersistentPrefixMeta,
  stagedMtpTmp: string | null = null,
  stagedBinTmp: string | null = null,
): boolean {
  let tmpBinPath: string | null = stagedBinTmp
  let mtpTmp = stagedMtpTmp
  try {
    mkdirSync(prefixCacheDir, { recursive: true, mode: 0o700 })
    const binPath = join(prefixCacheDir, 'prefix-cache.bin')
    const jsonPath = join(prefixCacheDir, 'prefix-cache.json')
    const mtpPath = join(prefixCacheDir, 'mtp-cache.bin')

    if (tmpBinPath === null) {
      tmpBinPath = streamSlicesToTempBinSync(
        prefixCacheDir,
        '.prefix-cache.bin.',
        highRamFd,
        slices,
        payload.encoding === 'shuffle-v1',
      )
    }
    renameSync(tmpBinPath, binPath)
    tmpBinPath = null

    if (mtpTmp !== null) {
      renameSync(mtpTmp, mtpPath)
      mtpTmp = null
    } else {
      safeUnlinkSync(mtpPath)
    }

    writeJsonAtomicSync(
      prefixCacheDir,
      '.prefix-cache.json.',
      jsonPath,
      payload,
    )
    return true
  } catch (error) {
    process.stderr.write(
      `metal-prefix-cache-save-failed error=${formatErrorMessage(error)}\n`,
    )
    return false
  } finally {
    safeUnlinkSync(tmpBinPath)
    safeUnlinkSync(mtpTmp)
  }
}

export async function writePersistentFilesAsync(
  prefixCacheDir: string,
  highRamFd: number,
  slices: readonly CacheSliceSpec[],
  payload: PersistentPrefixMeta,
  stagedMtpTmp: string | null = null,
  stagedBinTmp: string | null = null,
): Promise<boolean> {
  let tmpBinPath: string | null = stagedBinTmp
  let mtpTmp = stagedMtpTmp
  try {
    await mkdir(prefixCacheDir, { recursive: true, mode: 0o700 })
    const binPath = join(prefixCacheDir, 'prefix-cache.bin')
    const jsonPath = join(prefixCacheDir, 'prefix-cache.json')
    const mtpPath = join(prefixCacheDir, 'mtp-cache.bin')

    if (tmpBinPath === null) {
      tmpBinPath = await streamSlicesToTempBinAsync(
        prefixCacheDir,
        '.prefix-cache.bin.',
        highRamFd,
        slices,
        payload.encoding === 'shuffle-v1',
      )
    }
    await rename(tmpBinPath, binPath)
    tmpBinPath = null

    if (mtpTmp !== null) {
      await rename(mtpTmp, mtpPath)
      mtpTmp = null
    } else {
      await safeUnlinkAsync(mtpPath)
    }

    await writeJsonAtomicAsync(
      prefixCacheDir,
      '.prefix-cache.json.',
      jsonPath,
      payload,
    )
    return true
  } catch (error) {
    process.stderr.write(
      `metal-prefix-cache-save-failed error=${formatErrorMessage(error)}\n`,
    )
    return false
  } finally {
    await safeUnlinkAsync(tmpBinPath)
    await safeUnlinkAsync(mtpTmp)
  }
}

export function writePersistentRamSlotFilesSync(
  prefixCacheDir: string,
  highRamFd: number,
  slotId: number,
  slices: readonly CacheSliceSpec[],
  slotsPayload: PersistentRamSlotsMeta,
  evictedSlots: readonly number[] = [],
  stagedMtpTmp: string | null = null,
  stagedBinTmp: string | null = null,
): boolean {
  let tmpBinPath: string | null = stagedBinTmp
  let mtpTmp = stagedMtpTmp
  try {
    mkdirSync(prefixCacheDir, { recursive: true, mode: 0o700 })
    const binPath = join(prefixCacheDir, `prefix-slot-${slotId}.bin`)
    const mtpPath = join(prefixCacheDir, `mtp-slot-${slotId}.bin`)
    const jsonPath = join(prefixCacheDir, 'prefix-cache-slots.json')

    if (tmpBinPath === null) {
      const slotEntry = slotsPayload.slots.find(entry => entry.slot === slotId)
      tmpBinPath = streamSlicesToTempBinSync(
        prefixCacheDir,
        `.prefix-slot-${slotId}.bin.`,
        highRamFd,
        slices,
        slotEntry?.encoding === 'shuffle-v1',
      )
    }
    renameSync(tmpBinPath, binPath)
    tmpBinPath = null

    if (mtpTmp !== null) {
      renameSync(mtpTmp, mtpPath)
      mtpTmp = null
    } else {
      safeUnlinkSync(mtpPath)
    }

    writeJsonAtomicSync(
      prefixCacheDir,
      '.prefix-cache-slots.json.',
      jsonPath,
      slotsPayload,
    )

    const { activeSlotFiles, activeMtpFiles } =
      collectActiveSlotFileSets(slotsPayload)
    cleanupStaleSlotBinsSync(
      prefixCacheDir,
      activeSlotFiles,
      activeMtpFiles,
      evictedSlots,
    )
    return true
  } catch (error) {
    process.stderr.write(
      `metal-prefix-slot-save-failed slot=${slotId} error=${formatErrorMessage(error)}\n`,
    )
    return false
  } finally {
    safeUnlinkSync(tmpBinPath)
    safeUnlinkSync(mtpTmp)
  }
}

export async function writePersistentRamSlotFilesAsync(
  prefixCacheDir: string,
  highRamFd: number,
  slotId: number,
  slices: readonly CacheSliceSpec[],
  slotsPayload: PersistentRamSlotsMeta,
  evictedSlots: readonly number[] = [],
  stagedMtpTmp: string | null = null,
  stagedBinTmp: string | null = null,
): Promise<boolean> {
  let tmpBinPath: string | null = stagedBinTmp
  let mtpTmp = stagedMtpTmp
  try {
    await mkdir(prefixCacheDir, { recursive: true, mode: 0o700 })
    const binPath = join(prefixCacheDir, `prefix-slot-${slotId}.bin`)
    const mtpPath = join(prefixCacheDir, `mtp-slot-${slotId}.bin`)
    const jsonPath = join(prefixCacheDir, 'prefix-cache-slots.json')

    if (tmpBinPath === null) {
      const slotEntry = slotsPayload.slots.find(entry => entry.slot === slotId)
      tmpBinPath = await streamSlicesToTempBinAsync(
        prefixCacheDir,
        `.prefix-slot-${slotId}.bin.`,
        highRamFd,
        slices,
        slotEntry?.encoding === 'shuffle-v1',
      )
    }
    await rename(tmpBinPath, binPath)
    tmpBinPath = null

    if (mtpTmp !== null) {
      await rename(mtpTmp, mtpPath)
      mtpTmp = null
    } else {
      await safeUnlinkAsync(mtpPath)
    }

    await writeJsonAtomicAsync(
      prefixCacheDir,
      '.prefix-cache-slots.json.',
      jsonPath,
      slotsPayload,
    )

    const { activeSlotFiles, activeMtpFiles } =
      collectActiveSlotFileSets(slotsPayload)
    await cleanupStaleSlotBinsAsync(
      prefixCacheDir,
      activeSlotFiles,
      activeMtpFiles,
      evictedSlots,
    )
    return true
  } catch (error) {
    process.stderr.write(
      `metal-prefix-slot-save-failed slot=${slotId} error=${formatErrorMessage(error)}\n`,
    )
    return false
  } finally {
    await safeUnlinkAsync(tmpBinPath)
    await safeUnlinkAsync(mtpTmp)
  }
}

function parsePrefixEncoding(value: unknown): PrefixCacheEncoding | undefined {
  return value === 'shuffle-v1' ? 'shuffle-v1' : undefined
}

function isValidPersistentMetaHeader(
  raw: Record<string, unknown>,
  expectedContext: number,
  expectedModelSize: number,
  expectedAbi: string,
): boolean {
  return (
    raw['abi'] === expectedAbi &&
    typeof raw['context'] === 'number' &&
    Number.isInteger(raw['context']) &&
    raw['context'] === expectedContext &&
    typeof raw['model_size'] === 'number' &&
    Number.isInteger(raw['model_size']) &&
    raw['model_size'] === expectedModelSize
  )
}

function parseSlot0Meta(
  raw: unknown,
  expectedContext: number,
  expectedModelSize: number,
  expectedAbi: string,
  vocabSize: number,
): ParsedSlot0Meta | null {
  if (!isPlainRecord(raw)) {
    return null
  }
  const checkpoint = raw['checkpoint']
  const tokens = raw['tokens']
  if (
    !isValidPersistentMetaHeader(
      raw,
      expectedContext,
      expectedModelSize,
      expectedAbi,
    ) ||
    typeof checkpoint !== 'number' ||
    !Number.isInteger(checkpoint) ||
    !isValidTokenList(tokens, vocabSize) ||
    tokens.length !== checkpoint
  ) {
    return null
  }
  const rawLastTokens = raw['last_tokens']
  const persistentLastTokens =
    isValidTokenList(rawLastTokens, vocabSize) &&
    rawLastTokens.length >= checkpoint
      ? [...rawLastTokens]
      : null
  const rawInlineRamSlots = raw['ramSlots']
  const inlineRamSlots = Array.isArray(rawInlineRamSlots)
    ? (rawInlineRamSlots as unknown[])
    : null
  return {
    checkpoint,
    tokens: [...tokens],
    persistentLastTokens,
    encoding: parsePrefixEncoding(raw['encoding']),
    mtpFile: raw['mtp_file'],
    mtpBytes: raw['mtp_bytes'],
    mtpTokens: raw['mtp_tokens'],
    inlineRamSlots,
  }
}

function parseRamSlotsMetaHeader(
  raw: unknown,
  expectedContext: number,
  expectedModelSize: number,
  expectedAbi: string,
): unknown[] | null {
  if (!isPlainRecord(raw)) {
    return null
  }
  return isValidPersistentMetaHeader(
    raw,
    expectedContext,
    expectedModelSize,
    expectedAbi,
  ) && Array.isArray(raw['slots'])
    ? (raw['slots'] as unknown[])
    : null
}

function parseRamSlotItem(
  item: unknown,
  seenSlots: ReadonlySet<number>,
  maxRamSlots: number,
  vocabSize: number,
): ParsedRamSlotItem | null {
  if (!isPlainRecord(item)) {
    return null
  }
  const slotId = item['slot']
  const checkpoint = item['checkpoint']
  const tokens = item['tokens']
  const validSlot =
    typeof slotId === 'number' &&
    Number.isInteger(slotId) &&
    slotId >= 1 &&
    slotId <= maxRamSlots &&
    !seenSlots.has(slotId)
  if (
    !validSlot ||
    typeof checkpoint !== 'number' ||
    !Number.isInteger(checkpoint) ||
    !isValidTokenList(tokens, vocabSize) ||
    tokens.length !== checkpoint
  ) {
    return null
  }
  const encoding: PrefixCacheEncoding | undefined =
    item['encoding'] === 'shuffle-v1' ? 'shuffle-v1' : undefined
  const rawLastTokens = item['last_tokens']
  const lastTokens =
    isValidTokenList(rawLastTokens, vocabSize) &&
    rawLastTokens.length >= checkpoint &&
    tokensEqualPrefix(rawLastTokens, tokens, checkpoint)
      ? [...rawLastTokens]
      : null
  return {
    slotId,
    checkpoint,
    tokens: [...tokens],
    lastTokens,
    encoding,
    mtpFile: item['mtp_file'],
    mtpBytes: item['mtp_bytes'],
    mtpTokens: item['mtp_tokens'],
  }
}

function buildSlotMetaEntries(
  orderedSlots: ReadonlyArray<readonly [number, PersistedRamSlotRecord]>,
): PersistentRamSlotMetaEntry[] {
  const entries: PersistentRamSlotMetaEntry[] = []
  for (const [slotId, meta] of orderedSlots) {
    const entry: PersistentRamSlotMetaEntry = {
      slot: slotId,
      checkpoint: meta.checkpoint,
      tokens: [...meta.tokens],
    }
    if (meta.encoding !== undefined) {
      entry.encoding = meta.encoding
    }
    if (
      meta.mtpFile !== undefined &&
      meta.mtpBytes !== undefined &&
      meta.mtpTokens !== undefined
    ) {
      entry.mtp_file = meta.mtpFile
      entry.mtp_bytes = meta.mtpBytes
      entry.mtp_tokens = meta.mtpTokens
    }
    if (
      meta.lastTokens !== undefined &&
      meta.lastTokens !== null &&
      meta.lastTokens.length >= meta.checkpoint
    ) {
      entry.last_tokens = [...meta.lastTokens]
    }
    entries.push(entry)
  }
  return entries
}

function findOldestPersistedSlotId(
  records: ReadonlyMap<number, PersistedRamSlotRecord>,
): number | null {
  let oldestSlot: number | null = null
  let oldestOrder = Number.POSITIVE_INFINITY
  for (const [slotId, record] of records) {
    if (record.order < oldestOrder) {
      oldestOrder = record.order
      oldestSlot = slotId
    }
  }
  return oldestSlot
}

function emptyPlan(): PrefixCachePlan {
  return {
    reuseCheckpoint: 0,
    saveCheckpoint: 0,
    reuseSlot: 0,
    saveRamSlot: 0,
    saveCheckpoint2: 0,
    saveRamSlot2: 0,
    staticRamSlot: 0,
    skipSlot0Save: false,
    skipSlot0: false,
  }
}

function resolvePrefixCacheProfile(options: PrefixCacheManagerOptions): {
  readonly profile: ModelFamilyProfile
  readonly vocabSize: number
  readonly hasExplicitRamMax: boolean
  readonly ramPrefixMaxTokens: number
} {
  const profile = options.profile ?? QWEN35_PROFILE
  const vocabSize = options.vocabSize ?? profile.vocabSize
  const hasExplicitRamMax = options.ramPrefixMaxTokens !== undefined
  const ramPrefixMaxTokens =
    options.ramPrefixMaxTokens ?? profile.cache.ramCacheMaxTokens
  return { profile, vocabSize, hasExplicitRamMax, ramPrefixMaxTokens }
}

export class PrefixCacheManager {
  readonly machine: PrefixCacheMachine
  context: number
  profile: ModelFamilyProfile
  vocabSize: number
  modelPath: string | null
  prefixCacheDir: string | null
  prefixSlotsCacheDir: string | null
  highRamFd: number | null
  highRamPath: string | null
  highRamBytes: number
  checkpointMarkerOffset: number | null
  prefixModelIdentity: ModelIdentity
  prefixCacheEnabled: boolean
  lastCachedTokens = 0
  lastPrefixMismatchAt: number | null = null
  persistNextCommit = true
  persistentCheckpoint = 0
  persistentSlot0Tokens: number[] | null = null
  persistentLastTokens: number[] | null = null
  allowPersistentPromotion = false
  asyncPersist: boolean
  streamingWeights: boolean
  ramPrefixMaxTokens: number

  deferredPrefixBin: DeferredPrefixBin | null = null
  deferredRamSlotBins: DeferredRamSlotBin[] = []
  deferredMtpBin: DeferredMtpBin | null = null
  deferredMtpSlotBins: DeferredMtpSlotBin[] = []

  readonly ramPrefixSlots = new Map<number, RamSlotEntry>()
  ramPrefixClock = 0
  readonly persistedRamSlots = new Map<number, PersistedRamSlotRecord>()
  persistedRamSlotSeq = 0

  pendingFullTokens: number[] | null = null
  lastFullTokens: number[] | null = null
  pendingReuseSlot = 0
  pendingSaveRamSlot = 0
  pendingSaveCheckpoint2 = 0
  pendingSaveRamSlot2 = 0
  pendingStaticRamSlot = 0
  pendingSkipSlot0Save = false
  pendingSkipSlot0 = false
  private _pendingRamSlotBackfill: {
    readonly slotId: number
    readonly tokens: number[]
  } | null = null
  private _pendingPromotedPersistedSlotId = 0

  private readonly _hasExplicitRamPrefixMaxTokens: boolean
  private readonly _canUseWarmGuest: () => boolean
  private readonly _isMtpActive: () => boolean
  private _warmBridge: WarmGuestSyncBridge | null
  private _persistTail: Promise<void> = Promise.resolve()
  private readonly _pendingJobs: PersistJob[] = []
  private _slot0PersistGen = 0

  constructor(options: PrefixCacheManagerOptions) {
    this.machine = new PrefixCacheMachine()
    this.context = options.context
    const resolved = resolvePrefixCacheProfile(options)
    this.profile = resolved.profile
    this.vocabSize = resolved.vocabSize
    this.modelPath = options.modelPath ?? null
    this.prefixCacheDir = options.prefixCacheDir ?? null
    this.prefixSlotsCacheDir = options.prefixSlotsCacheDir ?? null
    this.highRamFd = options.highRamFd ?? null
    this.highRamPath = options.highRamPath ?? null
    this.highRamBytes = options.highRamBytes ?? 0
    this.checkpointMarkerOffset = options.checkpointMarkerOffset ?? null
    this.prefixModelIdentity = options.prefixModelIdentity ?? null
    this.prefixCacheEnabled = options.prefixCacheEnabled ?? false
    this.asyncPersist = options.asyncPersist ?? false
    this.streamingWeights = options.streamingWeights ?? false
    this._hasExplicitRamPrefixMaxTokens = resolved.hasExplicitRamMax
    this.ramPrefixMaxTokens = resolved.ramPrefixMaxTokens
    this._canUseWarmGuest = options.canUseWarmGuest ?? (() => false)
    this._isMtpActive = options.isMtpActive ?? (() => false)
    this._warmBridge = options.warmBridge ?? null
  }

  applyProfile(
    profile: ModelFamilyProfile,
    vocabSize: number = profile.vocabSize,
  ): void {
    this.profile = profile
    this.vocabSize = vocabSize
    if (!this._hasExplicitRamPrefixMaxTokens) {
      this.ramPrefixMaxTokens = profile.cache.ramCacheMaxTokens
    }
  }

  get cache(): PrefixCacheEntry | null {
    return this.machine.cache
  }

  set cache(value: PrefixCacheEntry | null) {
    this.machine.setCache(value)
  }

  get pending(): PendingPrefix | null {
    return this.machine.pending
  }

  set pending(value: PendingPrefix | null) {
    if (value === null) {
      if (this.isMachineInFlight()) {
        this.machine.invalidate()
      }
      return
    }
    this.machine.pending = value
  }

  get warmBridge(): WarmGuestSyncBridge | null {
    return this._warmBridge
  }

  set warmBridge(bridge: WarmGuestSyncBridge | null) {
    this._warmBridge = bridge
  }

  get activePersistJobs(): readonly PersistJob[] {
    return this._pendingJobs
  }

  get slotsCacheDir(): string | null {
    return this.prefixSlotsCacheDir ?? this.prefixCacheDir
  }

  get isSplitCacheDir(): boolean {
    const slotsDir = this.slotsCacheDir
    return (
      this.prefixCacheDir !== null &&
      slotsDir !== null &&
      slotsDir !== this.prefixCacheDir
    )
  }

  isMachineInFlight(): boolean {
    return (
      this.machine.state === PrefixCacheState.IN_FLIGHT ||
      this.machine.state === PrefixCacheState.CANCELLED_CONFIRMED
    )
  }

  invalidate(): void {
    this.machine.invalidate()
    this.lastPrefixMismatchAt = null
    this.persistNextCommit = true
    this.pendingFullTokens = null
    this.deferredPrefixBin = null
    this.deferredRamSlotBins = []
    this.deferredMtpBin = null
    this.deferredMtpSlotBins = []
    this.ramPrefixSlots.clear()
    this.resetPendingSlots()
    this.pendingSkipSlot0Save = false
    this.pendingSkipSlot0 = false
  }

  onWarmGuestClosed(wasRunning: boolean): void {
    this.ramPrefixSlots.clear()
    this.deferredRamSlotBins = []
    this.deferredMtpBin = null
    this.deferredMtpSlotBins = []
    this.resetPendingSlots()
    this.pendingSkipSlot0Save = false
    this.pendingSkipSlot0 = false
    if (wasRunning && this.prefixCacheDir === null) {
      this.machine.invalidate()
    }
  }

  evictRamSlotsForWrite(saveRamSlot: number, saveRamSlot2: number): void {
    if (saveRamSlot > 0) {
      this.ramPrefixSlots.delete(saveRamSlot)
      this.clearPendingRamSlotHydration(saveRamSlot)
    }
    if (saveRamSlot2 > 0) {
      this.ramPrefixSlots.delete(saveRamSlot2)
      this.clearPendingRamSlotHydration(saveRamSlot2)
    }
  }

  shouldSkipSlot0Save(
    useWarm: boolean,
    reuseCheckpoint: number,
    saveCheckpoint: number,
    reuseSlot: number,
    saveRamSlot: number,
    saveRamSlot2: number,
  ): boolean {
    return (
      useWarm &&
      this.pendingSkipSlot0Save &&
      reuseSlot > 0 &&
      saveCheckpoint === reuseCheckpoint &&
      saveRamSlot === 0 &&
      saveRamSlot2 === 0 &&
      !this.persistNextCommit
    )
  }

  shouldSkipSlot0(
    useWarm: boolean,
    saveCheckpoint: number,
    saveRamSlot: number,
  ): boolean {
    return (
      useWarm &&
      !this.persistNextCommit &&
      saveRamSlot > 0 &&
      saveCheckpoint > 0 &&
      saveCheckpoint <= this.ramPrefixMaxTokens
    )
  }

  bestRamSlotHit(tokens: readonly number[]): RamSlotHit {
    if (
      this.ramPrefixSlots.size === 0 ||
      !this.prefixCacheEnabled ||
      this.highRamPath === null ||
      !this.currentModelIdentityMatches()
    ) {
      return { slotId: 0, checkpoint: 0 }
    }
    let bestSlot = 0
    let bestCp = 0
    for (const [slotId, entry] of this.ramPrefixSlots) {
      const cp = entry.checkpoint
      if (
        Number.isInteger(cp) &&
        cp > bestCp &&
        tokens.length > cp &&
        entry.tokens.length === cp &&
        tokensEqualPrefix(tokens, entry.tokens, cp)
      ) {
        bestSlot = slotId
        bestCp = cp
      }
    }
    return { slotId: bestSlot, checkpoint: bestCp }
  }

  chooseRamSaveSlot(
    tokens: readonly number[],
    save: number,
    reuseSlot: number,
    excludeSlot = 0,
  ): number {
    const slotIds = this.profile.cache.ramSlotIds
    if (!(
      slotIds.length > 0 &&
      save > 0 &&
      save <= this.ramPrefixMaxTokens &&
      this._canUseWarmGuest()
    )) {
      return 0
    }
    for (const entry of this.ramPrefixSlots.values()) {
      if (
        entry.checkpoint === save &&
        entry.tokens.length === save &&
        tokensEqualPrefix(tokens, entry.tokens, save)
      ) {
        this.ramPrefixClock += 1
        entry.lastUsed = this.ramPrefixClock
        return 0
      }
    }
    for (const slotId of slotIds) {
      if (slotId !== excludeSlot && !this.ramPrefixSlots.has(slotId)) {
        return slotId
      }
    }
    return this.selectLruRamSlotVictim(reuseSlot, excludeSlot)
  }

  prefixCacheHits(tokens: readonly number[]): boolean {
    const cache = this.machine.cache
    if (
      cache === null ||
      !this.prefixCacheEnabled ||
      this.highRamPath === null ||
      !this.currentModelIdentityMatches()
    ) {
      return false
    }
    return (
      cache.context === this.context &&
      modelIdentityEquals(cache.model, this.prefixModelIdentity) &&
      cache.abi === this.profile.prefixCacheAbi &&
      Number.isInteger(cache.checkpoint) &&
      cache.checkpoint > 0 &&
      tokens.length > cache.checkpoint &&
      cache.tokens.length === cache.checkpoint &&
      tokensEqualPrefix(tokens, cache.tokens, cache.checkpoint)
    )
  }

  plan(tokens: readonly number[], staticCheckpoint = 0): PrefixCachePlan {
    if (this.highRamPath === null || !this.prefixCacheEnabled) {
      this.invalidate()
      return emptyPlan()
    }
    if (this.isMachineInFlight()) {
      this.invalidate()
    }
    this.pendingFullTokens = [...tokens]
    const checkpointTokens = this.profile.prefixCheckpointTokens
    const fullSave = Math.max(
      0,
      alignCheckpointDown(tokens.length - 1, checkpointTokens),
    )
    const { reuse, reuseSlot } = this.selectReuseHit(tokens)
    const alignedStatic =
      Number.isInteger(staticCheckpoint) && staticCheckpoint > 0
        ? alignCheckpointDown(staticCheckpoint, checkpointTokens)
        : 0
    const { save, persistNextCommit } = this.resolveSaveTarget(
      tokens,
      fullSave,
      reuse,
      reuseSlot,
      alignedStatic,
    )
    this.persistNextCommit = persistNextCommit
    this.planDualRamSlots(tokens, save, reuse, reuseSlot, alignedStatic)
    this.pendingSkipSlot0Save =
      reuseSlot > 0 &&
      !this.persistNextCommit &&
      fullSave === reuse &&
      save === reuse &&
      this.pendingSaveRamSlot === 0 &&
      this.pendingSaveRamSlot2 === 0
    this.pendingSkipSlot0 =
      !this.pendingSkipSlot0Save &&
      this.shouldSkipSlot0(
        this._canUseWarmGuest(),
        save,
        this.pendingSaveRamSlot,
      )
    this.machine.plan(tokens, save, reuse)
    return {
      reuseCheckpoint: reuse,
      saveCheckpoint: save,
      reuseSlot: this.pendingReuseSlot,
      saveRamSlot: this.pendingSaveRamSlot,
      saveCheckpoint2: this.pendingSaveCheckpoint2,
      saveRamSlot2: this.pendingSaveRamSlot2,
      staticRamSlot: this.pendingStaticRamSlot,
      skipSlot0Save: this.pendingSkipSlot0Save,
      skipSlot0: this.pendingSkipSlot0,
    }
  }

  confirmCancelledPrefix(acknowledged: number, target: number): boolean {
    const pending = this.machine.pending
    if (
      this.pendingSkipSlot0 ||
      this.machine.state !== PrefixCacheState.IN_FLIGHT ||
      pending === null ||
      this.highRamFd === null ||
      this.checkpointMarkerOffset === null ||
      !Number.isInteger(acknowledged) ||
      acknowledged <= 0 ||
      acknowledged > target ||
      target !== pending.checkpoint ||
      acknowledged % this.profile.prefixCheckpointTokens !== 0
    ) {
      return false
    }
    // The VM has exited. An interrupted copy leaves zero in this shared
    // word, even if an earlier snapshot was acknowledged on the serial port.
    const marker = Buffer.allocUnsafe(4)
    const bytesRead = readSync(
      this.highRamFd,
      marker,
      0,
      4,
      this.checkpointMarkerOffset,
    )
    if (bytesRead === 4 && marker.readUInt32LE(0) === acknowledged) {
      this.machine.confirmCancelled(acknowledged)
      return true
    }
    return false
  }

  cacheStorageSegments(
    storageOffset: number,
    size: number,
    shuffle: ShuffleStride = 0,
  ): ByteRange[] | null {
    if (
      this.highRamFd === null ||
      this.checkpointMarkerOffset === null ||
      this.prefixModelIdentity === null ||
      storageOffset < 0 ||
      size < 0
    ) {
      return null
    }
    const cacheOffset = PAGE_BYTES + storageOffset
    if (cacheOffset + size > this.highRamBytes) {
      return null
    }
    const offset = this.checkpointMarkerOffset + cacheOffset
    return [shuffle > 0 ? [offset, size, shuffle] : [offset, size]]
  }

  prefixCacheSlices(checkpoint: number): CacheSliceSpec[] | null {
    const { cache, prefixCheckpointTokens } = this.profile
    if (
      !this.prefixCacheEnabled ||
      this.prefixModelIdentity === null ||
      !Number.isInteger(checkpoint) ||
      checkpoint <= 0 ||
      checkpoint > this.context ||
      checkpoint % prefixCheckpointTokens !== 0
    ) {
      return null
    }
    const headRowBytes = cache.headRowBytes
    const headStride = this.context * headRowBytes
    const globalCacheBytes = headStride * cache.headSliceCount
    const sliceBytes = checkpoint * headRowBytes
    const specs: Array<readonly [number, number, ShuffleStride]> = []
    for (let index = 0; index < cache.headSliceCount; index++) {
      specs.push([index * headStride, sliceBytes, 2])
    }
    specs.push([globalCacheBytes, cache.localCheckpointBytes, 4])
    return this.mapStorageSpecsToSlices(specs)
  }

  ramSlotCacheSlices(
    slotId: number,
    checkpoint: number,
  ): CacheSliceSpec[] | null {
    const { cache, prefixCheckpointTokens } = this.profile
    if (
      !this.prefixCacheEnabled ||
      this.prefixModelIdentity === null ||
      cache.ramCacheSlots <= 0 ||
      !Number.isInteger(slotId) ||
      slotId < 1 ||
      slotId > cache.ramCacheSlots ||
      !Number.isInteger(checkpoint) ||
      checkpoint <= 0 ||
      checkpoint > this.ramPrefixMaxTokens ||
      checkpoint > this.context ||
      checkpoint % prefixCheckpointTokens !== 0
    ) {
      return null
    }
    const slotBase = profileRamSlotStorageOffset(
      this.context,
      slotId,
      this.profile,
    )
    if (slotBase === null) {
      return null
    }
    const headRowBytes = cache.headRowBytes
    const headRamStride = cache.ramCacheMaxTokens * headRowBytes
    const sliceBytes = checkpoint * headRowBytes
    const specs: Array<readonly [number, number, ShuffleStride]> = []
    for (let index = 0; index < cache.headSliceCount; index++) {
      specs.push([slotBase + index * headRamStride, sliceBytes, 2])
    }
    specs.push([slotBase + cache.ramSlotKvBytes, cache.localCheckpointBytes, 4])
    return this.mapStorageSpecsToSlices(specs)
  }

  materializeDeferredPrefixBin(): void {
    const deferred = this.deferredPrefixBin
    if (
      deferred === null ||
      this.highRamFd === null ||
      this.checkpointMarkerOffset === null
    ) {
      return
    }
    const slices = this.prefixCacheSlices(deferred.checkpoint)
    if (slices === null) {
      this.deferredPrefixBin = null
      return
    }
    const binFd = openSync(deferred.binPath, 'r')
    try {
      copyBinFdToHighRamSync(
        binFd,
        this.highRamFd,
        slices,
        'Truncated prefix cache binary',
        deferred.encoding === 'shuffle-v1',
      )
    } finally {
      try {
        closeSync(binFd)
      } catch {}
    }
    writeCheckpointMarkerSync(
      this.highRamFd,
      this.checkpointMarkerOffset,
      deferred.checkpoint,
    )
    this.deferredPrefixBin = null
  }

  isPrefixOfPersistedSlot0(tokens: readonly number[]): boolean {
    if (tokens.length === 0) {
      return false
    }
    let persistedSlot0 = this.persistentSlot0Tokens
    if (persistedSlot0 === null) {
      const slot0 = this.machine.cache
      if (
        slot0 !== null &&
        this.persistentCheckpoint > 0 &&
        slot0.checkpoint === this.persistentCheckpoint
      ) {
        persistedSlot0 = slot0.tokens
      }
    }
    return (
      persistedSlot0 !== null &&
      persistedSlot0.length >= tokens.length &&
      tokensEqualPrefix(persistedSlot0, tokens, tokens.length)
    )
  }

  loadPersistentPrefixCache(
    options: { readonly loadRamSlots?: boolean } = {},
  ): void {
    this.resetSlot0PersistenceState()
    if (!this.hasPersistentIoContext()) {
      return
    }
    const { shouldLoadSlots, loadedInlineSlots } = this.loadSlot0FromDisk()
    if (shouldLoadSlots && options.loadRamSlots !== false) {
      this.loadPersistentRamSlots({ merge: loadedInlineSlots })
    }
  }

  loadPersistentRamSlots(options: { readonly merge?: boolean } = {}): void {
    const merge = options.merge === true
    if (!merge) {
      this.deferredRamSlotBins = []
      this.deferredMtpSlotBins = []
      this.persistedRamSlots.clear()
      this.persistedRamSlotSeq = 0
    }
    if (
      !this.hasPersistentSlotsIoContext() ||
      this.profile.cache.ramCacheSlots <= 0
    ) {
      return
    }
    const slotsDir = this.slotsCacheDir!
    const modelSize = modelSizeFromIdentity(this.prefixModelIdentity)
    if (modelSize === null) {
      return
    }
    const slotsJsonPath = join(slotsDir, 'prefix-cache-slots.json')
    try {
      const rawSlots = parseRamSlotsMetaHeader(
        readRegularJsonSync(slotsJsonPath),
        this.context,
        modelSize,
        this.profile.prefixCacheAbi,
      )
      if (rawSlots === null) {
        return
      }
      this.hydrateRamSlotsFromMeta(slotsDir, rawSlots, {
        merge,
        allowPrune: !merge,
      })
    } catch {
      if (!merge) {
        this.deferredRamSlotBins = []
        this.deferredMtpSlotBins = []
        this.persistedRamSlots.clear()
      }
    }
  }

  prunePersistentRamSlotFiles(activeSlots: ReadonlySet<number>): void {
    const slotsDir = this.slotsCacheDir
    if (slotsDir === null || this.prefixModelIdentity === null) {
      return
    }
    const modelSize = modelSizeFromIdentity(this.prefixModelIdentity)
    if (modelSize === null) {
      return
    }
    const activeFiles = new Set<string>()
    for (const slotId of activeSlots) {
      activeFiles.add(`prefix-slot-${slotId}.bin`)
    }
    const orderedSlots = [...this.persistedRamSlots.entries()]
      .filter(([slotId]) => activeSlots.has(slotId))
      .toSorted((a, b) => a[1].order - b[1].order)
    const activeMtpFiles = new Set<string>()
    for (const [, meta] of orderedSlots) {
      if (meta.mtpFile !== undefined) {
        activeMtpFiles.add(meta.mtpFile)
      }
    }
    const slotsPayload: PersistentRamSlotsMeta = {
      abi: this.profile.prefixCacheAbi,
      context: this.context,
      model_size: modelSize,
      slots: buildSlotMetaEntries(orderedSlots),
    }
    try {
      const jsonPath = join(slotsDir, 'prefix-cache-slots.json')
      if (orderedSlots.length > 0) {
        writeJsonAtomicSync(
          slotsDir,
          '.prefix-cache-slots.json.',
          jsonPath,
          slotsPayload,
        )
      } else {
        safeUnlinkSync(jsonPath)
      }
      cleanupStaleSlotBinsSync(slotsDir, activeFiles, activeMtpFiles, [])
    } catch {}
  }

  hasPendingRamSlotHydration(slotId: number): boolean {
    if (slotId <= 0) {
      return false
    }
    return (
      this.deferredRamSlotBins.some(item => item.slotId === slotId) ||
      this.deferredMtpSlotBins.some(item => item.slotId === slotId)
    )
  }

  hasAnyPendingRamSlotHydration(): boolean {
    return (
      this.deferredRamSlotBins.length > 0 || this.deferredMtpSlotBins.length > 0
    )
  }

  nextPendingRamSlotId(): number | null {
    return (
      this.deferredRamSlotBins[0]?.slotId ??
      this.deferredMtpSlotBins[0]?.slotId ??
      null
    )
  }

  async hydrateWarmGuest(
    bridge: WarmGuestSyncBridge | null = this._warmBridge,
  ): Promise<void> {
    if (bridge === null || this.prefixCacheDir === null) {
      return
    }
    await this.hydrateSlot0IntoWarmGuest(bridge)
    await this.hydrateSlot0MtpIntoWarmGuest(bridge)
  }

  async ensureRamSlotHydrated(
    slotId: number,
    bridge: WarmGuestSyncBridge | null = this._warmBridge,
  ): Promise<boolean> {
    if (slotId <= 0 || bridge === null || this.slotsCacheDir === null) {
      return false
    }
    const slotItem = this.deferredRamSlotBins.find(
      item => item.slotId === slotId,
    )
    const mtpItem = this.deferredMtpSlotBins.find(
      item => item.slotId === slotId,
    )
    if (slotItem === undefined && mtpItem === undefined) {
      return false
    }
    let hydrated = false
    if (slotItem !== undefined) {
      if (await this.hydrateSingleRamSlotBin(slotItem, bridge)) {
        hydrated = true
      }
      this.deferredRamSlotBins = this.deferredRamSlotBins.filter(
        item => item.slotId !== slotId,
      )
    }
    if (mtpItem !== undefined) {
      if (await this.hydrateSingleRamSlotMtpBin(mtpItem, bridge)) {
        hydrated = true
      }
      this.deferredMtpSlotBins = this.deferredMtpSlotBins.filter(
        item => item.slotId !== slotId,
      )
    }
    return hydrated
  }

  async joinPersist(): Promise<void> {
    while (this._pendingJobs.length > 0) {
      await this._persistTail
    }
  }

  async savePersistentPrefixCache(
    lastTokens?: readonly number[] | null,
  ): Promise<boolean> {
    const validated = this.validateSlot0ForSave()
    if (validated === null) {
      return false
    }
    const { cacheDir, highRamFd, modelSize, checkpoint, tokens, slices } =
      validated
    await this.joinPersist()
    const syncResult = await this.syncSlot0OutFromWarmGuest(
      cacheDir,
      checkpoint,
      slices,
    )
    if (syncResult === null) {
      return false
    }
    const stagedBinTmp = syncResult.binTmpPath ?? null
    const payload = this.buildSlot0PersistPayload(
      modelSize,
      checkpoint,
      tokens,
      lastTokens ?? this.lastFullTokens,
      syncResult,
    )
    if (this.asyncPersist) {
      this.enqueuePersist('slot0', () =>
        writePersistentFilesAsync(
          cacheDir,
          highRamFd,
          slices,
          payload,
          syncResult.tmpPath,
          stagedBinTmp,
        ),
      )
      return true
    }
    return writePersistentFilesSync(
      cacheDir,
      highRamFd,
      slices,
      payload,
      syncResult.tmpPath,
      stagedBinTmp,
    )
  }

  async savePersistentRamSlot(
    slotId: number,
    lastTokens: readonly number[] | null = this.pendingFullTokens,
  ): Promise<boolean> {
    const validated = this.validateRamSlotForSave(slotId)
    if (validated === null) {
      return false
    }
    const { cacheDir, highRamFd, modelSize, checkpoint, tokens, slices } =
      validated
    await this.joinPersist()
    const syncResult = await this.syncRamSlotOutFromWarmGuest(
      cacheDir,
      slotId,
      checkpoint,
      slices,
    )
    if (syncResult === null) {
      return false
    }
    const stagedBinTmp = syncResult.binTmpPath ?? null
    const { slotsPayload, evictedSlots } = this.recordPersistedRamSlot(
      slotId,
      modelSize,
      checkpoint,
      tokens,
      syncResult,
      lastTokens,
    )
    if (this.asyncPersist) {
      this.enqueuePersist(
        'ram_slot',
        () =>
          writePersistentRamSlotFilesAsync(
            cacheDir,
            highRamFd,
            slotId,
            slices,
            slotsPayload,
            evictedSlots,
            syncResult.tmpPath,
            stagedBinTmp,
          ),
        slotId,
      )
      return true
    }
    return writePersistentRamSlotFilesSync(
      cacheDir,
      highRamFd,
      slotId,
      slices,
      slotsPayload,
      evictedSlots,
      syncResult.tmpPath,
      stagedBinTmp,
    )
  }

  private commitSlot0Machine(
    skipSlot0Save: boolean,
    skipSlot0: boolean,
  ): {
    readonly checkpoint: number
    readonly tokens: readonly number[]
  } | null {
    if (skipSlot0) {
      const pending = this.machine.pending
      const ramSaveEntry =
        pending !== null && pending.checkpoint > 0
          ? { checkpoint: pending.checkpoint, tokens: pending.tokens }
          : null
      this.machine.invalidate()
      return ramSaveEntry
    }
    this.machine.commit(
      this.context,
      this.prefixModelIdentity,
      this.profile.prefixCacheAbi,
      skipSlot0Save,
    )
    return this.machine.cache
  }

  async commitPrefixCache(): Promise<void> {
    const skipSlot0Save = this.pendingSkipSlot0Save
    this.pendingSkipSlot0Save = false
    const skipSlot0 = this.pendingSkipSlot0 && !this.persistNextCommit
    this.pendingSkipSlot0 = false
    const staticRamSlot = this.pendingStaticRamSlot
    this.pendingStaticRamSlot = 0
    const ramSlotBackfill = this._pendingRamSlotBackfill
    this._pendingRamSlotBackfill = null
    const promotedPersistedSlotId = this._pendingPromotedPersistedSlotId
    this._pendingPromotedPersistedSlotId = 0
    const fullTokensForCommit =
      this.pendingFullTokens !== null ? [...this.pendingFullTokens] : null
    const ramSaveEntry = this.commitSlot0Machine(skipSlot0Save, skipSlot0)
    const cache = this.machine.cache
    this.updateRamSlotsOnCommit(ramSaveEntry)
    const deferWarmSync = this.canDeferWarmSyncFileOut()
    if (
      !skipSlot0Save &&
      !skipSlot0 &&
      this.prefixCacheDir !== null &&
      cache !== null &&
      this.persistNextCommit
    ) {
      if (deferWarmSync) {
        this.scheduleDeferredSlot0Persist(cache)
      } else {
        await this.persistSlot0AfterCommit(cache)
      }
    }
    const staticEntry =
      staticRamSlot > 0 ? this.ramPrefixSlots.get(staticRamSlot) : undefined
    await this.persistStaticRamSlotOrBackfill(
      staticRamSlot,
      staticEntry,
      promotedPersistedSlotId,
      ramSlotBackfill,
      fullTokensForCommit,
      deferWarmSync,
    )
    this.pendingFullTokens = null
  }

  private async persistStaticRamSlotOrBackfill(
    staticRamSlot: number,
    staticEntry: RamPrefixSlotEntry | undefined,
    promotedPersistedSlotId: number,
    ramSlotBackfill: {
      readonly slotId: number
      readonly tokens: number[]
    } | null,
    fullTokensForCommit: number[] | null,
    deferWarmSync: boolean,
  ): Promise<void> {
    if (this.slotsCacheDir === null) {
      return
    }
    if (staticEntry !== undefined) {
      staticEntry.static = true
      const promotedRecord =
        promotedPersistedSlotId > 0
          ? this.persistedRamSlots.get(promotedPersistedSlotId)
          : undefined
      if (promotedRecord !== undefined) {
        promotedRecord.allowPromotion = false
      }
      if (deferWarmSync) {
        this.scheduleDeferredRamSlotPersist(staticRamSlot, fullTokensForCommit)
      } else {
        await this.savePersistentRamSlot(staticRamSlot, fullTokensForCommit)
      }
      return
    }
    if (ramSlotBackfill !== null) {
      this.backfillPersistedRamSlotLastTokens(
        ramSlotBackfill.slotId,
        ramSlotBackfill.tokens,
      )
    }
  }

  async close(): Promise<void> {
    await this.joinPersist()
    this.invalidate()
  }

  private resetPendingSlots(): void {
    this.pendingReuseSlot = 0
    this.pendingSaveRamSlot = 0
    this.pendingSaveCheckpoint2 = 0
    this.pendingSaveRamSlot2 = 0
    this.pendingStaticRamSlot = 0
    this._pendingRamSlotBackfill = null
    this._pendingPromotedPersistedSlotId = 0
  }

  private resetSlot0PersistenceState(): void {
    this.persistentCheckpoint = 0
    this.persistentSlot0Tokens = null
    this.persistentLastTokens = null
    this.allowPersistentPromotion = false
    this.deferredPrefixBin = null
    this.deferredMtpBin = null
  }

  private hasPersistentIoContext(): boolean {
    return (
      this.prefixCacheDir !== null &&
      this.prefixCacheEnabled &&
      this.highRamFd !== null &&
      this.checkpointMarkerOffset !== null &&
      this.prefixModelIdentity !== null
    )
  }

  private hasPersistentSlotsIoContext(): boolean {
    return (
      this.slotsCacheDir !== null &&
      this.prefixCacheEnabled &&
      this.highRamFd !== null &&
      this.checkpointMarkerOffset !== null &&
      this.prefixModelIdentity !== null
    )
  }

  private currentModelIdentityMatches(): boolean {
    if (this.modelPath === null) {
      return false
    }
    try {
      const current = getModelIdentity(this.modelPath)
      if (
        this.streamingWeights &&
        Array.isArray(this.prefixModelIdentity) &&
        this.prefixModelIdentity.length >= 3
      ) {
        return (
          current[0] === this.prefixModelIdentity[0] &&
          current[1] === this.prefixModelIdentity[1] &&
          current[2] === this.prefixModelIdentity[2]
        )
      }
      return modelIdentityEquals(current, this.prefixModelIdentity)
    } catch {
      return false
    }
  }

  private selectLruRamSlotVictim(
    reuseSlot: number,
    excludeSlot: number,
  ): number {
    const slotIds = this.profile.cache.ramSlotIds
    let candidates: readonly number[] = slotIds.filter(
      s => s !== reuseSlot && s !== excludeSlot,
    )
    if (candidates.length === 0) {
      const nonExcluded = slotIds.filter(s => s !== excludeSlot)
      candidates = nonExcluded.length > 0 ? nonExcluded : slotIds
    }
    let victim = candidates[0] ?? 1
    let minLastUsed = this.ramPrefixSlots.get(victim)?.lastUsed ?? 0
    for (let i = 1; i < candidates.length; i++) {
      const candidate = candidates[i]!
      const lastUsed = this.ramPrefixSlots.get(candidate)?.lastUsed ?? 0
      if (lastUsed < minLastUsed) {
        minLastUsed = lastUsed
        victim = candidate
      }
    }
    return victim
  }

  private selectReuseHit(tokens: readonly number[]): ReuseSelection {
    const cache = this.machine.cache
    const slot0Cp =
      this.prefixCacheHits(tokens) && cache !== null ? cache.checkpoint : 0
    const ramHit = this.bestRamSlotHit(tokens)
    if (ramHit.checkpoint > slot0Cp) {
      this.lastPrefixMismatchAt = null
      return { reuse: ramHit.checkpoint, reuseSlot: ramHit.slotId }
    }
    if (slot0Cp > 0) {
      this.lastPrefixMismatchAt = null
      return { reuse: slot0Cp, reuseSlot: 0 }
    }
    if (
      cache !== null &&
      Number.isInteger(cache.checkpoint) &&
      cache.checkpoint > 0
    ) {
      this.lastPrefixMismatchAt = tokenLcp(tokens, cache.tokens)
    } else {
      this.lastPrefixMismatchAt = null
    }
    return { reuse: 0, reuseSlot: 0 }
  }

  private resolveSaveTarget(
    tokens: readonly number[],
    fullSave: number,
    reuse: number,
    reuseSlot: number,
    alignedStatic: number,
  ): SaveTargetDecision {
    const checkpointTokens = this.profile.prefixCheckpointTokens
    if (reuse > 0) {
      if (
        reuseSlot === 0 &&
        this.prefixCacheDir !== null &&
        this.allowPersistentPromotion &&
        this.persistentLastTokens !== null &&
        this.persistentCheckpoint === reuse
      ) {
        const empLcp = tokenLcp(tokens, this.persistentLastTokens)
        const empCp = Math.min(
          alignCheckpointDown(empLcp, checkpointTokens),
          fullSave,
        )
        if (empCp > reuse) {
          return { save: empCp, persistNextCommit: true }
        }
      }
      return { save: fullSave, persistNextCommit: false }
    }
    if (this.prefixCacheDir !== null) {
      const mismatchCp =
        this.lastPrefixMismatchAt !== null
          ? alignCheckpointDown(this.lastPrefixMismatchAt, checkpointTokens)
          : 0
      const targetCp = Math.min(Math.max(alignedStatic, mismatchCp), fullSave)
      let save = fullSave
      if (!this._canUseWarmGuest() && targetCp >= checkpointTokens) {
        save = targetCp
      }
      const persistNextCommit =
        save > this.persistentCheckpoint ||
        (this.persistentCheckpoint === 0 && save >= FIRST_PERSIST_MIN_TOKENS)
      return { save, persistNextCommit }
    }
    return { save: fullSave, persistNextCommit: false }
  }

  private findPromotablePersistedRamSlot(
    reuseSlot: number,
    reuse: number,
    tokens: readonly number[],
  ): readonly [number, PersistedRamSlotRecord] | null {
    if (this.slotsCacheDir === null || reuseSlot <= 0 || reuse <= 0) {
      return null
    }
    const direct = this.persistedRamSlots.get(reuseSlot)
    if (
      direct !== undefined &&
      direct.allowPromotion === true &&
      direct.checkpoint === reuse &&
      tokensEqualPrefix(tokens, direct.tokens, reuse)
    ) {
      return [reuseSlot, direct]
    }
    for (const [slotId, record] of this.persistedRamSlots) {
      if (
        record.allowPromotion === true &&
        record.checkpoint === reuse &&
        tokensEqualPrefix(tokens, record.tokens, reuse)
      ) {
        return [slotId, record]
      }
    }
    return null
  }

  private planPersistedRamSlotPromotion(
    tokens: readonly number[],
    save: number,
    reuse: number,
    reuseSlot: number,
  ): boolean {
    const match = this.findPromotablePersistedRamSlot(reuseSlot, reuse, tokens)
    if (match === null) {
      return false
    }
    const [persistedSlotId, persistedRecord] = match
    if (
      persistedRecord.lastTokens === undefined ||
      persistedRecord.lastTokens === null
    ) {
      if (save > reuse && save <= this.ramPrefixMaxTokens) {
        this._pendingRamSlotBackfill = {
          slotId: persistedSlotId,
          tokens: [...tokens],
        }
      }
      return false
    }
    const empLcp = tokenLcp(tokens, persistedRecord.lastTokens)
    const empCp = Math.min(
      alignCheckpointDown(empLcp, this.profile.prefixCheckpointTokens),
      save,
    )
    if (empCp <= reuse || empCp > this.ramPrefixMaxTokens) {
      return false
    }
    if (empCp === save && this.pendingSaveRamSlot > 0) {
      this.pendingStaticRamSlot = this.pendingSaveRamSlot
      this._pendingPromotedPersistedSlotId = persistedSlotId
      return true
    }
    if (empCp < save) {
      const slot2 = this.chooseRamSaveSlot(
        tokens,
        empCp,
        reuseSlot,
        this.pendingSaveRamSlot,
      )
      if (slot2 > 0) {
        this.pendingSaveCheckpoint2 = empCp
        this.pendingSaveRamSlot2 = slot2
        this.pendingStaticRamSlot = slot2
        this._pendingPromotedPersistedSlotId = persistedSlotId
        return true
      }
      return false
    }
    return false
  }

  private planDualRamSlots(
    tokens: readonly number[],
    save: number,
    reuse: number,
    reuseSlot: number,
    alignedStatic: number,
  ): void {
    this.pendingReuseSlot = reuseSlot
    this.pendingSaveRamSlot =
      reuseSlot === 0 && reuse > 0 && reuse === save && !this.persistNextCommit
        ? 0
        : this.chooseRamSaveSlot(tokens, save, reuseSlot)
    this.pendingSaveCheckpoint2 = 0
    this.pendingSaveRamSlot2 = 0
    this.pendingStaticRamSlot = 0
    this._pendingRamSlotBackfill = null
    this._pendingPromotedPersistedSlotId = 0
    if (!this._canUseWarmGuest()) {
      return
    }
    if (this.planPersistedRamSlotPromotion(tokens, save, reuse, reuseSlot)) {
      return
    }
    if (
      reuse < alignedStatic &&
      alignedStatic < save &&
      alignedStatic <= this.ramPrefixMaxTokens
    ) {
      const slot2 = this.chooseRamSaveSlot(
        tokens,
        alignedStatic,
        reuseSlot,
        this.pendingSaveRamSlot,
      )
      if (slot2 > 0) {
        this.pendingSaveCheckpoint2 = alignedStatic
        this.pendingSaveRamSlot2 = slot2
        this.pendingStaticRamSlot = slot2
      }
      return
    }
    if (
      alignedStatic > 0 &&
      alignedStatic === save &&
      alignedStatic <= this.ramPrefixMaxTokens &&
      this.pendingSaveRamSlot > 0
    ) {
      this.pendingStaticRamSlot = this.pendingSaveRamSlot
    }
  }

  private mapStorageSpecsToSlices(
    specs: ReadonlyArray<readonly [number, number, ShuffleStride?]>,
  ): CacheSliceSpec[] | null {
    const result: CacheSliceSpec[] = []
    for (const [storageOffset, size, shuffle] of specs) {
      const segments = this.cacheStorageSegments(
        storageOffset,
        size,
        shuffle ?? 0,
      )
      if (segments === null) {
        return null
      }
      result.push({ size, segments })
    }
    return result
  }

  private loadSlot0FromDisk(): {
    readonly shouldLoadSlots: boolean
    readonly loadedInlineSlots: boolean
  } {
    const cacheDir = this.prefixCacheDir!
    const modelSize = modelSizeFromIdentity(this.prefixModelIdentity)
    if (modelSize === null) {
      return { shouldLoadSlots: false, loadedInlineSlots: false }
    }
    const jsonPath = join(cacheDir, 'prefix-cache.json')
    const binPath = join(cacheDir, 'prefix-cache.bin')
    let loadedInlineSlots = false
    try {
      const meta = parseSlot0Meta(
        readRegularJsonSync(jsonPath),
        this.context,
        modelSize,
        this.profile.prefixCacheAbi,
        this.vocabSize,
      )
      if (meta === null) {
        return { shouldLoadSlots: false, loadedInlineSlots: false }
      }
      const slices = this.prefixCacheSlices(meta.checkpoint)
      if (slices === null) {
        return { shouldLoadSlots: false, loadedInlineSlots: false }
      }
      if (
        !this.loadSlot0BinFile(binPath, meta.checkpoint, slices, meta.encoding)
      ) {
        return { shouldLoadSlots: false, loadedInlineSlots: false }
      }
      this.maybeDeferSlot0MtpBin(cacheDir, meta)
      this.machine.setCache({
        abi: this.profile.prefixCacheAbi,
        context: this.context,
        model: this.prefixModelIdentity,
        checkpoint: meta.checkpoint,
        tokens: [...meta.tokens],
      })
      this.persistentCheckpoint = meta.checkpoint
      this.persistentSlot0Tokens = [...meta.tokens]
      this.persistentLastTokens = meta.persistentLastTokens
      this.allowPersistentPromotion = meta.persistentLastTokens !== null
      if (
        meta.inlineRamSlots !== null &&
        meta.inlineRamSlots.length > 0 &&
        this.profile.cache.ramCacheSlots > 0
      ) {
        this.deferredRamSlotBins = []
        this.deferredMtpSlotBins = []
        this.persistedRamSlots.clear()
        this.persistedRamSlotSeq = 0
        this.hydrateRamSlotsFromMeta(cacheDir, meta.inlineRamSlots, {
          merge: false,
          allowPrune: false,
        })
        loadedInlineSlots = true
      }
    } catch {
      this.machine.invalidate()
      this.resetSlot0PersistenceState()
    }
    return { shouldLoadSlots: true, loadedInlineSlots }
  }

  private loadSlot0BinFile(
    binPath: string,
    checkpoint: number,
    slices: readonly CacheSliceSpec[],
    encoding?: PrefixCacheEncoding,
  ): boolean {
    const expectedBytes = sumSliceSizes(slices)
    const binFd = openSync(binPath, 'r')
    try {
      const st = fstatSync(binFd)
      if (!st.isFile() || st.size !== expectedBytes) {
        return false
      }
      if (this._canUseWarmGuest()) {
        this.deferredPrefixBin =
          encoding !== undefined
            ? { binPath, checkpoint, encoding }
            : { binPath, checkpoint }
      } else {
        copyBinFdToHighRamSync(
          binFd,
          this.highRamFd!,
          slices,
          'Truncated prefix cache binary',
          encoding === 'shuffle-v1',
        )
        writeCheckpointMarkerSync(
          this.highRamFd!,
          this.checkpointMarkerOffset!,
          checkpoint,
        )
      }
      return true
    } finally {
      try {
        closeSync(binFd)
      } catch {}
    }
  }

  private maybeDeferSlot0MtpBin(cacheDir: string, meta: ParsedSlot0Meta): void {
    if (
      this.deferredPrefixBin === null ||
      !this._isMtpActive() ||
      meta.mtpFile !== 'mtp-cache.bin' ||
      meta.mtpTokens !== meta.checkpoint
    ) {
      return
    }
    const mtpSlices = mtpSlot0Slices(
      this.context,
      meta.checkpoint,
      this.profile,
    )
    if (mtpSlices === null) {
      return
    }
    const expectedMtpBytes = sumByteRanges(mtpSlices)
    const mtpPath = join(cacheDir, 'mtp-cache.bin')
    if (
      meta.mtpBytes === expectedMtpBytes &&
      validateMtpBinFile(mtpPath, expectedMtpBytes, meta.checkpoint)
    ) {
      this.deferredMtpBin = { binPath: mtpPath, checkpoint: meta.checkpoint }
    }
  }

  private hydrateRamSlotsFromMeta(
    cacheDir: string,
    rawSlots: readonly unknown[],
    options: { readonly merge?: boolean; readonly allowPrune?: boolean } = {},
  ): void {
    const merge = options.merge === true
    const allowPrune = options.allowPrune !== false
    const seenSlots = new Set<number>(
      merge ? this.persistedRamSlots.keys() : [],
    )
    let loaded = merge ? this.persistedRamSlots.size : 0
    let prunedStale = false
    for (const item of rawSlots) {
      if (loaded >= PERSISTENT_RAM_SLOT_LIMIT) {
        prunedStale = true
        break
      }
      const parsed = parseRamSlotItem(
        item,
        seenSlots,
        this.profile.cache.ramCacheSlots,
        this.vocabSize,
      )
      if (parsed === null || this.isPrefixOfPersistedSlot0(parsed.tokens)) {
        prunedStale = true
        continue
      }
      const loadedSlotId = this.loadSingleRamSlotFromDisk(
        cacheDir,
        parsed,
        merge,
      )
      if (loadedSlotId === null) {
        prunedStale = true
        continue
      }
      seenSlots.add(loadedSlotId)
      loaded += 1
    }
    if (allowPrune && prunedStale) {
      this.prunePersistentRamSlotFiles(seenSlots)
    }
  }

  private hasLiveRamSlotMatch(
    checkpoint: number,
    tokens: readonly number[],
  ): boolean {
    for (const existing of this.ramPrefixSlots.values()) {
      if (
        existing.checkpoint === checkpoint &&
        existing.tokens.length === checkpoint &&
        tokensEqualPrefix(existing.tokens, tokens, checkpoint)
      ) {
        return true
      }
    }
    return false
  }

  private resolveMergeTargetSlotId(preferredSlotId: number): number | null {
    if (!this.ramPrefixSlots.has(preferredSlotId)) {
      return preferredSlotId
    }
    for (const candidate of this.profile.cache.ramSlotIds) {
      if (!this.ramPrefixSlots.has(candidate)) {
        return candidate
      }
    }
    return null
  }

  private recordMergedPersistedRamSlot(item: ParsedRamSlotItem): void {
    if (
      this.persistedRamSlots.has(item.slotId) ||
      this.hasPersistedRamSlotMatch(item.checkpoint, item.tokens)
    ) {
      return
    }
    const mtpName = `mtp-slot-${item.slotId}.bin`
    const mtpMeta =
      item.mtpFile === mtpName &&
      typeof item.mtpBytes === 'number' &&
      Number.isInteger(item.mtpBytes) &&
      item.mtpBytes > 0 &&
      item.mtpTokens === item.checkpoint
        ? {
            mtpFile: mtpName,
            mtpBytes: item.mtpBytes,
            mtpTokens: item.checkpoint,
          }
        : {}
    this.persistedRamSlotSeq += 1
    this.persistedRamSlots.set(item.slotId, {
      checkpoint: item.checkpoint,
      tokens: [...item.tokens],
      order: this.persistedRamSlotSeq,
      lastTokens: item.lastTokens,
      allowPromotion: true,
      ...(item.encoding !== undefined ? { encoding: item.encoding } : {}),
      ...mtpMeta,
    })
  }

  private loadSingleRamSlotFromDisk(
    cacheDir: string,
    item: ParsedRamSlotItem,
    merge = false,
  ): number | null {
    if (merge && this.hasLiveRamSlotMatch(item.checkpoint, item.tokens)) {
      this.recordMergedPersistedRamSlot(item)
      return item.slotId
    }
    const targetSlotId = merge
      ? this.resolveMergeTargetSlotId(item.slotId)
      : item.slotId
    if (targetSlotId === null) {
      return null
    }
    const slices = this.ramSlotCacheSlices(targetSlotId, item.checkpoint)
    if (slices === null) {
      return null
    }
    const binPath = join(cacheDir, `prefix-slot-${item.slotId}.bin`)
    if (
      !this.loadRamSlotBinFile(
        targetSlotId,
        binPath,
        item.checkpoint,
        slices,
        item.encoding,
      )
    ) {
      return null
    }
    const mtpMeta =
      targetSlotId === item.slotId
        ? this.maybeDeferRamSlotMtpBin(cacheDir, item)
        : {}
    this.ramPrefixClock += 1
    this.ramPrefixSlots.set(targetSlotId, {
      checkpoint: item.checkpoint,
      tokens: [...item.tokens],
      lastUsed: this.ramPrefixClock,
      static: true,
    })
    this.persistedRamSlotSeq += 1
    const record: PersistedRamSlotRecord = {
      checkpoint: item.checkpoint,
      tokens: [...item.tokens],
      order: this.persistedRamSlotSeq,
      lastTokens: item.lastTokens,
      allowPromotion: true,
      ...(item.encoding !== undefined ? { encoding: item.encoding } : {}),
      ...mtpMeta,
    }
    this.persistedRamSlots.set(item.slotId, record)
    return item.slotId
  }

  private loadRamSlotBinFile(
    slotId: number,
    binPath: string,
    checkpoint: number,
    slices: readonly CacheSliceSpec[],
    encoding?: PrefixCacheEncoding,
  ): boolean {
    const expectedBytes = sumSliceSizes(slices)
    let binFd: number | null = null
    try {
      binFd = openSync(binPath, 'r')
      const st = fstatSync(binFd)
      if (!st.isFile() || st.size !== expectedBytes) {
        return false
      }
      if (this._canUseWarmGuest()) {
        this.deferredRamSlotBins.push(
          encoding !== undefined
            ? { slotId, binPath, checkpoint, encoding }
            : { slotId, binPath, checkpoint },
        )
      } else {
        copyBinFdToHighRamSync(
          binFd,
          this.highRamFd!,
          slices,
          'Truncated RAM slot prefix cache binary',
          encoding === 'shuffle-v1',
        )
      }
      return true
    } catch {
      return false
    } finally {
      if (binFd !== null) {
        try {
          closeSync(binFd)
        } catch {}
      }
    }
  }

  private maybeDeferRamSlotMtpBin(
    cacheDir: string,
    item: ParsedRamSlotItem,
  ): { mtpFile?: string; mtpBytes?: number; mtpTokens?: number } {
    const mtpName = `mtp-slot-${item.slotId}.bin`
    if (
      !this._canUseWarmGuest() ||
      !this._isMtpActive() ||
      item.mtpFile !== mtpName ||
      item.mtpTokens !== item.checkpoint
    ) {
      return {}
    }
    const mtpSlices = mtpRamSlotSlices(
      this.context,
      item.slotId,
      item.checkpoint,
      this.profile,
    )
    if (mtpSlices === null) {
      return {}
    }
    const expectedBytes = sumByteRanges(mtpSlices)
    const mtpPath = join(cacheDir, mtpName)
    if (
      item.mtpBytes !== expectedBytes ||
      !validateMtpBinFile(mtpPath, expectedBytes, item.checkpoint)
    ) {
      return {}
    }
    this.deferredMtpSlotBins.push({
      slotId: item.slotId,
      binPath: mtpPath,
      checkpoint: item.checkpoint,
    })
    return {
      mtpFile: mtpName,
      mtpBytes: expectedBytes,
      mtpTokens: item.checkpoint,
    }
  }

  private async hydrateSlot0IntoWarmGuest(
    bridge: WarmGuestSyncBridge,
  ): Promise<void> {
    const cache = this.machine.cache
    if (
      this.highRamFd === null ||
      cache === null ||
      !Number.isInteger(cache.checkpoint) ||
      cache.checkpoint <= 0
    ) {
      return
    }
    const slices = this.prefixCacheSlices(cache.checkpoint)
    if (slices === null) {
      return
    }
    const deferred = this.deferredPrefixBin
    if (deferred !== null && deferred.checkpoint === cache.checkpoint) {
      const segs = flattenSliceSegments(slices)
      const wireSlices =
        deferred.encoding === 'shuffle-v1' ? segs : stripSliceShuffle(segs)
      const ok = await bridge.syncFileIn(
        deferred.binPath,
        wireSlices,
        deferred.checkpoint,
      )
      if (!ok) {
        throw new AdapterError(
          'Failed to sync prefix cache into warm guest',
          502,
          'guest_error',
        )
      }
      this.deferredPrefixBin = null
      return
    }
    const ranges: ByteRange[] = [
      [0, 4],
      ...stripSliceShuffle(flattenSliceSegments(slices)),
    ]
    const ok = await bridge.syncInBatch(ranges)
    if (!ok) {
      throw new AdapterError(
        'Failed to sync prefix cache into warm guest',
        502,
        'guest_error',
      )
    }
  }

  private clearPendingRamSlotHydration(slotId: number): void {
    if (slotId <= 0) {
      return
    }
    if (this.deferredRamSlotBins.length > 0) {
      this.deferredRamSlotBins = this.deferredRamSlotBins.filter(
        item => item.slotId !== slotId,
      )
    }
    if (this.deferredMtpSlotBins.length > 0) {
      this.deferredMtpSlotBins = this.deferredMtpSlotBins.filter(
        item => item.slotId !== slotId,
      )
    }
  }

  private async hydrateSingleRamSlotBin(
    item: DeferredRamSlotBin,
    bridge: WarmGuestSyncBridge,
  ): Promise<boolean> {
    const slotSlices = this.ramSlotCacheSlices(item.slotId, item.checkpoint)
    if (slotSlices === null) {
      return false
    }
    const segs = flattenSliceSegments(slotSlices)
    const wireSlices =
      item.encoding === 'shuffle-v1' ? segs : stripSliceShuffle(segs)
    const ok = await bridge.syncFileIn(item.binPath, wireSlices, 0)
    if (!ok) {
      throw new AdapterError(
        `Failed to sync RAM slot ${item.slotId} prefix cache into warm guest`,
        502,
        'guest_error',
      )
    }
    return true
  }

  private async hydrateSingleRamSlotMtpBin(
    item: DeferredMtpSlotBin,
    bridge: WarmGuestSyncBridge,
  ): Promise<boolean> {
    if (!this._isMtpActive()) {
      return false
    }
    const mtpSlices = mtpRamSlotSlices(
      this.context,
      item.slotId,
      item.checkpoint,
      this.profile,
    )
    if (mtpSlices === null) {
      return false
    }
    await bridge.syncDraftInSlices(item.binPath, mtpSlices)
    return true
  }

  private async hydrateSlot0MtpIntoWarmGuest(
    bridge: WarmGuestSyncBridge,
  ): Promise<void> {
    if (!this._isMtpActive()) {
      return
    }
    const cache = this.machine.cache
    const deferredMtp = this.deferredMtpBin
    if (
      deferredMtp !== null &&
      cache !== null &&
      deferredMtp.checkpoint === cache.checkpoint
    ) {
      const mtpSlices = mtpSlot0Slices(
        this.context,
        deferredMtp.checkpoint,
        this.profile,
      )
      if (mtpSlices !== null) {
        await bridge.syncDraftInSlices(deferredMtp.binPath, mtpSlices)
      }
      this.deferredMtpBin = null
    }
  }

  private async stageMtpSlicesOut(
    targetDir: string,
    prefixName: string,
    mtpSlices: readonly ByteRange[] | null,
    expectedTokens: number,
  ): Promise<StagedMtpResult> {
    const bridge = this._warmBridge
    if (
      !this._isMtpActive() ||
      bridge === null ||
      !bridge.isWarmAlive() ||
      mtpSlices === null ||
      mtpSlices.length === 0
    ) {
      return { tmpPath: null, bytes: 0 }
    }
    const expectedBytes = sumByteRanges(mtpSlices)
    let tmpPath: string | null = null
    try {
      mkdirSync(targetDir, { recursive: true, mode: 0o700 })
      tmpPath = makeTempPath(targetDir, `.${prefixName}.`)
      const fd = openSync(tmpPath, 'wx', 0o600)
      try {
        fchmodSync(fd, 0o600)
      } finally {
        closeSync(fd)
      }
      const ok = await bridge.syncDraftOutSlices(tmpPath, mtpSlices)
      if (ok && validateMtpBinFile(tmpPath, expectedBytes, expectedTokens)) {
        return { tmpPath, bytes: expectedBytes }
      }
    } catch {}
    safeUnlinkSync(tmpPath)
    return { tmpPath: null, bytes: 0 }
  }

  private validateSlot0ForSave(): {
    cacheDir: string
    highRamFd: number
    modelSize: number
    checkpoint: number
    tokens: number[]
    slices: CacheSliceSpec[]
  } | null {
    const cache = this.machine.cache
    if (!this.hasPersistentIoContext() || cache === null) {
      return null
    }
    const modelSize = modelSizeFromIdentity(this.prefixModelIdentity)
    if (
      modelSize === null ||
      cache.abi !== this.profile.prefixCacheAbi ||
      cache.context !== this.context ||
      !modelIdentityEquals(cache.model, this.prefixModelIdentity) ||
      !Number.isInteger(cache.checkpoint) ||
      cache.tokens.length !== cache.checkpoint
    ) {
      return null
    }
    const slices = this.prefixCacheSlices(cache.checkpoint)
    if (slices === null) {
      return null
    }
    return {
      cacheDir: this.prefixCacheDir!,
      highRamFd: this.highRamFd!,
      modelSize,
      checkpoint: cache.checkpoint,
      tokens: cache.tokens,
      slices,
    }
  }

  private async syncSlot0OutFromWarmGuest(
    cacheDir: string,
    checkpoint: number,
    slices: readonly CacheSliceSpec[],
  ): Promise<StagedMtpResult | null> {
    const bridge = this._warmBridge
    if (bridge === null || !bridge.isWarmAlive()) {
      return { tmpPath: null, bytes: 0, binTmpPath: null }
    }
    let binTmpPath: string | null = null
    if (typeof bridge.syncFileOut === 'function') {
      binTmpPath = await stageBinViaSyncFileOut(
        cacheDir,
        '.prefix-cache.bin.',
        slices,
        bridge.syncFileOut.bind(bridge),
      )
      if (binTmpPath === null) {
        return null
      }
    } else {
      const ranges: ByteRange[] = [[0, 4], ...flattenSliceSegments(slices)]
      const synced = await bridge.syncOutBatch(ranges)
      if (!synced) {
        return null
      }
    }
    if (!this._isMtpActive()) {
      return { tmpPath: null, bytes: 0, binTmpPath }
    }
    const mtp = await this.stageMtpSlicesOut(
      cacheDir,
      'mtp-cache.bin',
      mtpSlot0Slices(this.context, checkpoint, this.profile),
      checkpoint,
    )
    return { ...mtp, binTmpPath }
  }

  private buildSlot0PersistPayload(
    modelSize: number,
    checkpoint: number,
    tokens: readonly number[],
    lastTokens: readonly number[] | null,
    stagedMtp: StagedMtpResult,
  ): PersistentPrefixMeta {
    const payload: PersistentPrefixMeta = {
      abi: this.profile.prefixCacheAbi,
      context: this.context,
      model_size: modelSize,
      checkpoint,
      tokens: [...tokens],
    }
    if (stagedMtp.binTmpPath !== null && stagedMtp.binTmpPath !== undefined) {
      payload.encoding = 'shuffle-v1'
    }
    if (stagedMtp.tmpPath !== null && stagedMtp.bytes > 0) {
      payload.mtp_file = 'mtp-cache.bin'
      payload.mtp_bytes = stagedMtp.bytes
      payload.mtp_tokens = checkpoint
    }
    if (
      lastTokens !== null &&
      lastTokens.length >= checkpoint &&
      isValidTokenList(lastTokens, this.vocabSize)
    ) {
      payload.last_tokens = [...lastTokens]
    }
    return payload
  }

  private validateRamSlotForSave(slotId: number): {
    cacheDir: string
    highRamFd: number
    modelSize: number
    checkpoint: number
    tokens: number[]
    slices: CacheSliceSpec[]
  } | null {
    if (!this.hasPersistentSlotsIoContext()) {
      return null
    }
    const modelSize = modelSizeFromIdentity(this.prefixModelIdentity)
    const entry = this.ramPrefixSlots.get(slotId)
    if (
      modelSize === null ||
      entry === undefined ||
      !Number.isInteger(entry.checkpoint) ||
      entry.tokens.length !== entry.checkpoint
    ) {
      return null
    }
    if (
      this.isPrefixOfPersistedSlot0(entry.tokens) ||
      this.hasPersistedRamSlotMatch(entry.checkpoint, entry.tokens)
    ) {
      return null
    }
    const slices = this.ramSlotCacheSlices(slotId, entry.checkpoint)
    if (slices === null) {
      return null
    }
    return {
      cacheDir: this.slotsCacheDir!,
      highRamFd: this.highRamFd!,
      modelSize,
      checkpoint: entry.checkpoint,
      tokens: entry.tokens,
      slices,
    }
  }

  private hasPersistedRamSlotMatch(
    checkpoint: number,
    tokens: readonly number[],
  ): boolean {
    for (const existing of this.persistedRamSlots.values()) {
      if (
        existing.checkpoint === checkpoint &&
        existing.tokens.length === checkpoint &&
        tokensEqualPrefix(existing.tokens, tokens, checkpoint)
      ) {
        return true
      }
    }
    return false
  }

  private async syncRamSlotOutFromWarmGuest(
    cacheDir: string,
    slotId: number,
    checkpoint: number,
    slices: readonly CacheSliceSpec[],
  ): Promise<StagedMtpResult | null> {
    const bridge = this._warmBridge
    if (bridge === null || !bridge.isWarmAlive()) {
      return { tmpPath: null, bytes: 0, binTmpPath: null }
    }
    let binTmpPath: string | null = null
    if (typeof bridge.syncFileOut === 'function') {
      binTmpPath = await stageBinViaSyncFileOut(
        cacheDir,
        `.prefix-slot-${slotId}.bin.`,
        slices,
        bridge.syncFileOut.bind(bridge),
      )
      if (binTmpPath === null) {
        return null
      }
    } else {
      const synced = await bridge.syncOutBatch(flattenSliceSegments(slices))
      if (!synced) {
        return null
      }
    }
    if (!this._isMtpActive()) {
      return { tmpPath: null, bytes: 0, binTmpPath }
    }
    const mtp = await this.stageMtpSlicesOut(
      cacheDir,
      `mtp-slot-${slotId}.bin`,
      mtpRamSlotSlices(this.context, slotId, checkpoint, this.profile),
      checkpoint,
    )
    return { ...mtp, binTmpPath }
  }

  private recordPersistedRamSlot(
    slotId: number,
    modelSize: number,
    checkpoint: number,
    tokens: readonly number[],
    stagedMtp: StagedMtpResult,
    lastTokens: readonly number[] | null = null,
  ): { slotsPayload: PersistentRamSlotsMeta; evictedSlots: number[] } {
    this.persistedRamSlotSeq += 1
    const validLastTokens =
      lastTokens !== null &&
      lastTokens.length >= checkpoint &&
      isValidTokenList(lastTokens, this.vocabSize) &&
      tokensEqualPrefix(lastTokens, tokens, checkpoint)
        ? [...lastTokens]
        : null
    const slotRecord: PersistedRamSlotRecord = {
      checkpoint,
      tokens: [...tokens],
      order: this.persistedRamSlotSeq,
      lastTokens: validLastTokens,
      allowPromotion: false,
    }
    if (stagedMtp.binTmpPath !== null && stagedMtp.binTmpPath !== undefined) {
      slotRecord.encoding = 'shuffle-v1'
    }
    if (stagedMtp.tmpPath !== null && stagedMtp.bytes > 0) {
      slotRecord.mtpFile = `mtp-slot-${slotId}.bin`
      slotRecord.mtpBytes = stagedMtp.bytes
      slotRecord.mtpTokens = checkpoint
    }
    this.persistedRamSlots.set(slotId, slotRecord)
    this.clearPendingRamSlotHydration(slotId)
    const evictedSlots: number[] = []
    while (this.persistedRamSlots.size > PERSISTENT_RAM_SLOT_LIMIT) {
      const oldestSlot = findOldestPersistedSlotId(this.persistedRamSlots)
      if (oldestSlot === null) {
        break
      }
      this.persistedRamSlots.delete(oldestSlot)
      if (oldestSlot !== slotId) {
        evictedSlots.push(oldestSlot)
        if (this.hasPendingRamSlotHydration(oldestSlot)) {
          this.ramPrefixSlots.delete(oldestSlot)
          this.clearPendingRamSlotHydration(oldestSlot)
        }
      }
    }
    const orderedSlots = [...this.persistedRamSlots.entries()].toSorted(
      (a, b) => a[1].order - b[1].order,
    )
    const slotsPayload: PersistentRamSlotsMeta = {
      abi: this.profile.prefixCacheAbi,
      context: this.context,
      model_size: modelSize,
      slots: buildSlotMetaEntries(orderedSlots),
    }
    return { slotsPayload, evictedSlots }
  }

  private enqueuePersist(
    kind: 'slot0' | 'ram_slot',
    run: () => Promise<boolean>,
    slotId?: number,
  ): PersistJob {
    const jobPromise = this._persistTail.then(async () => {
      try {
        return await run()
      } catch {
        return false
      }
    })
    const job: PersistJob =
      slotId === undefined
        ? { kind, promise: jobPromise }
        : { kind, slotId, promise: jobPromise }
    this._pendingJobs.push(job)
    this._persistTail = jobPromise.then(() => {
      const idx = this._pendingJobs.indexOf(job)
      if (idx >= 0) {
        this._pendingJobs.splice(idx, 1)
      }
    })
    return job
  }

  private updateRamSlotsOnCommit(
    cache: {
      readonly checkpoint: number
      readonly tokens: readonly number[]
    } | null,
  ): void {
    const reusedEntry = this.ramPrefixSlots.get(this.pendingReuseSlot)
    if (reusedEntry !== undefined) {
      this.ramPrefixClock += 1
      reusedEntry.lastUsed = this.ramPrefixClock
    }
    if (
      this.pendingSaveRamSlot > 0 &&
      cache !== null &&
      cache.checkpoint > 0 &&
      cache.checkpoint <= this.ramPrefixMaxTokens
    ) {
      this.ramPrefixClock += 1
      this.ramPrefixSlots.set(this.pendingSaveRamSlot, {
        checkpoint: cache.checkpoint,
        tokens: [...cache.tokens],
        lastUsed: this.ramPrefixClock,
      })
      this.clearPendingRamSlotHydration(this.pendingSaveRamSlot)
    }
    const fullTokens = this.pendingFullTokens
    if (
      this.pendingSaveRamSlot2 > 0 &&
      this.pendingSaveCheckpoint2 > 0 &&
      this.pendingSaveCheckpoint2 <= this.ramPrefixMaxTokens &&
      fullTokens !== null &&
      fullTokens.length > this.pendingSaveCheckpoint2
    ) {
      this.ramPrefixClock += 1
      this.ramPrefixSlots.set(this.pendingSaveRamSlot2, {
        checkpoint: this.pendingSaveCheckpoint2,
        tokens: fullTokens.slice(0, this.pendingSaveCheckpoint2),
        lastUsed: this.ramPrefixClock,
        static: true,
      })
      this.clearPendingRamSlotHydration(this.pendingSaveRamSlot2)
    }
    this.pendingReuseSlot = 0
    this.pendingSaveRamSlot = 0
    this.pendingSaveCheckpoint2 = 0
    this.pendingSaveRamSlot2 = 0
  }

  private canDeferWarmSyncFileOut(): boolean {
    return (
      this.asyncPersist &&
      this._warmBridge !== null &&
      this._warmBridge.isWarmAlive() &&
      typeof this._warmBridge.syncFileOut === 'function'
    )
  }

  private pruneRedundantPersistedRamSlots(): void {
    const redundantSlots: number[] = []
    for (const [slotId, slotMeta] of this.persistedRamSlots) {
      if (this.isPrefixOfPersistedSlot0(slotMeta.tokens)) {
        redundantSlots.push(slotId)
      }
    }
    if (redundantSlots.length > 0) {
      for (const slotId of redundantSlots) {
        this.persistedRamSlots.delete(slotId)
        if (this.hasPendingRamSlotHydration(slotId)) {
          this.ramPrefixSlots.delete(slotId)
          this.clearPendingRamSlotHydration(slotId)
        }
      }
      this.prunePersistentRamSlotFiles(new Set(this.persistedRamSlots.keys()))
    }
  }

  private scheduleDeferredSlot0Persist(cache: PrefixCacheEntry): void {
    const validated = this.validateSlot0ForSave()
    if (validated === null) {
      return
    }
    const { cacheDir, highRamFd, modelSize, checkpoint, slices } = validated
    const tokens = [...validated.tokens]
    const lastTokens =
      this.pendingFullTokens !== null ? [...this.pendingFullTokens] : null
    this.lastFullTokens = lastTokens !== null ? [...lastTokens] : null

    const prevCheckpoint = this.persistentCheckpoint
    const prevSlot0Tokens = this.persistentSlot0Tokens
    const prevLastTokens = this.persistentLastTokens
    const prevAllowPromotion = this.allowPersistentPromotion
    const gen = ++this._slot0PersistGen

    this.allowPersistentPromotion = false
    this.persistentCheckpoint = cache.checkpoint
    this.persistentSlot0Tokens = [...cache.tokens]
    this.persistentLastTokens = lastTokens !== null ? [...lastTokens] : null
    this.persistNextCommit = false

    const rollbackIfCurrent = (): void => {
      if (this._slot0PersistGen === gen) {
        this.persistentCheckpoint = prevCheckpoint
        this.persistentSlot0Tokens = prevSlot0Tokens
        this.persistentLastTokens = prevLastTokens
        this.allowPersistentPromotion = prevAllowPromotion
        this.persistNextCommit = true
      }
    }

    this.enqueuePersist('slot0', async () => {
      const syncResult = await this.syncSlot0OutFromWarmGuest(
        cacheDir,
        checkpoint,
        slices,
      )
      if (syncResult === null) {
        rollbackIfCurrent()
        return false
      }
      const stagedBinTmp = syncResult.binTmpPath ?? null
      const payload = this.buildSlot0PersistPayload(
        modelSize,
        checkpoint,
        tokens,
        lastTokens,
        syncResult,
      )
      const ok = await writePersistentFilesAsync(
        cacheDir,
        highRamFd,
        slices,
        payload,
        syncResult.tmpPath,
        stagedBinTmp,
      )
      if (!ok) {
        rollbackIfCurrent()
        return false
      }
      this.pruneRedundantPersistedRamSlots()
      return true
    })
  }

  private backfillPersistedRamSlotLastTokens(
    slotId: number,
    fullTokens: readonly number[],
  ): void {
    const slotsDir = this.slotsCacheDir
    const record = this.persistedRamSlots.get(slotId)
    const modelSize = modelSizeFromIdentity(this.prefixModelIdentity)
    if (
      slotsDir === null ||
      record === undefined ||
      modelSize === null ||
      !this.currentModelIdentityMatches() ||
      fullTokens.length < record.checkpoint ||
      !isValidTokenList(fullTokens, this.vocabSize) ||
      !tokensEqualPrefix(fullTokens, record.tokens, record.checkpoint)
    ) {
      return
    }
    record.lastTokens = [...fullTokens]
    record.allowPromotion = false
    const writeBackfill = (): boolean => {
      if (
        this.slotsCacheDir !== slotsDir ||
        !this.persistedRamSlots.has(slotId) ||
        !this.currentModelIdentityMatches()
      ) {
        return false
      }
      const orderedSlots = [...this.persistedRamSlots.entries()].toSorted(
        (a, b) => a[1].order - b[1].order,
      )
      const slotsPayload: PersistentRamSlotsMeta = {
        abi: this.profile.prefixCacheAbi,
        context: this.context,
        model_size: modelSize,
        slots: buildSlotMetaEntries(orderedSlots),
      }
      try {
        writeJsonAtomicSync(
          slotsDir,
          '.prefix-cache-slots.json.',
          join(slotsDir, 'prefix-cache-slots.json'),
          slotsPayload,
        )
        return true
      } catch {
        return false
      }
    }
    if (this.asyncPersist) {
      this.enqueuePersist('ram_slot', async () => writeBackfill(), slotId)
      return
    }
    writeBackfill()
  }

  private scheduleDeferredRamSlotPersist(
    slotId: number,
    lastTokens: readonly number[] | null = null,
  ): void {
    const validated = this.validateRamSlotForSave(slotId)
    if (validated === null) {
      return
    }
    const { cacheDir, highRamFd, modelSize, checkpoint, slices } = validated
    const tokens = [...validated.tokens]
    const capturedLastTokens = lastTokens !== null ? [...lastTokens] : null
    this.enqueuePersist(
      'ram_slot',
      async () => {
        if (
          this.isPrefixOfPersistedSlot0(tokens) ||
          this.hasPersistedRamSlotMatch(checkpoint, tokens)
        ) {
          return false
        }
        const syncResult = await this.syncRamSlotOutFromWarmGuest(
          cacheDir,
          slotId,
          checkpoint,
          slices,
        )
        if (syncResult === null) {
          return false
        }
        const stagedBinTmp = syncResult.binTmpPath ?? null
        const { slotsPayload, evictedSlots } = this.recordPersistedRamSlot(
          slotId,
          modelSize,
          checkpoint,
          tokens,
          syncResult,
          capturedLastTokens,
        )
        return writePersistentRamSlotFilesAsync(
          cacheDir,
          highRamFd,
          slotId,
          slices,
          slotsPayload,
          evictedSlots,
          syncResult.tmpPath,
          stagedBinTmp,
        )
      },
      slotId,
    )
  }

  private async persistSlot0AfterCommit(
    cache: PrefixCacheEntry,
  ): Promise<void> {
    const lastTokens = this.pendingFullTokens
    this.lastFullTokens = lastTokens !== null ? [...lastTokens] : null
    const saved = await this.savePersistentPrefixCache(lastTokens)
    if (!saved) {
      return
    }
    this._slot0PersistGen += 1
    this.allowPersistentPromotion = false
    this.persistentCheckpoint = cache.checkpoint
    this.persistentSlot0Tokens = [...cache.tokens]
    this.persistentLastTokens = lastTokens !== null ? [...lastTokens] : null
    this.persistNextCommit = false
    this.pruneRedundantPersistedRamSlots()
  }
}
