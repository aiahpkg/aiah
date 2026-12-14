import {
  accessSync,
  closeSync,
  constants as fsConstants,
  fstatSync,
  openSync,
  readSync,
  statfsSync,
  statSync,
  writeSync,
} from 'node:fs'
import { isIPv4, isIPv6 } from 'node:net'
import { tmpdir } from 'node:os'

import {
  applyQwen35MtpQuantProfile,
  applyQwen35QuantProfile,
  computeRamResidentMoeBudget,
  DEFAULT_MODEL_FAMILY_PROFILE,
  DEFAULT_QWEN35_MTP_QUANT_ID,
  DEFAULT_QWEN35_QUANT_ID,
  GEMMA4_PROFILE,
  MODEL_FAMILY_PROFILES,
  MOE_PROFILE,
  profileRamSlotStorageOffset,
  profileTotalCacheBytes,
  QWEN35_MTP_QUANT_PROFILES,
  QWEN35_PROFILE,
  QWEN35_QUANT_PROFILES,
  resolveModelFamilyProfile,
  resolveQwen35MtpQuantProfile,
  resolveQwen35QuantProfile,
  tryResolveModelFamilyProfile,
  tryResolveQwen35MtpQuantProfile,
  tryResolveQwen35QuantProfile,
} from './model-profile.mts'
import type {
  CacheLayoutProfile,
  ModelFamilyId,
  ModelFamilyProfile,
  MoeProfileConfig,
  MoeRouterGating,
  MtpProfileConfig,
  Qwen35MtpQuantId,
  Qwen35MtpQuantProfile,
  Qwen35QuantId,
  Qwen35QuantProfile,
  RamResidentMoeBudget,
  RamResidentMoeBudgetOptions,
} from './model-profile.mts'

export {
  applyQwen35MtpQuantProfile,
  applyQwen35QuantProfile,
  computeRamResidentMoeBudget,
  DEFAULT_MODEL_FAMILY_PROFILE,
  DEFAULT_QWEN35_MTP_QUANT_ID,
  DEFAULT_QWEN35_QUANT_ID,
  GEMMA4_PROFILE,
  MODEL_FAMILY_PROFILES,
  MOE_PROFILE,
  profileRamSlotStorageOffset,
  profileTotalCacheBytes,
  QWEN35_MTP_QUANT_PROFILES,
  QWEN35_PROFILE,
  QWEN35_QUANT_PROFILES,
  resolveModelFamilyProfile,
  resolveQwen35MtpQuantProfile,
  resolveQwen35QuantProfile,
  tryResolveModelFamilyProfile,
  tryResolveQwen35MtpQuantProfile,
  tryResolveQwen35QuantProfile,
}
export type {
  CacheLayoutProfile,
  ModelFamilyId,
  ModelFamilyProfile,
  MoeProfileConfig,
  MoeRouterGating,
  MtpProfileConfig,
  Qwen35MtpQuantId,
  Qwen35MtpQuantProfile,
  Qwen35QuantId,
  Qwen35QuantProfile,
  RamResidentMoeBudget,
  RamResidentMoeBudgetOptions,
}

const QWEN35_MTP = QWEN35_PROFILE.mtp!

export const CONTEXT = QWEN35_PROFILE.context
export const DEFAULT_CONTEXT = QWEN35_PROFILE.defaultContext
export const VOCAB = QWEN35_PROFILE.vocabSize
export const SAMPLER_BYTES = 64 * 1024 * 1024
export const SAMPLER_SYNC_BYTES = 57 * 1024 * 1024
export const PERSISTENT_REQ_BYTES = SAMPLER_SYNC_BYTES + 64
export const SAMPLER_HINT_COUNT_BYTES = SAMPLER_SYNC_BYTES + 508
export const SAMPLER_HINT_TOKENS_BYTES = SAMPLER_SYNC_BYTES + 512
export const SAMPLER_HINT_MAX_TOKENS = 512
export const SAMPLER_HINT_CLEAR_SENTINEL = 0xff_ff_ff_ff
export const SAMPLER_STREAM_PROGRESS_OFFSET = 192
export const STREAM_PROGRESS_MAGIC = 0x53_54_52_4d
export const STREAM_PROGRESS_BYTES = 32
export const STREAM_PROGRESS_STATE = Object.freeze({
  DISABLED: 0,
  STREAMING: 1,
  COMPLETE: 2,
  ERROR: 3,
})
export const TOKEN_BASE_BYTES = 62 * 1024 * 1024
export const MODEL_BASE_BYTES = 0x1_00_00_00_00
export const MODEL_MAX_BYTES = 12 * 1024 ** 3
export const DRAFT_MODEL_BASE_BYTES = 0x4_00_00_00_00
export const DRAFT_CACHE_BASE_BYTES = 0x4_40_00_00_00
export const DRAFT_CACHE_BYTES = 0x40_00_00_00
export const LOW_RAM_BYTES = 64 * 1024 * 1024
export const LOW_RAM_BELOW_4G = 2048 * 1024 * 1024
export const GUEST_RAM_BYTES = 5416 * 1024 * 1024
export const MODEL_MAPPING_ALIGNMENT = 8 * 1024 * 1024
export const PAGE_BYTES = 4096
export const CACHE_ALIAS_BYTES = LOW_RAM_BELOW_4G - LOW_RAM_BYTES
export const LOCAL_CHECKPOINT_BYTES = QWEN35_PROFILE.cache.localCheckpointBytes
export const QWEN_FULL_LAYERS = QWEN35_PROFILE.cache.fullLayers
export const QWEN_LIN_LAYERS = QWEN35_PROFILE.cache.localLayers
export const QWEN_HEADS = QWEN35_PROFILE.cache.attnHeads
export const QWEN_KV_HEADS = QWEN35_PROFILE.cache.kvHeads
export const QWEN_HEAD_DIM = QWEN35_PROFILE.cache.headDim
export const QWEN_KV_DIM = QWEN35_PROFILE.cache.kvDim
export const QWEN_SSM_CONV_DIM = 8192
export const QWEN_SPEC_ROLLBACK_SLOTS = 12
export const MAX_SPEC_DRAFT_LEAD = 63
export const QWEN_SPEC_QKV_BYTES =
  QWEN_LIN_LAYERS * QWEN_SPEC_ROLLBACK_SLOTS * QWEN_SSM_CONV_DIM * 4
export const QWEN_RAM_CACHE_SLOTS = QWEN35_PROFILE.cache.ramCacheSlots
export const QWEN_RAM_CACHE_MAX_TOKENS = QWEN35_PROFILE.cache.ramCacheMaxTokens
export const QWEN_RAM_SLOT_KV_STRIDE = QWEN35_PROFILE.cache.ramSlotKvStride
export const QWEN_RAM_SLOT_KV_BYTES = QWEN35_PROFILE.cache.ramSlotKvBytes
export const QWEN_RAM_SLOT_BYTES = QWEN35_PROFILE.cache.ramSlotBytes
export const PERSISTENT_RAM_SLOT_LIMIT = 1
export const PREFIX_CACHE_ABI = 'qwen35-4b-q6_k-prefix-v5'
export const PREFIX_CHECKPOINT_TOKENS = QWEN35_PROFILE.prefixCheckpointTokens
export const RAM_PREFIX_SLOT_IDS: readonly number[] =
  QWEN35_PROFILE.cache.ramSlotIds
export const ENDOFTEXT_TOKEN_ID = QWEN35_PROFILE.defaultEndoftextTokenId
export const MODEL_ID = 'llama-server'

export const STOP_TOKEN_IDS: ReadonlySet<number> =
  QWEN35_PROFILE.defaultStopTokenIds

export const ALLOWED_REQUEST_KEYS: ReadonlySet<string> = new Set([
  'model',
  'messages',
  'stream',
  'temperature',
  'top_p',
  'top_k',
  'max_tokens',
  'max_completion_tokens',
  'response_format',
  'n',
  'stop',
  'seed',
  'presence_penalty',
  'frequency_penalty',
  'user',
  'stream_options',
  'tools',
  'tool_choice',
  'parallel_tool_calls',
  'cache_prompt',
  'slot_id',
  'metadata',
  'store',
  'reasoning_effort',
  'service_tier',
])

export const MTP_PERSIST_MAGIC = 0x50_50_54_4d // "MTPP"
export const MTP_PERSIST_VERSION = 1
export const MTP_PERSIST_HEADER_BYTES = 128
export const MTP_HIDDEN = QWEN35_MTP.hidden
export const MTP_HEADS = QWEN35_MTP.heads
export const MTP_KV_HEADS = QWEN35_MTP.kvHeads
export const MTP_HEAD_DIM = QWEN35_MTP.headDim
export const MTP_KV_DIM = QWEN35_MTP.kvDim
export const MTP_DYN_SLOTS = QWEN35_MTP.dynSlots
export const MTP_EMBD_ROW_BYTES = QWEN35_MTP.embdRowBytes
export const MTP_BITMAP_BYTES = QWEN35_MTP.bitmapBytes
export const MTP_RAM_CACHE_SLOTS = QWEN35_MTP.ramCacheSlots
export const MTP_RAM_CACHE_MAX_TOKENS = QWEN35_MTP.ramCacheMaxTokens
export const MTP_RAM_SLOT_KV_STRIDE = QWEN35_MTP.ramSlotKvStride
export const MTP_RAM_SLOT_KV_BYTES = QWEN35_MTP.ramSlotKvBytes
export const MTP_RAM_SLOT_LAST_H_BYTES = QWEN35_MTP.ramSlotLastHBytes
export const MTP_DRAFT_CACHE_BYTES = QWEN35_MTP.draftCacheBytes

export interface MtpCacheLayout {
  meta: number
  target_h: number
  kv_k: number
  kv_v: number
  attn_scores: number
  dyn_rows: number
  dyn_ids: number
  dyn_bitmap: number
  ram_slots: Array<readonly [number, number]>
  end: number
}

export function align64(value: number): number {
  return Math.ceil(value / 64) * 64
}

export function mtpCacheLayout(
  context: number,
  profile: ModelFamilyProfile = QWEN35_PROFILE,
): MtpCacheLayout | null {
  const mtp = profile.mtp
  if (mtp === null || !Number.isInteger(context) || context < 1) {
    return null
  }
  const targetHBytes = context * mtp.hidden * 2
  const kvBytes = mtp.kvHeads * context * mtp.headDim * 2
  const scoresBytes = mtp.heads * context * 4
  let ptr = 0
  const metaOff = ptr
  ptr = align64(ptr + MTP_PERSIST_HEADER_BYTES)
  const targetHOff = ptr
  ptr = align64(ptr + targetHBytes)
  const kvKOff = ptr
  ptr = align64(ptr + kvBytes)
  const kvVOff = ptr
  ptr = align64(ptr + kvBytes)
  const attnScoresOff = ptr
  ptr = align64(ptr + scoresBytes)
  const dynRowsOff = ptr
  ptr = align64(ptr + mtp.dynSlots * mtp.embdRowBytes)
  const dynIdsOff = ptr
  ptr = align64(ptr + mtp.dynSlots * 4)
  const dynBitmapOff = ptr
  ptr = align64(ptr + mtp.bitmapBytes)
  if (ptr > mtp.draftCacheBytes) {
    return null
  }
  const slotStride =
    align64(mtp.ramSlotKvBytes) + align64(mtp.ramSlotLastHBytes)
  const ramSlots: Array<readonly [number, number]> = []
  if (ptr + mtp.ramCacheSlots * slotStride <= mtp.draftCacheBytes) {
    for (let i = 0; i < mtp.ramCacheSlots; i++) {
      const kvOff = ptr
      ptr = align64(ptr + mtp.ramSlotKvBytes)
      const lastHOff = ptr
      ptr = align64(ptr + mtp.ramSlotLastHBytes)
      ramSlots.push([kvOff, lastHOff])
    }
  }
  return {
    meta: metaOff,
    target_h: targetHOff,
    kv_k: kvKOff,
    kv_v: kvVOff,
    attn_scores: attnScoresOff,
    dyn_rows: dynRowsOff,
    dyn_ids: dynIdsOff,
    dyn_bitmap: dynBitmapOff,
    ram_slots: ramSlots,
    end: ptr,
  }
}

export function mtpSlot0Slices(
  context: number,
  checkpoint: number,
  profile: ModelFamilyProfile = QWEN35_PROFILE,
): Array<readonly [number, number]> | null {
  const mtp = profile.mtp
  if (
    mtp === null ||
    !Number.isInteger(checkpoint) ||
    checkpoint < 1 ||
    checkpoint > context
  ) {
    return null
  }
  const layout = mtpCacheLayout(context, profile)
  if (layout === null) {
    return null
  }
  // Bytes [0..15]: magic, version, slot0.tokens, slot0.kv_start (never clobbers ram_slots[0..7]).
  const slices: Array<readonly [number, number]> = [[0, 16]]
  if (checkpoint > 1) {
    const kvLen = (checkpoint - 1) * mtp.headDim * 2
    const liveHeadStride = context * mtp.headDim * 2
    for (let kvh = 0; kvh < mtp.kvHeads; kvh++) {
      slices.push([layout.kv_k + kvh * liveHeadStride, kvLen])
    }
    for (let kvh = 0; kvh < mtp.kvHeads; kvh++) {
      slices.push([layout.kv_v + kvh * liveHeadStride, kvLen])
    }
  }
  slices.push([
    layout.target_h + (checkpoint - 1) * mtp.ramSlotLastHBytes,
    mtp.ramSlotLastHBytes,
  ])
  return slices
}

function isValidMtpRamSlotArgs(
  context: number,
  slotId: number,
  checkpoint: number,
  mtp: MtpProfileConfig,
): boolean {
  const validSlot =
    Number.isInteger(slotId) && slotId >= 1 && slotId <= mtp.ramCacheSlots
  const validCheckpoint =
    Number.isInteger(checkpoint) &&
    checkpoint >= 1 &&
    checkpoint <= context &&
    checkpoint <= mtp.ramCacheMaxTokens
  return validSlot && validCheckpoint
}

export function mtpRamSlotSlices(
  context: number,
  slotId: number,
  checkpoint: number,
  profile: ModelFamilyProfile = QWEN35_PROFILE,
): Array<readonly [number, number]> | null {
  const mtp = profile.mtp
  if (
    mtp === null ||
    !isValidMtpRamSlotArgs(context, slotId, checkpoint, mtp)
  ) {
    return null
  }
  const layout = mtpCacheLayout(context, profile)
  const slot = layout?.ram_slots[slotId - 1]
  if (slot === undefined) {
    return null
  }
  // Bytes [0..7]: magic, version; [16 + (slotId-1)*8 .. +8]: this slot's meta ONLY.
  const slices: Array<readonly [number, number]> = [
    [0, 8],
    [16 + (slotId - 1) * 8, 8],
  ]
  const [kvOff, lastHOff] = slot
  if (checkpoint > 1) {
    const kvLen = (checkpoint - 1) * mtp.headDim * 2
    const ramHeadStride = mtp.ramCacheMaxTokens * mtp.headDim * 2
    for (let kvh = 0; kvh < mtp.kvHeads; kvh++) {
      slices.push([kvOff + kvh * ramHeadStride, kvLen])
    }
    for (let kvh = 0; kvh < mtp.kvHeads; kvh++) {
      slices.push([kvOff + mtp.ramSlotKvStride + kvh * ramHeadStride, kvLen])
    }
  }
  slices.push([lastHOff, mtp.ramSlotLastHBytes])
  return slices
}

export function formatDraftSlicesCmd(
  op: string,
  filePath: string,
  slices: ReadonlyArray<readonly [number, number, (0 | 2 | 4)?]>,
): string {
  const parts: string[] = [op, filePath, String(slices.length)]
  for (const [off, length] of slices) {
    parts.push(String(off), String(length))
  }
  return `${parts.join(' ')}\n`
}

export function validateMtpBinFile(
  filePath: string,
  expectedBytes: number,
  expectedTokens: number,
): boolean {
  let fd: number | null = null
  try {
    fd = openSync(filePath, 'r')
    const st = fstatSync(fd)
    if (!st.isFile() || st.size !== expectedBytes) {
      return false
    }
    const hdr = Buffer.allocUnsafe(16)
    let received = 0
    while (received < 16) {
      const count = readSync(fd, hdr, received, 16 - received, received)
      if (count === 0) {
        return false
      }
      received += count
    }
    const magic = hdr.readUInt32LE(0)
    const version = hdr.readUInt32LE(4)
    const tokens = hdr.readUInt32LE(8)
    const kvStart = hdr.readUInt32LE(12)
    return (
      magic === MTP_PERSIST_MAGIC &&
      version === MTP_PERSIST_VERSION &&
      tokens === expectedTokens &&
      kvStart === 0
    )
  } catch {
    return false
  } finally {
    if (fd !== null) {
      try {
        closeSync(fd)
      } catch {}
    }
  }
}

export function qwenTotalCacheBytes(context: number): number {
  return profileTotalCacheBytes(context, QWEN35_PROFILE)
}

export function qwenRamSlotStorageOffset(
  context: number,
  slotId: number,
): number | null {
  return profileRamSlotStorageOffset(context, slotId, QWEN35_PROFILE)
}

export function checkpointMarkerOffset(_modelSize: number): number {
  return 0
}

export function cacheCapacity(_modelSize: number): number {
  return Math.max(0, CACHE_ALIAS_BYTES - PAGE_BYTES)
}

export function preadExactSync(
  fd: number,
  length: number,
  offset: number,
): Buffer {
  const buf = Buffer.allocUnsafe(length)
  let received = 0
  while (received < length) {
    const count = readSync(
      fd,
      buf,
      received,
      length - received,
      offset + received,
    )
    if (count === 0) {
      throw new Error('Unexpected EOF reading high RAM backing file')
    }
    received += count
  }
  return buf
}

export function pwriteAllSync(
  fd: number,
  data: Uint8Array,
  offset: number,
): void {
  let written = 0
  while (written < data.byteLength) {
    const count = writeSync(
      fd,
      data,
      written,
      data.byteLength - written,
      offset + written,
    )
    if (count <= 0) {
      throw new Error('Short write to high RAM backing file')
    }
    written += count
  }
}

export function tokenLcp(a: readonly number[], b: readonly number[]): number {
  const limit = Math.min(a.length, b.length)
  for (let i = 0; i < limit; i++) {
    if (a[i] !== b[i]) {
      return i
    }
  }
  return limit
}

export function tokensEqualPrefix(
  a: readonly number[],
  b: readonly number[],
  len: number,
): boolean {
  if (len < 0 || a.length < len || b.length < len) {
    return false
  }
  for (let i = 0; i < len; i++) {
    if (a[i] !== b[i]) {
      return false
    }
  }
  return true
}

function stableSerialize(value: unknown): string | undefined {
  if (value === null) {
    return 'null'
  }
  if (typeof value !== 'object') {
    return JSON.stringify(value)
  }
  if (
    'toJSON' in value &&
    typeof (value as { toJSON?: unknown }).toJSON === 'function'
  ) {
    return stableSerialize((value as { toJSON: () => unknown }).toJSON())
  }
  if (Array.isArray(value)) {
    const items = value.map(item => stableSerialize(item) ?? 'null')
    return `[${items.join(',')}]`
  }
  const record = value as Record<string, unknown>
  const pairs: string[] = []
  for (const key of Object.keys(record).toSorted()) {
    const serialized = stableSerialize(record[key])
    if (serialized !== undefined) {
      pairs.push(`${JSON.stringify(key)}:${serialized}`)
    }
  }
  return `{${pairs.join(',')}}`
}

export function stableStringify(value: unknown): string {
  return stableSerialize(value) ?? 'null'
}

export function samplerTempDir(): string {
  try {
    if (statSync('/dev/shm').isDirectory()) {
      accessSync('/dev/shm', fsConstants.W_OK | fsConstants.X_OK)
      const st = statfsSync('/dev/shm')
      if (st.bavail * st.bsize >= 128 * 1024 * 1024) {
        return '/dev/shm'
      }
    }
  } catch {}
  return tmpdir()
}

function normalizeIpv6Groups(host: string): string[] | null {
  let normalized = host
  if (normalized.includes('.')) {
    const lastColon = normalized.lastIndexOf(':')
    if (lastColon < 0) {
      return null
    }
    const ipv4Part = normalized.slice(lastColon + 1)
    if (!isIPv4(ipv4Part)) {
      return null
    }
    const octets = ipv4Part.split('.').map(part => Number.parseInt(part, 10))
    const hi = ((octets[0]! << 8) | octets[1]!).toString(16)
    const lo = ((octets[2]! << 8) | octets[3]!).toString(16)
    normalized = `${normalized.slice(0, lastColon + 1)}${hi}:${lo}`
  }
  const halves = normalized.split('::')
  if (halves.length > 2) {
    return null
  }
  const left = halves[0] ? halves[0].split(':') : []
  if (halves.length === 1) {
    return left.length === 8 ? left : null
  }
  const right = halves[1] ? halves[1].split(':') : []
  const missing = 8 - left.length - right.length
  if (missing < 1) {
    return null
  }
  return [
    ...left,
    ...Array.from<string>({ length: missing }).fill('0'),
    ...right,
  ]
}

function isIpv6Loopback(host: string): boolean {
  if (!isIPv6(host)) {
    return false
  }
  const groups = normalizeIpv6Groups(host)
  if (groups === null) {
    return false
  }
  let value = 0n
  for (const group of groups) {
    value = (value << 16n) | BigInt(Number.parseInt(group, 16))
  }
  return value === 1n || value >> 24n === 0xff_ff_7fn
}

export function validateLoopbackHost(host: string): string {
  if (host === 'localhost') {
    return host
  }
  if (isIPv4(host) && host.startsWith('127.')) {
    return host
  }
  if (isIpv6Loopback(host)) {
    return host
  }
  throw new Error('--host must be a loopback address')
}
