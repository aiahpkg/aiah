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

export const CONTEXT = 32_768
export const DEFAULT_CONTEXT = 4096
export const VOCAB = 248_320
export const SAMPLER_BYTES = 64 * 1024 * 1024
export const SAMPLER_SYNC_BYTES = 57 * 1024 * 1024
export const PERSISTENT_REQ_BYTES = SAMPLER_SYNC_BYTES + 64
export const SAMPLER_HINT_COUNT_BYTES = SAMPLER_SYNC_BYTES + 508
export const SAMPLER_HINT_TOKENS_BYTES = SAMPLER_SYNC_BYTES + 512
export const SAMPLER_HINT_MAX_TOKENS = 512
export const TOKEN_BASE_BYTES = 62 * 1024 * 1024
export const MODEL_BASE_BYTES = 0x1_00_00_00_00
export const DRAFT_MODEL_BASE_BYTES = 0x2_00_00_00_00
export const DRAFT_CACHE_BASE_BYTES = 0x2_40_00_00_00
export const DRAFT_CACHE_BYTES = 0x40_00_00_00
export const LOW_RAM_BYTES = 64 * 1024 * 1024
export const LOW_RAM_BELOW_4G = 2048 * 1024 * 1024
export const GUEST_RAM_BYTES = 5416 * 1024 * 1024
export const MODEL_MAPPING_ALIGNMENT = 8 * 1024 * 1024
export const PAGE_BYTES = 4096
export const CACHE_ALIAS_BYTES = LOW_RAM_BELOW_4G - LOW_RAM_BYTES
export const LOCAL_CHECKPOINT_BYTES = (24 * 32 * 128 * 128 + 24 * 3 * 8192) * 4
export const QWEN_FULL_LAYERS = 8
export const QWEN_LIN_LAYERS = 24
export const QWEN_HEADS = 16
export const QWEN_KV_HEADS = 4
export const QWEN_HEAD_DIM = 256
export const QWEN_KV_DIM = QWEN_KV_HEADS * QWEN_HEAD_DIM
export const QWEN_SSM_CONV_DIM = 8192
export const QWEN_SPEC_ROLLBACK_SLOTS = 12
export const QWEN_SPEC_QKV_BYTES =
  QWEN_LIN_LAYERS * QWEN_SPEC_ROLLBACK_SLOTS * QWEN_SSM_CONV_DIM * 4
export const QWEN_RAM_CACHE_SLOTS = 8
export const QWEN_RAM_CACHE_MAX_TOKENS = 1024
export const QWEN_RAM_SLOT_KV_STRIDE =
  QWEN_RAM_CACHE_MAX_TOKENS * QWEN_KV_DIM * 2
export const QWEN_RAM_SLOT_KV_BYTES =
  QWEN_FULL_LAYERS * 2 * QWEN_RAM_SLOT_KV_STRIDE
export const QWEN_RAM_SLOT_BYTES =
  QWEN_RAM_SLOT_KV_BYTES + LOCAL_CHECKPOINT_BYTES
export const PERSISTENT_RAM_SLOT_LIMIT = 1
export const PREFIX_CACHE_ABI = 'qwen35-4b-q6_k-prefix-v4'
export const PREFIX_CHECKPOINT_TOKENS = 16
export const RAM_PREFIX_SLOT_IDS: readonly number[] = Array.from(
  { length: QWEN_RAM_CACHE_SLOTS },
  (_, index) => index + 1,
)
export const ENDOFTEXT_TOKEN_ID = 248_044
export const MODEL_ID = 'llama-server'

export const STOP_TOKEN_IDS: ReadonlySet<number> = new Set([
  1, 50, 106, 248_044, 248_046,
])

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
export const MTP_HIDDEN = 2560
export const MTP_HEADS = QWEN_HEADS
export const MTP_KV_HEADS = QWEN_KV_HEADS
export const MTP_HEAD_DIM = QWEN_HEAD_DIM
export const MTP_KV_DIM = QWEN_KV_DIM
export const MTP_DYN_SLOTS = 1040
export const MTP_EMBD_ROW_BYTES = Math.trunc(MTP_HIDDEN / 256) * 210
export const MTP_BITMAP_BYTES = Math.floor((VOCAB + 7) / 8)
export const MTP_RAM_CACHE_SLOTS = QWEN_RAM_CACHE_SLOTS
export const MTP_RAM_CACHE_MAX_TOKENS = QWEN_RAM_CACHE_MAX_TOKENS
export const MTP_RAM_SLOT_KV_STRIDE = MTP_RAM_CACHE_MAX_TOKENS * MTP_KV_DIM * 2
export const MTP_RAM_SLOT_KV_BYTES = 2 * MTP_RAM_SLOT_KV_STRIDE
export const MTP_RAM_SLOT_LAST_H_BYTES = MTP_HIDDEN * 2
export const MTP_DRAFT_CACHE_BYTES = 1024 * 1024 * 1024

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

export function mtpCacheLayout(context: number): MtpCacheLayout | null {
  if (!Number.isInteger(context) || context < 1) {
    return null
  }
  const targetHBytes = context * MTP_HIDDEN * 2
  const kvBytes = MTP_KV_HEADS * context * MTP_HEAD_DIM * 2
  const scoresBytes = MTP_HEADS * context * 4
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
  ptr = align64(ptr + MTP_DYN_SLOTS * MTP_EMBD_ROW_BYTES)
  const dynIdsOff = ptr
  ptr = align64(ptr + MTP_DYN_SLOTS * 4)
  const dynBitmapOff = ptr
  ptr = align64(ptr + MTP_BITMAP_BYTES)
  if (ptr > MTP_DRAFT_CACHE_BYTES) {
    return null
  }
  const slotStride =
    align64(MTP_RAM_SLOT_KV_BYTES) + align64(MTP_RAM_SLOT_LAST_H_BYTES)
  const ramSlots: Array<readonly [number, number]> = []
  if (ptr + MTP_RAM_CACHE_SLOTS * slotStride <= MTP_DRAFT_CACHE_BYTES) {
    for (let i = 0; i < MTP_RAM_CACHE_SLOTS; i++) {
      const kvOff = ptr
      ptr = align64(ptr + MTP_RAM_SLOT_KV_BYTES)
      const lastHOff = ptr
      ptr = align64(ptr + MTP_RAM_SLOT_LAST_H_BYTES)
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
): Array<readonly [number, number]> | null {
  if (!Number.isInteger(checkpoint) || checkpoint < 1 || checkpoint > context) {
    return null
  }
  const layout = mtpCacheLayout(context)
  if (layout === null) {
    return null
  }
  // Bytes [0..15]: magic, version, slot0.tokens, slot0.kv_start (never clobbers ram_slots[0..7]).
  const slices: Array<readonly [number, number]> = [[0, 16]]
  if (checkpoint > 1) {
    const kvLen = (checkpoint - 1) * MTP_HEAD_DIM * 2
    const liveHeadStride = context * MTP_HEAD_DIM * 2
    for (let kvh = 0; kvh < MTP_KV_HEADS; kvh++) {
      slices.push([layout.kv_k + kvh * liveHeadStride, kvLen])
    }
    for (let kvh = 0; kvh < MTP_KV_HEADS; kvh++) {
      slices.push([layout.kv_v + kvh * liveHeadStride, kvLen])
    }
  }
  slices.push([
    layout.target_h + (checkpoint - 1) * MTP_RAM_SLOT_LAST_H_BYTES,
    MTP_RAM_SLOT_LAST_H_BYTES,
  ])
  return slices
}

function isValidMtpRamSlotArgs(
  context: number,
  slotId: number,
  checkpoint: number,
): boolean {
  const validSlot =
    Number.isInteger(slotId) && slotId >= 1 && slotId <= MTP_RAM_CACHE_SLOTS
  const validCheckpoint =
    Number.isInteger(checkpoint) &&
    checkpoint >= 1 &&
    checkpoint <= context &&
    checkpoint <= MTP_RAM_CACHE_MAX_TOKENS
  return validSlot && validCheckpoint
}

export function mtpRamSlotSlices(
  context: number,
  slotId: number,
  checkpoint: number,
): Array<readonly [number, number]> | null {
  if (!isValidMtpRamSlotArgs(context, slotId, checkpoint)) {
    return null
  }
  const layout = mtpCacheLayout(context)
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
    const kvLen = (checkpoint - 1) * MTP_HEAD_DIM * 2
    const ramHeadStride = MTP_RAM_CACHE_MAX_TOKENS * MTP_HEAD_DIM * 2
    for (let kvh = 0; kvh < MTP_KV_HEADS; kvh++) {
      slices.push([kvOff + kvh * ramHeadStride, kvLen])
    }
    for (let kvh = 0; kvh < MTP_KV_HEADS; kvh++) {
      slices.push([kvOff + MTP_RAM_SLOT_KV_STRIDE + kvh * ramHeadStride, kvLen])
    }
  }
  slices.push([lastHOff, MTP_RAM_SLOT_LAST_H_BYTES])
  return slices
}

export function formatDraftSlicesCmd(
  op: string,
  filePath: string,
  slices: ReadonlyArray<readonly [number, number]>,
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
  const kvBytes = QWEN_FULL_LAYERS * 2 * context * QWEN_KV_DIM * 2
  return (
    kvBytes +
    LOCAL_CHECKPOINT_BYTES * 3 +
    QWEN_HEADS * context * 4 +
    QWEN_SPEC_QKV_BYTES * 2
  )
}

export function qwenRamSlotStorageOffset(
  context: number,
  slotId: number,
): number | null {
  if (
    !Number.isInteger(slotId) ||
    slotId < 1 ||
    slotId > QWEN_RAM_CACHE_SLOTS
  ) {
    return null
  }
  const base = qwenTotalCacheBytes(context)
  if (
    base + QWEN_RAM_CACHE_SLOTS * QWEN_RAM_SLOT_BYTES >
    CACHE_ALIAS_BYTES - PAGE_BYTES
  ) {
    return null
  }
  return base + (slotId - 1) * QWEN_RAM_SLOT_BYTES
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
