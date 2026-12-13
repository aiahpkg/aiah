/**
 * Deterministic Proof-of-Inference receipts and compact HTTP header encoding.
 *
 * Binds the exact guest ELF digest, model weight digest, optional MTP draft
 * digest, CPU ISA, 0-ULP determinism guarantee, prompt bytes, output bytes,
 * and little-endian uint32 token stream under a canonical domain-separated
 * SHA-256 transcript (`aiah-poi-v1\0...`).
 */

import { createHash, timingSafeEqual } from 'node:crypto'

export const PROOF_OF_INFERENCE_VERSION = 1 as const
export const PROOF_OF_INFERENCE_DOMAIN = 'aiah-poi-v1'
export const PROOF_OF_INFERENCE_HEADER_NAME = 'X-Aiah-Proof'

const SHA256_HEX_RE = /^[0-9a-f]{64}$/i
const PREFIX12_HEX_RE = /^[0-9a-f]{12}$/i
const ISA_TOKEN_RE = /^[a-z0-9._-]+$/i
const MAX_UINT32 = 0xff_ff_ff_ff

export interface InferenceReceiptInput {
  readonly elfSha256: string
  readonly modelSha256: string
  readonly isa: string
  readonly prompt: string | Uint8Array
  readonly output: string | Uint8Array
  readonly outputTokens: readonly number[]
  readonly mtpSha256?: string | undefined
  readonly zeroUlp?: boolean | undefined
}

export interface InferenceReceipt {
  readonly version: 1
  readonly elfSha256: string
  readonly modelSha256: string
  readonly mtpSha256?: string | undefined
  readonly isa: string
  readonly zeroUlp: boolean
  readonly tokenCount: number
  readonly promptSha256: string
  readonly outputSha256: string
  readonly tokenStreamSha256: string
  readonly receiptSha256: string
}

export interface ParsedProofHeader {
  readonly version: 1
  readonly receiptSha256: string
  readonly modelPrefix: string
  readonly elfPrefix: string
  readonly isa: string
  readonly zeroUlp: boolean
  readonly mtpPrefix?: string | undefined
}

function normalizeSha256Hex(value: string, label: string): string {
  if (!SHA256_HEX_RE.test(value)) {
    throw new RangeError(`${label} must be a 64-character hex SHA-256 digest`)
  }
  return value.toLowerCase()
}

function normalizeIsa(value: string): string {
  const trimmed = value.trim()
  if (trimmed.length === 0 || !ISA_TOKEN_RE.test(trimmed)) {
    throw new RangeError(
      'isa must be a non-empty alphanumeric/hyphen identifier',
    )
  }
  return trimmed
}

function toBytes(value: string | Uint8Array): Uint8Array {
  if (typeof value === 'string') {
    return Buffer.from(value, 'utf8')
  }
  return value
}

function hashDomainBytes(subDomain: string, payload: Uint8Array): string {
  const hash = createHash('sha256')
  hash.update(`${PROOF_OF_INFERENCE_DOMAIN}\0${subDomain}\0`, 'utf8')
  hash.update(payload)
  return hash.digest('hex')
}

function encodeTokenStreamLe(tokens: readonly number[]): Uint8Array {
  const buf = new Uint8Array(tokens.length * 4)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]!
    if (!Number.isInteger(token) || token < 0 || token > MAX_UINT32) {
      throw new RangeError(
        `outputTokens[${String(i)}] must be a uint32 integer, got ${String(token)}`,
      )
    }
    view.setUint32(i * 4, token, true)
  }
  return buf
}

function safeHexEqual(a: string, b: string): boolean {
  if (a.length !== b.length) {
    return false
  }
  return timingSafeEqual(Buffer.from(a, 'utf8'), Buffer.from(b, 'utf8'))
}

/**
 * Computes a deterministic Proof-of-Inference SHA-256 receipt binding binary
 * artifacts, ISA, prompt, output text, and the exact uint32 LE token stream.
 */
export function computeInferenceReceipt(
  input: InferenceReceiptInput,
): InferenceReceipt {
  const elfSha256 = normalizeSha256Hex(input.elfSha256, 'elfSha256')
  const modelSha256 = normalizeSha256Hex(input.modelSha256, 'modelSha256')
  const mtpSha256 =
    input.mtpSha256 !== undefined
      ? normalizeSha256Hex(input.mtpSha256, 'mtpSha256')
      : undefined
  const isa = normalizeIsa(input.isa)
  const zeroUlp = input.zeroUlp ?? true

  const promptSha256 = hashDomainBytes('prompt', toBytes(input.prompt))
  const outputSha256 = hashDomainBytes('output', toBytes(input.output))
  const tokenStreamSha256 = hashDomainBytes(
    'tokens',
    encodeTokenStreamLe(input.outputTokens),
  )

  const transcript = [
    PROOF_OF_INFERENCE_DOMAIN,
    `elf=${elfSha256}`,
    `model=${modelSha256}`,
    `mtp=${mtpSha256 ?? ''}`,
    `isa=${isa}`,
    `zero_ulp=${zeroUlp ? '1' : '0'}`,
    `token_count=${String(input.outputTokens.length)}`,
    `prompt=${promptSha256}`,
    `output=${outputSha256}`,
    `tokens=${tokenStreamSha256}`,
    '',
  ].join('\0')

  const receiptSha256 = createHash('sha256')
    .update(transcript, 'utf8')
    .digest('hex')

  const base: InferenceReceipt = {
    version: PROOF_OF_INFERENCE_VERSION,
    elfSha256,
    modelSha256,
    isa,
    zeroUlp,
    tokenCount: input.outputTokens.length,
    promptSha256,
    outputSha256,
    tokenStreamSha256,
    receiptSha256,
  }
  if (mtpSha256 !== undefined) {
    return { ...base, mtpSha256 }
  }
  return base
}

/**
 * Verifies a receipt against its original inputs using constant-time digest
 * comparisons across every bound field.
 */
export function verifyInferenceReceipt(
  receipt: InferenceReceipt,
  input: InferenceReceiptInput,
): boolean {
  if (receipt.version !== PROOF_OF_INFERENCE_VERSION) {
    return false
  }
  let expected: InferenceReceipt
  try {
    expected = computeInferenceReceipt(input)
  } catch {
    return false
  }

  const mtpMatches =
    expected.mtpSha256 === undefined
      ? receipt.mtpSha256 === undefined
      : receipt.mtpSha256 !== undefined &&
        safeHexEqual(receipt.mtpSha256.toLowerCase(), expected.mtpSha256)

  return (
    mtpMatches &&
    receipt.isa === expected.isa &&
    receipt.zeroUlp === expected.zeroUlp &&
    receipt.tokenCount === expected.tokenCount &&
    safeHexEqual(receipt.elfSha256.toLowerCase(), expected.elfSha256) &&
    safeHexEqual(receipt.modelSha256.toLowerCase(), expected.modelSha256) &&
    safeHexEqual(receipt.promptSha256.toLowerCase(), expected.promptSha256) &&
    safeHexEqual(receipt.outputSha256.toLowerCase(), expected.outputSha256) &&
    safeHexEqual(
      receipt.tokenStreamSha256.toLowerCase(),
      expected.tokenStreamSha256,
    ) &&
    safeHexEqual(receipt.receiptSha256.toLowerCase(), expected.receiptSha256)
  )
}

/**
 * Encodes a receipt into the compact `X-Aiah-Proof` HTTP header value:
 * `v=1;receipt=<hex>;model=<12hex>;elf=<12hex>;isa=<isa>;ulp=0`
 * (with `;mtp=<12hex>` appended when `mtpSha256` is present).
 */
export function formatProofHeader(receipt: InferenceReceipt): string {
  const receiptHex = normalizeSha256Hex(receipt.receiptSha256, 'receiptSha256')
  const modelHex = normalizeSha256Hex(receipt.modelSha256, 'modelSha256')
  const elfHex = normalizeSha256Hex(receipt.elfSha256, 'elfSha256')
  const isa = normalizeIsa(receipt.isa)
  const parts = [
    `v=${String(receipt.version)}`,
    `receipt=${receiptHex}`,
    `model=${modelHex.slice(0, 12)}`,
    `elf=${elfHex.slice(0, 12)}`,
    `isa=${isa}`,
    `ulp=${receipt.zeroUlp ? '0' : '1'}`,
  ]
  if (receipt.mtpSha256 !== undefined) {
    const mtpHex = normalizeSha256Hex(receipt.mtpSha256, 'mtpSha256')
    parts.push(`mtp=${mtpHex.slice(0, 12)}`)
  }
  return parts.join(';')
}

const ALLOWED_HEADER_KEYS = new Set([
  'v',
  'receipt',
  'model',
  'elf',
  'isa',
  'ulp',
  'mtp',
])

function parseHeaderPairs(raw: string): Map<string, string> | null {
  let body = raw.trim()
  if (body.toLowerCase().startsWith('x-aiah-proof:')) {
    body = body.slice('x-aiah-proof:'.length).trim()
  }
  if (body.length === 0) {
    return null
  }
  const pairs = new Map<string, string>()
  for (const segment of body.split(';')) {
    const eq = segment.indexOf('=')
    if (eq <= 0 || eq === segment.length - 1) {
      return null
    }
    const key = segment.slice(0, eq).trim()
    const val = segment.slice(eq + 1).trim()
    if (!ALLOWED_HEADER_KEYS.has(key) || pairs.has(key) || val.length === 0) {
      return null
    }
    pairs.set(key, val)
  }
  return pairs
}

function getValidatedField(
  pairs: ReadonlyMap<string, string>,
  key: string,
  pattern: RegExp,
): string | null {
  const value = pairs.get(key)
  if (value === undefined || !pattern.test(value)) {
    return null
  }
  return value
}

/**
 * Parses a compact `X-Aiah-Proof` header value (with or without leading
 * `X-Aiah-Proof:` prefix). Returns `null` on any malformed or unknown field.
 */
export function parseProofHeader(header: string): ParsedProofHeader | null {
  const pairs = parseHeaderPairs(header)
  if (pairs === null || pairs.get('v') !== '1') {
    return null
  }
  const receipt = getValidatedField(pairs, 'receipt', SHA256_HEX_RE)
  const model = getValidatedField(pairs, 'model', PREFIX12_HEX_RE)
  const elf = getValidatedField(pairs, 'elf', PREFIX12_HEX_RE)
  const isa = getValidatedField(pairs, 'isa', ISA_TOKEN_RE)
  const ulp = pairs.get('ulp')

  if (
    receipt === null ||
    model === null ||
    elf === null ||
    isa === null ||
    (ulp !== '0' && ulp !== '1')
  ) {
    return null
  }
  const mtp = pairs.get('mtp')
  if (mtp !== undefined && !PREFIX12_HEX_RE.test(mtp)) {
    return null
  }

  const parsed: ParsedProofHeader = {
    version: PROOF_OF_INFERENCE_VERSION,
    receiptSha256: receipt.toLowerCase(),
    modelPrefix: model.toLowerCase(),
    elfPrefix: elf.toLowerCase(),
    isa,
    zeroUlp: ulp === '0',
  }
  if (mtp !== undefined) {
    return { ...parsed, mtpPrefix: mtp.toLowerCase() }
  }
  return parsed
}

/**
 * Verifies that an encoded `X-Aiah-Proof` header matches a full receipt.
 */
export function verifyProofHeader(
  header: string,
  receipt: InferenceReceipt,
): boolean {
  const parsed = parseProofHeader(header)
  if (parsed === null || parsed.version !== receipt.version) {
    return false
  }
  const mtpMatches =
    receipt.mtpSha256 === undefined
      ? parsed.mtpPrefix === undefined
      : parsed.mtpPrefix !== undefined &&
        receipt.mtpSha256.toLowerCase().startsWith(parsed.mtpPrefix)

  return (
    mtpMatches &&
    parsed.isa === receipt.isa &&
    parsed.zeroUlp === receipt.zeroUlp &&
    safeHexEqual(parsed.receiptSha256, receipt.receiptSha256.toLowerCase()) &&
    receipt.modelSha256.toLowerCase().startsWith(parsed.modelPrefix) &&
    receipt.elfSha256.toLowerCase().startsWith(parsed.elfPrefix)
  )
}
