/**
 * @file Browser-safe Proof-of-Inference header parsing, formatting, and compact
 *   verifiable badge rendering for `X-Aiah-Proof` receipts. Zero Node built-ins
 *   so `@aiah/core` and `@aiah/browser` can parse and surface receipts
 *   anywhere.
 */

export const PROOF_OF_INFERENCE_VERSION = 1 as const
export const PROOF_OF_INFERENCE_DOMAIN = 'aiah-poi-v1'
export const PROOF_OF_INFERENCE_HEADER_NAME = 'X-Aiah-Proof'

const SHA256_HEX_RE = /^[0-9a-f]{64}$/i
const PREFIX12_HEX_RE = /^[0-9a-f]{12}$/i
const ISA_TOKEN_RE = /^[a-z0-9._-]+$/i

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

export interface InferenceProof extends ParsedProofHeader {
  /**
   * Canonical raw `X-Aiah-Proof` header value captured from the response.
   */
  readonly rawHeader: string
}

export interface ProofBadgeOptions {
  /**
   * Include the full 64-hex SHA-256 digest instead of the compact 12-hex
   * prefix.
   */
  fullDigest?: boolean | undefined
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

function stripHeaderPrefix(raw: string): string {
  const trimmed = raw.trim()
  if (trimmed.toLowerCase().startsWith('x-aiah-proof:')) {
    return trimmed.slice('x-aiah-proof:'.length).trim()
  }
  return trimmed
}

function parseHeaderPairs(raw: string): Map<string, string> | null {
  const body = stripHeaderPrefix(raw)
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
 * Parses a compact `X-Aiah-Proof` header and retains the canonical raw value
 * alongside the structured fields.
 */
export function parseInferenceProof(header: string): InferenceProof | null {
  const parsed = parseProofHeader(header)
  if (parsed === null) {
    return null
  }
  return {
    ...parsed,
    rawHeader: stripHeaderPrefix(header),
  }
}

/**
 * Extracts and parses an `X-Aiah-Proof` header from a Fetch `Headers` object.
 * Returns `undefined` when absent or malformed.
 */
export function readProofFromHeaders(
  headers: Pick<Headers, 'get'>,
): InferenceProof | undefined {
  const raw =
    headers.get(PROOF_OF_INFERENCE_HEADER_NAME) ??
    headers.get(PROOF_OF_INFERENCE_HEADER_NAME.toLowerCase())
  if (raw === null) {
    return undefined
  }
  return parseInferenceProof(raw) ?? undefined
}

/**
 * Formats a compact verifiable Proof-of-Inference badge suitable for CLI logs,
 * step summaries, and PR comments:
 * `0-ULP verified · sha256:<12hex> · <isa>`
 */
export function formatProofBadge(
  proof: ParsedProofHeader | InferenceReceipt | string,
  options?: ProofBadgeOptions | undefined,
): string {
  const resolved = typeof proof === 'string' ? parseProofHeader(proof) : proof
  if (resolved === null) {
    throw new RangeError('Invalid X-Aiah-Proof header')
  }
  const digest = normalizeSha256Hex(resolved.receiptSha256, 'receiptSha256')
  const isa = normalizeIsa(resolved.isa)
  const shownDigest =
    options?.fullDigest === true ? digest : digest.slice(0, 12)
  const label = resolved.zeroUlp ? '0-ULP verified' : 'verified'
  return `${label} · sha256:${shownDigest} · ${isa}`
}

/**
 * Formats a compact verifiable badge line for Pullfrog PR comments and GitHub
 * step summaries, embedding the raw header in an HTML comment when available
 * so auditors can verify receipts offline.
 */
export function formatProofCommentBadge(
  proof: ParsedProofHeader | InferenceProof | InferenceReceipt | string,
): string {
  const badge = formatProofBadge(proof)
  let rawHeader: string | undefined
  if (typeof proof === 'string') {
    const parsed = parseInferenceProof(proof)
    rawHeader = parsed?.rawHeader
  } else if ('rawHeader' in proof && typeof proof.rawHeader === 'string') {
    rawHeader = proof.rawHeader
  } else if ('promptSha256' in proof) {
    rawHeader = formatProofHeader(proof)
  }
  return rawHeader !== undefined
    ? `<!-- aiah-proof:${rawHeader} -->\n\`${badge}\``
    : `\`${badge}\``
}
