/**
 * @file Node-only cryptographic Proof-of-Inference computation and offline
 *   verification (`aiah-poi-v1` canonical SHA-256 transcript).
 */

import { createHash, timingSafeEqual } from 'node:crypto'

import {
  formatProofBadge,
  formatProofHeader,
  parseProofHeader,
  PROOF_OF_INFERENCE_DOMAIN,
  PROOF_OF_INFERENCE_VERSION,
} from './proof.mts'
import type {
  InferenceReceipt,
  InferenceReceiptInput,
  ParsedProofHeader,
} from './proof.mts'

const SHA256_HEX_RE = /^[0-9a-f]{64}$/i
const ISA_TOKEN_RE = /^[a-z0-9._-]+$/i
const MAX_UINT32 = 0xff_ff_ff_ff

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
  for (let i = 0; i < tokens.length; i += 1) {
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

function computeTranscriptDigest(fields: {
  elfSha256: string
  modelSha256: string
  mtpSha256?: string | undefined
  isa: string
  zeroUlp: boolean
  tokenCount: number
  promptSha256: string
  outputSha256: string
  tokenStreamSha256: string
}): string {
  const transcript = [
    PROOF_OF_INFERENCE_DOMAIN,
    `elf=${fields.elfSha256}`,
    `model=${fields.modelSha256}`,
    `mtp=${fields.mtpSha256 ?? ''}`,
    `isa=${fields.isa}`,
    `zero_ulp=${fields.zeroUlp ? '1' : '0'}`,
    `token_count=${String(fields.tokenCount)}`,
    `prompt=${fields.promptSha256}`,
    `output=${fields.outputSha256}`,
    `tokens=${fields.tokenStreamSha256}`,
    '',
  ].join('\0')
  return createHash('sha256').update(transcript, 'utf8').digest('hex')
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

  const receiptSha256 = computeTranscriptDigest({
    elfSha256,
    modelSha256,
    mtpSha256,
    isa,
    zeroUlp,
    tokenCount: input.outputTokens.length,
    promptSha256,
    outputSha256,
    tokenStreamSha256,
  })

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
 * Verifies the internal canonical SHA-256 transcript digest of a standalone
 * `InferenceReceipt` object without needing the raw prompt/output bytes.
 */
export function verifyReceiptTranscript(receipt: InferenceReceipt): boolean {
  if (receipt.version !== PROOF_OF_INFERENCE_VERSION) {
    return false
  }
  if (
    !Number.isInteger(receipt.tokenCount) ||
    receipt.tokenCount < 0 ||
    typeof receipt.zeroUlp !== 'boolean'
  ) {
    return false
  }
  try {
    const elfSha256 = normalizeSha256Hex(receipt.elfSha256, 'elfSha256')
    const modelSha256 = normalizeSha256Hex(receipt.modelSha256, 'modelSha256')
    const mtpSha256 =
      receipt.mtpSha256 !== undefined
        ? normalizeSha256Hex(receipt.mtpSha256, 'mtpSha256')
        : undefined
    const isa = normalizeIsa(receipt.isa)
    const promptSha256 = normalizeSha256Hex(
      receipt.promptSha256,
      'promptSha256',
    )
    const outputSha256 = normalizeSha256Hex(
      receipt.outputSha256,
      'outputSha256',
    )
    const tokenStreamSha256 = normalizeSha256Hex(
      receipt.tokenStreamSha256,
      'tokenStreamSha256',
    )
    const receiptSha256 = normalizeSha256Hex(
      receipt.receiptSha256,
      'receiptSha256',
    )
    const expected = computeTranscriptDigest({
      elfSha256,
      modelSha256,
      mtpSha256,
      isa,
      zeroUlp: receipt.zeroUlp,
      tokenCount: receipt.tokenCount,
      promptSha256,
      outputSha256,
      tokenStreamSha256,
    })
    return safeHexEqual(receiptSha256, expected)
  } catch {
    return false
  }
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

export interface OfflineProofVerificationResult {
  readonly badge?: string | undefined
  readonly error?: string | undefined
  readonly header?: string | undefined
  readonly headerMatches?: boolean | undefined
  readonly mode:
    | 'header'
    | 'header-input'
    | 'header-receipt'
    | 'invalid'
    | 'receipt'
    | 'transcript'
  readonly ok: boolean
  readonly parsed?: ParsedProofHeader | undefined
  readonly receipt?: InferenceReceipt | undefined
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function isReceiptCandidate(value: unknown): value is InferenceReceipt {
  if (!isRecord(value)) {
    return false
  }
  return (
    value['version'] === PROOF_OF_INFERENCE_VERSION &&
    typeof value['elfSha256'] === 'string' &&
    typeof value['modelSha256'] === 'string' &&
    typeof value['isa'] === 'string' &&
    typeof value['zeroUlp'] === 'boolean' &&
    typeof value['tokenCount'] === 'number' &&
    typeof value['promptSha256'] === 'string' &&
    typeof value['outputSha256'] === 'string' &&
    typeof value['tokenStreamSha256'] === 'string' &&
    typeof value['receiptSha256'] === 'string'
  )
}

function isReceiptInputCandidate(
  value: unknown,
): value is InferenceReceiptInput {
  if (!isRecord(value)) {
    return false
  }
  return (
    typeof value['elfSha256'] === 'string' &&
    typeof value['modelSha256'] === 'string' &&
    typeof value['isa'] === 'string' &&
    typeof value['prompt'] === 'string' &&
    typeof value['output'] === 'string' &&
    Array.isArray(value['outputTokens'])
  )
}

function verifyReceiptWithInput(
  rawReceipt: InferenceReceipt,
  rawInput: unknown,
  rawHeader: string | undefined,
): OfflineProofVerificationResult {
  if (!isReceiptInputCandidate(rawInput)) {
    return {
      error: 'Bundle "input" is missing required receipt input fields.',
      mode: 'receipt',
      ok: false,
    }
  }
  const receiptOk = verifyInferenceReceipt(rawReceipt, rawInput)
  const headerMatches =
    rawHeader !== undefined
      ? verifyProofHeader(rawHeader, rawReceipt)
      : undefined
  const ok = receiptOk && (headerMatches ?? true)
  return {
    ...(ok
      ? {
          badge: formatProofBadge(rawReceipt),
          header: rawHeader ?? formatProofHeader(rawReceipt),
        }
      : {
          error: !receiptOk
            ? 'Cryptographic receipt digest does not match inputs.'
            : 'X-Aiah-Proof header does not match verified receipt.',
        }),
    ...(headerMatches !== undefined ? { headerMatches } : {}),
    mode: 'receipt',
    ok,
    receipt: rawReceipt,
  }
}

function verifyReceiptOnly(
  rawReceipt: InferenceReceipt,
  rawHeader: string | undefined,
): OfflineProofVerificationResult {
  const transcriptOk = verifyReceiptTranscript(rawReceipt)
  if (rawHeader !== undefined) {
    const headerMatches = verifyProofHeader(rawHeader, rawReceipt)
    const ok = transcriptOk && headerMatches
    return {
      ...(ok
        ? {
            badge: formatProofBadge(rawReceipt),
            header: rawHeader,
          }
        : {
            error: !transcriptOk
              ? 'Receipt transcript SHA-256 verification failed.'
              : 'X-Aiah-Proof header does not match receipt.',
          }),
      headerMatches,
      mode: 'header-receipt',
      ok,
      receipt: rawReceipt,
    }
  }
  return {
    ...(transcriptOk
      ? {
          badge: formatProofBadge(rawReceipt),
          header: formatProofHeader(rawReceipt),
        }
      : { error: 'Receipt transcript SHA-256 verification failed.' }),
    mode: 'transcript',
    ok: transcriptOk,
    receipt: rawReceipt,
  }
}

function verifyHeaderOnly(rawHeader: string): OfflineProofVerificationResult {
  const parsed = parseProofHeader(rawHeader)
  if (parsed === null) {
    return {
      error: 'Malformed X-Aiah-Proof header.',
      mode: 'header',
      ok: false,
    }
  }
  return {
    badge: formatProofBadge(parsed),
    header: rawHeader,
    mode: 'header',
    ok: true,
    parsed,
  }
}

function verifyHeaderWithInput(
  rawHeader: string,
  rawInput: unknown,
): OfflineProofVerificationResult {
  const parsed = parseProofHeader(rawHeader)
  if (parsed === null) {
    return {
      error: 'Malformed X-Aiah-Proof header.',
      mode: 'header-input',
      ok: false,
    }
  }
  if (!isReceiptInputCandidate(rawInput)) {
    return {
      error: 'Bundle "input" is missing required receipt input fields.',
      mode: 'header-input',
      ok: false,
      parsed,
    }
  }
  let computed: InferenceReceipt
  try {
    computed = computeInferenceReceipt(rawInput)
  } catch (error) {
    return {
      error:
        error instanceof Error
          ? error.message
          : 'Invalid receipt input fields.',
      mode: 'header-input',
      ok: false,
      parsed,
    }
  }
  const headerMatches = verifyProofHeader(rawHeader, computed)
  return {
    ...(headerMatches
      ? {
          badge: formatProofBadge(computed),
          header: rawHeader,
        }
      : {
          error:
            'X-Aiah-Proof header does not match cryptographically recomputed receipt.',
        }),
    headerMatches,
    mode: 'header-input',
    ok: headerMatches,
    parsed,
    receipt: computed,
  }
}

function extractBundleHeader(
  record: Record<string, unknown>,
): string | undefined {
  if (typeof record['header'] === 'string') {
    return record['header']
  }
  if (typeof record['rawHeader'] === 'string') {
    return record['rawHeader']
  }
  const nestedProof = record['proof']
  if (isRecord(nestedProof) && typeof nestedProof['rawHeader'] === 'string') {
    return nestedProof['rawHeader']
  }
  return undefined
}

function verifyJsonBundle(
  record: Record<string, unknown>,
): OfflineProofVerificationResult {
  const rawReceipt = record['receipt']
  const rawInput = record['input']
  const rawHeader = extractBundleHeader(record)

  if (rawReceipt !== undefined) {
    if (!isReceiptCandidate(rawReceipt)) {
      return {
        error: 'Bundle "receipt" is missing required receipt fields.',
        mode: 'invalid',
        ok: false,
      }
    }
    return rawInput !== undefined
      ? verifyReceiptWithInput(rawReceipt, rawInput, rawHeader)
      : verifyReceiptOnly(rawReceipt, rawHeader)
  }
  if (rawInput !== undefined) {
    if (rawHeader !== undefined) {
      return verifyHeaderWithInput(rawHeader, rawInput)
    }
    return {
      error:
        'Bundle "input" requires a "receipt" or "header" to verify against.',
      mode: 'invalid',
      ok: false,
    }
  }
  if (rawHeader !== undefined) {
    return verifyHeaderOnly(rawHeader)
  }
  if (isReceiptCandidate(record)) {
    return verifyReceiptOnly(record, undefined)
  }
  return {
    error:
      'Expected an X-Aiah-Proof header string, a Proof-of-Inference receipt JSON, or a { receipt, input?, header? } bundle.',
    mode: 'invalid',
    ok: false,
  }
}

/**
 * Offline verifier entrypoint for `aiah verify-proof`. Accepts:
 *
 * - A compact `X-Aiah-Proof` header string (`v=1;receipt=...`),
 * - A standalone `InferenceReceipt` JSON object (verifies canonical transcript),
 * - Or a `{ receipt, input?, header? }` JSON verification bundle (full SHA-256
 *   recomputation + optional header binding check).
 */
export function verifyProofPayload(
  rawText: string,
): OfflineProofVerificationResult {
  const trimmed = rawText.trim()
  if (trimmed.length === 0) {
    return {
      error: 'Input is empty.',
      mode: 'invalid',
      ok: false,
    }
  }
  if (trimmed.startsWith('{')) {
    let parsed: unknown
    try {
      parsed = JSON.parse(trimmed)
    } catch {
      return {
        error: 'Input looks like JSON but failed to parse.',
        mode: 'invalid',
        ok: false,
      }
    }
    if (!isRecord(parsed)) {
      return {
        error: 'Expected a JSON object for Proof-of-Inference verification.',
        mode: 'invalid',
        ok: false,
      }
    }
    return verifyJsonBundle(parsed)
  }

  const parsedHeader = parseProofHeader(trimmed)
  if (parsedHeader === null) {
    return {
      error: 'Malformed X-Aiah-Proof header.',
      mode: 'header',
      ok: false,
    }
  }
  return {
    badge: formatProofBadge(parsedHeader),
    header: trimmed.toLowerCase().startsWith('x-aiah-proof:')
      ? trimmed.slice('x-aiah-proof:'.length).trim()
      : trimmed,
    mode: 'header',
    ok: true,
    parsed: parsedHeader,
  }
}
