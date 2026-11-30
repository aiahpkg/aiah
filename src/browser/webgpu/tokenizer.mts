/**
 * @file Browser-native SentencePiece tokenizer backed directly by the vocab and
 *   unigram scores embedded in a parsed GGUF header (zero WASM dependencies).
 */

import type { Message } from '../../types.mts'
import type { GgufHeader } from '../gguf.mts'

const SPIECE_UNDERLINE = '\u2581'
const BYTE_TOKEN_RE = /^<0x([0-9A-Fa-f]{2})>$/
const utf8Encoder = new TextEncoder()

export interface GgufTokenizer {
  readonly addBos: boolean
  readonly bosTokenId: number
  readonly eosTokenId: number
  readonly stopTokenIds: ReadonlySet<number>
  readonly vocabSize: number
  decode(tokenIds: readonly number[]): string
  decodeToken(tokenId: number): string
  encode(text: string, options?: { addBos?: boolean | undefined }): number[]
}

function readIntMeta(
  header: GgufHeader,
  key: string,
  fallback: number,
): number {
  const value = header.metadata[key]
  return typeof value === 'number' && Number.isSafeInteger(value)
    ? value
    : fallback
}

function buildByteTokenTable(
  tokenToId: ReadonlyMap<string, number>,
): ReadonlyArray<number | undefined> {
  const table: Array<number | undefined> = Array.from({ length: 256 })
  for (let byte = 0; byte < 256; byte += 1) {
    const hex = byte.toString(16).toUpperCase().padStart(2, '0')
    table[byte] = tokenToId.get(`<0x${hex}>`)
  }
  return table
}

function encodeByteFallback(
  text: string,
  byteTokens: ReadonlyArray<number | undefined>,
  unkId: number,
): number[] {
  const bytes = utf8Encoder.encode(text)
  const ids: number[] = []
  for (let i = 0; i < bytes.length; i += 1) {
    ids.push(byteTokens[bytes[i]!] ?? unkId)
  }
  return ids
}

function splitBySpecialTokens(
  text: string,
  specialTokens: readonly string[],
): Array<{ special: boolean; text: string }> {
  if (specialTokens.length === 0 || text.length === 0) {
    return text.length === 0 ? [] : [{ special: false, text }]
  }
  const segments: Array<{ special: boolean; text: string }> = []
  let cursor = 0
  while (cursor < text.length) {
    let bestPos = -1
    let bestToken = ''
    for (const token of specialTokens) {
      const pos = text.indexOf(token, cursor)
      if (pos !== -1 && (bestPos === -1 || pos < bestPos)) {
        bestPos = pos
        bestToken = token
      }
    }
    if (bestPos === -1) {
      segments.push({ special: false, text: text.slice(cursor) })
      break
    }
    if (bestPos > cursor) {
      segments.push({ special: false, text: text.slice(cursor, bestPos) })
    }
    segments.push({ special: true, text: bestToken })
    cursor = bestPos + bestToken.length
  }
  return segments
}

function encodeUnigramSegment(
  normalized: string,
  tokenToId: ReadonlyMap<string, number>,
  scores: readonly number[],
  maxPieceLen: number,
  byteTokens: ReadonlyArray<number | undefined>,
  unkId: number,
): number[] {
  const n = normalized.length
  const bestScore = new Float64Array(n + 1)
  bestScore.fill(Number.NEGATIVE_INFINITY)
  bestScore[0] = 0
  const bestPrev = new Int32Array(n + 1)
  const bestTokenId = new Int32Array(n + 1)
  bestTokenId.fill(-1)

  for (let i = 0; i < n; i += 1) {
    if (bestScore[i] === Number.NEGATIVE_INFINITY) {
      continue
    }
    const maxEnd = Math.min(n, i + maxPieceLen)
    let matched = false
    for (let end = i + 1; end <= maxEnd; end += 1) {
      const id = tokenToId.get(normalized.slice(i, end))
      if (id === undefined) {
        continue
      }
      matched = true
      const score = bestScore[i]! + (scores[id] ?? 0)
      if (score > bestScore[end]!) {
        bestScore[end] = score
        bestPrev[end] = i
        bestTokenId[end] = id
      }
    }
    if (!matched) {
      const charEnd = i + (normalized.codePointAt(i)! > 0xff_ff ? 2 : 1)
      const penalty = bestScore[i]! - 100
      if (penalty > bestScore[charEnd]!) {
        bestScore[charEnd] = penalty
        bestPrev[charEnd] = i
        bestTokenId[charEnd] = -1
      }
    }
  }

  const reversed: number[] = []
  let pos = n
  while (pos > 0) {
    const prev = bestPrev[pos]!
    const id = bestTokenId[pos]!
    if (id >= 0) {
      reversed.push(id)
    } else {
      const fallback = encodeByteFallback(
        normalized.slice(prev, pos),
        byteTokens,
        unkId,
      )
      for (let k = fallback.length - 1; k >= 0; k -= 1) {
        reversed.push(fallback[k]!)
      }
    }
    pos = prev
  }
  reversed.reverse()
  return reversed
}

/**
 * Extracts a SentencePiece tokenizer directly from a parsed GGUF header.
 */
export function createGgufTokenizer(header: GgufHeader): GgufTokenizer {
  const rawTokens = header.metadata['tokenizer.ggml.tokens']
  if (!Array.isArray(rawTokens) || rawTokens.length === 0) {
    throw new Error('GGUF header is missing tokenizer.ggml.tokens metadata.')
  }
  const tokens: string[] = rawTokens.map(value => String(value))
  const rawScores = header.metadata['tokenizer.ggml.scores']
  const scores: number[] = Array.isArray(rawScores)
    ? rawScores.map(value => (typeof value === 'number' ? value : 0))
    : tokens.map(() => 0)

  const tokenToId = new Map<string, number>()
  let maxPieceLen = 1
  for (let i = 0; i < tokens.length; i += 1) {
    const piece = tokens[i]!
    tokenToId.set(piece, i)
    if (piece.length > maxPieceLen && piece.length <= 64) {
      maxPieceLen = piece.length
    }
  }

  const bosTokenId = readIntMeta(header, 'tokenizer.ggml.bos_token_id', 2)
  const eosTokenId = readIntMeta(header, 'tokenizer.ggml.eos_token_id', 1)
  const unkTokenId = readIntMeta(header, 'tokenizer.ggml.unknown_token_id', 3)
  const addBos = header.metadata['tokenizer.ggml.add_bos_token'] !== false
  const byteTokens = buildByteTokenTable(tokenToId)

  const candidateSpecials = [
    '<bos>',
    '<eos>',
    '<start_of_turn>',
    '<end_of_turn>',
    '<|turn>',
    '<turn|>',
  ]
  const specialTokens = candidateSpecials.filter(tok => tokenToId.has(tok))
  const stopTokenIds = new Set<number>([eosTokenId])
  for (const stop of ['<end_of_turn>', '<turn|>']) {
    const id = tokenToId.get(stop)
    if (id !== undefined) {
      stopTokenIds.add(id)
    }
  }

  const specialSet = new Set(specialTokens)

  function decodePieceBytes(tokenId: number): Uint8Array {
    const piece = tokens[tokenId]
    if (piece === undefined || specialSet.has(piece)) {
      return new Uint8Array(0)
    }
    const byteMatch = BYTE_TOKEN_RE.exec(piece)
    if (byteMatch !== null) {
      return new Uint8Array([Number.parseInt(byteMatch[1]!, 16)])
    }
    return utf8Encoder.encode(piece.replaceAll(SPIECE_UNDERLINE, ' '))
  }

  return {
    addBos,
    bosTokenId,
    decode(tokenIds: readonly number[]): string {
      const decoder = new TextDecoder('utf-8')
      let text = ''
      for (const id of tokenIds) {
        const bytes = decodePieceBytes(id)
        if (bytes.byteLength > 0) {
          text += decoder.decode(bytes, { stream: true })
        }
      }
      text += decoder.decode()
      return text
    },
    decodeToken(tokenId: number): string {
      const bytes = decodePieceBytes(tokenId)
      return bytes.byteLength === 0
        ? ''
        : new TextDecoder('utf-8').decode(bytes)
    },
    encode(text: string, options?: { addBos?: boolean | undefined }): number[] {
      const ids: number[] = []
      if (options?.addBos ?? addBos) {
        ids.push(bosTokenId)
      }
      const segments = splitBySpecialTokens(text, specialTokens)
      for (const segment of segments) {
        if (segment.special) {
          ids.push(tokenToId.get(segment.text)!)
          continue
        }
        const normalized = segment.text.replaceAll(' ', SPIECE_UNDERLINE)
        ids.push(
          ...encodeUnigramSegment(
            normalized,
            tokenToId,
            scores,
            maxPieceLen,
            byteTokens,
            unkTokenId,
          ),
        )
      }
      return ids
    },
    eosTokenId,
    stopTokenIds,
    vocabSize: tokens.length,
  }
}

/**
 * Formats Aiah chat messages into Gemma instruction-tuned turn markers.
 */
export function formatGemmaMessages(messages: readonly Message[]): string {
  let out = ''
  for (const message of messages) {
    const role = message.role === 'assistant' ? 'model' : 'user'
    out += `<start_of_turn>${role}\n${message.content}<end_of_turn>\n`
  }
  out += '<start_of_turn>model\n'
  return out
}
