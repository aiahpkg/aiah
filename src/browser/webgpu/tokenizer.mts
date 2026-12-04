/**
 * @file Browser-native GGUF tokenizer supporting both Qwen3.5 GPT-2 byte-level
 *   BPE and SentencePiece unigram vocabularies directly from a parsed GGUF
 *   header (zero WASM dependencies).
 */

import type { Message } from '../../types.mts'
import type { GgufHeader } from '../gguf.mts'

const SPIECE_UNDERLINE = '\u2581'
const BYTE_TOKEN_RE = /^<0x([0-9A-Fa-f]{2})>$/
const utf8Encoder = new TextEncoder()

export interface GgufTokenizer {
  readonly addBos: boolean
  readonly bosTokenId: number
  readonly endThinkTokenId: number | undefined
  readonly eosTokenId: number
  readonly modelType: 'gpt2' | 'spiece'
  readonly stopTokenIds: ReadonlySet<number>
  readonly vocabSize: number
  decode(tokenIds: readonly number[]): string
  decodeToken(tokenId: number): string
  encode(text: string, options?: { addBos?: boolean | undefined }): number[]
}

export interface ChatFormatOptions {
  /**
   * Enable Qwen3.5 thinking block (`<think>\n`) at generation prompt start.
   * Defaults to true (paired with bounded reasoning budget in decode).
   */
  readonly enableThinking?: boolean | undefined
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

// Standard GPT-2 bytes-to-unicode reversible table used by Qwen3.5 BPE.
function buildGpt2ByteMaps(): {
  byteToChar: readonly string[]
  charToByte: ReadonlyMap<string, number>
} {
  const printable: number[] = []
  for (let b = 33; b <= 126; b += 1) {
    printable.push(b)
  }
  for (let b = 161; b <= 172; b += 1) {
    printable.push(b)
  }
  for (let b = 174; b <= 255; b += 1) {
    printable.push(b)
  }
  const present = new Set(printable)
  const byteToChar: string[] = Array.from({ length: 256 })
  const charToByte = new Map<string, number>()
  let extra = 256
  for (let b = 0; b < 256; b += 1) {
    const code = present.has(b) ? b : extra++
    const ch = String.fromCodePoint(code)
    byteToChar[b] = ch
    charToByte.set(ch, b)
  }
  return { byteToChar, charToByte }
}

const GPT2_MAPS = buildGpt2ByteMaps()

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

function encodeGpt2BpeSegment(
  text: string,
  tokenToId: ReadonlyMap<string, number>,
  mergeRanks: ReadonlyMap<string, number>,
  unkId: number,
): number[] {
  const rawBytes = utf8Encoder.encode(text)
  if (rawBytes.byteLength === 0) {
    return []
  }
  const symbols: string[] = []
  for (let i = 0; i < rawBytes.byteLength; i += 1) {
    symbols.push(GPT2_MAPS.byteToChar[rawBytes[i]!]!)
  }

  while (symbols.length > 1) {
    let bestRank = Number.POSITIVE_INFINITY
    let bestIndex = -1
    for (let i = 0; i < symbols.length - 1; i += 1) {
      const rank = mergeRanks.get(`${symbols[i]} ${symbols[i + 1]}`)
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank
        bestIndex = i
      }
    }
    if (bestIndex === -1) {
      break
    }
    symbols.splice(
      bestIndex,
      2,
      `${symbols[bestIndex]}${symbols[bestIndex + 1]}`,
    )
  }

  const ids: number[] = []
  for (const sym of symbols) {
    const id = tokenToId.get(sym)
    if (id !== undefined) {
      ids.push(id)
    } else {
      for (const ch of sym) {
        ids.push(tokenToId.get(ch) ?? unkId)
      }
    }
  }
  return ids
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

const CANDIDATE_SPECIAL_TOKENS = [
  '<|im_start|>',
  '<|im_end|>',
  '<|endoftext|>',
  '<think>',
  '</think>',
  '<bos>',
  '<eos>',
  '<start_of_turn>',
  '<end_of_turn>',
  '<|turn>',
  '<turn|>',
] as const

const CANDIDATE_STOP_TOKENS = [
  '<|im_end|>',
  '<|endoftext|>',
  '<end_of_turn>',
  '<turn|>',
] as const

function buildMergeRanks(rawMerges: unknown): Map<string, number> {
  const mergeRanks = new Map<string, number>()
  if (Array.isArray(rawMerges)) {
    for (let i = 0; i < rawMerges.length; i += 1) {
      mergeRanks.set(String(rawMerges[i]), i)
    }
  }
  return mergeRanks
}

function buildTokenLookup(tokens: readonly string[]): {
  maxPieceLen: number
  tokenToId: Map<string, number>
} {
  const tokenToId = new Map<string, number>()
  let maxPieceLen = 1
  for (let i = 0; i < tokens.length; i += 1) {
    const piece = tokens[i]!
    tokenToId.set(piece, i)
    if (piece.length > maxPieceLen && piece.length <= 64) {
      maxPieceLen = piece.length
    }
  }
  return { maxPieceLen, tokenToId }
}

function decodeGpt2PieceBytes(piece: string): Uint8Array {
  const bytes: number[] = []
  for (const ch of piece) {
    const b = GPT2_MAPS.charToByte.get(ch)
    if (b !== undefined) {
      bytes.push(b)
    } else {
      for (const u of utf8Encoder.encode(ch)) {
        bytes.push(u)
      }
    }
  }
  return new Uint8Array(bytes)
}

function decodeTokenizerPieceBytes(
  piece: string | undefined,
  specialSet: ReadonlySet<string>,
  modelType: 'gpt2' | 'spiece',
): Uint8Array {
  if (piece === undefined || specialSet.has(piece)) {
    return new Uint8Array(0)
  }
  if (modelType === 'gpt2') {
    return decodeGpt2PieceBytes(piece)
  }
  const byteMatch = BYTE_TOKEN_RE.exec(piece)
  if (byteMatch !== null) {
    return new Uint8Array([Number.parseInt(byteMatch[1]!, 16)])
  }
  return utf8Encoder.encode(piece.replaceAll(SPIECE_UNDERLINE, ' '))
}

/**
 * Extracts a GPT-2 BPE (Qwen3.5) or SentencePiece tokenizer directly from a
 * parsed GGUF header.
 */
export function createGgufTokenizer(header: GgufHeader): GgufTokenizer {
  const rawTokens = header.metadata['tokenizer.ggml.tokens']
  if (!Array.isArray(rawTokens) || rawTokens.length === 0) {
    throw new Error('GGUF header is missing tokenizer.ggml.tokens metadata.')
  }
  const tokens: string[] = rawTokens.map(value => String(value))
  const modelType: 'gpt2' | 'spiece' =
    header.metadata['tokenizer.ggml.model'] === 'gpt2' ||
    Array.isArray(header.metadata['tokenizer.ggml.merges'])
      ? 'gpt2'
      : 'spiece'

  const rawScores = header.metadata['tokenizer.ggml.scores']
  const scores: number[] = Array.isArray(rawScores)
    ? rawScores.map(value => (typeof value === 'number' ? value : 0))
    : tokens.map(() => 0)

  const mergeRanks = buildMergeRanks(header.metadata['tokenizer.ggml.merges'])
  const { maxPieceLen, tokenToId } = buildTokenLookup(tokens)

  const bosTokenId = readIntMeta(
    header,
    'tokenizer.ggml.bos_token_id',
    modelType === 'gpt2' ? 248_044 : 2,
  )
  const eosTokenId = readIntMeta(
    header,
    'tokenizer.ggml.eos_token_id',
    modelType === 'gpt2' ? 248_046 : 1,
  )
  const unkTokenId = readIntMeta(header, 'tokenizer.ggml.unknown_token_id', 0)
  const addBos =
    modelType === 'gpt2'
      ? header.metadata['tokenizer.ggml.add_bos_token'] === true
      : header.metadata['tokenizer.ggml.add_bos_token'] !== false
  const byteTokens = buildByteTokenTable(tokenToId)

  const specialTokens = CANDIDATE_SPECIAL_TOKENS.filter(tok =>
    tokenToId.has(tok),
  )
  const stopTokenIds = new Set<number>([eosTokenId])
  for (const stop of CANDIDATE_STOP_TOKENS) {
    const id = tokenToId.get(stop)
    if (id !== undefined) {
      stopTokenIds.add(id)
    }
  }
  const endThinkTokenId = tokenToId.get('</think>')
  const specialSet = new Set<string>(specialTokens)

  return {
    addBos,
    bosTokenId,
    decode(tokenIds: readonly number[]): string {
      const decoder = new TextDecoder('utf-8')
      let text = ''
      for (const id of tokenIds) {
        const bytes = decodeTokenizerPieceBytes(
          tokens[id],
          specialSet,
          modelType,
        )
        if (bytes.byteLength > 0) {
          text += decoder.decode(bytes, { stream: true })
        }
      }
      text += decoder.decode()
      return text
    },
    decodeToken(tokenId: number): string {
      const bytes = decodeTokenizerPieceBytes(
        tokens[tokenId],
        specialSet,
        modelType,
      )
      return bytes.byteLength === 0
        ? ''
        : new TextDecoder('utf-8').decode(bytes)
    },
    encode(text: string, options?: { addBos?: boolean | undefined }): number[] {
      const ids: number[] = []
      if (options?.addBos ?? addBos) {
        ids.push(bosTokenId)
      }
      for (const segment of splitBySpecialTokens(text, specialTokens)) {
        if (segment.special) {
          ids.push(tokenToId.get(segment.text)!)
        } else if (modelType === 'gpt2') {
          ids.push(
            ...encodeGpt2BpeSegment(
              segment.text,
              tokenToId,
              mergeRanks,
              unkTokenId,
            ),
          )
        } else {
          ids.push(
            ...encodeUnigramSegment(
              segment.text.replaceAll(' ', SPIECE_UNDERLINE),
              tokenToId,
              scores,
              maxPieceLen,
              byteTokens,
              unkTokenId,
            ),
          )
        }
      }
      return ids
    },
    endThinkTokenId,
    eosTokenId,
    modelType,
    stopTokenIds,
    vocabSize: tokens.length,
  }
}

/**
 * Formats Aiah chat messages into Qwen3.5 ChatML turn markers.
 */
export function formatChatMessages(
  messages: readonly Message[],
  options: ChatFormatOptions = {},
): string {
  const enableThinking = options.enableThinking ?? true
  let out = ''
  for (const message of messages) {
    out += `<|im_start|>${message.role}\n${message.content}<|im_end|>\n`
  }
  out += enableThinking
    ? '<|im_start|>assistant\n<think>\n'
    : '<|im_start|>assistant\n<think>\n\n</think>\n\n'
  return out
}
