/**
 * @file Chunked HTTP Range / pre-split shard weight streamer with Web Crypto
 *   SHA-256 verification and OPFS persistence. Keeps peak JS heap bounded to
 *   one chunk (<= 256 MiB) and serves arbitrary byte ranges (GGUF headers,
 *   tensor slices, and per-token PLE rows) directly from cached chunks.
 */

import {
  DEFAULT_CHUNK_BYTES,
  planModelChunks,
  type ModelChunkPlan,
} from './gguf.mts'

export interface ChunkProgressEvent {
  readonly cached: boolean
  readonly chunkIndex: number
  readonly loadedBytes: number
  readonly totalBytes: number
  readonly totalChunks: number
}

/**
 * Minimal OPFS-compatible storage backend (persisted or in-memory).
 */
export interface ChunkStorageBackend {
  read(chunkIndex: number): Promise<Uint8Array | undefined>
  write(chunkIndex: number, data: Uint8Array): Promise<void>
}

export interface ChunkStreamOptions {
  readonly abortSignal?: AbortSignal | undefined
  readonly chunkBytes?: number | undefined
  readonly expectedSha256s?: readonly string[] | undefined
  readonly fetch?: typeof fetch | undefined
  readonly onProgress?: ((event: ChunkProgressEvent) => void) | undefined
  /**
   * Optional list of pre-split shard URLs (e.g. 256 MiB parts). When provided,
   * chunk `i` is fetched from `shardUrls[i]` instead of using an HTTP `Range`
   * header against `url`.
   */
  readonly shardUrls?: readonly string[] | undefined
  readonly storage?: ChunkStorageBackend | undefined
  readonly totalBytes: number
  readonly url: string
}

/**
 * Minimal subset of the Origin Private File System directory handle API.
 */
export interface OpfsDirectoryLike {
  getFileHandle(
    name: string,
    options?: { create?: boolean | undefined },
  ): Promise<{
    createWritable(): Promise<{
      close(): Promise<void>
      write(data: Uint8Array): Promise<void>
    }>
    getFile(): Promise<{
      arrayBuffer(): Promise<ArrayBuffer>
    }>
  }>
}

/**
 * Creates a chunk store backed by the browser's Origin Private File System
 * (OPFS) so downloaded model chunks survive page reloads with near-native I/O.
 */
export function createOpfsChunkStore(
  directory: OpfsDirectoryLike,
  prefix = 'gemma-chunk-',
): ChunkStorageBackend {
  return {
    async read(chunkIndex: number): Promise<Uint8Array | undefined> {
      try {
        const handle = await directory.getFileHandle(`${prefix}${chunkIndex}`, {
          create: false,
        })
        const file = await handle.getFile()
        return new Uint8Array(await file.arrayBuffer())
      } catch {
        return undefined
      }
    },
    async write(chunkIndex: number, data: Uint8Array): Promise<void> {
      const handle = await directory.getFileHandle(`${prefix}${chunkIndex}`, {
        create: true,
      })
      const writable = await handle.createWritable()
      try {
        await writable.write(data)
      } finally {
        await writable.close()
      }
    },
  }
}

/**
 * Creates an in-memory chunk store (useful for tests or private browsing tabs
 * without OPFS).
 */
export function createMemoryChunkStore(): ChunkStorageBackend {
  const chunks = new Map<number, Uint8Array>()
  return {
    async read(chunkIndex: number): Promise<Uint8Array | undefined> {
      return chunks.get(chunkIndex)
    },
    async write(chunkIndex: number, data: Uint8Array): Promise<void> {
      chunks.set(chunkIndex, data)
    },
  }
}

async function sha256Hex(data: Uint8Array): Promise<string> {
  const copy = new Uint8Array(data.byteLength)
  copy.set(data)
  const digest = await crypto.subtle.digest('SHA-256', copy)
  const bytes = new Uint8Array(digest)
  let hex = ''
  for (let i = 0; i < bytes.length; i += 1) {
    hex += bytes[i]!.toString(16).padStart(2, '0')
  }
  return hex
}

async function verifyChunkDigest(
  chunk: ModelChunkPlan,
  data: Uint8Array,
): Promise<void> {
  if (chunk.expectedSha256 === undefined) {
    return
  }
  const actual = await sha256Hex(data)
  if (actual !== chunk.expectedSha256.toLowerCase()) {
    throw new Error(
      `Chunk ${chunk.index} SHA-256 mismatch: expected ${chunk.expectedSha256}, got ${actual}.`,
    )
  }
}

/**
 * Streams a model in bounded chunks (`<= 256 MiB`) via HTTP `Range` requests
 * or pre-split shard URLs, verifies optional SHA-256 digests, caches chunks in
 * OPFS (or memory), and serves arbitrary byte ranges across chunk boundaries.
 */
export class ChunkedModelReader {
  readonly chunks: readonly ModelChunkPlan[]
  readonly chunkBytes: number
  readonly totalBytes: number
  private readonly fetchImpl: typeof fetch
  private readonly shardUrls: readonly string[] | undefined
  private readonly storage: ChunkStorageBackend
  private readonly url: string
  private loadedBytes = 0
  private readonly onProgress: ((event: ChunkProgressEvent) => void) | undefined

  constructor(options: ChunkStreamOptions) {
    this.url = options.url
    this.totalBytes = options.totalBytes
    this.chunkBytes = options.chunkBytes ?? DEFAULT_CHUNK_BYTES
    this.chunks = planModelChunks(options.totalBytes, {
      chunkBytes: this.chunkBytes,
      expectedSha256s: options.expectedSha256s,
    })
    if (
      options.shardUrls !== undefined &&
      options.shardUrls.length !== this.chunks.length
    ) {
      throw new RangeError(
        `shardUrls length (${options.shardUrls.length}) must match chunk count (${this.chunks.length}).`,
      )
    }
    this.shardUrls = options.shardUrls
    this.fetchImpl = options.fetch ?? globalThis.fetch
    this.storage = options.storage ?? createMemoryChunkStore()
    this.onProgress = options.onProgress
  }

  /**
   * Fetches (or reads from OPFS cache) a single chunk and verifies its length
   * and optional SHA-256 digest.
   */
  async loadChunk(
    chunkIndex: number,
    abortSignal?: AbortSignal | undefined,
  ): Promise<Uint8Array> {
    const plan = this.chunks[chunkIndex]
    if (plan === undefined) {
      throw new RangeError(`Chunk index ${chunkIndex} out of bounds.`)
    }
    const cached = await this.storage.read(chunkIndex)
    if (cached !== undefined && cached.byteLength === plan.byteLength) {
      await verifyChunkDigest(plan, cached)
      this.loadedBytes = Math.min(
        this.totalBytes,
        this.loadedBytes + plan.byteLength,
      )
      this.onProgress?.({
        cached: true,
        chunkIndex,
        loadedBytes: this.loadedBytes,
        totalBytes: this.totalBytes,
        totalChunks: this.chunks.length,
      })
      return cached
    }

    const shardUrl = this.shardUrls?.[chunkIndex]
    const requestInit: RequestInit = {}
    if (shardUrl === undefined) {
      requestInit.headers = { Range: `bytes=${plan.startByte}-${plan.endByte}` }
    }
    if (abortSignal !== undefined) {
      requestInit.signal = abortSignal
    }
    const response = await this.fetchImpl(shardUrl ?? this.url, requestInit)
    if (!response.ok) {
      throw new Error(
        `Failed to fetch model chunk ${chunkIndex} (HTTP ${response.status}).`,
      )
    }
    const data = new Uint8Array(await response.arrayBuffer())
    if (data.byteLength !== plan.byteLength) {
      throw new Error(
        `Model chunk ${chunkIndex} length mismatch: expected ${plan.byteLength} bytes, got ${data.byteLength}.`,
      )
    }
    await verifyChunkDigest(plan, data)
    await this.storage.write(chunkIndex, data)
    this.loadedBytes = Math.min(
      this.totalBytes,
      this.loadedBytes + plan.byteLength,
    )
    this.onProgress?.({
      cached: false,
      chunkIndex,
      loadedBytes: this.loadedBytes,
      totalBytes: this.totalBytes,
      totalChunks: this.chunks.length,
    })
    return data
  }

  /**
   * Reads an arbitrary `[offset, offset + length)` byte range spanning one or
   * more chunks. Used for GGUF header parsing, sliced GPU tensor uploads, and
   * on-demand OPFS row lookups for Gemma 4's Per-Layer Embeddings.
   */
  async readRange(
    offset: number,
    length: number,
    abortSignal?: AbortSignal | undefined,
  ): Promise<Uint8Array> {
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(length) ||
      offset < 0 ||
      length < 0 ||
      offset + length > this.totalBytes
    ) {
      throw new RangeError(
        `Byte range [${offset}, ${offset + length}) is outside model size ${this.totalBytes}.`,
      )
    }
    if (length === 0) {
      return new Uint8Array(0)
    }
    const output = new Uint8Array(length)
    let written = 0
    while (written < length) {
      const pos = offset + written
      const chunkIndex = Math.floor(pos / this.chunkBytes)
      const chunkOffset = pos - chunkIndex * this.chunkBytes
      const chunkData = await this.loadChunk(chunkIndex, abortSignal)
      const take = Math.min(
        length - written,
        chunkData.byteLength - chunkOffset,
      )
      output.set(chunkData.subarray(chunkOffset, chunkOffset + take), written)
      written += take
    }
    return output
  }
}
