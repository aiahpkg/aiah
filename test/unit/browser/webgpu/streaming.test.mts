import { createHash } from 'node:crypto'

import { describe, expect, it, vi } from 'vitest'

import {
  ChunkedModelReader,
  DEFAULT_CHUNK_BYTES,
  GGML_TYPE,
  GGUF_MAGIC,
  MAX_WEBGPU_CHUNK_BYTES,
  MIN_REQUIRED_BUFFER_BYTES,
  buildConv1dSiluShader,
  buildDeltaNetShader,
  buildGeGluShader,
  buildQ4_0MatvecShader,
  buildQ6_KMatvecShader,
  buildQ8_0MatvecShader,
  buildRmsNormShader,
  buildRopeShader,
  buildSwiGluShader,
  createMemoryChunkStore,
  createOpfsChunkStore,
  createWebGpuBackend,
  extractModelConfig,
  ggmlTensorByteLength,
  loadWebGpuModel,
  parseGgufHeader,
  planModelChunks,
  planTensorBuffers,
  probeWebGpuAvailability,
  shouldKeepTensorInOpfs,
  type OpfsDirectoryLike,
  type WebGpuBufferLike,
  type WebGpuDeviceLike,
  type WebGpuNavigatorLike,
} from '../../../../src/browser.mts'

const encoder = new TextEncoder()

interface SyntheticTensorSpec {
  readonly dims: readonly number[]
  readonly ggmlType: number
  readonly name: string
  readonly payload: Uint8Array
}

interface SyntheticMetadataEntry {
  readonly key: string
  readonly type: number
  readonly value: unknown
}

function writeString(parts: Uint8Array[], value: string): void {
  const bytes = encoder.encode(value)
  const len = new ArrayBuffer(8)
  new DataView(len).setBigUint64(0, BigInt(bytes.byteLength), true)
  parts.push(new Uint8Array(len), bytes)
}

function writeU32(parts: Uint8Array[], value: number): void {
  const buf = new ArrayBuffer(4)
  new DataView(buf).setUint32(0, value, true)
  parts.push(new Uint8Array(buf))
}

function writeU64(parts: Uint8Array[], value: bigint): void {
  const buf = new ArrayBuffer(8)
  new DataView(buf).setBigUint64(0, value, true)
  parts.push(new Uint8Array(buf))
}

function writeScalarMeta(
  parts: Uint8Array[],
  type: number,
  value: unknown,
): void {
  const buf = new ArrayBuffer(8)
  const view = new DataView(buf)
  switch (type) {
    case 0:
      view.setUint8(0, value as number)
      parts.push(new Uint8Array(buf, 0, 1))
      return
    case 1:
      view.setInt8(0, value as number)
      parts.push(new Uint8Array(buf, 0, 1))
      return
    case 2:
      view.setUint16(0, value as number, true)
      parts.push(new Uint8Array(buf, 0, 2))
      return
    case 3:
      view.setInt16(0, value as number, true)
      parts.push(new Uint8Array(buf, 0, 2))
      return
    case 4:
      view.setUint32(0, value as number, true)
      parts.push(new Uint8Array(buf, 0, 4))
      return
    case 5:
      view.setInt32(0, value as number, true)
      parts.push(new Uint8Array(buf, 0, 4))
      return
    case 6:
      view.setFloat32(0, value as number, true)
      parts.push(new Uint8Array(buf, 0, 4))
      return
    case 7:
      view.setUint8(0, value ? 1 : 0)
      parts.push(new Uint8Array(buf, 0, 1))
      return
    case 8:
      writeString(parts, value as string)
      return
    case 10:
      view.setBigUint64(0, value as bigint, true)
      parts.push(new Uint8Array(buf, 0, 8))
      return
    case 11:
      view.setBigInt64(0, value as bigint, true)
      parts.push(new Uint8Array(buf, 0, 8))
      return
    case 12:
      view.setFloat64(0, value as number, true)
      parts.push(new Uint8Array(buf, 0, 8))
      return
    default:
      throw new Error(`Unexpected test metadata type ${type}`)
  }
}

function writeMetaValue(
  parts: Uint8Array[],
  type: number,
  value: unknown,
): void {
  if (type !== 9) {
    writeScalarMeta(parts, type, value)
    return
  }
  const { elementType, items } = value as {
    elementType: number
    items: unknown[]
  }
  writeU32(parts, elementType)
  writeU64(parts, BigInt(items.length))
  for (const item of items) {
    writeMetaValue(parts, elementType, item)
  }
}

function buildSyntheticGguf(options: {
  alignment?: number
  metadata?: readonly SyntheticMetadataEntry[]
  tensors: readonly SyntheticTensorSpec[]
  version?: number
}): Uint8Array {
  const parts: Uint8Array[] = []
  writeU32(parts, GGUF_MAGIC)
  writeU32(parts, options.version ?? 3)
  writeU64(parts, BigInt(options.tensors.length))
  const metadata = options.metadata ?? []
  writeU64(parts, BigInt(metadata.length))

  for (const entry of metadata) {
    writeString(parts, entry.key)
    writeU32(parts, entry.type)
    writeMetaValue(parts, entry.type, entry.value)
  }

  let runningOffset = 0
  for (const tensor of options.tensors) {
    writeString(parts, tensor.name)
    writeU32(parts, tensor.dims.length)
    for (const dim of tensor.dims) {
      writeU64(parts, BigInt(dim))
    }
    writeU32(parts, tensor.ggmlType)
    writeU64(parts, BigInt(runningOffset))
    runningOffset += tensor.payload.byteLength
  }

  const headerSize = parts.reduce((sum, part) => sum + part.byteLength, 0)
  const alignment = options.alignment ?? 32
  const rem = headerSize % alignment
  const pad = rem === 0 ? 0 : alignment - rem
  if (pad > 0) {
    parts.push(new Uint8Array(pad))
  }
  for (const tensor of options.tensors) {
    parts.push(tensor.payload)
  }

  const total = parts.reduce((sum, part) => sum + part.byteLength, 0)
  const out = new Uint8Array(total)
  let pos = 0
  for (const part of parts) {
    out.set(part, pos)
    pos += part.byteLength
  }
  return out
}

function createFakeOpfs(): OpfsDirectoryLike {
  const files = new Map<string, Uint8Array>()
  return {
    async getFileHandle(name, opts) {
      if (!files.has(name) && !opts?.create) {
        throw new Error(`ENOENT: ${name}`)
      }
      return {
        async createWritable() {
          let buf = new Uint8Array(0)
          return {
            async close() {
              files.set(name, buf)
            },
            async write(data: Uint8Array) {
              buf = new Uint8Array(data)
            },
          }
        },
        async getFile() {
          const data = files.get(name)!
          return {
            async arrayBuffer() {
              return data.buffer.slice(
                data.byteOffset,
                data.byteOffset + data.byteLength,
              )
            },
          }
        },
      }
    },
  }
}

function createRangeFetch(model: Uint8Array): typeof fetch {
  return (async (_input: RequestInfo | URL, init?: RequestInit) => {
    const headers = init?.headers as Record<string, string> | undefined
    const range = headers?.['Range']
    if (range === undefined) {
      return new Response(model, { status: 200 })
    }
    const match = /^bytes=(\d+)-(\d+)$/.exec(range)
    if (match === null) {
      return new Response(null, { status: 416 })
    }
    const start = Number(match[1])
    const end = Number(match[2])
    const slice = model.subarray(start, end + 1)
    return new Response(slice, { status: 206 })
  }) as typeof fetch
}

function createMockGpu(
  options: {
    f16?: boolean
    maxBindingBytes?: number
    maxBufferBytes?: number
    subgroups?: boolean
  } = {},
): {
  createdBuffers: WebGpuBufferLike[]
  createdShaders: string[]
  destroyed: boolean
  gpu: WebGpuNavigatorLike
  writes: Array<{ buffer: WebGpuBufferLike; data: Uint8Array }>
} {
  const createdBuffers: WebGpuBufferLike[] = []
  const createdShaders: string[] = []
  const writes: Array<{ buffer: WebGpuBufferLike; data: Uint8Array }> = []
  const state = { destroyed: false }
  const features = new Set<string>()
  if (options.f16) {
    features.add('shader-f16')
  }
  if (options.subgroups) {
    features.add('subgroups')
  }
  const maxBufferSize = options.maxBufferBytes ?? 256 * 1024 * 1024
  const maxStorageBufferBindingSize =
    options.maxBindingBytes ?? 128 * 1024 * 1024

  const device: WebGpuDeviceLike = {
    createBuffer({ size }) {
      const buf: WebGpuBufferLike = {
        destroy: vi.fn(),
        size,
      }
      createdBuffers.push(buf)
      return buf
    },
    createShaderModule({ code }) {
      createdShaders.push(code)
      return {}
    },
    destroy() {
      state.destroyed = true
    },
    features,
    limits: { maxBufferSize, maxStorageBufferBindingSize },
    queue: {
      writeBuffer(buffer, _offset, data) {
        writes.push({ buffer, data: new Uint8Array(data) })
      },
    },
  }

  const gpu: WebGpuNavigatorLike = {
    async requestAdapter() {
      return {
        features,
        limits: { maxBufferSize, maxStorageBufferBindingSize },
        async requestDevice() {
          return device
        },
      }
    },
  }

  return {
    createdBuffers,
    createdShaders,
    get destroyed() {
      return state.destroyed
    },
    gpu,
    writes,
  }
}

describe('browser GGUF parser and WebGPU buffer planner', () => {
  it('parses GGUF v3 metadata types, tensor descriptors, and Gemma config', () => {
    const gguf = buildSyntheticGguf({
      alignment: 64,
      metadata: [
        { key: 'general.architecture', type: 8, value: 'gemma4' },
        { key: 'general.alignment', type: 4, value: 64 },
        { key: 'gemma4.block_count', type: 4, value: 35 },
        { key: 'gemma4.embedding_length', type: 4, value: 1536 },
        { key: 'gemma4.feed_forward_length', type: 4, value: 6144 },
        { key: 'gemma4.attention.head_count', type: 4, value: 8 },
        { key: 'gemma4.attention.head_count_kv', type: 4, value: 1 },
        { key: 'gemma4.embedding_length_per_layer_input', type: 4, value: 256 },
        {
          key: 'gemma4.attention.layer_norm_rms_epsilon',
          type: 6,
          value: 1e-6,
        },
        { key: 'gemma4.rope.freq_base', type: 6, value: 1_000_000 },
        { key: 'gemma4.attention.sliding_window', type: 4, value: 512 },
        { key: 'meta.u8', type: 0, value: 7 },
        { key: 'meta.i8', type: 1, value: -3 },
        { key: 'meta.u16', type: 2, value: 512 },
        { key: 'meta.i16', type: 3, value: -12 },
        { key: 'meta.i32', type: 5, value: -42 },
        { key: 'meta.bool', type: 7, value: true },
        { key: 'meta.u64', type: 10, value: 99n },
        { key: 'meta.i64', type: 11, value: -99n },
        { key: 'meta.f64', type: 12, value: 3.5 },
        {
          key: 'tokenizer.ggml.tokens',
          type: 9,
          value: { elementType: 8, items: ['<pad>', 'hello', 'world'] },
        },
      ],
      tensors: [
        {
          dims: [32, 4],
          ggmlType: GGML_TYPE.Q4_0,
          name: 'token_embd.weight',
          payload: new Uint8Array(ggmlTensorByteLength(128, GGML_TYPE.Q4_0)),
        },
        {
          dims: [32, 3],
          ggmlType: GGML_TYPE.Q4_0,
          name: 'per_layer_token_embd.weight',
          payload: new Uint8Array(ggmlTensorByteLength(96, GGML_TYPE.Q4_0)),
        },
      ],
    })

    const header = parseGgufHeader(gguf)
    expect(header.version).toBe(3)
    expect(header.alignment).toBe(64)
    expect(header.dataOffset % 64).toBe(0)
    expect(header.tensors).toHaveLength(2)
    expect(header.metadata['meta.bool']).toBe(true)
    expect(header.metadata['meta.u64']).toBe(99n)
    expect(header.metadata['meta.i64']).toBe(-99n)
    expect(header.metadata['meta.f64']).toBe(3.5)

    const config = extractModelConfig(header)
    expect(config.architecture).toBe('gemma4')
    expect(config.blockCount).toBe(35)
    expect(config.embeddingLength).toBe(1536)
    expect(config.vocabSize).toBe(3)
    expect(shouldKeepTensorInOpfs('per_layer_token_embd.weight')).toBe(true)
    expect(shouldKeepTensorInOpfs('token_embd.weight')).toBe(false)

    // Slice token_embd (72 bytes, 4 rows of 18 bytes) with 40-byte max binding -> 2 slices of 2 rows each
    const plan = planTensorBuffers(header, { maxBindingBytes: 40 })
    expect(plan.gpuBytes).toBe(72)
    expect(plan.opfsBytes).toBe(54)
    expect(plan.slices.filter(s => s.storage === 'gpu')).toHaveLength(2)
    expect(plan.slices.filter(s => s.storage === 'opfs')).toHaveLength(1)

    // With keepPleInOpfs: false, PLE also goes to GPU
    const allGpu = planTensorBuffers(header, {
      keepPleInOpfs: false,
      maxBindingBytes: 1024,
    })
    expect(allGpu.opfsBytes).toBe(0)
    expect(allGpu.gpuBytes).toBe(126)
  })

  it('rejects invalid GGUF headers, unsupported types, and invalid chunk plans', () => {
    expect(() => parseGgufHeader(new Uint8Array([0, 0, 0, 0]))).toThrow(
      'Invalid GGUF magic',
    )
    expect(() => parseGgufHeader(new Uint8Array([0x47, 0x47]))).toThrow(
      'truncated',
    )
    const badVersion = buildSyntheticGguf({ tensors: [], version: 99 })
    expect(() => parseGgufHeader(badVersion)).toThrow(
      'Unsupported GGUF version',
    )

    expect(() => ggmlTensorByteLength(32, 999)).toThrow('Unsupported GGML')
    expect(() => ggmlTensorByteLength(31, GGML_TYPE.Q4_0)).toThrow(
      'not divisible',
    )
    expect(() => planModelChunks(0)).toThrow('positive safe integer')
    expect(() =>
      planModelChunks(1024, { chunkBytes: MAX_WEBGPU_CHUNK_BYTES + 1 }),
    ).toThrow('256 MiB')
    expect(() =>
      planTensorBuffers(parseGgufHeader(buildSyntheticGguf({ tensors: [] })), {
        maxBindingBytes: 0,
      }),
    ).toThrow('positive safe integer')

    const defaultConfig = extractModelConfig(
      parseGgufHeader(buildSyntheticGguf({ tensors: [] })),
    )
    expect(defaultConfig.architecture).toBe('qwen35')
    expect(defaultConfig.vocabSize).toBe(248_320)
    expect(defaultConfig.blockCount).toBe(32)
    expect(defaultConfig.embeddingLength).toBe(2560)
  })

  it('plans 256 MiB and 32 MiB download chunks accurately', () => {
    const chunks256 = planModelChunks(2_841_481_184, {
      chunkBytes: MAX_WEBGPU_CHUNK_BYTES,
    })
    expect(chunks256).toHaveLength(11)
    expect(chunks256[0]!.byteLength).toBe(MAX_WEBGPU_CHUNK_BYTES)
    expect(chunks256.at(-1)!.endByte).toBe(2_841_481_183)

    const chunks32 = planModelChunks(2_841_481_184, {
      chunkBytes: DEFAULT_CHUNK_BYTES,
    })
    expect(chunks32).toHaveLength(85)
    expect(planModelChunks(1024)).toHaveLength(1)
  })

  it('handles 1D tensors, already-aligned headers, u64 overflow, and unknown metadata types', () => {
    // 1D tensor + default planTensorBuffers options
    const oneDimGguf = buildSyntheticGguf({
      tensors: [
        {
          dims: [32],
          ggmlType: GGML_TYPE.Q4_0,
          name: 'output_norm.weight',
          payload: new Uint8Array(18),
        },
      ],
    })
    const oneDimHeader = parseGgufHeader(oneDimGguf)
    const defaultPlan = planTensorBuffers(oneDimHeader)
    expect(defaultPlan.gpuBytes).toBe(18)
    expect(defaultPlan.slices[0]!.rowCount).toBe(1)

    // Header already aligned to 32 bytes (0 padding bytes: 24-byte header + 8-byte key/value)
    const alignedGguf = buildSyntheticGguf({
      alignment: 1,
      metadata: [{ key: 'general.alignment', type: 4, value: 1 }],
      tensors: [],
    })
    expect(parseGgufHeader(alignedGguf).alignment).toBe(1)

    // u64 exceeding Number.MAX_SAFE_INTEGER
    const overflow = new Uint8Array(24)
    const view = new DataView(overflow.buffer)
    view.setUint32(0, GGUF_MAGIC, true)
    view.setUint32(4, 3, true)
    view.setBigUint64(8, BigInt(Number.MAX_SAFE_INTEGER) + 1n, true)
    view.setBigUint64(16, 0n, true)
    expect(() => parseGgufHeader(overflow)).toThrow('MAX_SAFE_INTEGER')

    // Unsupported GGUF metadata type id (99)
    const badMetaParts: Uint8Array[] = []
    writeU32(badMetaParts, GGUF_MAGIC)
    writeU32(badMetaParts, 3)
    writeU64(badMetaParts, 0n)
    writeU64(badMetaParts, 1n)
    writeString(badMetaParts, 'bad.key')
    writeU32(badMetaParts, 99)
    const total = badMetaParts.reduce((s, p) => s + p.byteLength, 0)
    const badMeta = new Uint8Array(total)
    let pos = 0
    for (const p of badMetaParts) {
      badMeta.set(p, pos)
      pos += p.byteLength
    }
    expect(() => parseGgufHeader(badMeta)).toThrow('Unsupported GGUF metadata')
  })
})

describe('ChunkedModelReader and OPFS persistence', () => {
  it('streams chunks via Range, verifies SHA-256, caches in OPFS, and reads across boundaries', async () => {
    const model = new Uint8Array(250)
    for (let i = 0; i < model.length; i += 1) {
      model[i] = i & 0xff
    }
    const sha0 = createHash('sha256')
      .update(model.subarray(0, 100))
      .digest('hex')
    const sha1 = createHash('sha256')
      .update(model.subarray(100, 200))
      .digest('hex')
    const sha2 = createHash('sha256')
      .update(model.subarray(200, 250))
      .digest('hex')

    const fetchSpy = vi.fn(createRangeFetch(model))
    const opfs = createOpfsChunkStore(createFakeOpfs())
    const progress: Array<{ cached: boolean; chunkIndex: number }> = []

    const reader = new ChunkedModelReader({
      chunkBytes: 100,
      expectedSha256s: [sha0, sha1, sha2],
      fetch: fetchSpy as unknown as typeof fetch,
      onProgress: event =>
        progress.push({ cached: event.cached, chunkIndex: event.chunkIndex }),
      storage: opfs,
      totalBytes: model.byteLength,
      url: 'https://example.test/gemma.gguf',
    })

    // Cross-boundary read spanning chunks 0, 1, and 2
    const span = await reader.readRange(80, 140)
    expect(span).toEqual(model.subarray(80, 220))
    expect(fetchSpy).toHaveBeenCalledTimes(3)
    expect(progress.every(p => p.cached === false)).toBe(true)

    // Second read hits OPFS cache with zero network requests
    const cachedSpan = await reader.readRange(10, 20)
    expect(cachedSpan).toEqual(model.subarray(10, 30))
    expect(fetchSpy).toHaveBeenCalledTimes(3)
    expect(progress.at(-1)?.cached).toBe(true)

    expect(await reader.readRange(0, 0)).toEqual(new Uint8Array(0))
    await expect(reader.readRange(240, 20)).rejects.toThrow(
      'outside model size',
    )
    await expect(reader.loadChunk(99)).rejects.toThrow('out of bounds')
  })

  it('supports pre-split shard URLs and detects SHA-256 or HTTP errors', async () => {
    const shards = [new Uint8Array([1, 2, 3, 4]), new Uint8Array([5, 6])]
    const fetchShard = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('part-0')) {
        return new Response(shards[0], { status: 200 })
      }
      return new Response(shards[1], { status: 200 })
    })
    const reader = new ChunkedModelReader({
      chunkBytes: 4,
      fetch: fetchShard as unknown as typeof fetch,
      shardUrls: ['https://cdn.test/part-0', 'https://cdn.test/part-1'],
      storage: createMemoryChunkStore(),
      totalBytes: 6,
      url: 'https://cdn.test/gemma.gguf',
    })
    expect(await reader.readRange(2, 4)).toEqual(new Uint8Array([3, 4, 5, 6]))

    expect(
      () =>
        new ChunkedModelReader({
          chunkBytes: 4,
          shardUrls: ['https://cdn.test/only-one'],
          totalBytes: 6,
          url: 'https://cdn.test/gemma.gguf',
        }),
    ).toThrow('shardUrls length')

    const badHashReader = new ChunkedModelReader({
      chunkBytes: 4,
      expectedSha256s: ['0'.repeat(64)],
      fetch: fetchShard as unknown as typeof fetch,
      totalBytes: 4,
      url: 'https://cdn.test/part-0',
    })
    await expect(badHashReader.loadChunk(0)).rejects.toThrow('SHA-256 mismatch')

    const httpErrorReader = new ChunkedModelReader({
      chunkBytes: 4,
      fetch: (async () => new Response(null, { status: 404 })) as typeof fetch,
      totalBytes: 4,
      url: 'https://cdn.test/missing',
    })
    await expect(httpErrorReader.loadChunk(0)).rejects.toThrow('HTTP 404')

    const shortChunkReader = new ChunkedModelReader({
      chunkBytes: 4,
      fetch: (async () =>
        new Response(new Uint8Array([1, 2]), { status: 206 })) as typeof fetch,
      totalBytes: 4,
      url: 'https://cdn.test/short',
    })
    await expect(shortChunkReader.loadChunk(0)).rejects.toThrow(
      'length mismatch',
    )

    // Default chunkBytes + default globalThis.fetch + abortSignal forwarding
    const seenSignals: Array<AbortSignal | null | undefined> = []
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementation(async (_input, init) => {
        seenSignals.push(init?.signal)
        return new Response(new Uint8Array([9, 8, 7, 6]), { status: 206 })
      })
    try {
      const controller = new AbortController()
      const defaultReader = new ChunkedModelReader({
        totalBytes: 4,
        url: 'https://cdn.test/default',
      })
      expect(defaultReader.chunkBytes).toBe(DEFAULT_CHUNK_BYTES)
      expect(await defaultReader.loadChunk(0, controller.signal)).toEqual(
        new Uint8Array([9, 8, 7, 6]),
      )
      expect(seenSignals[0]).toBe(controller.signal)
    } finally {
      fetchSpy.mockRestore()
    }
  })
})

describe('WebGPU shaders and createWebGpuBackend', () => {
  it('generates WGSL shaders with and without f16 and subgroups extensions', () => {
    const baseline = buildQ6_KMatvecShader()
    expect(baseline).not.toContain('enable f16;')
    expect(baseline).not.toContain('enable subgroups;')
    expect(baseline).toContain('@workgroup_size(32)')
    expect(baseline).toContain('array<f32, 32>')
    expect(baseline).toContain('workgroupBarrier()')
    expect(baseline).toContain('read_u32_aligned2')
    expect(baseline).not.toContain('read_u8')
    expect(baseline).toContain('210u')

    const fast = buildQ6_KMatvecShader({ useF16: true, useSubgroups: true })
    expect(fast).toContain('enable f16;')
    expect(fast).toContain('enable subgroups;')
    expect(fast).toContain('@builtin(subgroup_invocation_id) sg_lid: u32')
    expect(fast).toContain('@builtin(subgroup_size) sg_size: u32')
    expect(fast).toContain('subgroupAdd(acc)')
    expect(fast).toContain('if (sg_size >= 32u)')
    expect(fast).toContain(
      'shared_acc[lid] = select(0.0, sg_sum, sg_lid == 0u);',
    )
    expect(fast).toContain('workgroupBarrier()')

    const q8 = buildQ8_0MatvecShader({ useSubgroups: true })
    expect(q8).toContain('34u')
    expect(q8).toContain('@workgroup_size(32)')
    expect(q8).toContain('read_u32_aligned2')
    expect(q8).not.toContain('read_u8')
    expect(q8).toContain('subgroupAdd(acc)')
    expect(q8).toContain('workgroupBarrier()')

    const q4 = buildQ4_0MatvecShader({ useSubgroups: true })
    expect(q4).toContain('18u')
    expect(q4).toContain('@workgroup_size(32)')
    expect(q4).toContain('read_u32_aligned2')
    expect(q4).not.toContain('read_u8')
    expect(q4).toContain('subgroupAdd(acc)')
    expect(q4).toContain('workgroupBarrier()')

    expect(buildRmsNormShader()).toContain('inverseSqrt')
    expect(buildSwiGluShader()).toContain('exp(-x)')
    expect(buildConv1dSiluShader()).toContain('conv_state')
    const deltaNet = buildDeltaNetShader()
    expect(deltaNet).toContain('state_mat')
    // WGSL uniformity rule: must not early-return on non-uniform `lid.x` before `workgroupBarrier()`.
    expect(deltaNet).toContain('if (h >= params.n_v_heads) { return; }')
    expect(deltaNet).not.toMatch(/j >= params\.state_dim[\s\S]*return;/)
    expect(buildGeGluShader()).toContain('tanh(inner)')
    expect(buildRopeShader()).toContain('params.theta')
  })

  it('matches GGML Q6_K, Q8_0, and Q4_0 matvec math across alignments and all subgroup sizes', () => {
    const f16ToF32 = (bits: number): number => {
      const sign = (bits >>> 15) & 1
      const exp = (bits >>> 10) & 0x1f
      const frac = bits & 0x03_ff
      if (exp === 0) {
        return (sign ? -1 : 1) * (frac / 1024) * 2 ** -14
      }
      if (exp === 31) {
        return frac === 0 ? (sign ? -Infinity : Infinity) : Number.NaN
      }
      return (sign ? -1 : 1) * (1 + frac / 1024) * 2 ** (exp - 15)
    }

    const extractI8 = (word: number, bitOffset: number): number =>
      ((word << (24 - bitOffset)) >> 24) | 0

    const makeWordReaders = (raw: Uint8Array) => {
      const padded = new Uint8Array(Math.ceil(raw.byteLength / 4) * 4)
      padded.set(raw)
      const u32 = new Uint32Array(
        padded.buffer,
        padded.byteOffset,
        padded.byteLength / 4,
      )
      const readU32Aligned2 = (byteOffset: number): number => {
        const wordIdx = byteOffset >>> 2
        if (wordIdx >= u32.length) {
          throw new RangeError(
            `OOB word read at ${wordIdx} (len ${u32.length})`,
          )
        }
        const lo = u32[wordIdx]!
        if ((byteOffset & 2) === 0) {
          return lo >>> 0
        }
        if (wordIdx + 1 >= u32.length) {
          throw new RangeError(
            `OOB hi word read at ${wordIdx + 1} (len ${u32.length})`,
          )
        }
        const hi = u32[wordIdx + 1]!
        return ((lo >>> 16) | (hi << 16)) >>> 0
      }
      const readF16 = (byteOffset: number): number => {
        const wordIdx = byteOffset >>> 2
        if (wordIdx >= u32.length) {
          throw new RangeError(
            `OOB f16 word read at ${wordIdx} (len ${u32.length})`,
          )
        }
        const word = u32[wordIdx]!
        const bits = (byteOffset & 2) !== 0 ? word >>> 16 : word & 0xff_ff
        return f16ToF32(bits)
      }
      return { readF16, readU32Aligned2 }
    }

    const reduceWorkgroup = (
      laneAccs: readonly number[],
      sgSize: number,
      scrambled: boolean,
    ): number => {
      const wgSize = laneAccs.length
      if (sgSize >= wgSize) {
        return laneAccs.reduce((a, b) => a + b, 0)
      }
      const numGroups = wgSize / sgSize
      const groups: number[][] = Array.from({ length: numGroups }, () => [])
      for (let lid = 0; lid < wgSize; lid += 1) {
        const gid = scrambled ? lid % numGroups : Math.floor(lid / sgSize)
        groups[gid]!.push(lid)
      }
      const shared = new Float32Array(wgSize)
      for (const members of groups) {
        const sgSum = members.reduce((acc, lid) => acc + laneAccs[lid]!, 0)
        for (let sgLid = 0; sgLid < members.length; sgLid += 1) {
          shared[members[sgLid]!] = sgLid === 0 ? sgSum : 0
        }
      }
      for (let stride = wgSize >>> 1; stride > 0; stride >>>= 1) {
        for (let lid = 0; lid < stride; lid += 1) {
          shared[lid] = shared[lid]! + shared[lid + stride]!
        }
      }
      return shared[0]!
    }

    const assertAllSubgroupSizes = (
      laneAccs: readonly number[],
      ref: number,
      precision: number,
    ) => {
      for (const sgSize of [4, 8, 16, 32, 64]) {
        expect(reduceWorkgroup(laneAccs, sgSize, false)).toBeCloseTo(
          ref,
          precision,
        )
        expect(reduceWorkgroup(laneAccs, sgSize, true)).toBeCloseTo(
          ref,
          precision,
        )
      }
    }

    let seed = 0x12_34_56_78
    const nextByte = () => {
      seed = (Math.imul(seed, 1_664_525) + 1_013_904_223) >>> 0
      return (seed >>> 24) & 0xff
    }
    const f16Scales = [0x3c_00, 0x38_00, 0xbc_00, 0x34_00, 0x40_00, 0xb8_00] // 1, 0.5, -1, 0.25, 2, -0.5

    const verifyQ6K = (rows: number, cols: number) => {
      const blocksPerRow = cols / 256
      const weights = new Uint8Array(rows * blocksPerRow * 210)
      for (let r = 0; r < rows; r += 1) {
        for (let b = 0; b < blocksPerRow; b += 1) {
          const off = (r * blocksPerRow + b) * 210
          for (let i = 0; i < 208; i += 1) {
            weights[off + i] = nextByte()
          }
          const dBits = f16Scales[(r * blocksPerRow + b) % f16Scales.length]!
          weights[off + 208] = dBits & 0xff
          weights[off + 209] = (dBits >>> 8) & 0xff
        }
      }
      const input = Float32Array.from(
        { length: cols },
        (_, i) => ((i % 19) - 9) * 0.125,
      )
      const { readF16, readU32Aligned2 } = makeWordReaders(weights)
      const scalarQ6KRow = (rowBase: number): number => {
        let ref = 0
        for (let b = 0; b < blocksPerRow; b += 1) {
          const blockOff = rowBase + b * 210
          const d = f16ToF32(
            weights[blockOff + 208]! | (weights[blockOff + 209]! << 8),
          )
          let blockSum = 0
          for (let half = 0; half < 2; half += 1) {
            const qlBase = blockOff + half * 64
            const qhBase = blockOff + 128 + half * 32
            const scBase = blockOff + 192 + half * 8
            const xBase = b * 256 + half * 128
            for (let l = 0; l < 32; l += 1) {
              const isIdx = l >>> 4
              const ql0 = weights[qlBase + l]!
              const ql1 = weights[qlBase + l + 32]!
              const qh = weights[qhBase + l]!
              const q1 = ((ql0 & 0xf) | (((qh >>> 0) & 3) << 4)) - 32
              const q2 = ((ql1 & 0xf) | (((qh >>> 2) & 3) << 4)) - 32
              const q3 = ((ql0 >>> 4) | (((qh >>> 4) & 3) << 4)) - 32
              const q4 = ((ql1 >>> 4) | (((qh >>> 6) & 3) << 4)) - 32
              const sc = (idx: number) => {
                const v = weights[scBase + idx]!
                return v >= 128 ? v - 256 : v
              }
              blockSum +=
                sc(isIdx + 0) * q1 * input[xBase + l + 0]! +
                sc(isIdx + 2) * q2 * input[xBase + l + 32]! +
                sc(isIdx + 4) * q3 * input[xBase + l + 64]! +
                sc(isIdx + 6) * q4 * input[xBase + l + 96]!
            }
          }
          ref += d * blockSum
        }
        return ref
      }
      const totalQuads = blocksPerRow * 16
      for (let row = 0; row < rows; row += 1) {
        const rowBase = row * blocksPerRow * 210
        const laneAccs = Array.from({ length: 32 }, (_, lid) => {
          let acc = 0
          for (let qIdx = lid; qIdx < totalQuads; qIdx += 32) {
            const b = qIdx >>> 4
            const quadInBlock = qIdx & 15
            const half = quadInBlock >>> 3
            const quad = quadInBlock & 7
            const lBase = quad * 4
            const isIdx = quad >>> 2
            const blockOff = rowBase + b * 210
            const d = readF16(blockOff + 208)
            const qlBase = blockOff + half * 64
            const qhBase = blockOff + 128 + half * 32
            const scBase = blockOff + 192 + half * 8
            const xBase = b * 256 + half * 128 + lBase
            const ql0W = readU32Aligned2(qlBase + lBase)
            const ql1W = readU32Aligned2(qlBase + 32 + lBase)
            const qhW = readU32Aligned2(qhBase + lBase)
            const scW0 = readU32Aligned2(scBase)
            const scW1 = readU32Aligned2(scBase + 4)
            const sc0 = extractI8(scW0, isIdx * 8)
            const sc2 = extractI8(scW0, (isIdx + 2) * 8)
            const sc4 = extractI8(scW1, isIdx * 8)
            const sc6 = extractI8(scW1, (isIdx + 2) * 8)
            let sum0 = 0
            let sum2 = 0
            let sum4 = 0
            let sum6 = 0
            for (let k = 0; k < 4; k += 1) {
              const shift = k * 8
              const ql0 = (ql0W >>> shift) & 0xff
              const ql1 = (ql1W >>> shift) & 0xff
              const qh = (qhW >>> shift) & 0xff
              const q1 = ((ql0 & 0xf) | (((qh >>> 0) & 3) << 4)) - 32
              const q2 = ((ql1 & 0xf) | (((qh >>> 2) & 3) << 4)) - 32
              const q3 = ((ql0 >>> 4) | (((qh >>> 4) & 3) << 4)) - 32
              const q4 = ((ql1 >>> 4) | (((qh >>> 6) & 3) << 4)) - 32
              sum0 += q1 * input[xBase + k + 0]!
              sum2 += q2 * input[xBase + k + 32]!
              sum4 += q3 * input[xBase + k + 64]!
              sum6 += q4 * input[xBase + k + 96]!
            }
            acc += d * (sc0 * sum0 + sc2 * sum2 + sc4 * sum4 + sc6 * sum6)
          }
          return acc
        })
        assertAllSubgroupSizes(laneAccs, scalarQ6KRow(rowBase), 2)
      }
    }

    const verifyQ8_0 = (rows: number, cols: number) => {
      const blocksPerRow = cols / 32
      const weights = new Uint8Array(rows * blocksPerRow * 34)
      for (let r = 0; r < rows; r += 1) {
        for (let b = 0; b < blocksPerRow; b += 1) {
          const off = (r * blocksPerRow + b) * 34
          const sBits = f16Scales[(r * blocksPerRow + b) % f16Scales.length]!
          weights[off] = sBits & 0xff
          weights[off + 1] = (sBits >>> 8) & 0xff
          for (let i = 0; i < 32; i += 1) {
            weights[off + 2 + i] = nextByte()
          }
        }
      }
      const input = Float32Array.from(
        { length: cols },
        (_, i) => ((i % 13) - 6) * 0.25,
      )
      const { readF16, readU32Aligned2 } = makeWordReaders(weights)
      const totalQuads = blocksPerRow * 8
      for (let row = 0; row < rows; row += 1) {
        const rowBase = row * blocksPerRow * 34
        let ref = 0
        for (let b = 0; b < blocksPerRow; b += 1) {
          const off = rowBase + b * 34
          const scale = f16ToF32(weights[off]! | (weights[off + 1]! << 8))
          let blockSum = 0
          for (let i = 0; i < 32; i += 1) {
            const raw = weights[off + 2 + i]!
            blockSum += (raw >= 128 ? raw - 256 : raw) * input[b * 32 + i]!
          }
          ref += scale * blockSum
        }
        const laneAccs = Array.from({ length: 32 }, (_, lid) => {
          let acc = 0
          for (let qIdx = lid; qIdx < totalQuads; qIdx += 32) {
            const b = qIdx >>> 3
            const quad = qIdx & 7
            const blockOff = rowBase + b * 34
            const scale = readF16(blockOff)
            const colBase = b * 32 + quad * 4
            const qsW = readU32Aligned2(blockOff + 2 + quad * 4)
            acc +=
              scale *
              (extractI8(qsW, 0) * input[colBase + 0]! +
                extractI8(qsW, 8) * input[colBase + 1]! +
                extractI8(qsW, 16) * input[colBase + 2]! +
                extractI8(qsW, 24) * input[colBase + 3]!)
          }
          return acc
        })
        assertAllSubgroupSizes(laneAccs, ref, 3)
      }
    }

    const verifyQ4_0 = (rows: number, cols: number) => {
      const blocksPerRow = cols / 32
      const weights = new Uint8Array(rows * blocksPerRow * 18)
      for (let r = 0; r < rows; r += 1) {
        for (let b = 0; b < blocksPerRow; b += 1) {
          const off = (r * blocksPerRow + b) * 18
          const sBits = f16Scales[(r * blocksPerRow + b) % f16Scales.length]!
          weights[off] = sBits & 0xff
          weights[off + 1] = (sBits >>> 8) & 0xff
          for (let i = 0; i < 16; i += 1) {
            weights[off + 2 + i] = nextByte()
          }
        }
      }
      const input = Float32Array.from(
        { length: cols },
        (_, i) => ((i % 11) - 5) * 0.5,
      )
      const { readF16, readU32Aligned2 } = makeWordReaders(weights)
      const totalQuads = blocksPerRow * 4
      for (let row = 0; row < rows; row += 1) {
        const rowBase = row * blocksPerRow * 18
        let ref = 0
        for (let b = 0; b < blocksPerRow; b += 1) {
          const off = rowBase + b * 18
          const scale = f16ToF32(weights[off]! | (weights[off + 1]! << 8))
          let blockSum = 0
          for (let i = 0; i < 16; i += 1) {
            const packed = weights[off + 2 + i]!
            blockSum +=
              ((packed & 0xf) - 8) * input[b * 32 + i]! +
              ((packed >>> 4) - 8) * input[b * 32 + 16 + i]!
          }
          ref += scale * blockSum
        }
        const laneAccs = Array.from({ length: 32 }, (_, lid) => {
          let acc = 0
          for (let qIdx = lid; qIdx < totalQuads; qIdx += 32) {
            const b = qIdx >>> 2
            const quad = qIdx & 3
            const blockOff = rowBase + b * 18
            const scale = readF16(blockOff)
            const colBase = b * 32 + quad * 4
            const qsW = readU32Aligned2(blockOff + 2 + quad * 4)
            let blockSum = 0
            for (let k = 0; k < 4; k += 1) {
              const packed = (qsW >>> (k * 8)) & 0xff
              blockSum +=
                ((packed & 0xf) - 8) * input[colBase + k]! +
                ((packed >>> 4) - 8) * input[colBase + 16 + k]!
            }
            acc += scale * blockSum
          }
          return acc
        })
        assertAllSubgroupSizes(laneAccs, ref, 3)
      }
    }

    verifyQ6K(3, 2560)
    verifyQ6K(1, 256)
    verifyQ8_0(3, 96)
    verifyQ8_0(1, 32)
    verifyQ4_0(3, 96)
    verifyQ4_0(1, 32)
  })

  it('probes WebGPU availability and reports missing adapter or low limits', async () => {
    expect((await probeWebGpuAvailability(undefined)).available).toBe(false)

    const noAdapter: WebGpuNavigatorLike = {
      async requestAdapter() {
        return null
      },
    }
    expect((await probeWebGpuAvailability(noAdapter)).reason).toContain(
      'no usable GPU adapter',
    )

    const lowLimits = createMockGpu({
      maxBindingBytes: MIN_REQUIRED_BUFFER_BYTES - 1,
    })
    expect((await probeWebGpuAvailability(lowLimits.gpu)).reason).toContain(
      'below the',
    )

    const ok = createMockGpu()
    expect((await probeWebGpuAvailability(ok.gpu)).available).toBe(true)
  })

  it('streams GGUF into sliced WebGPU buffers, keeps PLE in OPFS, and runs a session', async () => {
    const tokenPayload = new Uint8Array(
      ggmlTensorByteLength(64, GGML_TYPE.Q4_0),
    )
    tokenPayload.fill(0x2a)
    const plePayload = new Uint8Array(ggmlTensorByteLength(64, GGML_TYPE.Q4_0))
    plePayload.fill(0x55, 0, 18)
    plePayload.fill(0x77, 18, 36)

    const gguf = buildSyntheticGguf({
      metadata: [{ key: 'general.architecture', type: 8, value: 'gemma4' }],
      tensors: [
        {
          dims: [32, 2],
          ggmlType: GGML_TYPE.Q4_0,
          name: 'token_embd.weight',
          payload: tokenPayload,
        },
        {
          dims: [32, 2],
          ggmlType: GGML_TYPE.Q4_0,
          name: 'per_layer_token_embd.weight',
          payload: plePayload,
        },
      ],
    })

    const mockGpu = createMockGpu({
      f16: true,
      maxBindingBytes: 128 * 1024 * 1024,
      subgroups: true,
    })

    // Also verify Qwen3.5 Q6_K shader selection in loadWebGpuModel
    const qwenGguf = buildSyntheticGguf({
      metadata: [{ key: 'general.architecture', type: 8, value: 'qwen35' }],
      tensors: [
        {
          dims: [256, 1],
          ggmlType: GGML_TYPE.Q6_K,
          name: 'token_embd.weight',
          payload: new Uint8Array(210).fill(0x33),
        },
      ],
    })
    const qwenGpu = createMockGpu({ f16: true, subgroups: true })
    const qwenLoaded = await loadWebGpuModel({
      fetch: createRangeFetch(qwenGguf),
      gpu: qwenGpu.gpu,
      modelBytes: qwenGguf.byteLength,
      storage: createMemoryChunkStore(),
    })
    expect(qwenLoaded.config.architecture).toBe('qwen35')
    expect(qwenLoaded.shaders.matvecQ6_K).toContain('210u')
    expect(qwenLoaded.shaders.matvecQ8_0).toContain('34u')
    expect(qwenLoaded.shaders.deltaNet).toContain('state_mat')
    expect(qwenLoaded.shaders.matvecQ4_0).toBeUndefined()
    expect(qwenLoaded.uploadedTensors[0]!.buffer.size).toBe(212)
    qwenLoaded.destroy()

    const loaded = await loadWebGpuModel({
      chunkBytes: 64,
      fetch: createRangeFetch(gguf),
      gpu: mockGpu.gpu,
      headerBytes: gguf.byteLength,
      modelBytes: gguf.byteLength,
      modelUrl: 'https://example.test/gemma.gguf',
      opfsDirectory: createFakeOpfs(),
    })

    expect(loaded.features).toEqual({ useF16: true, useSubgroups: true })
    expect(loaded.uploadedTensors).toHaveLength(1)
    expect(loaded.uploadedTensors[0]!.slice.tensorName).toBe(
      'token_embd.weight',
    )
    expect(mockGpu.createdShaders).toHaveLength(7)
    expect(mockGpu.writes).toHaveLength(1)

    // PLE row lookup reads directly from OPFS without GPU VRAM allocation
    const row0 = await loaded.readPleRow(0)
    const row1 = await loaded.readPleRow(1)
    expect(row0).toEqual(new Uint8Array(18).fill(0x55))
    expect(row1).toEqual(new Uint8Array(18).fill(0x77))
    await expect(loaded.readPleRow(9)).rejects.toThrow('out of bounds')

    loaded.destroy()
    expect(mockGpu.destroyed).toBe(true)

    // Full AiahBackend contract with custom runSession
    const backend = createWebGpuBackend({
      chunkBytes: 64,
      fetch: createRangeFetch(gguf),
      gpu: mockGpu.gpu,
      headerBytes: gguf.byteLength,
      modelBytes: gguf.byteLength,
      modelUrl: 'https://example.test/gemma.gguf',
      runSession: model => ({
        destroy: () => model.destroy(),
        prompt: async text => `gpu:${model.config.architecture}:${text}`,
        promptStreaming: () =>
          (async function* () {
            yield 'gpu'
          })(),
      }),
    })
    expect(backend.name).toBe('webgpu')
    expect((await backend.availability()).available).toBe(true)
    const lm = await backend.languageModel()
    expect(await lm.availability?.()).toBe('available')
    const session = await lm.create()
    expect(await session.prompt('hi')).toBe('gpu:gemma4:hi')
    session.destroy?.()

    // Unavailable backend throws clearly
    await expect(createWebGpuBackend().languageModel()).rejects.toThrow(
      'WebGPU is unavailable',
    )
    await expect(loadWebGpuModel()).rejects.toThrow('WebGPU is unavailable')
    await expect(
      loadWebGpuModel({
        gpu: {
          async requestAdapter() {
            return null
          },
        },
      }),
    ).rejects.toThrow('no usable GPU adapter')
  })

  it('pads non-4-byte-aligned tensors, handles missing PLE, and uses default session creation', async () => {
    // Single 18-byte Q4_0 tensor (not divisible by 4 -> exercises alignUp4 padding)
    // and no PLE tensor -> readPleRow throws cleanly.
    const gguf = buildSyntheticGguf({
      metadata: [
        { key: 'general.architecture', type: 8, value: 'gemma4' },
        {
          key: 'tokenizer.ggml.tokens',
          type: 9,
          value: {
            elementType: 8,
            items: [
              '<pad>',
              '<eos>',
              '<bos>',
              '<unk>',
              '<start_of_turn>',
              '<end_of_turn>',
              'user',
              'model',
              '\n',
              'ok',
            ],
          },
        },
      ],
      tensors: [
        {
          dims: [32, 1],
          ggmlType: GGML_TYPE.Q4_0,
          name: 'token_embd.weight',
          payload: new Uint8Array(18).fill(0x11),
        },
      ],
    })

    // Adapter without features set and 0 limits -> falls back to defaults
    let adapterAvailable = true
    const zeroLimitGpu: WebGpuNavigatorLike = {
      async requestAdapter() {
        if (!adapterAvailable) {
          return null
        }
        return {
          limits: {
            maxBufferSize: 128 * 1024 * 1024,
            maxStorageBufferBindingSize: 128 * 1024 * 1024,
          },
          async requestDevice() {
            return {
              createBuffer: ({ size }) => ({ destroy: vi.fn(), size }),
              limits: { maxBufferSize: 0, maxStorageBufferBindingSize: 0 },
              queue: { writeBuffer: vi.fn() },
            }
          },
        }
      },
    }

    const loaded = await loadWebGpuModel({
      fetch: createRangeFetch(gguf),
      gpu: zeroLimitGpu,
      keepPleInOpfs: false,
      modelBytes: gguf.byteLength,
      storage: createMemoryChunkStore(),
    })
    expect(loaded.features).toEqual({ useF16: false, useSubgroups: false })
    expect(loaded.uploadedTensors[0]!.buffer.size).toBe(20)
    await expect(loaded.readPleRow(0)).rejects.toThrow('no OPFS-backed')
    loaded.destroy()

    // Default createWebGpuBackend() session wiring with AbortSignal and stepToken
    const backend = createWebGpuBackend({
      decode: {
        stepToken: async ({ position }) => (position < 9 ? 0 : 1),
      },
      fetch: createRangeFetch(gguf),
      gpu: zeroLimitGpu,
      modelBytes: gguf.byteLength,
    })
    const lm = await backend.languageModel()
    const controller = new AbortController()
    const session = await lm.create({ signal: controller.signal })
    expect(await session.prompt('ok')).toBe('')
    session.destroy?.()

    // Default modelBytes fallback uses DEFAULT_WEBGPU_MODEL_BYTES when omitted.
    const paddedChunk = new Uint8Array(1024 * 1024)
    paddedChunk.set(gguf, 0)
    const defaultBytesLoaded = await loadWebGpuModel({
      chunkBytes: paddedChunk.byteLength,
      fetch: async () => new Response(paddedChunk, { status: 206 }),
      gpu: zeroLimitGpu,
      headerBytes: gguf.byteLength,
      keepPleInOpfs: false,
      storage: createMemoryChunkStore(),
    })
    expect(defaultBytesLoaded.reader.totalBytes).toBeGreaterThan(
      gguf.byteLength,
    )
    defaultBytesLoaded.destroy()

    // Availability transitions to unavailable when adapter disappears
    adapterAvailable = false
    expect(await lm.availability?.()).toBe('unavailable')
  })
})
