/**
 * @file Browser-safe GGUF v2/v3 header parser, chunk download planner, and
 *   WebGPU buffer slicer for streaming model weights into the browser without
 *   exceeding WebGPU's 256 MiB maxBufferSize / 128 MiB storage binding limits.
 */

export const GGUF_MAGIC = 0x46_55_47_47 // 'GGUF' little-endian
export const GGUF_DEFAULT_ALIGNMENT = 32
export const DEFAULT_CHUNK_BYTES = 32 * 1024 * 1024 // 32 MiB (matches model.pin)
export const MAX_WEBGPU_CHUNK_BYTES = 256 * 1024 * 1024 // 256 MiB WebGPU default maxBufferSize
export const DEFAULT_MAX_BINDING_BYTES = 128 * 1024 * 1024 // 128 MiB WebGPU default maxStorageBufferBindingSize

/**
 * GGML tensor quantization types used by Aiah GGUF checkpoints.
 */
export const GGML_TYPE = {
  BF16: 30,
  F16: 1,
  F32: 0,
  Q4_0: 2,
  Q4_K: 12,
  Q6_K: 14,
  Q8_0: 8,
} as const

export type GgmlTypeId = number

interface GgmlTypeLayout {
  blockElements: number
  blockBytes: number
}

const GGML_TYPE_LAYOUTS: Record<number, GgmlTypeLayout> = {
  [GGML_TYPE.F32]: { blockBytes: 4, blockElements: 1 },
  [GGML_TYPE.F16]: { blockBytes: 2, blockElements: 1 },
  [GGML_TYPE.BF16]: { blockBytes: 2, blockElements: 1 },
  [GGML_TYPE.Q4_0]: { blockBytes: 18, blockElements: 32 },
  [GGML_TYPE.Q8_0]: { blockBytes: 34, blockElements: 32 },
  [GGML_TYPE.Q4_K]: { blockBytes: 144, blockElements: 256 },
  [GGML_TYPE.Q6_K]: { blockBytes: 210, blockElements: 256 },
}

export type GgufMetadataValue =
  | boolean
  | number
  | bigint
  | string
  | GgufMetadataValue[]

export interface GgufTensorInfo {
  readonly byteLength: number
  readonly dimensions: readonly number[]
  readonly elementCount: number
  readonly ggmlType: GgmlTypeId
  readonly name: string
  /**
   * Offset in bytes relative to `dataOffset`.
   */
  readonly offset: number
}

export interface GgufHeader {
  readonly alignment: number
  /**
   * Byte offset in the GGUF file where tensor payloads begin.
   */
  readonly dataOffset: number
  readonly metadata: Readonly<Record<string, GgufMetadataValue>>
  readonly tensors: readonly GgufTensorInfo[]
  readonly version: number
}

export interface ModelChunkPlan {
  readonly byteLength: number
  readonly endByte: number
  readonly expectedSha256?: string | undefined
  readonly index: number
  readonly startByte: number
}

export interface TensorBufferSlice {
  /**
   * Absolute byte offset in the GGUF file.
   */
  readonly fileOffset: number
  readonly byteLength: number
  readonly rowCount: number
  readonly rowStart: number
  readonly sliceIndex: number
  readonly storage: 'gpu' | 'opfs'
  readonly tensorName: string
}

export interface TensorBufferPlan {
  readonly gpuBytes: number
  readonly opfsBytes: number
  readonly slices: readonly TensorBufferSlice[]
}

export interface GgufModelConfig {
  readonly architecture: string
  readonly blockCount: number
  readonly embeddingLength: number
  readonly feedForwardLength: number
  readonly fullAttentionInterval: number
  readonly headCount: number
  readonly headCountKv: number
  readonly headDim: number
  readonly perLayerEmbeddingLength: number
  readonly rmsNormEps: number
  readonly ropeDimCount: number
  readonly ropeTheta: number
  readonly slidingWindow: number
  readonly ssmConvKernel: number
  readonly ssmGroupCount: number
  readonly ssmInnerSize: number
  readonly ssmStateSize: number
  readonly ssmTimeStepRank: number
  readonly vocabSize: number
}

const textDecoder = new TextDecoder('utf-8')

class BinaryReader {
  readonly view: DataView
  readonly bytes: Uint8Array
  offset = 0

  constructor(buffer: Uint8Array) {
    this.bytes = buffer
    this.view = new DataView(
      buffer.buffer,
      buffer.byteOffset,
      buffer.byteLength,
    )
  }

  ensure(length: number): void {
    if (this.offset + length > this.bytes.byteLength) {
      throw new RangeError(
        `GGUF header truncated at byte ${this.offset} (needed ${length} bytes).`,
      )
    }
  }

  u8(): number {
    this.ensure(1)
    const v = this.view.getUint8(this.offset)
    this.offset += 1
    return v
  }

  i8(): number {
    this.ensure(1)
    const v = this.view.getInt8(this.offset)
    this.offset += 1
    return v
  }

  u16(): number {
    this.ensure(2)
    const v = this.view.getUint16(this.offset, true)
    this.offset += 2
    return v
  }

  i16(): number {
    this.ensure(2)
    const v = this.view.getInt16(this.offset, true)
    this.offset += 2
    return v
  }

  u32(): number {
    this.ensure(4)
    const v = this.view.getUint32(this.offset, true)
    this.offset += 4
    return v
  }

  i32(): number {
    this.ensure(4)
    const v = this.view.getInt32(this.offset, true)
    this.offset += 4
    return v
  }

  f32(): number {
    this.ensure(4)
    const v = this.view.getFloat32(this.offset, true)
    this.offset += 4
    return v
  }

  f64(): number {
    this.ensure(8)
    const v = this.view.getFloat64(this.offset, true)
    this.offset += 8
    return v
  }

  u64(): bigint {
    this.ensure(8)
    const v = this.view.getBigUint64(this.offset, true)
    this.offset += 8
    return v
  }

  i64(): bigint {
    this.ensure(8)
    const v = this.view.getBigInt64(this.offset, true)
    this.offset += 8
    return v
  }

  u64AsNumber(label: string): number {
    const raw = this.u64()
    if (raw > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new RangeError(`GGUF ${label} exceeds Number.MAX_SAFE_INTEGER.`)
    }
    return Number(raw)
  }

  string(): string {
    const length = this.u64AsNumber('string length')
    this.ensure(length)
    const slice = this.bytes.subarray(this.offset, this.offset + length)
    this.offset += length
    return textDecoder.decode(slice)
  }
}

function readScalarMetadata(
  reader: BinaryReader,
  typeId: number,
): GgufMetadataValue {
  switch (typeId) {
    case 0:
      return reader.u8()
    case 1:
      return reader.i8()
    case 2:
      return reader.u16()
    case 3:
      return reader.i16()
    case 4:
      return reader.u32()
    case 5:
      return reader.i32()
    case 6:
      return reader.f32()
    case 7:
      return reader.u8() !== 0
    case 8:
      return reader.string()
    case 10:
      return reader.u64()
    case 11:
      return reader.i64()
    case 12:
      return reader.f64()
    default:
      throw new Error(`Unsupported GGUF metadata type id: ${typeId}.`)
  }
}

function readMetadataValue(
  reader: BinaryReader,
  typeId: number,
): GgufMetadataValue {
  if (typeId !== 9) {
    return readScalarMetadata(reader, typeId)
  }
  const elementType = reader.u32()
  const count = reader.u64AsNumber('array length')
  const items: GgufMetadataValue[] = []
  for (let i = 0; i < count; i += 1) {
    items.push(readMetadataValue(reader, elementType))
  }
  return items
}

/**
 * Computes the byte size of a GGML tensor from its element count and type.
 */
export function ggmlTensorByteLength(
  elementCount: number,
  ggmlType: GgmlTypeId,
): number {
  const layout = GGML_TYPE_LAYOUTS[ggmlType]
  if (layout === undefined) {
    throw new Error(`Unsupported GGML tensor type: ${ggmlType}.`)
  }
  if (elementCount % layout.blockElements !== 0) {
    throw new RangeError(
      `Element count ${elementCount} is not divisible by block size ${layout.blockElements} for GGML type ${ggmlType}.`,
    )
  }
  return (elementCount / layout.blockElements) * layout.blockBytes
}

/**
 * Parses a GGUF v2 or v3 binary header (typically the first few MiB of a
 * checkpoint fetched via an HTTP `Range` request).
 */
export function parseGgufHeader(bytes: Uint8Array): GgufHeader {
  const reader = new BinaryReader(bytes)
  const magic = reader.u32()
  if (magic !== GGUF_MAGIC) {
    throw new Error(
      `Invalid GGUF magic: expected 0x${GGUF_MAGIC.toString(16)}, got 0x${magic.toString(16)}.`,
    )
  }
  const version = reader.u32()
  if (version !== 2 && version !== 3) {
    throw new Error(`Unsupported GGUF version: ${version}.`)
  }
  const tensorCount = reader.u64AsNumber('tensor count')
  const metadataCount = reader.u64AsNumber('metadata count')

  const metadata: Record<string, GgufMetadataValue> = {}
  for (let i = 0; i < metadataCount; i += 1) {
    const key = reader.string()
    const valueType = reader.u32()
    metadata[key] = readMetadataValue(reader, valueType)
  }

  const tensors: GgufTensorInfo[] = []
  for (let i = 0; i < tensorCount; i += 1) {
    const name = reader.string()
    const nDims = reader.u32()
    const dimensions: number[] = []
    let elementCount = 1
    for (let d = 0; d < nDims; d += 1) {
      const dim = reader.u64AsNumber(`dimension ${d}`)
      dimensions.push(dim)
      elementCount *= dim
    }
    const ggmlType = reader.u32()
    const offset = reader.u64AsNumber('tensor offset')
    const byteLength = ggmlTensorByteLength(elementCount, ggmlType)
    tensors.push({
      byteLength,
      dimensions,
      elementCount,
      ggmlType,
      name,
      offset,
    })
  }

  const rawAlignment = metadata['general.alignment']
  const alignment =
    typeof rawAlignment === 'number' && rawAlignment > 0
      ? rawAlignment
      : GGUF_DEFAULT_ALIGNMENT
  const remainder = reader.offset % alignment
  const dataOffset =
    remainder === 0 ? reader.offset : reader.offset + (alignment - remainder)

  return { alignment, dataOffset, metadata, tensors, version }
}

/**
 * Splits a total model byte length into bounded download chunks (e.g. 32 MiB
 * matching `model.pin` or 256 MiB matching WebGPU's `maxBufferSize` ceiling).
 */
export function planModelChunks(
  totalBytes: number,
  options: {
    chunkBytes?: number | undefined
    expectedSha256s?: readonly string[] | undefined
  } = {},
): ModelChunkPlan[] {
  if (!Number.isSafeInteger(totalBytes) || totalBytes <= 0) {
    throw new RangeError('Model totalBytes must be a positive safe integer.')
  }
  const chunkBytes = options.chunkBytes ?? DEFAULT_CHUNK_BYTES
  if (
    !Number.isSafeInteger(chunkBytes) ||
    chunkBytes <= 0 ||
    chunkBytes > MAX_WEBGPU_CHUNK_BYTES
  ) {
    throw new RangeError(
      `chunkBytes must be between 1 and ${MAX_WEBGPU_CHUNK_BYTES} bytes (256 MiB).`,
    )
  }
  const chunks: ModelChunkPlan[] = []
  for (let start = 0, index = 0; start < totalBytes; start += chunkBytes) {
    const endByte = Math.min(totalBytes, start + chunkBytes) - 1
    chunks.push({
      byteLength: endByte - start + 1,
      endByte,
      expectedSha256: options.expectedSha256s?.[index],
      index,
      startByte: start,
    })
    index += 1
  }
  return chunks
}

/**
 * Determines whether a tensor should stay in OPFS (read row-by-row on demand)
 * rather than occupying WebGPU VRAM. Gemma 4 E2B's `per_layer_token_embd` is
 * ~1.3 GB and only indexed by one token per step, so keeping it in OPFS halves
 * browser GPU VRAM usage.
 */
export function shouldKeepTensorInOpfs(tensorName: string): boolean {
  return (
    tensorName === 'per_layer_token_embd.weight' ||
    tensorName === 'per_layer_token_embd'
  )
}

/**
 * Plans WebGPU buffer allocations for every tensor in a GGUF header, slicing
 * any tensor larger than `maxBindingBytes` (default 128 MiB) along whole row
 * boundaries and routing Per-Layer Embeddings (PLE) to OPFS.
 */
export function planTensorBuffers(
  header: GgufHeader,
  options: {
    keepPleInOpfs?: boolean | undefined
    maxBindingBytes?: number | undefined
  } = {},
): TensorBufferPlan {
  const maxBindingBytes = options.maxBindingBytes ?? DEFAULT_MAX_BINDING_BYTES
  if (!Number.isSafeInteger(maxBindingBytes) || maxBindingBytes <= 0) {
    throw new RangeError('maxBindingBytes must be a positive safe integer.')
  }
  const keepPleInOpfs = options.keepPleInOpfs ?? true
  const slices: TensorBufferSlice[] = []
  let gpuBytes = 0
  let opfsBytes = 0

  for (const tensor of header.tensors) {
    const fileOffset = header.dataOffset + tensor.offset
    const storage: 'gpu' | 'opfs' =
      keepPleInOpfs && shouldKeepTensorInOpfs(tensor.name) ? 'opfs' : 'gpu'
    const rowCount = tensor.dimensions.length >= 2 ? tensor.dimensions[1]! : 1
    const bytesPerRow = tensor.byteLength / rowCount

    if (storage === 'opfs' || tensor.byteLength <= maxBindingBytes) {
      slices.push({
        byteLength: tensor.byteLength,
        fileOffset,
        rowCount,
        rowStart: 0,
        sliceIndex: 0,
        storage,
        tensorName: tensor.name,
      })
      if (storage === 'opfs') {
        opfsBytes += tensor.byteLength
      } else {
        gpuBytes += tensor.byteLength
      }
      continue
    }

    const maxRowsPerSlice = Math.max(
      1,
      Math.floor(maxBindingBytes / bytesPerRow),
    )
    for (
      let rowStart = 0, sliceIndex = 0;
      rowStart < rowCount;
      rowStart += maxRowsPerSlice, sliceIndex += 1
    ) {
      const sliceRows = Math.min(maxRowsPerSlice, rowCount - rowStart)
      const sliceBytes = sliceRows * bytesPerRow
      slices.push({
        byteLength: sliceBytes,
        fileOffset: fileOffset + rowStart * bytesPerRow,
        rowCount: sliceRows,
        rowStart,
        sliceIndex,
        storage: 'gpu',
        tensorName: tensor.name,
      })
      gpuBytes += sliceBytes
    }
  }

  return { gpuBytes, opfsBytes, slices }
}

function readNumericMeta(
  metadata: Readonly<Record<string, GgufMetadataValue>>,
  keys: readonly string[],
  fallback: number,
): number {
  for (const key of keys) {
    const value = metadata[key]
    if (typeof value === 'number' && Number.isFinite(value)) {
      return value
    }
  }
  return fallback
}

const QWEN35_DEFAULTS = {
  blockCount: 32,
  embeddingLength: 2560,
  feedForwardLength: 9216,
  fullAttentionInterval: 4,
  headCount: 16,
  headCountKv: 4,
  headDim: 256,
  perLayerEmbeddingLength: 0,
  ropeDimCount: 64,
  ropeTheta: 10_000_000,
  slidingWindow: 0,
  ssmConvKernel: 4,
  ssmGroupCount: 16,
  ssmInnerSize: 4096,
  ssmStateSize: 128,
  ssmTimeStepRank: 32,
  vocabSize: 248_320,
} as const

const GEMMA4_DEFAULTS = {
  blockCount: 35,
  embeddingLength: 1536,
  feedForwardLength: 6144,
  fullAttentionInterval: 0,
  headCount: 8,
  headCountKv: 1,
  headDim: 0,
  perLayerEmbeddingLength: 256,
  ropeDimCount: 0,
  ropeTheta: 1_000_000,
  slidingWindow: 512,
  ssmConvKernel: 0,
  ssmGroupCount: 0,
  ssmInnerSize: 0,
  ssmStateSize: 0,
  ssmTimeStepRank: 0,
  vocabSize: 262_144,
} as const

/**
 * Extracts model architecture hyperparameters from parsed GGUF metadata.
 * Defaults to Aiah's pinned Qwen3.5-4B Q6_K configuration when keys are
 * omitted.
 */
export function extractModelConfig(header: GgufHeader): GgufModelConfig {
  const arch =
    typeof header.metadata['general.architecture'] === 'string'
      ? header.metadata['general.architecture']
      : 'qwen35'
  const prefix = `${arch}.`
  const defaults = arch.startsWith('gemma') ? GEMMA4_DEFAULTS : QWEN35_DEFAULTS
  const tokens = header.metadata['tokenizer.ggml.tokens']
  const vocabSize = Array.isArray(tokens) ? tokens.length : defaults.vocabSize

  const embeddingLength = readNumericMeta(
    header.metadata,
    [`${prefix}embedding_length`],
    defaults.embeddingLength,
  )
  const headCount = readNumericMeta(
    header.metadata,
    [`${prefix}attention.head_count`],
    defaults.headCount,
  )
  const fallbackHeadDim =
    defaults.headDim || Math.floor(embeddingLength / Math.max(1, headCount))
  const headDim = readNumericMeta(
    header.metadata,
    [`${prefix}attention.key_length`],
    fallbackHeadDim,
  )

  return {
    architecture: arch,
    blockCount: readNumericMeta(
      header.metadata,
      [`${prefix}block_count`],
      defaults.blockCount,
    ),
    embeddingLength,
    feedForwardLength: readNumericMeta(
      header.metadata,
      [`${prefix}feed_forward_length`],
      defaults.feedForwardLength,
    ),
    fullAttentionInterval: readNumericMeta(
      header.metadata,
      [`${prefix}full_attention_interval`],
      defaults.fullAttentionInterval,
    ),
    headCount,
    headCountKv: readNumericMeta(
      header.metadata,
      [`${prefix}attention.head_count_kv`],
      defaults.headCountKv,
    ),
    headDim,
    perLayerEmbeddingLength: readNumericMeta(
      header.metadata,
      [`${prefix}embedding_length_per_layer_input`],
      defaults.perLayerEmbeddingLength,
    ),
    rmsNormEps: readNumericMeta(
      header.metadata,
      [`${prefix}attention.layer_norm_rms_epsilon`],
      1e-6,
    ),
    ropeDimCount: readNumericMeta(
      header.metadata,
      [`${prefix}rope.dimension_count`],
      defaults.ropeDimCount || headDim,
    ),
    ropeTheta: readNumericMeta(
      header.metadata,
      [`${prefix}rope.freq_base`],
      defaults.ropeTheta,
    ),
    slidingWindow: readNumericMeta(
      header.metadata,
      [`${prefix}attention.sliding_window`],
      defaults.slidingWindow,
    ),
    ssmConvKernel: readNumericMeta(
      header.metadata,
      [`${prefix}ssm.conv_kernel`],
      defaults.ssmConvKernel,
    ),
    ssmGroupCount: readNumericMeta(
      header.metadata,
      [`${prefix}ssm.group_count`],
      defaults.ssmGroupCount,
    ),
    ssmInnerSize: readNumericMeta(
      header.metadata,
      [`${prefix}ssm.inner_size`],
      defaults.ssmInnerSize,
    ),
    ssmStateSize: readNumericMeta(
      header.metadata,
      [`${prefix}ssm.state_size`],
      defaults.ssmStateSize,
    ),
    ssmTimeStepRank: readNumericMeta(
      header.metadata,
      [`${prefix}ssm.time_step_rank`],
      defaults.ssmTimeStepRank,
    ),
    vocabSize,
  }
}
