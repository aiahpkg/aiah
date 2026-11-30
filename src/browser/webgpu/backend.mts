/**
 * @file Browser WebGPU backend (`createWebGpuBackend`) that streams Gemma GGUF
 *   weights in bounded chunks (32 MiB–256 MiB) via HTTP Range or pre-split
 *   shards, caches them in OPFS, keeps Per-Layer Embeddings (PLE) off-GPU in
 *   OPFS, and uploads active tensors into sliced WebGPU storage buffers.
 */

import type { AiahBackend, BackendAvailability } from '../../backends/types.mts'
import type { LanguageModelLike, SessionLike } from '../../types.mts'
import {
  ChunkedModelReader,
  createOpfsChunkStore,
  type ChunkProgressEvent,
  type ChunkStorageBackend,
  type OpfsDirectoryLike,
} from '../chunk-stream.mts'
import {
  DEFAULT_CHUNK_BYTES,
  DEFAULT_MAX_BINDING_BYTES,
  extractGemmaConfig,
  parseGgufHeader,
  planTensorBuffers,
  type GemmaModelConfig,
  type GgufHeader,
  type TensorBufferPlan,
  type TensorBufferSlice,
} from '../gguf.mts'
import {
  buildArgmaxShader,
  buildAttentionShader,
  buildGeGluShader,
  buildQ4_0MatvecShader,
  buildResidualAddShader,
  buildRmsNormShader,
  buildRopeShader,
} from './shaders.mts'
import { createWebGpuSession, type WebGpuDecodeOptions } from './decode.mts'

export const DEFAULT_GEMMA_WEBGPU_URL =
  'https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/2a8538c2e2d4687953a86c422c7c623cfd022880/gemma-4-E2B-it-Q4_0.gguf'
export const DEFAULT_GEMMA_WEBGPU_BYTES = 2_841_481_184
export const DEFAULT_HEADER_PROBE_BYTES = 16 * 1024 * 1024
export const MIN_REQUIRED_BUFFER_BYTES = 64 * 1024 * 1024

/**
 * Minimal WebGPU buffer interface (avoids requiring `@webgpu/types`).
 */
export interface WebGpuBufferLike {
  destroy(): void
  readonly size: number
}

/**
 * Minimal WebGPU device interface.
 */
export interface WebGpuDeviceLike {
  createBuffer(descriptor: { size: number; usage: number }): WebGpuBufferLike
  createShaderModule?(descriptor: { code: string }): unknown
  destroy?(): void
  readonly features?: ReadonlySet<string> | undefined
  readonly limits: {
    readonly maxBufferSize: number
    readonly maxStorageBufferBindingSize: number
  }
  readonly queue: {
    writeBuffer(
      buffer: WebGpuBufferLike,
      bufferOffset: number,
      data: Uint8Array,
    ): void
  }
}

/**
 * Minimal WebGPU adapter interface.
 */
export interface WebGpuAdapterLike {
  readonly features?: ReadonlySet<string> | undefined
  readonly limits: {
    readonly maxBufferSize: number
    readonly maxStorageBufferBindingSize: number
  }
  requestDevice(descriptor?: {
    requiredFeatures?: string[] | undefined
    requiredLimits?: Record<string, number> | undefined
  }): Promise<WebGpuDeviceLike>
}

/**
 * Minimal `navigator.gpu` interface.
 */
export interface WebGpuNavigatorLike {
  requestAdapter(options?: {
    powerPreference?: 'high-performance' | 'low-power' | undefined
  }): Promise<WebGpuAdapterLike | null>
}

export interface WebGpuUploadedTensor {
  readonly buffer: WebGpuBufferLike
  readonly slice: TensorBufferSlice
}

export interface WebGpuLoadedModel {
  readonly config: GemmaModelConfig
  readonly device: WebGpuDeviceLike
  readonly features: {
    readonly useF16: boolean
    readonly useSubgroups: boolean
  }
  readonly header: GgufHeader
  readonly plan: TensorBufferPlan
  readonly reader: ChunkedModelReader
  readonly shaders: {
    readonly argmax: string
    readonly attention: string
    readonly geglu: string
    readonly matvecQ4_0: string
    readonly residualAdd: string
    readonly rmsNorm: string
    readonly rope: string
  }
  readonly uploadedTensors: readonly WebGpuUploadedTensor[]
  destroy(): void
  readPleRow(tokenId: number, abortSignal?: AbortSignal): Promise<Uint8Array>
}

export interface WebGpuBackendOptions {
  /**
   * Download chunk size in bytes (default 32 MiB; max 256 MiB).
   */
  readonly chunkBytes?: number | undefined
  /**
   * Decode-loop options (`maxTokens`, `maxSeqLen`, custom `stepToken`).
   */
  readonly decode?: WebGpuDecodeOptions | undefined
  /**
   * Optional per-chunk SHA-256 hex digests (matching `gemma.pin`).
   */
  readonly expectedSha256s?: readonly string[] | undefined
  readonly fetch?: typeof fetch | undefined
  /**
   * Injectable `navigator.gpu` for tests or custom WebGPU hosts.
   */
  readonly gpu?: WebGpuNavigatorLike | undefined
  /**
   * Header prefix length fetched first to parse GGUF metadata (default 16 MiB).
   */
  readonly headerBytes?: number | undefined
  /**
   * Keep `per_layer_token_embd` in OPFS instead of GPU VRAM (default true).
   */
  readonly keepPleInOpfs?: boolean | undefined
  readonly modelBytes?: number | undefined
  readonly modelUrl?: string | undefined
  readonly onProgress?: ((event: ChunkProgressEvent) => void) | undefined
  /**
   * Optional OPFS directory handle for persistent chunk caching.
   */
  readonly opfsDirectory?: OpfsDirectoryLike | undefined
  /**
   * Optional custom session runner invoked once the WebGPU model is loaded.
   * Allows plugging in a Worker-hosted compute loop or test harness.
   */
  readonly runSession?: ((loaded: WebGpuLoadedModel) => SessionLike) | undefined
  /**
   * Optional pre-split shard URLs (e.g. 256 MiB parts) instead of Range
   * requests.
   */
  readonly shardUrls?: readonly string[] | undefined
  readonly storage?: ChunkStorageBackend | undefined
}

// GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
const GPU_USAGE_STORAGE_COPY_DST = 0x80 | 0x08

function resolveNavigatorGpu(
  override?: WebGpuNavigatorLike | undefined,
): WebGpuNavigatorLike | undefined {
  if (override !== undefined) {
    return override
  }
  const nav = (
    globalThis as { navigator?: { gpu?: WebGpuNavigatorLike | undefined } }
  ).navigator
  return nav?.gpu
}

function alignUp4(bytes: number): number {
  const rem = bytes % 4
  return rem === 0 ? bytes : bytes + (4 - rem)
}

/**
 * Probes WebGPU availability and checks whether the adapter's buffer limits
 * can host sliced Gemma tensors.
 */
export async function probeWebGpuAvailability(
  gpu?: WebGpuNavigatorLike | undefined,
): Promise<BackendAvailability> {
  const provider = resolveNavigatorGpu(gpu)
  if (provider === undefined) {
    return {
      available: false,
      reason: 'WebGPU is unavailable in this browser or runtime.',
    }
  }
  const adapter = await provider.requestAdapter({
    powerPreference: 'high-performance',
  })
  if (adapter === null) {
    return {
      available: false,
      reason: 'WebGPU returned no usable GPU adapter on this device.',
    }
  }
  if (
    adapter.limits.maxBufferSize < MIN_REQUIRED_BUFFER_BYTES ||
    adapter.limits.maxStorageBufferBindingSize < MIN_REQUIRED_BUFFER_BYTES
  ) {
    return {
      available: false,
      reason: `WebGPU adapter buffer limits (${adapter.limits.maxStorageBufferBindingSize} bytes) are below the ${MIN_REQUIRED_BUFFER_BYTES}-byte minimum for sliced Gemma tensors.`,
    }
  }
  return { available: true }
}

async function uploadGpuSlices(
  device: WebGpuDeviceLike,
  reader: ChunkedModelReader,
  plan: TensorBufferPlan,
  abortSignal?: AbortSignal | undefined,
): Promise<WebGpuUploadedTensor[]> {
  const uploaded: WebGpuUploadedTensor[] = []
  for (const slice of plan.slices) {
    if (slice.storage !== 'gpu') {
      continue
    }
    const raw = await reader.readRange(
      slice.fileOffset,
      slice.byteLength,
      abortSignal,
    )
    const paddedSize = alignUp4(raw.byteLength)
    const uploadBytes =
      paddedSize === raw.byteLength ? raw : new Uint8Array(paddedSize)
    if (paddedSize !== raw.byteLength) {
      uploadBytes.set(raw)
    }
    const buffer = device.createBuffer({
      size: paddedSize,
      usage: GPU_USAGE_STORAGE_COPY_DST,
    })
    device.queue.writeBuffer(buffer, 0, uploadBytes)
    uploaded.push({ buffer, slice })
  }
  return uploaded
}

function createPleRowReader(
  reader: ChunkedModelReader,
  pleSlice: TensorBufferSlice | undefined,
): (tokenId: number, signal?: AbortSignal) => Promise<Uint8Array> {
  return async (tokenId: number, signal?: AbortSignal): Promise<Uint8Array> => {
    if (pleSlice === undefined) {
      throw new Error('Model has no OPFS-backed per_layer_token_embd tensor.')
    }
    if (
      !Number.isSafeInteger(tokenId) ||
      tokenId < 0 ||
      tokenId >= pleSlice.rowCount
    ) {
      throw new RangeError(
        `PLE token id ${tokenId} is out of bounds [0, ${pleSlice.rowCount}).`,
      )
    }
    const rowBytes = pleSlice.byteLength / pleSlice.rowCount
    return await reader.readRange(
      pleSlice.fileOffset + tokenId * rowBytes,
      rowBytes,
      signal,
    )
  }
}

async function acquireWebGpuDevice(
  gpu?: WebGpuNavigatorLike | undefined,
): Promise<{
  device: WebGpuDeviceLike
  useF16: boolean
  useSubgroups: boolean
}> {
  const provider = resolveNavigatorGpu(gpu)
  if (provider === undefined) {
    throw new Error('WebGPU is unavailable in this browser or runtime.')
  }
  const adapter = await provider.requestAdapter({
    powerPreference: 'high-performance',
  })
  if (adapter === null) {
    throw new Error('WebGPU returned no usable GPU adapter on this device.')
  }
  const useF16 = adapter.features?.has('shader-f16') ?? false
  const useSubgroups = adapter.features?.has('subgroups') ?? false
  const requiredFeatures = [
    ...(useF16 ? ['shader-f16'] : []),
    ...(useSubgroups ? ['subgroups'] : []),
  ]
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    },
  })
  return { device, useF16, useSubgroups }
}

/**
 * Streams a GGUF checkpoint in bounded chunks (32 MiB–256 MiB), parses its
 * header, uploads GPU tensor slices `<= maxStorageBufferBindingSize`, and
 * leaves Per-Layer Embeddings (PLE) in OPFS for on-demand row reads.
 */
export async function loadWebGpuGemmaModel(
  options: WebGpuBackendOptions = {},
  abortSignal?: AbortSignal | undefined,
): Promise<WebGpuLoadedModel> {
  const { device, useF16, useSubgroups } = await acquireWebGpuDevice(
    options.gpu,
  )

  const totalBytes = options.modelBytes ?? DEFAULT_GEMMA_WEBGPU_BYTES
  const storage =
    options.storage ??
    (options.opfsDirectory !== undefined
      ? createOpfsChunkStore(options.opfsDirectory)
      : undefined)
  const reader = new ChunkedModelReader({
    abortSignal,
    chunkBytes: options.chunkBytes ?? DEFAULT_CHUNK_BYTES,
    expectedSha256s: options.expectedSha256s,
    fetch: options.fetch,
    onProgress: options.onProgress,
    shardUrls: options.shardUrls,
    storage,
    totalBytes,
    url: options.modelUrl ?? DEFAULT_GEMMA_WEBGPU_URL,
  })

  const headerLength = Math.min(
    totalBytes,
    options.headerBytes ?? DEFAULT_HEADER_PROBE_BYTES,
  )
  const header = parseGgufHeader(
    await reader.readRange(0, headerLength, abortSignal),
  )
  const config = extractGemmaConfig(header)

  const maxBindingBytes = Math.min(
    device.limits.maxStorageBufferBindingSize || DEFAULT_MAX_BINDING_BYTES,
    device.limits.maxBufferSize || DEFAULT_MAX_BINDING_BYTES,
  )
  const plan = planTensorBuffers(header, {
    keepPleInOpfs: options.keepPleInOpfs ?? true,
    maxBindingBytes,
  })
  const uploadedTensors = await uploadGpuSlices(
    device,
    reader,
    plan,
    abortSignal,
  )

  const shaders = {
    argmax: buildArgmaxShader(),
    attention: buildAttentionShader(),
    geglu: buildGeGluShader(),
    matvecQ4_0: buildQ4_0MatvecShader({ useF16, useSubgroups }),
    residualAdd: buildResidualAddShader(),
    rmsNorm: buildRmsNormShader(),
    rope: buildRopeShader(),
  }
  for (const code of Object.values(shaders)) {
    device.createShaderModule?.({ code })
  }

  const pleSlice = plan.slices.find(slice => slice.storage === 'opfs')

  return {
    config,
    destroy() {
      for (const entry of uploadedTensors) {
        entry.buffer.destroy()
      }
      device.destroy?.()
    },
    device,
    features: { useF16, useSubgroups },
    header,
    plan,
    readPleRow: createPleRowReader(reader, pleSlice),
    reader,
    shaders,
    uploadedTensors,
  }
}

/**
 * Creates an Aiah WebGPU browser backend (`AiahBackend`) that streams Gemma
 * weights in bounded chunks (default 32 MiB, up to 256 MiB) into OPFS + sliced
 * WebGPU storage buffers.
 */
export function createWebGpuBackend(
  options: WebGpuBackendOptions = {},
): AiahBackend {
  return {
    async availability() {
      return await probeWebGpuAvailability(options.gpu)
    },
    async languageModel(): Promise<LanguageModelLike> {
      const check = await probeWebGpuAvailability(options.gpu)
      if (!check.available) {
        throw new Error(check.reason ?? 'WebGPU backend is unavailable.')
      }
      return {
        async availability() {
          const probe = await probeWebGpuAvailability(options.gpu)
          return probe.available ? 'available' : 'unavailable'
        },
        async create(createOptions) {
          const signal =
            createOptions !== undefined &&
            'signal' in createOptions &&
            createOptions.signal instanceof AbortSignal
              ? createOptions.signal
              : undefined
          const loaded = await loadWebGpuGemmaModel(options, signal)
          if (options.runSession !== undefined) {
            return options.runSession(loaded)
          }
          return createWebGpuSession(loaded, options.decode)
        },
      }
    },
    name: 'webgpu',
  }
}
