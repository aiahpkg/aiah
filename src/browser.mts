/**
 * @file Browser entry point (`@aiah/browser`) built on top of `@aiah/core`.
 *   Provides browser-safe local inference, chunked GGUF streaming into OPFS +
 *   WebGPU (`createWebGpuBackend`), and task helpers with zero Node built-ins.
 */

export * from './index.mts'

export {
  DEFAULT_CHUNK_BYTES,
  DEFAULT_MAX_BINDING_BYTES,
  GGML_TYPE,
  GGUF_DEFAULT_ALIGNMENT,
  GGUF_MAGIC,
  MAX_WEBGPU_CHUNK_BYTES,
  extractGemmaConfig,
  ggmlTensorByteLength,
  parseGgufHeader,
  planModelChunks,
  planTensorBuffers,
  shouldKeepTensorInOpfs,
} from './browser/gguf.mts'
export type {
  GemmaModelConfig,
  GgmlTypeId,
  GgufHeader,
  GgufMetadataValue,
  GgufTensorInfo,
  ModelChunkPlan,
  TensorBufferPlan,
  TensorBufferSlice,
} from './browser/gguf.mts'

export {
  ChunkedModelReader,
  createMemoryChunkStore,
  createOpfsChunkStore,
} from './browser/chunk-stream.mts'
export type {
  ChunkProgressEvent,
  ChunkStorageBackend,
  ChunkStreamOptions,
  OpfsDirectoryLike,
} from './browser/chunk-stream.mts'

export {
  buildArgmaxShader,
  buildAttentionShader,
  buildGeGluShader,
  buildQ4_0MatvecShader,
  buildResidualAddShader,
  buildRmsNormShader,
  buildRopeShader,
} from './browser/webgpu/shaders.mts'
export type { ShaderFeatureFlags } from './browser/webgpu/shaders.mts'

export {
  createGgufTokenizer,
  formatGemmaMessages,
} from './browser/webgpu/tokenizer.mts'
export type { GgufTokenizer } from './browser/webgpu/tokenizer.mts'

export {
  DEFAULT_WEBGPU_MAX_SEQ_LEN,
  DEFAULT_WEBGPU_MAX_TOKENS,
  createWebGpuSession,
} from './browser/webgpu/decode.mts'
export type {
  WebGpuCommandEncoderLike,
  WebGpuComputeDeviceLike,
  WebGpuComputePassLike,
  WebGpuDecodeOptions,
  WebGpuReadbackBufferLike,
} from './browser/webgpu/decode.mts'

export {
  DEFAULT_GEMMA_WEBGPU_BYTES,
  DEFAULT_GEMMA_WEBGPU_URL,
  DEFAULT_HEADER_PROBE_BYTES,
  MIN_REQUIRED_BUFFER_BYTES,
  createWebGpuBackend,
  loadWebGpuGemmaModel,
  probeWebGpuAvailability,
} from './browser/webgpu/backend.mts'
export type {
  WebGpuAdapterLike,
  WebGpuBackendOptions,
  WebGpuBufferLike,
  WebGpuDeviceLike,
  WebGpuLoadedModel,
  WebGpuNavigatorLike,
  WebGpuUploadedTensor,
} from './browser/webgpu/backend.mts'
