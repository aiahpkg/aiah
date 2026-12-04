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
  extractModelConfig,
  ggmlTensorByteLength,
  parseGgufHeader,
  planModelChunks,
  planTensorBuffers,
  shouldKeepTensorInOpfs,
} from './browser/gguf.mts'
export type {
  GgmlTypeId,
  GgufHeader,
  GgufMetadataValue,
  GgufModelConfig,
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
  buildConv1dSiluShader,
  buildDeltaNetShader,
  buildGeGluShader,
  buildQ4_0MatvecShader,
  buildQ6_KMatvecShader,
  buildQ8_0MatvecShader,
  buildResidualAddShader,
  buildRmsNormShader,
  buildRopeShader,
  buildSwiGluShader,
} from './browser/webgpu/shaders.mts'
export type { ShaderFeatureFlags } from './browser/webgpu/shaders.mts'

export {
  createGgufTokenizer,
  formatChatMessages,
} from './browser/webgpu/tokenizer.mts'
export type {
  ChatFormatOptions,
  GgufTokenizer,
} from './browser/webgpu/tokenizer.mts'

export {
  DEFAULT_WEBGPU_MAX_SEQ_LEN,
  DEFAULT_WEBGPU_MAX_TOKENS,
  DEFAULT_WEBGPU_REASONING_BUDGET,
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
  DEFAULT_HEADER_PROBE_BYTES,
  DEFAULT_WEBGPU_MODEL_BYTES,
  DEFAULT_WEBGPU_MODEL_URL,
  MIN_REQUIRED_BUFFER_BYTES,
  createWebGpuBackend,
  loadWebGpuModel,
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
