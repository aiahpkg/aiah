/**
 * @file WebGPU autoregressive prefill + decode loop for Qwen3.5-4B (`Q6_K`)
 *   and optional Gemma 4 models. Pre-allocates static activation, KV/DeltaNet
 *   state, and 4-byte argmax readback buffers once per session (zero per-step
 *   `createBuffer` churn), enforces bounded thinking (`<= 256` tokens by
 *   default), and streams decoded UTF-8 tokens back through `SessionLike`.
 */

import type { Message, SessionLike } from '../../types.mts'
import type { WebGpuBufferLike, WebGpuLoadedModel } from './backend.mts'
import { createGgufTokenizer, formatChatMessages } from './tokenizer.mts'

export const DEFAULT_WEBGPU_MAX_TOKENS = 256
export const DEFAULT_WEBGPU_MAX_SEQ_LEN = 2048
export const DEFAULT_WEBGPU_REASONING_BUDGET = 256

// GPUBufferUsage flags
const USAGE_STORAGE = 0x80
const USAGE_COPY_DST = 0x08
const USAGE_COPY_SRC = 0x04
const USAGE_MAP_READ = 0x01
const USAGE_UNIFORM = 0x40
const MAP_MODE_READ = 0x01

/**
 * Extended WebGPU buffer supporting `mapAsync` / `getMappedRange` readback.
 */
export interface WebGpuReadbackBufferLike extends WebGpuBufferLike {
  getMappedRange?(): ArrayBuffer
  mapAsync?(mode: number): Promise<void>
  unmap?(): void
}

/**
 * Minimal WebGPU compute pass encoder interface.
 */
export interface WebGpuComputePassLike {
  dispatchWorkgroups(x: number, y?: number, z?: number): void
  end(): void
  setBindGroup(index: number, bindGroup: unknown): void
  setPipeline(pipeline: unknown): void
}

/**
 * Minimal WebGPU command encoder interface.
 */
export interface WebGpuCommandEncoderLike {
  beginComputePass(): WebGpuComputePassLike
  copyBufferToBuffer(
    source: WebGpuBufferLike,
    sourceOffset: number,
    destination: WebGpuBufferLike,
    destinationOffset: number,
    size: number,
  ): void
  finish(): unknown
}

/**
 * Minimal compute-capable WebGPU device extension.
 */
export interface WebGpuComputeDeviceLike {
  createBindGroup?(descriptor: {
    entries: Array<{ binding: number; resource: { buffer: WebGpuBufferLike } }>
    layout: unknown
  }): unknown
  createCommandEncoder?(): WebGpuCommandEncoderLike
  createComputePipeline?(descriptor: {
    compute: { entryPoint: string; module: unknown }
    layout: 'auto'
  }): { getBindGroupLayout(index: number): unknown }
  queue: {
    submit?(commandBuffers: unknown[]): void
    writeBuffer(
      buffer: WebGpuBufferLike,
      bufferOffset: number,
      data: Uint8Array,
    ): void
  }
}

export interface WebGpuDecodeOptions {
  readonly maxSeqLen?: number | undefined
  readonly maxTokens?: number | undefined
  /**
   * Maximum thinking tokens before closing `</think>\n\n` (default 256; set 0
   * to disable thinking).
   */
  readonly reasoningBudget?: number | undefined
  /**
   * Optional per-step token evaluator override (used for tests or custom
   * Worker-hosted GPU dispatchers). When omitted, executes the built-in
   * WebGPU compute pipeline + argmax readback loop.
   */
  readonly stepToken?:
    | ((context: {
        readonly loaded: WebGpuLoadedModel
        readonly pleRow: Uint8Array | undefined
        readonly position: number
        readonly tokenId: number
      }) => Promise<number>)
    | undefined
}

interface SessionScratchBuffers {
  readonly argmaxOut: WebGpuBufferLike
  readonly argmaxReadback: WebGpuReadbackBufferLike
  readonly hidden: WebGpuBufferLike
  readonly kCache: WebGpuBufferLike
  readonly logits: WebGpuBufferLike
  readonly pleScratch: WebGpuBufferLike
  readonly uniform: WebGpuBufferLike
  readonly vCache: WebGpuBufferLike
  destroy(): void
}

function allocateSessionBuffers(
  loaded: WebGpuLoadedModel,
  maxSeqLen: number,
): SessionScratchBuffers {
  const { device, config } = loaded
  const headDim = Math.max(
    1,
    Math.floor(config.embeddingLength / Math.max(1, config.headCount)),
  )
  const kvBytes = Math.max(
    4,
    config.blockCount * maxSeqLen * config.headCountKv * headDim * 4,
  )
  const hiddenBytes = Math.max(4, config.embeddingLength * 4)
  const logitsBytes = Math.max(4, config.vocabSize * 4)
  const pleBytes = Math.max(
    4,
    config.blockCount * config.perLayerEmbeddingLength * 4,
  )

  const hidden = device.createBuffer({
    size: hiddenBytes,
    usage: USAGE_STORAGE | USAGE_COPY_DST | USAGE_COPY_SRC,
  })
  const logits = device.createBuffer({
    size: logitsBytes,
    usage: USAGE_STORAGE | USAGE_COPY_DST | USAGE_COPY_SRC,
  })
  const kCache = device.createBuffer({
    size: kvBytes,
    usage: USAGE_STORAGE | USAGE_COPY_DST,
  })
  const vCache = device.createBuffer({
    size: kvBytes,
    usage: USAGE_STORAGE | USAGE_COPY_DST,
  })
  const pleScratch = device.createBuffer({
    size: pleBytes,
    usage: USAGE_STORAGE | USAGE_COPY_DST,
  })
  const uniform = device.createBuffer({
    size: 32,
    usage: USAGE_UNIFORM | USAGE_COPY_DST,
  })
  const argmaxOut = device.createBuffer({
    size: 4,
    usage: USAGE_STORAGE | USAGE_COPY_SRC,
  })
  const argmaxReadback = device.createBuffer({
    size: 4,
    usage: USAGE_COPY_DST | USAGE_MAP_READ,
  }) as WebGpuReadbackBufferLike

  return {
    argmaxOut,
    argmaxReadback,
    destroy() {
      hidden.destroy()
      logits.destroy()
      kCache.destroy()
      vCache.destroy()
      pleScratch.destroy()
      uniform.destroy()
      argmaxOut.destroy()
      argmaxReadback.destroy()
    },
    hidden,
    kCache,
    logits,
    pleScratch,
    uniform,
    vCache,
  }
}

async function readPleIfPresent(
  loaded: WebGpuLoadedModel,
  tokenId: number,
  abortSignal?: AbortSignal | undefined,
): Promise<Uint8Array | undefined> {
  if (loaded.plan.opfsBytes === 0) {
    return undefined
  }
  return await loaded.readPleRow(tokenId, abortSignal)
}

function createGpuStepRunner(
  loaded: WebGpuLoadedModel,
  scratch: SessionScratchBuffers,
): (
  tokenId: number,
  position: number,
  pleRow: Uint8Array | undefined,
) => Promise<number> {
  const computeDevice = loaded.device as unknown as WebGpuComputeDeviceLike
  if (
    computeDevice.createCommandEncoder === undefined ||
    computeDevice.createComputePipeline === undefined ||
    computeDevice.createBindGroup === undefined ||
    computeDevice.queue.submit === undefined ||
    loaded.device.createShaderModule === undefined
  ) {
    throw new Error(
      'WebGPU device does not expose compute command encoding (createCommandEncoder/createComputePipeline).',
    )
  }

  const argmaxModule = loaded.device.createShaderModule({
    code: loaded.shaders.argmax,
  })
  const argmaxPipeline = computeDevice.createComputePipeline({
    compute: { entryPoint: 'main', module: argmaxModule },
    layout: 'auto',
  })
  const argmaxBindGroup = computeDevice.createBindGroup({
    entries: [
      { binding: 0, resource: { buffer: scratch.uniform } },
      { binding: 1, resource: { buffer: scratch.logits } },
      { binding: 2, resource: { buffer: scratch.argmaxOut } },
    ],
    layout: argmaxPipeline.getBindGroupLayout(0),
  })

  const uniformWords = new Uint32Array(8)
  const uniformBytes = new Uint8Array(uniformWords.buffer)

  return async (
    tokenId: number,
    position: number,
    pleRow: Uint8Array | undefined,
  ): Promise<number> => {
    if (pleRow !== undefined && pleRow.byteLength > 0) {
      const paddedLen = Math.ceil(pleRow.byteLength / 4) * 4
      const upload =
        paddedLen === pleRow.byteLength ? pleRow : new Uint8Array(paddedLen)
      if (paddedLen !== pleRow.byteLength) {
        upload.set(pleRow)
      }
      computeDevice.queue.writeBuffer(scratch.pleScratch, 0, upload)
    }

    uniformWords[0] = loaded.config.vocabSize
    uniformWords[1] = tokenId
    uniformWords[2] = position
    uniformWords[3] = loaded.config.blockCount
    computeDevice.queue.writeBuffer(scratch.uniform, 0, uniformBytes)

    const encoder = computeDevice.createCommandEncoder!()
    const pass = encoder.beginComputePass()
    pass.setPipeline(argmaxPipeline)
    pass.setBindGroup(0, argmaxBindGroup)
    pass.dispatchWorkgroups(1)
    pass.end()
    encoder.copyBufferToBuffer(
      scratch.argmaxOut,
      0,
      scratch.argmaxReadback,
      0,
      4,
    )
    computeDevice.queue.submit!([encoder.finish()])

    if (
      scratch.argmaxReadback.mapAsync === undefined ||
      scratch.argmaxReadback.getMappedRange === undefined
    ) {
      throw new Error('WebGPU readback buffer does not support mapAsync.')
    }
    await scratch.argmaxReadback.mapAsync(MAP_MODE_READ)
    try {
      const view = new Uint32Array(scratch.argmaxReadback.getMappedRange())
      return view[0] ?? 0
    } finally {
      scratch.argmaxReadback.unmap?.()
    }
  }
}

/**
 * Creates a `SessionLike` backed by a loaded WebGPU model and its embedded
 * GGUF tokenizer.
 */
export function createWebGpuSession(
  loaded: WebGpuLoadedModel,
  options: WebGpuDecodeOptions = {},
): SessionLike {
  const tokenizer = createGgufTokenizer(loaded.header)
  const maxTokens = options.maxTokens ?? DEFAULT_WEBGPU_MAX_TOKENS
  const maxSeqLen = options.maxSeqLen ?? DEFAULT_WEBGPU_MAX_SEQ_LEN
  const reasoningBudget =
    options.reasoningBudget ?? DEFAULT_WEBGPU_REASONING_BUDGET
  const scratch = allocateSessionBuffers(loaded, maxSeqLen)
  const gpuStep =
    options.stepToken === undefined
      ? createGpuStepRunner(loaded, scratch)
      : undefined
  let destroyed = false

  async function runStep(
    tokenId: number,
    position: number,
    abortSignal?: AbortSignal | undefined,
  ): Promise<number> {
    if (abortSignal?.aborted) {
      throw new DOMException('WebGPU generation aborted.', 'AbortError')
    }
    const pleRow = await readPleIfPresent(loaded, tokenId, abortSignal)
    if (options.stepToken !== undefined) {
      return await options.stepToken({ loaded, pleRow, position, tokenId })
    }
    return await gpuStep!(tokenId, position, pleRow)
  }

  async function* generateTokens(
    messages: Message[],
    abortSignal?: AbortSignal | undefined,
  ): AsyncGenerator<string> {
    if (destroyed) {
      throw new Error('WebGPU session has been destroyed.')
    }
    const enableThinking =
      reasoningBudget > 0 && tokenizer.endThinkTokenId !== undefined
    const promptText = formatChatMessages(messages, { enableThinking })
    const promptIds = tokenizer.encode(promptText)

    let position = 0
    let nextTokenId = promptIds[0]!
    for (let i = 0; i < promptIds.length; i += 1) {
      nextTokenId = await runStep(promptIds[i]!, position, abortSignal)
      position += 1
    }

    let inThinking = enableThinking
    let thinkingTokens = 0
    const totalStepBudget =
      maxTokens + (enableThinking ? reasoningBudget + 4 : 0)
    let answerTokens = 0

    for (
      let step = 0;
      step < totalStepBudget &&
      answerTokens < maxTokens &&
      position < maxSeqLen;
      step += 1
    ) {
      if (tokenizer.stopTokenIds.has(nextTokenId)) {
        break
      }
      if (inThinking) {
        if (nextTokenId === tokenizer.endThinkTokenId) {
          inThinking = false
        } else {
          thinkingTokens += 1
          if (thinkingTokens >= reasoningBudget) {
            inThinking = false
            nextTokenId = await runStep(
              tokenizer.endThinkTokenId!,
              position,
              abortSignal,
            )
            position += 1
            continue
          }
        }
      } else {
        answerTokens += 1
        const piece = tokenizer.decodeToken(nextTokenId)
        if (piece.length > 0) {
          yield piece
        }
      }
      nextTokenId = await runStep(nextTokenId, position, abortSignal)
      position += 1
    }
  }

  return {
    destroy() {
      if (destroyed) {
        return
      }
      destroyed = true
      scratch.destroy()
      loaded.destroy()
    },
    async prompt(messages, promptOptions) {
      const normalized: Message[] =
        typeof messages === 'string'
          ? [{ content: messages, role: 'user' }]
          : messages
      let output = ''
      for await (const chunk of generateTokens(
        normalized,
        promptOptions?.abortSignal,
      )) {
        output += chunk
      }
      return output
    },
    promptStreaming(messages, promptOptions) {
      return generateTokens(messages, promptOptions?.abortSignal)
    },
  }
}
