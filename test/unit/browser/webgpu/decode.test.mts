import { describe, expect, it, vi } from 'vitest'

import {
  GGML_TYPE,
  buildArgmaxShader,
  buildAttentionShader,
  buildResidualAddShader,
  createGgufTokenizer,
  createWebGpuBackend,
  createWebGpuSession,
  formatGemmaMessages,
  ggmlTensorByteLength,
  type GgufHeader,
  type WebGpuBufferLike,
  type WebGpuComputeDeviceLike,
  type WebGpuLoadedModel,
  type WebGpuNavigatorLike,
} from '../../../../src/browser.mts'

function createSyntheticHeader(
  tokens: readonly string[],
  scores?: readonly number[],
): GgufHeader {
  return {
    alignment: 32,
    dataOffset: 64,
    metadata: {
      'general.architecture': 'gemma4',
      'tokenizer.ggml.add_bos_token': true,
      'tokenizer.ggml.bos_token_id': 2,
      'tokenizer.ggml.eos_token_id': 1,
      'tokenizer.ggml.scores': [...(scores ?? tokens.map(() => -1))],
      'tokenizer.ggml.tokens': [...tokens],
      'tokenizer.ggml.unknown_token_id': 3,
    },
    tensors: [],
    version: 3,
  }
}

function createComputeMockDevice(returnedTokens: readonly number[]) {
  let stepIndex = 0
  let submitted = 0
  const createdBuffers: WebGpuBufferLike[] = []
  const writes: Uint8Array[] = []
  const destroyed = { count: 0 }

  const device = {
    createBindGroup: vi.fn(() => ({})),
    createBuffer({ size }: { size: number; usage: number }) {
      const readbackBuf = new ArrayBuffer(Math.max(4, size))
      const buf = {
        destroy: vi.fn(() => {
          destroyed.count += 1
        }),
        getMappedRange() {
          const view = new Uint32Array(readbackBuf)
          view[0] =
            returnedTokens[Math.min(stepIndex, returnedTokens.length - 1)] ?? 1
          stepIndex += 1
          return readbackBuf
        },
        async mapAsync() {},
        size,
        unmap: vi.fn(),
      }
      createdBuffers.push(buf)
      return buf
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            dispatchWorkgroups: vi.fn(),
            end: vi.fn(),
            setBindGroup: vi.fn(),
            setPipeline: vi.fn(),
          }
        },
        copyBufferToBuffer: vi.fn(),
        finish: () => ({}),
      }
    },
    createComputePipeline() {
      return {
        getBindGroupLayout: () => ({}),
      }
    },
    createShaderModule: vi.fn(() => ({})),
    destroy: vi.fn(),
    features: new Set<string>(['shader-f16', 'subgroups']),
    limits: {
      maxBufferSize: 256 * 1024 * 1024,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
    },
    queue: {
      submit: vi.fn(() => {
        submitted += 1
      }),
      writeBuffer(_buf: WebGpuBufferLike, _off: number, data: Uint8Array) {
        writes.push(new Uint8Array(data))
      },
    },
  }

  return {
    createdBuffers,
    destroyed,
    device: device as unknown as WebGpuLoadedModel['device'] &
      WebGpuComputeDeviceLike,
    get submitted() {
      return submitted
    },
    writes,
  }
}

describe('GGUF SentencePiece tokenizer', () => {
  it('encodes special tokens, unigram merges, byte fallback, and decodes back cleanly', () => {
    const tokens = [
      '<pad>',
      '<eos>',
      '<bos>',
      '<unk>',
      '<start_of_turn>',
      '<end_of_turn>',
      'user',
      'model',
      '\n',
      'hello',
      '\u2581world',
      'h',
      'e',
      'l',
      'o',
      '<0xF0>',
      '<0x9F>',
      '<0x94>',
      '<0xA5>',
    ]
    const scores = tokens.map(tok => (tok.length > 1 ? -0.5 : -5))
    const header = createSyntheticHeader(tokens, scores)
    const tokenizer = createGgufTokenizer(header)

    expect(tokenizer.vocabSize).toBe(tokens.length)
    expect(tokenizer.bosTokenId).toBe(2)
    expect(tokenizer.eosTokenId).toBe(1)
    expect(tokenizer.stopTokenIds.has(1)).toBe(true)
    expect(tokenizer.stopTokenIds.has(5)).toBe(true)

    const formatted = formatGemmaMessages([
      { content: 'hello world', role: 'user' },
      { content: 'ok', role: 'assistant' },
    ])
    expect(formatted).toContain(
      '<start_of_turn>user\nhello world<end_of_turn>\n',
    )
    expect(formatted).toContain('<start_of_turn>model\nok<end_of_turn>\n')

    const ids = tokenizer.encode('<start_of_turn>hello world🔥<end_of_turn>')
    // BOS + <start_of_turn> + 'hello' + '▁world' + 4 UTF-8 bytes for 🔥 + <end_of_turn>
    expect(ids).toEqual([2, 4, 9, 10, 15, 16, 17, 18, 5])
    expect(tokenizer.decode(ids)).toBe('hello world🔥')
    expect(tokenizer.decodeToken(2)).toBe('')
    expect(tokenizer.decodeToken(9)).toBe('hello')
    expect(tokenizer.encode('', { addBos: false })).toEqual([])

    expect(() =>
      createGgufTokenizer({
        alignment: 32,
        dataOffset: 32,
        metadata: {},
        tensors: [],
        version: 3,
      }),
    ).toThrow('tokenizer.ggml.tokens')
  })

  it('handles missing scores, missing special tokens, unknown byte fallback, and tie-breaking', () => {
    // No scores array, no special tokens, no <0xXX> byte tokens -> exercises defaults & unk fallback
    const minimalHeader: GgufHeader = {
      alignment: 32,
      dataOffset: 32,
      metadata: {
        'tokenizer.ggml.add_bos_token': false,
        'tokenizer.ggml.tokens': [
          '<pad>',
          '<eos>',
          '<bos>',
          '<unk>',
          'a',
          'ab',
        ],
      },
      tensors: [],
      version: 3,
    }
    const minimal = createGgufTokenizer(minimalHeader)
    expect(minimal.bosTokenId).toBe(2)
    expect(minimal.eosTokenId).toBe(1)
    expect(minimal.encode('')).toEqual([])
    expect(minimal.encode('ab🔥z')).toEqual([5, 3, 3, 3, 3, 3])
    expect(minimal.decode([999, 4])).toBe('a')

    // Non-numeric score entry + shorter scores array (exercises scores[id] ?? 0 fallback)
    const mixedScoresHeader: GgufHeader = {
      alignment: 32,
      dataOffset: 32,
      metadata: {
        'tokenizer.ggml.scores': ['bad', -1],
        'tokenizer.ggml.tokens': [
          '<pad>',
          '<eos>',
          '<bos>',
          '<unk>',
          '<|turn>',
          '<turn|>',
          'xy',
        ],
      },
      tensors: [],
      version: 3,
    }
    const mixed = createGgufTokenizer(mixedScoresHeader)
    expect(mixed.stopTokenIds.has(5)).toBe(true)
    expect(mixed.encode('<|turn>xy<turn|>', { addBos: false })).toEqual([
      4, 6, 5,
    ])
  })
})

describe('WebGPU attention/residual/argmax shaders and autoregressive decode loop', () => {
  it('builds attention, residual add, and argmax WGSL shaders', () => {
    expect(buildAttentionShader()).toContain('window_size')
    expect(buildResidualAddShader()).toContain('lhs[i] + rhs[i]')
    expect(buildArgmaxShader()).toContain('best_token[0]')
  })

  it('runs prefill + autoregressive GPU decode with OPFS PLE reads and stops on <end_of_turn>', async () => {
    const tokens = [
      '<pad>',
      '<eos>',
      '<bos>',
      '<unk>',
      '<start_of_turn>',
      '<end_of_turn>',
      'user',
      'model',
      '\n',
      'hi',
      'hello',
      '\u2581world',
    ]
    const header = createSyntheticHeader(
      tokens,
      tokens.map(() => -1),
    )
    // Prompt encodes to 10 tokens (<bos><start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n);
    // 10th prefill step returns 10 ('hello'), then 11 (' world'), then 5 (<end_of_turn>).
    const mock = createComputeMockDevice([
      0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 10, 11, 5,
    ])
    const pleReads: number[] = []

    const loaded: WebGpuLoadedModel = {
      config: {
        architecture: 'gemma4',
        blockCount: 2,
        embeddingLength: 32,
        feedForwardLength: 64,
        headCount: 2,
        headCountKv: 1,
        perLayerEmbeddingLength: 8,
        rmsNormEps: 1e-6,
        ropeTheta: 1_000_000,
        slidingWindow: 512,
        vocabSize: tokens.length,
      },
      destroy: vi.fn(),
      device: mock.device,
      features: { useF16: true, useSubgroups: true },
      header,
      plan: {
        gpuBytes: ggmlTensorByteLength(64, GGML_TYPE.Q4_0),
        opfsBytes: 36,
        slices: [],
      },
      async readPleRow(tokenId) {
        pleReads.push(tokenId)
        return new Uint8Array(18).fill(tokenId & 0xff)
      },
      reader: {} as WebGpuLoadedModel['reader'],
      shaders: {
        argmax: buildArgmaxShader(),
        attention: buildAttentionShader(),
        geglu: '',
        matvecQ4_0: '',
        residualAdd: buildResidualAddShader(),
        rmsNorm: '',
        rope: '',
      },
      uploadedTensors: [],
    }

    const session = createWebGpuSession(loaded, {
      maxSeqLen: 64,
      maxTokens: 16,
    })
    const reply = await session.prompt([{ content: 'hi', role: 'user' }])
    expect(reply).toBe('hello world')
    expect(mock.submitted).toBe(13)
    expect(pleReads).toHaveLength(13)

    // Streaming + abort check
    const controller = new AbortController()
    controller.abort()
    const stream = session.promptStreaming([{ content: 'hi', role: 'user' }], {
      abortSignal: controller.signal,
    })
    await expect(
      (async () => {
        const items: string[] = []
        for await (const chunk of stream) {
          items.push(chunk)
        }
        return items
      })(),
    ).rejects.toThrow('aborted')

    session.destroy?.()
    // Idempotent destroy and post-destroy guard
    session.destroy?.()
    await expect(session.prompt('hi')).rejects.toThrow('destroyed')
  })

  it('supports custom stepToken override and surfaces missing compute API clearly', async () => {
    const tokens = [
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
    ]
    const header = createSyntheticHeader(tokens)
    const bareDevice = {
      createBuffer: ({ size }: { size: number }) => ({
        destroy: vi.fn(),
        size,
      }),
      limits: {
        maxBufferSize: 256 * 1024 * 1024,
        maxStorageBufferBindingSize: 128 * 1024 * 1024,
      },
      queue: { writeBuffer: vi.fn() },
    }
    const loaded: WebGpuLoadedModel = {
      config: {
        architecture: 'gemma4',
        blockCount: 1,
        embeddingLength: 16,
        feedForwardLength: 32,
        headCount: 1,
        headCountKv: 1,
        perLayerEmbeddingLength: 4,
        rmsNormEps: 1e-6,
        ropeTheta: 1_000_000,
        slidingWindow: 512,
        vocabSize: tokens.length,
      },
      destroy: vi.fn(),
      device: bareDevice,
      features: { useF16: false, useSubgroups: false },
      header,
      plan: { gpuBytes: 0, opfsBytes: 0, slices: [] },
      async readPleRow() {
        return new Uint8Array(0)
      },
      reader: {} as WebGpuLoadedModel['reader'],
      shaders: {
        argmax: buildArgmaxShader(),
        attention: '',
        geglu: '',
        matvecQ4_0: '',
        residualAdd: '',
        rmsNorm: '',
        rope: '',
      },
      uploadedTensors: [],
    }

    expect(() => createWebGpuSession(loaded)).toThrow('createCommandEncoder')

    let emits = 0
    const session = createWebGpuSession(loaded, {
      stepToken: async ({ position }) => {
        if (position < 9) {
          return 0
        }
        emits += 1
        return emits === 1 ? 9 : 1
      },
    })
    const chunks: string[] = []
    for await (const chunk of session.promptStreaming([
      { content: 'ok', role: 'user' },
    ])) {
      chunks.push(chunk)
    }
    expect(chunks.join('')).toBe('ok')
    session.destroy?.()

    // Ensure createWebGpuBackend exposes availability cleanly when adapter is present
    const gpu: WebGpuNavigatorLike = {
      async requestAdapter() {
        return {
          limits: bareDevice.limits,
          async requestDevice() {
            return bareDevice
          },
        }
      },
    }
    expect((await createWebGpuBackend({ gpu }).availability()).available).toBe(
      true,
    )

    // GPU step without mapAsync throws clearly; aligned PLE row & empty readback fallback to 0
    const noMapDevice = {
      ...createComputeMockDevice([1]).device,
      createBuffer: ({ size }: { size: number }) => ({
        destroy: vi.fn(),
        size,
      }),
    }
    const noMapSession = createWebGpuSession({
      ...loaded,
      device: noMapDevice,
    })
    await expect(noMapSession.prompt('ok')).rejects.toThrow(
      'does not support mapAsync',
    )
    noMapSession.destroy?.()

    // Aligned 16-byte PLE row + 0-byte readback buffer (falls back to token 0, then stops on maxTokens: 1)
    const emptyReadbackDevice = {
      ...createComputeMockDevice([1]).device,
      createBuffer: ({ size }: { size: number }) => ({
        destroy: vi.fn(),
        getMappedRange: () => new ArrayBuffer(0),
        async mapAsync() {},
        size,
        unmap: vi.fn(),
      }),
    }
    const alignedPleSession = createWebGpuSession(
      {
        ...loaded,
        device: emptyReadbackDevice,
        plan: { gpuBytes: 0, opfsBytes: 16, slices: [] },
        readPleRow: async () => new Uint8Array(16),
      },
      { maxTokens: 1 },
    )
    expect(await alignedPleSession.prompt('ok')).toBe('<pad>')
    alignedPleSession.destroy?.()
  })
})
