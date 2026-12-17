import { describe, expect, it, vi } from 'vitest'

import {
  GGML_TYPE,
  buildArgmaxShader,
  buildAttentionShader,
  buildConv1dSiluShader,
  buildDeltaNetShader,
  buildResidualAddShader,
  buildSwiGluShader,
  createGgufTokenizer,
  createWebGpuBackend,
  createWebGpuSession,
  formatChatMessages,
  ggmlTensorByteLength,
  type GgufHeader,
  type WebGpuBufferLike,
  type WebGpuComputeDeviceLike,
  type WebGpuLoadedModel,
  type WebGpuNavigatorLike,
} from '../../../../src/browser.mts'

function createQwenSyntheticHeader(
  tokens: readonly string[],
  merges: readonly string[] = [],
): GgufHeader {
  return {
    alignment: 32,
    dataOffset: 64,
    metadata: {
      'general.architecture': 'qwen35',
      'tokenizer.ggml.eos_token_id': tokens.indexOf('<|im_end|>'),
      'tokenizer.ggml.merges': [...merges],
      'tokenizer.ggml.model': 'gpt2',
      'tokenizer.ggml.tokens': [...tokens],
    },
    tensors: [],
    version: 3,
  }
}

function createSpieceSyntheticHeader(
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

describe('GGUF tokenizer (Qwen3.5 GPT-2 BPE and SentencePiece)', () => {
  it('encodes Qwen3.5 ChatML special tokens, BPE merges, and decodes UTF-8 cleanly', () => {
    const tokens = [
      '<|endoftext|>',
      '<|im_start|>',
      '<|im_end|>',
      '<think>',
      '</think>',
      'h',
      'i',
      'hi',
      '\u0120',
      'w',
      'o',
      '\u0120w',
      '\u0120wo',
      '\u010a',
      'u',
      's',
      'e',
      'r',
      'a',
      't',
      'n',
    ]
    const merges = ['h i', '\u0120 w', '\u0120w o']
    const header = createQwenSyntheticHeader(tokens, merges)
    const tokenizer = createGgufTokenizer(header)

    expect(tokenizer.modelType).toBe('gpt2')
    expect(tokenizer.addBos).toBe(false)
    expect(tokenizer.eosTokenId).toBe(2)
    expect(tokenizer.endThinkTokenId).toBe(4)
    expect(tokenizer.stopTokenIds.has(0)).toBe(true)
    expect(tokenizer.stopTokenIds.has(2)).toBe(true)

    const formatted = formatChatMessages([{ content: 'hi', role: 'user' }])
    expect(formatted).toBe(
      '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n',
    )
    const noThink = formatChatMessages([{ content: 'hi', role: 'user' }], {
      enableThinking: false,
    })
    expect(noThink).toContain('<think>\n\n</think>\n\n')

    const ids = tokenizer.encode('<|im_start|>hi wo<|im_end|>')
    expect(ids).toEqual([1, 7, 12, 2])
    expect(tokenizer.decode(ids)).toBe('hi wo')
    expect(tokenizer.decodeToken(1)).toBe('')
    expect(tokenizer.decodeToken(7)).toBe('hi')
    expect(tokenizer.encode('')).toEqual([])

    // Non-byte-mapped Unicode token piece exercises the UTF-8 fallback in GPT-2 decode.
    const unicodeTokenizer = createGgufTokenizer(
      createQwenSyntheticHeader(['<|im_end|>', 'h', '🔥']),
    )
    expect(unicodeTokenizer.decodeToken(2)).toBe('🔥')
    // No special tokens in vocab exercises splitBySpecialTokens non-empty fast path.
    const plainGpt2 = createGgufTokenizer({
      alignment: 32,
      dataOffset: 64,
      metadata: {
        'tokenizer.ggml.model': 'gpt2',
        'tokenizer.ggml.tokens': ['h', 'i'],
      },
      tensors: [],
      version: 3,
    })
    expect(plainGpt2.encode('hi')).toEqual([0, 1])
  })

  it('encodes SentencePiece special tokens, unigram merges, byte fallback, and decodes cleanly', () => {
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
    const header = createSpieceSyntheticHeader(tokens, scores)
    const tokenizer = createGgufTokenizer(header)

    expect(tokenizer.modelType).toBe('spiece')
    expect(tokenizer.vocabSize).toBe(tokens.length)
    expect(tokenizer.bosTokenId).toBe(2)
    expect(tokenizer.eosTokenId).toBe(1)
    expect(tokenizer.stopTokenIds.has(1)).toBe(true)
    expect(tokenizer.stopTokenIds.has(5)).toBe(true)

    const ids = tokenizer.encode('<start_of_turn>hello world🔥<end_of_turn>')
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
    expect(minimal.encode('ab🔥z')).toEqual([5, 0, 0, 0, 0, 0])
    expect(minimal.decode([999, 4])).toBe('a')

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

describe('WebGPU Qwen3.5 shaders and autoregressive decode loop', () => {
  it('builds attention, DeltaNet, conv1d, SwiGLU, residual add, and argmax WGSL shaders', () => {
    const attention = buildAttentionShader()
    expect(attention).toContain('use_gate')
    // Cooperative shared-memory GQA: uniform workgroup-level early return + 64-lane shared_dot reduction + online softmax across 512-dim tiles (0 redundant q·k recomputes for head_dim <= 512).
    expect(attention).toContain('@workgroup_size(64)')
    expect(attention).toContain('var<workgroup> shared_dot: array<f32, 64>;')
    expect(attention).toContain('if (head >= params.num_heads) { return; }')
    expect(attention).not.toContain('lid.x >= params.head_dim')
    expect(attention).toContain('workgroupBarrier()')
    expect(attention).toContain(
      'let rescale = select(exp(min(max_score - new_max, 0.0)), 0.0, is_first);',
    )
    // Verify the 512-dim tiled 64-lane x 8-slot traversal visits every dimension 0..head_dim-1 exactly once across all head_dim values (including <64 and >512).
    for (const headDim of [16, 64, 80, 256, 512, 1024]) {
      const visits = Array.from({ length: headDim }, () => 0)
      for (let dBlock = 0; dBlock < headDim; dBlock += 512) {
        for (let lid = 0; lid < 64; lid++) {
          for (let s = 0; s < 8; s++) {
            const d = dBlock + s * 64 + lid
            if (d < headDim) {
              visits[d] = (visits[d] ?? 0) + 1
            }
          }
        }
      }
      expect(visits.every(count => count === 1)).toBe(true)
    }
    expect(buildDeltaNetShader()).toContain('state_mat')
    expect(buildConv1dSiluShader()).toContain('conv_state')
    expect(buildSwiGluShader()).toContain('exp(-x)')
    expect(buildResidualAddShader()).toContain('lhs[i] + rhs[i]')
    expect(buildArgmaxShader()).toContain('best_token[0]')
  })

  it('runs Qwen3.5 prefill + bounded thinking + GPU decode and stops on <|im_end|>', async () => {
    const tokens = [
      '<|endoftext|>',
      '<|im_start|>',
      '<|im_end|>',
      '<think>',
      '</think>',
      'user',
      'assistant',
      '\u010a',
      'hi',
      'thought',
      'hello',
      '\u0120world',
    ]
    const header = createQwenSyntheticHeader(tokens)
    const promptIds = createGgufTokenizer(header).encode(
      formatChatMessages([{ content: 'hi', role: 'user' }], {
        enableThinking: true,
      }),
    )
    // Prefill emits dummy 0s until the final prompt position returns 9 ('thought'),
    // then 2nd thinking token 9 hits reasoningBudget=2 -> session injects </think> (4)
    // -> next steps emit 'hello' (10), ' world' (11), and stop on <|im_end|> (2).
    const mock = createComputeMockDevice([
      ...Array.from({ length: promptIds.length - 1 }, () => 0),
      9,
      9,
      10,
      11,
      2,
    ])

    const loaded: WebGpuLoadedModel = {
      config: {
        architecture: 'qwen35',
        blockCount: 4,
        embeddingLength: 32,
        feedForwardLength: 64,
        fullAttentionInterval: 4,
        headCount: 2,
        headCountKv: 1,
        headDim: 16,
        perLayerEmbeddingLength: 0,
        rmsNormEps: 1e-6,
        ropeDimCount: 8,
        ropeTheta: 10_000_000,
        slidingWindow: 0,
        ssmConvKernel: 4,
        ssmGroupCount: 2,
        ssmInnerSize: 32,
        ssmStateSize: 16,
        ssmTimeStepRank: 4,
        vocabSize: tokens.length,
      },
      destroy: vi.fn(),
      device: mock.device,
      features: { useF16: true, useSubgroups: true },
      header,
      plan: {
        gpuBytes: ggmlTensorByteLength(256, GGML_TYPE.Q6_K),
        opfsBytes: 0,
        slices: [],
      },
      async readPleRow() {
        return new Uint8Array(0)
      },
      reader: {} as WebGpuLoadedModel['reader'],
      shaders: {
        argmax: buildArgmaxShader(),
        attention: buildAttentionShader(),
        conv1dSilu: buildConv1dSiluShader(),
        deltaNet: buildDeltaNetShader(),
        matvecQ6_K: '',
        matvecQ8_0: '',
        residualAdd: buildResidualAddShader(),
        rmsNorm: '',
        rope: '',
        swiglu: buildSwiGluShader(),
      },
      uploadedTensors: [],
    }

    const session = createWebGpuSession(loaded, {
      maxSeqLen: 64,
      maxTokens: 16,
      reasoningBudget: 2,
    })
    const reply = await session.prompt([{ content: 'hi', role: 'user' }])
    expect(reply).toBe('hello world')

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
    session.destroy?.()
    await expect(session.prompt('hi')).rejects.toThrow('destroyed')
  })

  it('supports custom stepToken override and surfaces missing compute API clearly', async () => {
    const tokens = [
      '<|endoftext|>',
      '<|im_start|>',
      '<|im_end|>',
      '<think>',
      '</think>',
      'user',
      'assistant',
      '\u010a',
      'ok',
    ]
    const header = createQwenSyntheticHeader(tokens)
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
        architecture: 'qwen35',
        blockCount: 1,
        embeddingLength: 16,
        feedForwardLength: 32,
        fullAttentionInterval: 4,
        headCount: 1,
        headCountKv: 1,
        headDim: 16,
        perLayerEmbeddingLength: 0,
        rmsNormEps: 1e-6,
        ropeDimCount: 8,
        ropeTheta: 10_000_000,
        slidingWindow: 0,
        ssmConvKernel: 4,
        ssmGroupCount: 1,
        ssmInnerSize: 16,
        ssmStateSize: 16,
        ssmTimeStepRank: 1,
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
        residualAdd: '',
        rmsNorm: '',
        rope: '',
      },
      uploadedTensors: [],
    }

    expect(() => createWebGpuSession(loaded)).toThrow('createCommandEncoder')

    const noThinkPromptLen = createGgufTokenizer(header).encode(
      formatChatMessages([{ content: 'ok', role: 'user' }], {
        enableThinking: false,
      }),
    ).length
    let emits = 0
    const session = createWebGpuSession(loaded, {
      reasoningBudget: 0,
      stepToken: async ({ position }) => {
        if (position < noThinkPromptLen - 1) {
          return 0
        }
        emits += 1
        return emits === 1 ? 8 : 2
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

    const noMapDevice = {
      ...createComputeMockDevice([2]).device,
      createBuffer: ({ size }: { size: number }) => ({
        destroy: vi.fn(),
        size,
      }),
    }
    const noMapSession = createWebGpuSession(
      { ...loaded, device: noMapDevice },
      { reasoningBudget: 0 },
    )
    await expect(noMapSession.prompt('ok')).rejects.toThrow(
      'does not support mapAsync',
    )
    noMapSession.destroy?.()
  })

  it('uploads aligned/unaligned OPFS PLE rows, handles natural </think>, and defaults empty readback to token 0', async () => {
    const tokens = [
      '<|endoftext|>',
      '<|im_start|>',
      '<|im_end|>',
      '<think>',
      '</think>',
      'user',
      'assistant',
      '\u010a',
      'hi',
      'yes',
    ]
    const header = createQwenSyntheticHeader(tokens)
    const promptIds = createGgufTokenizer(header).encode(
      formatChatMessages([{ content: 'hi', role: 'user' }], {
        enableThinking: true,
      }),
    )
    // Emit natural </think> (4) on first decode step, then non-stop empty token <think> (3),
    // then 'yes' (9), then <|im_end|> (2).
    const mock = createComputeMockDevice([
      ...Array.from({ length: promptIds.length - 1 }, () => 0),
      4,
      3,
      9,
      2,
    ])
    let pleCall = 0
    const pleRows = [
      new Uint8Array([1, 2, 3, 4]), // 4-byte aligned PLE upload
      new Uint8Array([5, 6, 7]), // 3-byte unaligned PLE upload -> padded to 4 bytes
      new Uint8Array(0), // empty PLE row -> skipped upload
    ]
    const loaded: WebGpuLoadedModel = {
      config: {
        architecture: 'qwen35',
        blockCount: 1,
        embeddingLength: 16,
        feedForwardLength: 32,
        fullAttentionInterval: 4,
        headCount: 1,
        headCountKv: 1,
        headDim: 16,
        perLayerEmbeddingLength: 4,
        rmsNormEps: 1e-6,
        ropeDimCount: 8,
        ropeTheta: 10_000_000,
        slidingWindow: 0,
        ssmConvKernel: 4,
        ssmGroupCount: 1,
        ssmInnerSize: 16,
        ssmStateSize: 16,
        ssmTimeStepRank: 1,
        vocabSize: tokens.length,
      },
      destroy: vi.fn(),
      device: mock.device,
      features: { useF16: true, useSubgroups: true },
      header,
      plan: { gpuBytes: 64, opfsBytes: 16, slices: [] },
      async readPleRow() {
        const row = pleRows[pleCall % pleRows.length]!
        pleCall += 1
        return row
      },
      reader: {} as WebGpuLoadedModel['reader'],
      shaders: {
        argmax: buildArgmaxShader(),
        attention: '',
        residualAdd: '',
        rmsNorm: '',
        rope: '',
      },
      uploadedTensors: [],
    }

    const session = createWebGpuSession(loaded, {
      maxSeqLen: 64,
      maxTokens: 8,
      reasoningBudget: 4,
    })
    expect(await session.prompt([{ content: 'hi', role: 'user' }])).toBe('yes')
    // Verify the unaligned 3-byte PLE row was zero-padded to 4 bytes before writeBuffer.
    expect(
      mock.writes.some(
        w =>
          w.byteLength === 4 &&
          w[0] === 5 &&
          w[1] === 6 &&
          w[2] === 7 &&
          w[3] === 0,
      ),
    ).toBe(true)
    session.destroy?.()

    // Empty mapped range falls back to token 0 (<|endoftext|> stop token).
    const emptyReadbackDevice = {
      ...createComputeMockDevice([2]).device,
      createBuffer: ({ size }: { size: number }) => ({
        destroy: vi.fn(),
        getMappedRange: () => new ArrayBuffer(0),
        async mapAsync() {},
        size,
        unmap: vi.fn(),
      }),
    }
    const emptySession = createWebGpuSession(
      {
        ...loaded,
        device: emptyReadbackDevice,
        plan: { gpuBytes: 64, opfsBytes: 0, slices: [] },
      },
      { reasoningBudget: 0 },
    )
    expect(await emptySession.prompt('hi')).toBe('')
    emptySession.destroy?.()
  })
})
