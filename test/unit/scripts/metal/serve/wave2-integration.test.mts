import { EventEmitter } from 'node:events'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { PassThrough } from 'node:stream'
import { afterEach, describe, expect, it } from 'vitest'

import {
  buildKvmFeatureArgs,
  readPhaseCyclesFromShm,
  SAMPLER_DIFF_TRIE_MAX_BYTES,
  SAMPLER_DIFF_TRIE_OFFSET,
  SAMPLER_PHASE_CYCLES_OFFSET,
  writeDiffTrieToShm,
} from '../../../../../scripts/boot/metal/guest.mts'
import { MetalAdapter } from '../../../../../scripts/boot/metal/serve/adapter.mts'
import type {
  GenerateOptions,
  MetalAdapterOptions,
} from '../../../../../scripts/boot/metal/serve/adapter.mts'
import {
  DIFF_TRIE_MAGIC,
  extractDiffTrieCandidates,
  lookupDiffTrie,
  packDiffTrieBuffer,
} from '../../../../../scripts/boot/metal/serve/diff-trie.mts'
import { createHttpRequestHandler } from '../../../../../scripts/boot/metal/serve/http-server.mts'
import type { HttpAdapter } from '../../../../../scripts/boot/metal/serve/http-server.mts'
import {
  parseProofHeader,
  PROOF_OF_INFERENCE_HEADER_NAME,
  verifyInferenceReceipt,
  verifyProofHeader,
} from '../../../../../scripts/boot/metal/serve/proof-of-inference.mts'
import { renderRooflineStepSummary } from '../../../../../scripts/boot/metal/serve/roofline-report.mts'
import type { RooflineCallRecord } from '../../../../../scripts/boot/metal/serve/roofline-report.mts'

const SAMPLE_ELF_SHA =
  '1111111111111111111111111111111111111111111111111111111111111111'
const SAMPLE_MODEL_SHA =
  '2222222222222222222222222222222222222222222222222222222222222222'
const SAMPLE_MTP_SHA =
  '3333333333333333333333333333333333333333333333333333333333333333'

interface MockHttpResult {
  readonly status: number
  readonly headers: Record<string, string | number | readonly string[]>
  readonly body: string
}

async function invokeHandler(
  handler: (req: IncomingMessage, res: ServerResponse) => Promise<void>,
  method: string,
  url: string,
  body?: unknown,
): Promise<MockHttpResult> {
  const reqStream = new PassThrough()
  const req = Object.assign(reqStream, {
    method,
    url,
    httpVersion: '1.1',
    headers: {} as Record<string, string>,
    socket: { destroyed: false },
  })
  if (body !== undefined) {
    const raw = Buffer.from(JSON.stringify(body), 'utf8')
    req.headers['content-type'] = 'application/json'
    req.headers['content-length'] = String(raw.byteLength)
    reqStream.end(raw)
  } else {
    reqStream.end()
  }

  let statusCode = 200
  const headers: Record<string, string | number | readonly string[]> = {}
  const chunks: Buffer[] = []
  let ended = false
  const emitter = new EventEmitter()

  const res = Object.assign(emitter, {
    destroyed: false,
    writableEnded: false,
    headersSent: false,
    socket: {
      setNoDelay: () => {},
    },
    writeHead(
      status: number,
      hdrs?: Record<string, string | number | readonly string[]>,
    ) {
      statusCode = status
      res.headersSent = true
      if (hdrs !== undefined) {
        for (const [k, v] of Object.entries(hdrs)) {
          headers[k.toLowerCase()] = v
        }
      }
      return res
    },
    flushHeaders() {
      res.headersSent = true
    },
    write(chunk: string | Buffer) {
      chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, 'utf8'))
      return true
    },
    end(chunk?: string | Buffer) {
      if (chunk !== undefined) {
        chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, 'utf8'))
      }
      ended = true
      res.writableEnded = true
      emitter.emit('close')
      return res
    },
  })

  await handler(
    req as unknown as IncomingMessage,
    res as unknown as ServerResponse,
  )
  if (!ended) {
    res.end()
  }
  return {
    status: statusCode,
    headers,
    body: Buffer.concat(chunks).toString('utf8'),
  }
}

class DeterministicTestAdapter extends MetalAdapter {
  readonly generatedTokens: readonly number[]
  readonly renderedPrompt: string
  readonly decodedOutput: string

  constructor(
    options: Partial<MetalAdapterOptions> & {
      readonly renderedPrompt?: string
      readonly decodedOutput?: string
      readonly generatedTokens?: readonly number[]
    } = {},
  ) {
    const renderedPrompt = options.renderedPrompt ?? '<|user|>Review PR #99'
    const decodedOutput =
      options.decodedOutput ?? '{"verdict":"approve","summary":"0-ULP clean"}'
    const generatedTokens = options.generatedTokens ?? [101, 202, 303, 248_044]
    super({
      guestDir: 'unused',
      elfSha256: SAMPLE_ELF_SHA,
      modelSha256: SAMPLE_MODEL_SHA,
      mtpSha256: SAMPLE_MTP_SHA,
      tokenizer: (op, payload) => {
        if (op === 'apply-template') {
          return { prompt: renderedPrompt, tokens: [10, 20, 30, 40] }
        }
        if (op === 'detokenize') {
          return { content: decodedOutput }
        }
        if (op === 'tokenize') {
          const content =
            typeof payload['content'] === 'string' ? payload['content'] : ''
          const tokens = Array.from(content).map(
            (ch, idx) => 1000 + ((ch.charCodeAt(0) + idx) % 500),
          )
          return { tokens }
        }
        return {}
      },
      ...options,
    })
    this.renderedPrompt = renderedPrompt
    this.decodedOutput = decodedOutput
    this.generatedTokens = generatedTokens
  }

  override async generate(
    _tokens: readonly number[],
    _count: number,
    options: GenerateOptions = {},
  ): Promise<number[]> {
    const out: number[] = []
    for (const tok of this.generatedTokens) {
      out.push(tok)
      if (options.onToken !== undefined && (await options.onToken(out))) {
        break
      }
    }
    return out
  }
}

function numOrUndef(
  rec: Record<string, unknown>,
  key: string,
): number | undefined {
  const value = rec[key]
  return typeof value === 'number' ? value : undefined
}

function parseMetalGenerationLogLines(logText: string): {
  readonly calls: RooflineCallRecord[]
  readonly isa: string | undefined
} {
  const calls: RooflineCallRecord[] = []
  let isa: string | undefined
  for (const line of logText.split(/\r?\n/)) {
    if (!line.startsWith('metal-generation ')) {
      continue
    }
    const rec = JSON.parse(line.slice('metal-generation '.length)) as Record<
      string,
      unknown
    >
    if (typeof rec['isa'] === 'string' && rec['isa'].length > 0) {
      isa = rec['isa']
    }
    const totalMs = numOrUndef(rec, 'total_ms') ?? 0
    const prefixWait = numOrUndef(rec, 'prefix_wait_ms') ?? 0
    const warmWait = numOrUndef(rec, 'warm_wait_ms') ?? 0
    calls.push({
      inputTokens: numOrUndef(rec, 'input_tokens'),
      reusedPrefixTokens: numOrUndef(rec, 'reused_prefix_tokens'),
      outputTokens: numOrUndef(rec, 'output_tokens') ?? 0,
      totalMs,
      decodeTokS: numOrUndef(rec, 'decode_tok_s'),
      specEvents: numOrUndef(rec, 'spec_events'),
      specAcceptedDrafts: numOrUndef(rec, 'spec_accepted_drafts'),
      specAcceptAvg: numOrUndef(rec, 'spec_accept_avg'),
      draftAccepted: numOrUndef(rec, 'draft_accepted'),
      draftDrafted: numOrUndef(rec, 'draft_drafted'),
      draftHitPct: numOrUndef(rec, 'draft_hit_pct'),
      estDramGbS: numOrUndef(rec, 'est_dram_gb_s'),
      activeMs: Math.max(1, totalMs - prefixWait - warmWait),
    })
  }
  return { calls, isa }
}

const cleanupAdapters: MetalAdapter[] = []

function registerAdapter<T extends MetalAdapter>(adapter: T): T {
  cleanupAdapters.push(adapter)
  return adapter
}

afterEach(async () => {
  while (cleanupAdapters.length > 0) {
    await cleanupAdapters.pop()!.close()
  }
})

describe('Wave 2B guest.mts KVM feature flags & SHM helpers', () => {
  it('buildKvmFeatureArgs returns empty by default and emits configured CoW snapshot & tile4 flags', () => {
    expect(buildKvmFeatureArgs({ env: {} })).toEqual([])
    expect(
      buildKvmFeatureArgs({
        env: { AIAH_METAL_REPACK_TILE4: '0' },
      }),
    ).toEqual([])

    expect(
      buildKvmFeatureArgs({
        snapshotCowPath: '/tmp/aiah.cow',
        snapshotSavePath: '/tmp/aiah.save',
        repackTile4: true,
        env: {},
      }),
    ).toEqual([
      '--snapshot-cow',
      '/tmp/aiah.cow',
      '--snapshot-save',
      '/tmp/aiah.save',
      '--repack-tile4',
    ])

    expect(
      buildKvmFeatureArgs({
        env: {
          AIAH_METAL_SNAPSHOT_COW: ' /dev/shm/base.snap ',
          AIAH_METAL_SNAPSHOT_SAVE: '/dev/shm/out.snap',
          AIAH_METAL_REPACK_TILE4: '1',
        },
      }),
    ).toEqual([
      '--snapshot-cow',
      '/dev/shm/base.snap',
      '--snapshot-save',
      '/dev/shm/out.snap',
      '--repack-tile4',
    ])

    // Explicit repackTile4: false overrides env AIAH_METAL_REPACK_TILE4=1.
    expect(
      buildKvmFeatureArgs({
        repackTile4: false,
        env: { AIAH_METAL_REPACK_TILE4: '1' },
      }),
    ).toEqual([])
  })

  it('round-trips Diff-Trie SHM writes at offset 131_072 and phase cycles at offset 128', () => {
    expect(SAMPLER_PHASE_CYCLES_OFFSET).toBe(128)
    expect(SAMPLER_DIFF_TRIE_OFFSET).toBe(131_072)
    expect(SAMPLER_DIFF_TRIE_MAX_BYTES).toBe(32_768)

    const syncOffset = 4096
    const shm = new Uint8Array(
      syncOffset + SAMPLER_DIFF_TRIE_OFFSET + SAMPLER_DIFF_TRIE_MAX_BYTES,
    )

    // 1. Pack & write Diff-Trie into SHM at syncOffset + 131_072.
    const packed = packDiffTrieBuffer([
      [100, 200, 300, 400, 500],
      [700, 800, 900, 901],
    ])
    writeDiffTrieToShm(shm, syncOffset, packed)

    const trieSlice = shm.subarray(
      syncOffset + SAMPLER_DIFF_TRIE_OFFSET,
      syncOffset + SAMPLER_DIFF_TRIE_OFFSET + packed.byteLength,
    )
    const trieView = new DataView(
      trieSlice.buffer,
      trieSlice.byteOffset,
      trieSlice.byteLength,
    )
    expect(trieView.getUint32(0, true)).toBe(DIFF_TRIE_MAGIC)
    expect(lookupDiffTrie(trieSlice, 100, 200)).toEqual([300, 400, 500])
    expect(lookupDiffTrie(trieSlice, 700, 800)).toEqual([900, 901])

    // Empty write zeroes the magic header cleanly.
    writeDiffTrieToShm(shm, syncOffset, new Uint8Array(0))
    expect(trieView.getUint32(0, true)).toBe(0)
    expect(lookupDiffTrie(trieSlice, 100, 200)).toEqual([])

    // Bounds checks throw RangeError.
    expect(() =>
      writeDiffTrieToShm(
        shm,
        syncOffset,
        new Uint8Array(SAMPLER_DIFF_TRIE_MAX_BYTES + 1),
      ),
    ).toThrow(RangeError)
    expect(() => writeDiffTrieToShm(new Uint8Array(1024), 0, packed)).toThrow(
      RangeError,
    )

    // 2. Write 8 x uint64_t LE counters at syncOffset + 128 and read back.
    const cycleBase = syncOffset + SAMPLER_PHASE_CYCLES_OFFSET
    const cycleView = new DataView(shm.buffer, shm.byteOffset + cycleBase, 64)
    cycleView.setBigUint64(0, 125_000_000n, true) // prefillCycles
    cycleView.setBigUint64(8, 450_000_000n, true) // specVerifyCycles
    cycleView.setBigUint64(16, 85_000_000n, true) // mtpDraftCycles
    cycleView.setBigUint64(24, 140_000_000n, true) // lmHeadCycles
    cycleView.setBigUint64(32, 15_000_000n, true) // samplerWaitCycles
    cycleView.setBigUint64(40, 42n, true) // diffTrieHits
    cycleView.setBigUint64(48, 64n, true) // diffTrieDrafted
    cycleView.setBigUint64(56, 7n, true) // reserved

    const reading = readPhaseCyclesFromShm(shm, syncOffset)
    expect(reading.prefill).toBe(125_000_000)
    expect(reading.specVerify).toBe(450_000_000)
    expect(reading.mtpDraft).toBe(85_000_000)
    expect(reading.lmHead).toBe(140_000_000)
    expect(reading.sampler).toBe(15_000_000)
    expect(reading.diffTrieHits).toBe(42)
    expect(reading.diffTrieDrafted).toBe(64)
    expect(reading.reserved).toBe(7)
    expect(reading.phaseCycles).toEqual({
      prefill: 125_000_000,
      specVerify: 450_000_000,
      mtpDraft: 85_000_000,
      lmHead: 140_000_000,
      sampler: 15_000_000,
    })

    expect(() => readPhaseCyclesFromShm(new Uint8Array(64), 0)).toThrow(
      RangeError,
    )
  })
})

describe('Wave 2B Proof-of-Inference HTTP header & /metrics/roofline', () => {
  it('attaches verifiable X-Aiah-Proof header on JSON and SSE completions through createHttpRequestHandler', async () => {
    const adapter = registerAdapter(new DeterministicTestAdapter())
    const handler = createHttpRequestHandler(
      adapter as unknown as HttpAdapter,
      {
        log: () => {},
      },
    )

    // 1. Buffered JSON completion returns X-Aiah-Proof HTTP header.
    const jsonRes = await invokeHandler(
      handler,
      'POST',
      '/v1/chat/completions',
      {
        messages: [{ role: 'user', content: 'Review PR #99' }],
        stream: false,
      },
    )
    expect(jsonRes.status).toBe(200)
    const rawHeader =
      jsonRes.headers[PROOF_OF_INFERENCE_HEADER_NAME.toLowerCase()]
    expect(typeof rawHeader).toBe('string')

    const parsedHeader = parseProofHeader(rawHeader as string)
    expect(parsedHeader).not.toBeNull()
    expect(parsedHeader?.zeroUlp).toBe(true)
    expect(parsedHeader?.modelPrefix).toBe(SAMPLE_MODEL_SHA.slice(0, 12))
    expect(parsedHeader?.elfPrefix).toBe(SAMPLE_ELF_SHA.slice(0, 12))
    expect(parsedHeader?.mtpPrefix).toBe(SAMPLE_MTP_SHA.slice(0, 12))

    const receipt = adapter.lastProof
    expect(receipt).not.toBeNull()
    expect(verifyProofHeader(rawHeader as string, receipt!)).toBe(true)
    expect(
      verifyInferenceReceipt(receipt!, {
        elfSha256: SAMPLE_ELF_SHA,
        modelSha256: SAMPLE_MODEL_SHA,
        mtpSha256: SAMPLE_MTP_SHA,
        isa: 'unknown',
        prompt: adapter.renderedPrompt,
        output: adapter.decodedOutput,
        outputTokens: adapter.generatedTokens,
        zeroUlp: true,
      }),
    ).toBe(true)

    // 2. Streaming SSE completion emits x_aiah_proof on final finish chunk cleanly.
    const sseRes = await invokeHandler(
      handler,
      'POST',
      '/v1/chat/completions',
      {
        messages: [{ role: 'user', content: 'Review PR #99' }],
        stream: true,
      },
    )
    expect(sseRes.status).toBe(200)
    expect(sseRes.headers['content-type']).toBe('text/event-stream')
    expect(sseRes.body.endsWith('data: [DONE]\n\n')).toBe(true)
    const sseFrames = sseRes.body
      .split('\n\n')
      .filter(line => line.startsWith('data: {'))
      .map(line => JSON.parse(line.slice(6)) as Record<string, unknown>)
    const finishFrame = sseFrames[sseFrames.length - 1]!
    expect(typeof finishFrame['x_aiah_proof']).toBe('string')
    expect(
      verifyProofHeader(
        finishFrame['x_aiah_proof'] as string,
        adapter.lastProof!,
      ),
    ).toBe(true)

    // 3. GET /metrics/roofline returns valid Roofline X-Ray Markdown + ?format=json returns JSON records.
    const mdRes = await invokeHandler(handler, 'GET', '/metrics/roofline')
    expect(mdRes.status).toBe(200)
    expect(mdRes.headers['content-type']).toBe('text/markdown; charset=utf-8')
    expect(mdRes.body).toContain('## Aiah Metal Roofline X-Ray')
    expect(mdRes.body).toContain('**Proof-of-Inference:** `0-ULP`')
    expect(mdRes.body).toContain('| **Total** |')

    const jsonMetrics = await invokeHandler(
      handler,
      'GET',
      '/metrics/roofline?format=json',
    )
    expect(jsonMetrics.status).toBe(200)
    expect(jsonMetrics.headers['content-type']).toBe('application/json')
    const parsedMetrics = JSON.parse(jsonMetrics.body) as {
      status: string
      count: number
      records: RooflineCallRecord[]
    }
    expect(parsedMetrics.status).toBe('ok')
    expect(parsedMetrics.count).toBe(2)
    expect(parsedMetrics.records).toHaveLength(2)
    expect(parsedMetrics.records[0]!.proofReceiptSha256).toBe(
      receipt!.receiptSha256,
    )
  })

  it('prepareDiffTrieForPrompt builds <= 32 KiB packed trie for diff prompts and no-ops for short prompts', async () => {
    const adapter = registerAdapter(new DeterministicTestAdapter())

    // Empty / short / non-code prompts gracefully no-op.
    expect(await adapter.prepareDiffTrieForPrompt('')).toBeNull()
    expect(await adapter.prepareDiffTrieForPrompt('Hello world!')).toBeNull()

    const diffPrompt = [
      'diff --git a/scripts/boot/metal/serve/adapter.mts b/scripts/boot/metal/serve/adapter.mts',
      '--- a/scripts/boot/metal/serve/adapter.mts',
      '+++ b/scripts/boot/metal/serve/adapter.mts',
      '@@ -10,3 +10,5 @@',
      '+export function prepareDiffTrieForPrompt(promptText: string): void {',
    ].join('\n')

    expect(extractDiffTrieCandidates(diffPrompt).length).toBeGreaterThan(0)
    const packed = await adapter.prepareDiffTrieForPrompt(diffPrompt)
    expect(packed).not.toBeNull()
    expect(packed!.byteLength).toBeGreaterThan(16)
    expect(packed!.byteLength).toBeLessThanOrEqual(SAMPLER_DIFF_TRIE_MAX_BYTES)

    // Respects AIAH_METAL_DISABLE_DIFF_TRIE=1 opt-out.
    const disabledAdapter = registerAdapter(
      new DeterministicTestAdapter({
        env: { AIAH_METAL_DISABLE_DIFF_TRIE: '1' },
      }),
    )
    expect(
      await disabledAdapter.prepareDiffTrieForPrompt(diffPrompt),
    ).toBeNull()
  })

  it('parses real metal-generation log lines into renderRooflineStepSummary Markdown output', () => {
    const sampleLog = [
      'metal-ready http://127.0.0.1:8403',
      'metal-http: "GET /health HTTP/1.1" 200 -',
      'metal-generation {"input_tokens":1024,"output_tokens":128,"reused_prefix_tokens":896,"total_ms":1600,"decode_tok_s":80,"spec_events":32,"spec_accepted_drafts":96,"spec_accept_avg":4,"draft_accepted":96,"draft_drafted":128,"draft_hit_pct":75,"est_dram_gb_s":35,"warm_wait_ms":10,"prefix_wait_ms":5,"isa":"avx512-vnni","error":"none"}',
      'metal-generation {"input_tokens":512,"output_tokens":64,"reused_prefix_tokens":512,"total_ms":800,"decode_tok_s":80,"spec_events":16,"spec_accepted_drafts":48,"spec_accept_avg":4,"draft_accepted":48,"draft_drafted":64,"draft_hit_pct":75,"est_dram_gb_s":40,"warm_wait_ms":0,"prefix_wait_ms":0,"isa":"avx512-vnni","error":"none"}',
    ].join('\n')

    const { calls, isa } = parseMetalGenerationLogLines(sampleLog)
    expect(calls).toHaveLength(2)
    expect(isa).toBe('avx512-vnni')

    const md = renderRooflineStepSummary(calls, {
      title: 'Aiah Metal Roofline X-Ray (Publish)',
      isa,
    })
    expect(md).toContain('## Aiah Metal Roofline X-Ray (Publish)')
    expect(md).toContain('**ISA:** `avx512-vnni`')
    expect(md).toContain(
      '| 2 | 2400.0 ms | 80.0 tok/s | 40.0 GB/s (80.0%) | 4.00 tok/step |',
    )
    expect(md).toContain(
      '| 1 | 1024/896 | 128 | 1600.0 | 80.0 | 4.00 | 75.0% | 35.0 |',
    )
    expect(md).toContain(
      '| 2 | 512/512 | 64 | 800.0 | 80.0 | 4.00 | 75.0% | 40.0 |',
    )
    expect(md).toContain(
      '| **Total** | 1536/1408 | **192** | **2400.0** | **80.0** | **4.00** | **75.0%** |',
    )
  })
})
