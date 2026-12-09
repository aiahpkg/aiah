import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import {
  closeSync,
  ftruncateSync,
  mkdtempSync,
  openSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough, Writable } from 'node:stream'
import { afterEach, describe, expect, it } from 'vitest'

import {
  buildKvmFeatureArgs,
  decodeMultiReqPacket,
  encodeMultiReqPacket,
  MULTIREQ_OP_COMMIT_SPEC,
  MULTIREQ_OP_RESET_SLOT,
  MULTIREQ_OP_RUN_LOCKSTEP,
  MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
  MULTIREQ_PERSISTENT_SENTINEL,
  MULTIREQ_STATUS_DONE,
  MULTIREQ_STATUS_ERROR,
  MULTIREQ_STATUS_PENDING,
  readMultiReqPacketFromShm,
  readPhaseCyclesFromShm,
  SAMPLER_DIFF_TRIE_MAX_BYTES,
  SAMPLER_DIFF_TRIE_OFFSET,
  SAMPLER_MULTIREQ_OFFSET,
  SAMPLER_MULTIREQ_PACKET_BYTES,
  SAMPLER_PHASE_CYCLES_OFFSET,
  writeDiffTrieToShm,
  writeMultiReqPacketToShm,
} from '../../../../../scripts/boot/metal/guest.mts'
import { MetalAdapter } from '../../../../../scripts/boot/metal/serve/adapter.mts'
import type {
  GenerateOptions,
  MetalAdapterOptions,
  SpawnLike,
} from '../../../../../scripts/boot/metal/serve/adapter.mts'
import {
  PERSISTENT_REQ_BYTES,
  preadExactSync,
  pwriteAllSync,
  SAMPLER_SYNC_BYTES,
} from '../../../../../scripts/boot/metal/serve/constants.mts'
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
const cleanupDirs: string[] = []

function registerAdapter<T extends MetalAdapter>(adapter: T): T {
  cleanupAdapters.push(adapter)
  return adapter
}

function createWarmGuestFixture(): {
  readonly guestDir: string
  readonly modelPath: string
  readonly cacheDir: string
} {
  const root = mkdtempSync(join(tmpdir(), 'aiah-wave2-'))
  cleanupDirs.push(root)
  const guestDir = mkdtempSync(join(root, 'guest-'))
  const cacheDir = join(root, 'cache')
  const modelPath = join(root, 'model.gguf')
  writeFileSync(modelPath, '')
  const fd = openSync(modelPath, 'r+')
  try {
    ftruncateSync(fd, 8 * 1024 * 1024)
  } finally {
    closeSync(fd)
  }
  writeFileSync(join(guestDir, 'aiah-metal.elf'), Buffer.from('\x7fELF'))
  return { guestDir, modelPath, cacheDir }
}

class FakeWarmGuestProc extends EventEmitter {
  readonly stdin: Writable
  readonly stdout: PassThrough
  readonly writes: string[] = []
  exitCode: number | null = null
  signalCode: NodeJS.Signals | null = null
  killed = false
  readonly pid: number | undefined = undefined

  constructor(
    initialStdout: string,
    onWrite: (data: string, proc: FakeWarmGuestProc) => void,
  ) {
    super()
    this.stdout = new PassThrough()
    this.stdin = new Writable({
      write: (chunk, _encoding, callback) => {
        const text = Buffer.isBuffer(chunk)
          ? chunk.toString('utf8')
          : String(chunk)
        this.writes.push(text)
        if (text === 'quit\n') {
          this.finish(0)
          callback()
          return
        }
        try {
          onWrite(text, this)
        } catch (error: unknown) {
          callback(error instanceof Error ? error : new Error(String(error)))
          return
        }
        callback()
      },
    })
    if (initialStdout.length > 0) {
      this.stdout.write(initialStdout)
    }
  }

  pushStdout(text: string): void {
    if (!this.stdout.destroyed && !this.stdout.writableEnded) {
      this.stdout.write(text)
    }
  }

  finish(code: number | null = 0, signal: NodeJS.Signals | null = null): void {
    if (this.exitCode !== null || this.signalCode !== null) {
      return
    }
    this.exitCode = code
    this.signalCode = signal
    if (!this.stdout.destroyed && !this.stdout.writableEnded) {
      this.stdout.end()
    }
    this.emit('exit', code, signal)
  }

  kill(signal?: NodeJS.Signals | number): boolean {
    this.killed = true
    this.finish(null, typeof signal === 'string' ? signal : 'SIGTERM')
    return true
  }
}

afterEach(async () => {
  while (cleanupAdapters.length > 0) {
    await cleanupAdapters.pop()!.close()
  }
  while (cleanupDirs.length > 0) {
    rmSync(cleanupDirs.pop()!, { recursive: true, force: true })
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

describe('Priority 1A + 2A SAMPLER_MULTIREQ codec, telemetry, and live host driver', () => {
  it('encodes and decodes MultiReqShmPacket at exact 344-byte offsets and SHM offset 98_304', () => {
    expect(SAMPLER_MULTIREQ_OFFSET).toBe(98_304)
    expect(SAMPLER_MULTIREQ_PACKET_BYTES).toBe(344)
    expect(MULTIREQ_PERSISTENT_SENTINEL).toBe(0x4d_52_51_31)
    expect(MULTIREQ_OP_RESET_SLOT).toBe(1)
    expect(MULTIREQ_OP_RUN_LOCKSTEP).toBe(2)
    expect(MULTIREQ_OP_RUN_LOCKSTEP_SPEC).toBe(3)
    expect(MULTIREQ_OP_COMMIT_SPEC).toBe(4)
    expect(MULTIREQ_STATUS_DONE).toBe(2)
    expect(MULTIREQ_STATUS_ERROR).toBe(3)

    const encoded = encodeMultiReqPacket({
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      status: MULTIREQ_STATUS_DONE,
      nReqs: 3,
      sharedPrefixLen: 128,
      totalTokens: 5,
      nanMask: 0x0a,
      slotIds: [1, 2, 4],
      basePositions: [140, 200, 310],
      tokenCounts: [2, 2, 1],
      tokens: [1001, 1002, 2001, 2002, 3001],
      argmaxOut: [4001, 4002, 5001, 5002, 6001],
      waveCycles: 987_654_321n,
    })

    expect(encoded.byteLength).toBe(344)
    const dv = new DataView(
      encoded.buffer,
      encoded.byteOffset,
      encoded.byteLength,
    )
    expect(dv.getUint32(0, true)).toBe(0x4d_52_51_31) // +0 magic
    expect(dv.getUint32(4, true)).toBe(1) // +4 version
    expect(dv.getUint32(8, true)).toBe(3) // +8 op
    expect(dv.getUint32(12, true)).toBe(2) // +12 status
    expect(dv.getUint32(16, true)).toBe(3) // +16 n_reqs
    expect(dv.getUint32(20, true)).toBe(128) // +20 shared_prefix_len
    expect(dv.getUint32(24, true)).toBe(5) // +24 total_tokens
    expect(dv.getUint32(28, true)).toBe(0x0a) // +28 nan_mask
    expect([
      dv.getUint32(32, true),
      dv.getUint32(36, true),
      dv.getUint32(40, true),
      dv.getUint32(44, true),
    ]).toEqual([1, 2, 4, 0]) // +32 slot_ids[4]
    expect([
      dv.getUint32(48, true),
      dv.getUint32(52, true),
      dv.getUint32(56, true),
      dv.getUint32(60, true),
    ]).toEqual([140, 200, 310, 0]) // +48 base_positions[4]
    expect([
      dv.getUint32(64, true),
      dv.getUint32(68, true),
      dv.getUint32(72, true),
      dv.getUint32(76, true),
    ]).toEqual([2, 2, 1, 0]) // +64 token_counts[4]
    expect([
      dv.getUint32(80, true),
      dv.getUint32(84, true),
      dv.getUint32(88, true),
      dv.getUint32(92, true),
      dv.getUint32(96, true),
    ]).toEqual([1001, 1002, 2001, 2002, 3001]) // +80 tokens[32]
    expect([
      dv.getUint32(208, true),
      dv.getUint32(212, true),
      dv.getUint32(216, true),
      dv.getUint32(220, true),
      dv.getUint32(224, true),
    ]).toEqual([4001, 4002, 5001, 5002, 6001]) // +208 argmax_out[32]
    expect(dv.getBigUint64(336, true)).toBe(987_654_321n) // +336 wave_cycles

    const decoded = decodeMultiReqPacket(encoded)
    expect(decoded).toEqual({
      magic: MULTIREQ_PERSISTENT_SENTINEL,
      version: 1,
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      status: MULTIREQ_STATUS_DONE,
      nReqs: 3,
      sharedPrefixLen: 128,
      totalTokens: 5,
      nanMask: 0x0a,
      slotIds: [1, 2, 4],
      basePositions: [140, 200, 310],
      tokenCounts: [2, 2, 1],
      tokens: [1001, 1002, 2001, 2002, 3001],
      argmaxOut: [4001, 4002, 5001, 5002, 6001],
      waveCycles: 987_654_321,
    })

    // Round-trip through SHM buffer at syncOffset + SAMPLER_MULTIREQ_OFFSET (98_304).
    const syncOffset = 2048
    const shm = new Uint8Array(
      syncOffset + SAMPLER_MULTIREQ_OFFSET + SAMPLER_MULTIREQ_PACKET_BYTES,
    )
    writeMultiReqPacketToShm(shm, syncOffset, {
      op: MULTIREQ_OP_RUN_LOCKSTEP,
      slotIds: [1, 2],
      basePositions: [10, 20],
      tokenCounts: [1, 1],
      tokens: [55, 66],
    })
    const shmRead = readMultiReqPacketFromShm(shm, syncOffset)
    expect(shmRead.magic).toBe(MULTIREQ_PERSISTENT_SENTINEL)
    expect(shmRead.status).toBe(MULTIREQ_STATUS_PENDING)
    expect(shmRead.slotIds).toEqual([1, 2])
    expect(shmRead.basePositions).toEqual([10, 20])
    expect(shmRead.tokens).toEqual([55, 66])

    // Bounds checks throw RangeError.
    expect(() => decodeMultiReqPacket(new Uint8Array(343))).toThrow(RangeError)
    expect(() =>
      writeMultiReqPacketToShm(new Uint8Array(1024), 0, {
        op: MULTIREQ_OP_RESET_SLOT,
        slotIds: [1],
      }),
    ).toThrow(RangeError)
    expect(() => readMultiReqPacketFromShm(new Uint8Array(1024), 0)).toThrow(
      RangeError,
    )
  })

  it('emits phase_cycles, diff_trie_hits, and diff_trie_drafted in metal-generation JSON only when non-zero', async () => {
    const fixture = createWarmGuestFixture()
    const stdoutLines: string[] = []
    let samplerPath = ''
    let callIndex = 0

    const spawnImpl: SpawnLike = (_cmd, args) => {
      const idx = args.indexOf('--sampler-file')
      samplerPath = idx >= 0 ? (args[idx + 1] ?? '') : ''
      const proc = new FakeWarmGuestProc(
        'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
        (data, self) => {
          if (data !== 'go\n') {
            return
          }
          callIndex += 1
          const fd = openSync(samplerPath, 'r+')
          try {
            const buf = Buffer.alloc(64)
            if (callIndex === 1) {
              // Non-zero phase cycles + diff-trie counters
              buf.writeBigUInt64LE(120_000_000n, 0) // prefill
              buf.writeBigUInt64LE(450_000_000n, 8) // spec_verify
              buf.writeBigUInt64LE(75_000_000n, 16) // mtp_draft
              buf.writeBigUInt64LE(130_000_000n, 24) // lm_head
              buf.writeBigUInt64LE(12_000_000n, 32) // sampler_wait
              buf.writeBigUInt64LE(18n, 40) // diff_trie_hits
              buf.writeBigUInt64LE(24n, 48) // diff_trie_drafted
            }
            pwriteAllSync(
              fd,
              buf,
              SAMPLER_SYNC_BYTES + SAMPLER_PHASE_CYCLES_OFFSET,
            )
          } finally {
            closeSync(fd)
          }
          self.pushStdout('token 11\ntoken 22\nrequest-done\n')
        },
      )
      return proc as unknown as ChildProcess
    }

    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        prefixCacheDir: fixture.cacheDir,
        kvmBin: process.execPath,
        devKvmPath: null,
        startWarmGuest: true,
        spawnImpl,
        stdoutWrite: s => stdoutLines.push(s),
        stderrWrite: () => {},
        tokenizer: () => ({ ready: true }),
      }),
    )
    await adapter.init()

    await adapter.generate([1, 2, 3, 4], 2)
    await adapter.generate([5, 6, 7, 8], 2)

    const records = stdoutLines
      .join('')
      .split('\n')
      .filter(line => line.startsWith('metal-generation '))
      .map(
        line =>
          JSON.parse(line.slice('metal-generation '.length)) as Record<
            string,
            unknown
          >,
      )

    expect(records).toHaveLength(2)
    // First run had non-zero SHM counters -> attached cleanly to metal-generation JSON.
    expect(records[0]!['phase_cycles']).toEqual({
      prefill: 120_000_000,
      spec_verify: 450_000_000,
      mtp_draft: 75_000_000,
      lm_head: 130_000_000,
      sampler_wait: 12_000_000,
    })
    expect(records[0]!['diff_trie_hits']).toBe(18)
    expect(records[0]!['diff_trie_drafted']).toBe(24)

    // Second run had all-zero SHM counters -> omitted cleanly.
    expect(records[1]!['phase_cycles']).toBeUndefined()
    expect(records[1]!['diff_trie_hits']).toBeUndefined()
    expect(records[1]!['diff_trie_drafted']).toBeUndefined()
  })

  it('dispatches live SAMPLER_MULTIREQ lockstep waves via runWarmMultiReqWave and executeBatchWave', async () => {
    const fixture = createWarmGuestFixture()
    let samplerPath = ''
    const seenSentinels: number[] = []
    const seenPackets: Array<{
      readonly op: number
      readonly slotIds: readonly number[]
      readonly basePositions: readonly number[]
      readonly tokens: readonly number[]
      readonly sharedPrefixLen: number
    }> = []

    const spawnImpl: SpawnLike = (_cmd, args) => {
      const idx = args.indexOf('--sampler-file')
      samplerPath = idx >= 0 ? (args[idx + 1] ?? '') : ''
      const proc = new FakeWarmGuestProc(
        'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
        (data, self) => {
          if (data !== 'go\n') {
            return
          }
          const fd = openSync(samplerPath, 'r+')
          try {
            const sentinelBuf = preadExactSync(fd, 4, PERSISTENT_REQ_BYTES)
            const sentinel = sentinelBuf.readUInt32LE(0)
            seenSentinels.push(sentinel)
            expect(sentinel).toBe(MULTIREQ_PERSISTENT_SENTINEL)

            const rawReq = preadExactSync(
              fd,
              SAMPLER_MULTIREQ_PACKET_BYTES,
              SAMPLER_SYNC_BYTES + SAMPLER_MULTIREQ_OFFSET,
            )
            const decoded = decodeMultiReqPacket(rawReq)
            seenPackets.push({
              op: decoded.op,
              slotIds: decoded.slotIds,
              basePositions: decoded.basePositions,
              tokens: decoded.tokens,
              sharedPrefixLen: decoded.sharedPrefixLen,
            })

            const argmaxOut = decoded.tokens.map(tok => tok + 1)
            const reply = encodeMultiReqPacket({
              op: decoded.op,
              status: MULTIREQ_STATUS_DONE,
              nReqs: decoded.nReqs,
              sharedPrefixLen: decoded.sharedPrefixLen,
              totalTokens: decoded.totalTokens,
              nanMask: 0,
              slotIds: decoded.slotIds,
              basePositions: decoded.basePositions,
              tokenCounts: decoded.tokenCounts,
              tokens: decoded.tokens,
              argmaxOut,
              waveCycles: 55_000n,
            })
            pwriteAllSync(
              fd,
              reply,
              SAMPLER_SYNC_BYTES + SAMPLER_MULTIREQ_OFFSET,
            )
          } finally {
            closeSync(fd)
          }
          self.pushStdout('request-done\n')
        },
      )
      return proc as unknown as ChildProcess
    }

    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        prefixCacheDir: fixture.cacheDir,
        kvmBin: process.execPath,
        devKvmPath: null,
        startWarmGuest: true,
        spawnImpl,
        maxConcurrentRequests: 4,
        batchCoalesceWindowMs: 5,
        stdoutWrite: () => {},
        stderrWrite: () => {},
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const messages = payload['messages'] as Array<{
              readonly content: string
            }>
            const content = messages[0]?.content ?? ''
            return content.includes('A')
              ? { prompt: 'A', tokens: [10, 20, 100] }
              : { prompt: 'B', tokens: [10, 20, 200] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            return { content: toks.join(',') }
          }
          return { ready: true }
        },
      }),
    )
    await adapter.init()

    // 1. Direct runWarmMultiReqWave round-trip.
    const directOut = await adapter.runWarmMultiReqWave({
      op: MULTIREQ_OP_RUN_LOCKSTEP,
      slotIds: [1, 2],
      basePositions: [3, 3],
      tokenCounts: [1, 1],
      tokens: [500, 600],
      sharedPrefixLen: 2,
    })
    expect(directOut.status).toBe(MULTIREQ_STATUS_DONE)
    expect(directOut.argmaxOut).toEqual([501, 601])
    expect(directOut.nanMask).toBe(0)
    expect(directOut.waveCycles).toBe(55_000)

    // 2. Two concurrent completions coalesce into live lockstep waves via executeBatchWave.
    const [resA, resB] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'Request A' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'Request B' }],
        max_tokens: 2,
      }),
    ])
    expect(resA.text).toBe('101,102')
    expect(resB.text).toBe('201,202')
    expect(seenSentinels).toEqual([
      MULTIREQ_PERSISTENT_SENTINEL,
      MULTIREQ_PERSISTENT_SENTINEL,
      MULTIREQ_PERSISTENT_SENTINEL,
    ])
    // Wave 1 fed prompt last tokens [100, 200] at basePositions [3, 3] with sharedPrefixLen=2.
    expect(seenPackets[1]).toEqual({
      op: MULTIREQ_OP_RUN_LOCKSTEP,
      slotIds: [1, 2],
      basePositions: [3, 3],
      tokens: [100, 200],
      sharedPrefixLen: 2,
    })
    // Wave 2 advanced per-slot positions to [4, 4] and fed Wave 1's argmax outputs [101, 201].
    expect(seenPackets[2]).toEqual({
      op: MULTIREQ_OP_RUN_LOCKSTEP,
      slotIds: [1, 2],
      basePositions: [4, 4],
      tokens: [101, 201],
      sharedPrefixLen: 2,
    })
  })
})
