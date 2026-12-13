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
  decodeMultiReqAutoCommitExt,
  decodeMultiReqPacket,
  encodeMultiReqArgmaxExt,
  encodeMultiReqAutoCommitExt,
  encodeMultiReqPacket,
  encodeMultiReqPrefillExt,
  MULTIREQ_AUTOCOMMIT_DONE_MAGIC,
  MULTIREQ_ARGMAX_EXT_OFFSET,
  MULTIREQ_AUTOCOMMIT_EXT_BYTES,
  MULTIREQ_AUTOCOMMIT_MAGIC,
  MULTIREQ_DRAFT_FLAG_MTP,
  MULTIREQ_MAX_DIRECT_PER_REQ,
  MULTIREQ_MAX_DIRECT_TOKENS,
  MULTIREQ_MAX_PREFILL_TOKENS,
  MULTIREQ_OP_COMMIT_SPEC,
  MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP,
  MULTIREQ_OP_DRAFT_MTP_BATCH,
  MULTIREQ_OP_PREFILL_SHARED,
  MULTIREQ_OP_RESET_SLOT,
  MULTIREQ_OP_RESTORE_SHARED_SLOT0,
  MULTIREQ_OP_RUN_LOCKSTEP,
  MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
  MULTIREQ_OP_SNAPSHOT_DN_SLOT,
  MULTIREQ_PERSISTENT_SENTINEL,
  MULTIREQ_PREFILL_EXT_OFFSET,
  MULTIREQ_REASONING_INACTIVE,
  MULTIREQ_STATUS_DONE,
  MULTIREQ_STATUS_ERROR,
  MULTIREQ_STATUS_PENDING,
  MULTIREQ_TOK_COUNT_MASK,
  MULTIREQ_TOK_FLAG_DIRECT_COMMIT,
  MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
  MULTIREQ_TOK_FLAG_SKIP_LM,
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
import type {
  MultiReqWaveInput,
  MultiReqWaveOutput,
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
    expect(MULTIREQ_OP_SNAPSHOT_DN_SLOT).toBe(5)
    expect(MULTIREQ_OP_PREFILL_SHARED).toBe(6)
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

    // OP_SNAPSHOT_DN_SLOT (5) and OP_PREFILL_SHARED (6) round-trip cleanly.
    const snapEncoded = encodeMultiReqPacket({
      op: MULTIREQ_OP_SNAPSHOT_DN_SLOT,
      nReqs: 4,
      sharedPrefixLen: 32,
      totalTokens: 0,
      slotIds: [1, 2, 3, 4],
    })
    expect(snapEncoded.byteLength).toBe(344)
    const snapDecoded = decodeMultiReqPacket(snapEncoded)
    expect(snapDecoded.op).toBe(MULTIREQ_OP_SNAPSHOT_DN_SLOT)
    expect(snapDecoded.nReqs).toBe(4)
    expect(snapDecoded.totalTokens).toBe(0)
    expect(snapDecoded.slotIds).toEqual([1, 2, 3, 4])

    const prefillTokens = Array.from({ length: 32 }, (_, idx) => 100 + idx)
    const prefillEncoded = encodeMultiReqPacket({
      op: MULTIREQ_OP_PREFILL_SHARED,
      nReqs: 1,
      sharedPrefixLen: 0,
      totalTokens: 32,
      slotIds: [0],
      basePositions: [0],
      tokenCounts: [32],
      tokens: prefillTokens,
    })
    expect(prefillEncoded.byteLength).toBe(344)
    const prefillDecoded = decodeMultiReqPacket(prefillEncoded)
    expect(prefillDecoded.op).toBe(MULTIREQ_OP_PREFILL_SHARED)
    expect(prefillDecoded.totalTokens).toBe(32)
    expect(prefillDecoded.basePositions).toEqual([0])
    expect(prefillDecoded.tokens).toEqual(prefillTokens)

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
      readonly tokenCounts: readonly number[]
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
              tokenCounts: decoded.tokenCounts,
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
    // 1 direct wave + 2 OP_RESET_SLOT (LCP=2 < 16) + 1 direct-commit suffix SPEC (0 suffix COMMIT!) + decode SPEC/COMMIT = 6 packets.
    expect(seenSentinels).toHaveLength(6)
    expect(seenSentinels.every(s => s === MULTIREQ_PERSISTENT_SENTINEL)).toBe(
      true,
    )
    expect(seenPackets[1]).toEqual({
      op: MULTIREQ_OP_RESET_SLOT,
      slotIds: [1],
      basePositions: [0],
      tokenCounts: [0],
      tokens: [],
      sharedPrefixLen: 0,
    })
    expect(seenPackets[2]).toEqual({
      op: MULTIREQ_OP_RESET_SLOT,
      slotIds: [2],
      basePositions: [0],
      tokenCounts: [0],
      tokens: [],
      sharedPrefixLen: 0,
    })
    // Wave 1 prefilled full private prompts [10,20,100] and [10,20,200] at basePositions [0, 0]
    // with DIRECT_COMMIT | LM_LAST_ONLY (zero separate OP_COMMIT_SPEC packet).
    expect(seenPackets[3]).toEqual({
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      slotIds: [1, 2],
      basePositions: [0, 0],
      tokenCounts: [
        3 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
        3 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
      ],
      tokens: [10, 20, 100, 10, 20, 200],
      sharedPrefixLen: 0,
    })
    // Wave 2 advanced per-slot positions to [3, 3] and fed Wave 1's Token 0 outputs [101, 201].
    expect(seenPackets[4]).toEqual({
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      slotIds: [1, 2],
      basePositions: [3, 3],
      tokenCounts: [1, 1],
      tokens: [101, 201],
      sharedPrefixLen: 0,
    })
    expect(seenPackets[5]?.op).toBe(MULTIREQ_OP_COMMIT_SPEC)
  })

  it('runs 4-way Shared-Prefix Radix KV + lockstep suffix prefill + speculative decode accept/reject rollback via AIAH_METAL_BATCH_CONCURRENCY=4', async () => {
    const sharedPrefix = Array.from({ length: 32 }, (_, idx) => 1000 + idx)
    const promptByKey: Record<string, readonly number[]> = {
      R1: [...sharedPrefix, 5001, 5011, 5021, 5031, 1000, 1001],
      R2: [...sharedPrefix, 5002, 5012, 5022, 5032, 1000, 1001],
      R3: [...sharedPrefix, 5003, 5013, 5023, 5033, 1000, 1001],
      R4: [...sharedPrefix, 5004, 5014, 5024, 5034, 1000, 1001],
    }

    const calls: MultiReqWaveInput[] = []
    let specWaveIndex = 0

    class MockRadixMultiReqAdapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        calls.push(packet)
        const nReqs = packet.nReqs ?? packet.slotIds.length
        const totalTokens = packet.totalTokens ?? packet.tokens?.length ?? 0
        let argmaxOut: number[] = []
        if (packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC) {
          specWaveIndex += 1
          if (specWaveIndex === 1) {
            // Suffix prefill wave: every slot's last prompt token (1001) predicts Token 0 = 1002
            // so history ends with [..., 1000, 1001, 1002], triggering n-gram drafts [1003..1006].
            argmaxOut = (packet.tokens ?? []).map(tok => tok + 1)
          } else if (specWaveIndex === 2) {
            // 4-way speculative decode wave (tokenCounts = [5, 4, 3, 5] = 17 tokens):
            // - Slot 1 (5): full accept + bonus (acceptCount = 5) -> [1003, 1004, 1005, 1006, 1007]
            // - Slot 2 (4): 1 draft accepted, 2nd rejected + correction (acceptCount = 2) -> [1003, 9000]
            // - Slot 3 (3): 1st draft rejected + correction (acceptCount = 1) -> [7001]
            // - Slot 4 (5): 1 draft accepted, EOS hit at k=1 (acceptCount = 2) -> [1003, 248_044]
            argmaxOut = [
              1003, 1004, 1005, 1006, 1007, 1003, 9000, 8888, 7777, 7001, 7002,
              7003, 1003, 248_044, 1005, 1006, 1007,
            ]
          } else {
            // Subsequent decode waves for remaining Slots 2 & 3 (no n-gram match, 1 token each).
            argmaxOut = (packet.tokens ?? []).map(tok => tok + 1)
          }
        }
        return {
          magic: MULTIREQ_PERSISTENT_SENTINEL,
          version: 1,
          op: packet.op,
          status: MULTIREQ_STATUS_DONE,
          nReqs,
          sharedPrefixLen: packet.sharedPrefixLen ?? 0,
          totalTokens,
          nanMask: 0,
          slotIds: [...packet.slotIds],
          basePositions: [...(packet.basePositions ?? [])],
          tokenCounts: [...(packet.tokenCounts ?? [])],
          tokens: [...(packet.tokens ?? [])],
          argmaxOut,
          waveCycles: 12_345,
        }
      }
    }

    const adapter = registerAdapter(
      new MockRadixMultiReqAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '4' },
        batchCoalesceWindowMs: 5,
        stdoutWrite: () => {},
        stderrWrite: () => {},
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const messages = payload['messages'] as Array<{
              readonly content: string
            }>
            const key = messages[0]?.content ?? 'R1'
            return { prompt: key, tokens: [...(promptByKey[key] ?? [])] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            return { content: toks.join(',') }
          }
          return { ready: true }
        },
      }),
    )

    expect(adapter.maxConcurrentRequests).toBe(4)
    expect(adapter.batchScheduler).not.toBeNull()

    const [r1, r2, r3, r4] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'R1' }],
        max_tokens: 6,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'R2' }],
        max_tokens: 5,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'R3' }],
        max_tokens: 4,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'R4' }],
        max_tokens: 6,
      }),
    ])

    // Exact 0-ULP greedy outputs across all 4 concurrent requests:
    // Slot 1: Token 0 (1002) + full 5-token spec accept [1003..1007] (done in 2 waves!)
    expect(r1.text).toBe('1002,1003,1004,1005,1006,1007')
    // Slot 2: Token 0 (1002) + partial spec [1003, 9000] + 2 normal steps [9001, 9002]
    expect(r2.text).toBe('1002,1003,9000,9001,9002')
    // Slot 3: Token 0 (1002) + rejected spec correction [7001] + 2 normal steps [7002, 7003]
    expect(r3.text).toBe('1002,7001,7002,7003')
    // Slot 4: Token 0 (1002) + [1003, EOS(248_044)] (EOS stripped cleanly during detokenize)
    expect(r4.text).toBe('1002,1003')

    // 1. OP_PREFILL_SHARED called ONCE for the 32-token shared prefix into slot 0.
    const prefillCalls = calls.filter(c => c.op === MULTIREQ_OP_PREFILL_SHARED)
    expect(prefillCalls).toHaveLength(1)
    expect(prefillCalls[0]).toMatchObject({
      op: MULTIREQ_OP_PREFILL_SHARED,
      nReqs: 1,
      sharedPrefixLen: 0,
      totalTokens: 32,
      slotIds: [0],
      basePositions: [0],
      tokenCounts: [32],
      tokens: sharedPrefix,
    })

    // 2. OP_SNAPSHOT_DN_SLOT called ONCE across all 4 slots (and 0 OP_RESET_SLOT calls).
    const snapshotCalls = calls.filter(
      c => c.op === MULTIREQ_OP_SNAPSHOT_DN_SLOT,
    )
    expect(snapshotCalls).toHaveLength(1)
    expect(snapshotCalls[0]).toMatchObject({
      op: MULTIREQ_OP_SNAPSHOT_DN_SLOT,
      nReqs: 4,
      sharedPrefixLen: 32,
      totalTokens: 0,
      slotIds: [1, 2, 3, 4],
    })
    expect(calls.filter(c => c.op === MULTIREQ_OP_RESET_SLOT)).toHaveLength(0)

    // 3. Suffix prefill wave + commit: 4 x 6 private tokens at basePos=32, sharedPrefixLen=32.
    const specCalls = calls.filter(c => c.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC)
    const commitCalls = calls.filter(c => c.op === MULTIREQ_OP_COMMIT_SPEC)
    expect(specCalls[0]).toMatchObject({
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      nReqs: 4,
      sharedPrefixLen: 32,
      totalTokens: 24,
      slotIds: [1, 2, 3, 4],
      basePositions: [32, 32, 32, 32],
      tokenCounts: [6, 6, 6, 6],
    })
    expect(commitCalls[0]).toMatchObject({
      op: MULTIREQ_OP_COMMIT_SPEC,
      nReqs: 4,
      sharedPrefixLen: 32,
      totalTokens: 0,
      slotIds: [1, 2, 3, 4],
      tokenCounts: [6, 6, 6, 6],
    })

    // 4. Speculative decode wave 2: n-gram drafts produced [5, 4, 3, 5] tokens (capped by remainingBudget-1).
    expect(specCalls[1]).toMatchObject({
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      nReqs: 4,
      sharedPrefixLen: 32,
      slotIds: [1, 2, 3, 4],
      basePositions: [38, 38, 38, 38],
    })
    expect(specCalls[1]!.tokenCounts).toEqual([5, 4, 3, 5])
    // Exact OP_COMMIT_SPEC acceptCounts: Slot 1=5 (full accept), Slot 2=2 (partial), Slot 3=1 (reject), Slot 4=2 (EOS).
    expect(commitCalls[1]).toMatchObject({
      op: MULTIREQ_OP_COMMIT_SPEC,
      nReqs: 4,
      sharedPrefixLen: 32,
      totalTokens: 0,
      slotIds: [1, 2, 3, 4],
      tokenCounts: [5, 2, 1, 2],
    })

    // 5. Wave 3 continues only Slots 2 & 3 at exact rolled-back positions [40, 39] with [9000, 7001].
    expect(specCalls[2]).toMatchObject({
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      nReqs: 2,
      sharedPrefixLen: 32,
      slotIds: [2, 3],
      basePositions: [40, 39],
      tokenCounts: [1, 1],
      tokens: [9000, 7001],
    })
    expect(commitCalls[2]).toMatchObject({
      op: MULTIREQ_OP_COMMIT_SPEC,
      nReqs: 2,
      sharedPrefixLen: 32,
      slotIds: [2, 3],
      tokenCounts: [1, 1],
    })
  })

  it('dispatches batched 4-slot MULTIREQ_OP_DRAFT_MTP_BATCH before lockstep target verification on novel tokens and preserves deterministic proofs', async () => {
    expect(MULTIREQ_OP_DRAFT_MTP_BATCH).toBe(7)
    const encoded = encodeMultiReqPacket({
      op: MULTIREQ_OP_DRAFT_MTP_BATCH,
      nReqs: 4,
      sharedPrefixLen: 16,
      totalTokens: 4,
      slotIds: [1, 2, 3, 4],
      basePositions: [20, 20, 20, 20],
      tokenCounts: [4, 4, 4, 4],
      tokens: [100, 200, 300, 400],
    })
    const decoded = decodeMultiReqPacket(encoded)
    expect(decoded.op).toBe(MULTIREQ_OP_DRAFT_MTP_BATCH)
    expect(decoded.slotIds).toEqual([1, 2, 3, 4])
    expect(decoded.tokenCounts).toEqual([4, 4, 4, 4])
    expect(decoded.tokens).toEqual([100, 200, 300, 400])

    const sharedPrefix = Array.from({ length: 16 }, (_, idx) => 100 + idx)
    const promptByKey: Record<string, readonly number[]> = {
      T1: [...sharedPrefix, 1001, 1002],
      T2: [...sharedPrefix, 2001, 2002],
      T3: [...sharedPrefix, 3001, 3002],
      T4: [...sharedPrefix, 4001, 4002],
    }

    const calls: MultiReqWaveInput[] = []
    const simulateMtpDraft = (
      packet: MultiReqWaveInput,
      nReqs: number,
    ): { readonly counts: number[]; readonly drafts: number[] } => {
      const counts: number[] = []
      const drafts: number[] = []
      for (let r = 0; r < nReqs; r++) {
        const root = packet.tokens?.[r] ?? 0
        const cap = Math.min(3, packet.tokenCounts?.[r] ?? 0)
        counts.push(cap)
        for (let d = 1; d <= cap; d++) {
          drafts.push(root + d)
        }
      }
      return { counts, drafts }
    }

    class MockMtpMultiReqAdapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      protected override canUseWarmMultiReqMtp(): boolean {
        return true
      }

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        calls.push(packet)
        const nReqs = packet.nReqs ?? packet.slotIds.length
        let totalTokens = packet.totalTokens ?? packet.tokens?.length ?? 0
        let tokenCounts = [...(packet.tokenCounts ?? [])]
        let argmaxOut: number[] = []
        if (packet.op === MULTIREQ_OP_DRAFT_MTP_BATCH) {
          const { counts, drafts } = simulateMtpDraft(packet, nReqs)
          tokenCounts = counts
          totalTokens = drafts.length
          argmaxOut = drafts
        } else if (packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC) {
          // Exact target verification: every token predicts tok + 1, EXCEPT slot 3's
          // 2nd draft token (3005) diverges to 3999 to exercise mid-batch rollback!
          argmaxOut = (packet.tokens ?? []).map(tok =>
            tok === 3004 ? 3999 : tok + 1,
          )
        }
        return {
          magic: MULTIREQ_PERSISTENT_SENTINEL,
          version: 1,
          op: packet.op,
          status: MULTIREQ_STATUS_DONE,
          nReqs,
          sharedPrefixLen: packet.sharedPrefixLen ?? 0,
          totalTokens,
          nanMask: 0,
          slotIds: [...packet.slotIds],
          basePositions: [...(packet.basePositions ?? [])],
          tokenCounts,
          tokens: [...(packet.tokens ?? [])],
          argmaxOut,
          waveCycles: 9000,
        }
      }
    }

    const adapter = registerAdapter(
      new MockMtpMultiReqAdapter({
        guestDir: 'unused',
        elfSha256: SAMPLE_ELF_SHA,
        modelSha256: SAMPLE_MODEL_SHA,
        mtpSha256: SAMPLE_MTP_SHA,
        env: { AIAH_METAL_BATCH_CONCURRENCY: '4' },
        batchCoalesceWindowMs: 5,
        stdoutWrite: () => {},
        stderrWrite: () => {},
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const messages = payload['messages'] as Array<{
              readonly content: string
            }>
            const key = messages[0]?.content ?? 'T1'
            return { prompt: key, tokens: [...(promptByKey[key] ?? [])] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            return { content: toks.join(',') }
          }
          return { ready: true }
        },
      }),
    )

    const [r1, r2, r3, r4] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'T1' }],
        max_tokens: 5,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'T2' }],
        max_tokens: 5,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'T3' }],
        max_tokens: 5,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'T4' }],
        max_tokens: 5,
      }),
    ])

    // All 4 slots receive exact target outputs:
    // Slots 1, 2, 4 accept all 3 MTP drafts + bonus token in 1 wave!
    expect(r1.text).toBe('1003,1004,1005,1006,1007')
    expect(r2.text).toBe('2003,2004,2005,2006,2007')
    // Slot 3 rejects 2nd draft (3005 -> 3999), rolls back cleanly, then finishes [4000, 4001]!
    expect(r3.text).toBe('3003,3004,3999,4000,4001')
    expect(r4.text).toBe('4003,4004,4005,4006,4007')

    // Batched MTP draft wave was issued across all 4 slots in ONE shared packet!
    const mtpCalls = calls.filter(c => c.op === MULTIREQ_OP_DRAFT_MTP_BATCH)
    expect(mtpCalls.length).toBeGreaterThanOrEqual(1)
    expect(mtpCalls[0]).toMatchObject({
      op: MULTIREQ_OP_DRAFT_MTP_BATCH,
      nReqs: 4,
      sharedPrefixLen: 16,
      slotIds: [1, 2, 3, 4],
      basePositions: [18, 18, 18, 18],
      tokens: [1003, 2003, 3003, 4003],
    })

    // Deterministic X-Aiah-Proof receipts are attached and verify cleanly against exact inputs!
    expect(r1.proof).toBeDefined()
    expect(
      verifyInferenceReceipt(r1.proof!, {
        elfSha256: SAMPLE_ELF_SHA,
        modelSha256: SAMPLE_MODEL_SHA,
        mtpSha256: SAMPLE_MTP_SHA,
        isa: r1.proof!.isa,
        prompt: 'T1',
        output: r1.text,
        outputTokens: [1003, 1004, 1005, 1006, 1007],
        zeroUlp: true,
      }),
    ).toBe(true)
    expect(r3.proof).toBeDefined()
    expect(
      verifyInferenceReceipt(r3.proof!, {
        elfSha256: SAMPLE_ELF_SHA,
        modelSha256: SAMPLE_MODEL_SHA,
        mtpSha256: SAMPLE_MTP_SHA,
        isa: r3.proof!.isa,
        prompt: 'T3',
        output: r3.text,
        outputTokens: [3003, 3004, 3999, 4000, 4001],
        zeroUlp: true,
      }),
    ).toBe(true)
  })

  it('enriches warm SHM diff_trie from response_format.json_schema while skipping non-diff non-schema prompts', async () => {
    const adapter = registerAdapter(
      new DeterministicTestAdapter({
        env: {},
        stdoutWrite: () => {},
        stderrWrite: () => {},
      }),
    )

    // Plain prose prompt with no response_format must return null (0 regressions on non-diff prompts).
    const plain = await adapter.prepareDiffTrieForPrompt(
      'Explain why the sky appears blue during the afternoon.',
    )
    expect(plain).toBeNull()

    // Structured Call 1 / Call 3 Pullfrog json_schema review builds a non-empty valid TRIE buffer.
    const schemaFormat = {
      type: 'json_schema' as const,
      json_schema: {
        name: 'review',
        strict: true,
        schema: {
          type: 'object',
          required: ['file', 'line', 'severity', 'message'],
          properties: {
            file: { type: 'string' },
            line: { type: 'integer' },
            severity: { type: 'string', enum: ['high', 'medium', 'low'] },
            message: { type: 'string' },
          },
        },
      },
    }
    const packed = await adapter.prepareDiffTrieForPrompt(
      'Review this PR change and output structured JSON findings.',
      schemaFormat,
    )
    expect(packed).not.toBeNull()
    expect(packed!.byteLength).toBeGreaterThan(16)
    const view = new DataView(
      packed!.buffer,
      packed!.byteOffset,
      packed!.byteLength,
    )
    expect(view.getUint32(0, true)).toBe(DIFF_TRIE_MAGIC)
    expect(view.getUint32(8, true)).toBeGreaterThan(0)
  })

  it('gracefully falls back to n-gram + target verification when OP_DRAFT_MTP_BATCH returns STATUS_ERROR', async () => {
    const calls: MultiReqWaveInput[] = []
    const sharedPrefix = Array.from({ length: 16 }, (_v, idx) => 100 + idx)
    const promptByKey: Record<string, number[]> = {
      F1: [...sharedPrefix, 501, 502],
      F2: [...sharedPrefix, 601, 602],
    }

    class FallbackMtpMultiReqAdapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      enableWarmMtpForTest(): void {
        ;(this as unknown as { _warmMtpReady: boolean })._warmMtpReady = true
      }

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        calls.push(packet)
        const nReqs = packet.nReqs ?? packet.slotIds.length
        if (packet.op === MULTIREQ_OP_DRAFT_MTP_BATCH) {
          return {
            magic: MULTIREQ_PERSISTENT_SENTINEL,
            version: 1,
            op: packet.op,
            status: MULTIREQ_STATUS_ERROR,
            nReqs,
            sharedPrefixLen: packet.sharedPrefixLen ?? 0,
            totalTokens: 0,
            nanMask: 0,
            slotIds: [...packet.slotIds],
            basePositions: [...(packet.basePositions ?? [])],
            tokenCounts: [],
            tokens: [],
            argmaxOut: [],
            waveCycles: 0,
          }
        }
        const argmaxOut =
          packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC
            ? (packet.tokens ?? []).map(tok => tok + 1)
            : []
        return {
          magic: MULTIREQ_PERSISTENT_SENTINEL,
          version: 1,
          op: packet.op,
          status: MULTIREQ_STATUS_DONE,
          nReqs,
          sharedPrefixLen: packet.sharedPrefixLen ?? 0,
          totalTokens: packet.totalTokens ?? packet.tokens?.length ?? 0,
          nanMask: 0,
          slotIds: [...packet.slotIds],
          basePositions: [...(packet.basePositions ?? [])],
          tokenCounts: [...(packet.tokenCounts ?? [])],
          tokens: [...(packet.tokens ?? [])],
          argmaxOut,
          waveCycles: 4000,
        }
      }
    }

    const adapter = registerAdapter(
      new FallbackMtpMultiReqAdapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '4' },
        batchCoalesceWindowMs: 5,
        stdoutWrite: () => {},
        stderrWrite: () => {},
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const messages = payload['messages'] as Array<{
              readonly content: string
            }>
            const key = messages[0]?.content ?? 'F1'
            return { prompt: key, tokens: [...(promptByKey[key] ?? [])] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            return { content: toks.join(',') }
          }
          return { ready: true }
        },
      }),
    )
    adapter.enableWarmMtpForTest()

    const [r1, r2] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'F1' }],
        max_tokens: 4,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'F2' }],
        max_tokens: 4,
      }),
    ])

    expect(r1.text).toBe('503,504,505,506')
    expect(r2.text).toBe('603,604,605,606')
    // OP_DRAFT_MTP_BATCH was attempted once, failed gracefully, and disabled itself for subsequent waves.
    const mtpCalls = calls.filter(c => c.op === MULTIREQ_OP_DRAFT_MTP_BATCH)
    expect(mtpCalls.length).toBe(1)
  })

  it('auto-enables MULTIREQ_OP_DRAFT_MTP_BATCH on --snapshot-cow resume when CoW ready banner emits Draft model ready (Qwen3.5-4B-MTP)', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'aiah-cow-mtp-batch-'))
    cleanupDirs.push(dir)
    const modelPath = join(dir, 'model.gguf')
    const snapshotPath = join(dir, 'warm.snap')
    writeFileSync(join(dir, 'aiah-metal.elf'), 'ELF')
    writeFileSync(modelPath, Buffer.alloc(4096, 1))
    writeFileSync(snapshotPath, 'SNAP')

    const calls: MultiReqWaveInput[] = []
    const sharedPrefix = Array.from({ length: 16 }, (_v, idx) => 100 + idx)
    const promptByKey: Record<string, number[]> = {
      C1: [...sharedPrefix, 701, 702],
      C2: [...sharedPrefix, 801, 802],
    }

    const cowSpawn: SpawnLike = () =>
      new FakeWarmGuestProc(
        'SMP workers ready: 4\nISA: avx512-vnni\nDraft model ready (Qwen3.5-4B-MTP)\nguest-ready\n',
        () => {},
      ) as unknown as ChildProcess

    const buildCowMtpDraftOutput = (
      packet: MultiReqWaveInput,
      nReqs: number,
    ): MultiReqWaveOutput => {
      const rootTokens = packet.tokens ?? []
      const maxDrafts = packet.tokenCounts ?? []
      const draftCountsOut: number[] = []
      const draftsOut: number[] = []
      for (let r = 0; r < nReqs; r++) {
        const k = Math.min(maxDrafts[r] ?? 0, 2)
        draftCountsOut.push(k)
        const root = rootTokens[r] ?? 0
        for (let d = 1; d <= k; d++) {
          draftsOut.push(root + d)
        }
      }
      return {
        magic: MULTIREQ_PERSISTENT_SENTINEL,
        version: 1,
        op: packet.op,
        status: MULTIREQ_STATUS_DONE,
        nReqs,
        sharedPrefixLen: packet.sharedPrefixLen ?? 0,
        totalTokens: draftsOut.length,
        nanMask: 0,
        slotIds: [...packet.slotIds],
        basePositions: [...(packet.basePositions ?? [])],
        tokenCounts: draftCountsOut,
        tokens: [...rootTokens],
        argmaxOut: draftsOut,
        waveCycles: 1200,
      }
    }

    class CowMtpBatchAdapter extends MetalAdapter {
      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        calls.push(packet)
        const nReqs = packet.nReqs ?? packet.slotIds.length
        if (packet.op === MULTIREQ_OP_DRAFT_MTP_BATCH) {
          return buildCowMtpDraftOutput(packet, nReqs)
        }
        const tokens = packet.tokens ?? []
        const argmaxOut =
          packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC
            ? tokens.map(tok => tok + 1)
            : []
        return {
          magic: MULTIREQ_PERSISTENT_SENTINEL,
          version: 1,
          op: packet.op,
          status: MULTIREQ_STATUS_DONE,
          nReqs,
          sharedPrefixLen: packet.sharedPrefixLen ?? 0,
          totalTokens: packet.totalTokens ?? tokens.length,
          nanMask: 0,
          slotIds: [...packet.slotIds],
          basePositions: [...(packet.basePositions ?? [])],
          tokenCounts: [...(packet.tokenCounts ?? [])],
          tokens: [...tokens],
          argmaxOut,
          waveCycles: 4000,
        }
      }
    }

    const adapter = registerAdapter(
      new CowMtpBatchAdapter({
        guestDir: dir,
        model: modelPath,
        kvmBin: process.execPath,
        devKvmPath: null,
        startWarmGuest: true,
        snapshotCowPath: snapshotPath,
        spawnImpl: cowSpawn,
        env: { AIAH_METAL_BATCH_CONCURRENCY: '4' },
        batchCoalesceWindowMs: 5,
        stdoutWrite: () => {},
        stderrWrite: () => {},
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const messages = payload['messages'] as Array<{
              readonly content: string
            }>
            const key = messages[0]?.content ?? 'C1'
            return { prompt: key, tokens: [...(promptByKey[key] ?? [])] }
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
    await adapter.startWarmGuestBackground()

    const [r1, r2] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'C1' }],
        max_tokens: 4,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'C2' }],
        max_tokens: 4,
      }),
    ])

    expect(r1.text).toBe('703,704,705,706')
    expect(r2.text).toBe('803,804,805,806')
    const mtpCalls = calls.filter(c => c.op === MULTIREQ_OP_DRAFT_MTP_BATCH)
    expect(mtpCalls.length).toBeGreaterThanOrEqual(1)
    await adapter.close()
  })

  it('round-trips 96-token OP_PREFILL_SHARED ext buffer and chunks uncached shared prefixes by 96 while reusing persisted Slot 0 via OP_RESTORE_SHARED_SLOT0', async () => {
    expect(MULTIREQ_MAX_PREFILL_TOKENS).toBe(96)
    expect(MULTIREQ_PREFILL_EXT_OFFSET).toBe(352)
    expect(MULTIREQ_OP_RESTORE_SHARED_SLOT0).toBe(8)
    expect(MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP).toBe(9)
    expect(MULTIREQ_DRAFT_FLAG_MTP).toBe(0x00_01_00_00)

    const tokens96 = Array.from({ length: 96 }, (_, i) => 500 + i)
    const encoded96 = encodeMultiReqPacket({
      op: MULTIREQ_OP_PREFILL_SHARED,
      nReqs: 1,
      sharedPrefixLen: 0,
      totalTokens: 96,
      slotIds: [0],
      basePositions: [0],
      tokenCounts: [96],
      tokens: tokens96,
    })
    expect(encoded96.byteLength).toBe(SAMPLER_MULTIREQ_PACKET_BYTES)
    const ext96 = encodeMultiReqPrefillExt(tokens96)
    expect(ext96.byteLength).toBe(64 * 4)

    const shm = new Uint8Array(
      SAMPLER_MULTIREQ_OFFSET + MULTIREQ_PREFILL_EXT_OFFSET + 64 * 4,
    )
    writeMultiReqPacketToShm(shm, 0, {
      op: MULTIREQ_OP_PREFILL_SHARED,
      nReqs: 1,
      sharedPrefixLen: 0,
      totalTokens: 96,
      slotIds: [0],
      basePositions: [0],
      tokenCounts: [96],
      tokens: tokens96,
    })
    const readBack = readMultiReqPacketFromShm(shm, 0)
    expect(readBack.op).toBe(MULTIREQ_OP_PREFILL_SHARED)
    expect(readBack.totalTokens).toBe(96)
    expect(readBack.tokens).toEqual(tokens96)
    expect(() =>
      encodeMultiReqPacket({
        op: MULTIREQ_OP_PREFILL_SHARED,
        nReqs: 1,
        slotIds: [0],
        tokens: Array.from({ length: 97 }, (_, i) => i),
      }),
    ).toThrow(RangeError)

    // 1. Uncached 160-token shared prefix chunks into [96, 64] (2 waves, not 5).
    const shared160 = Array.from({ length: 160 }, (_, i) => 200 + i)
    const calls: MultiReqWaveInput[] = []
    let restoreSlot0Status = MULTIREQ_STATUS_DONE

    class Slot0AndChunk96Adapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      seedSlot0Cache(tokens: readonly number[]): void {
        this.prefixCache.prefixCacheEnabled = true
        this.prefixCache.prefixModelIdentity = ['mock-model', 0, 1024]
        this.prefixCache.machine.cache = {
          context: this.context,
          model: ['mock-model', 0, 1024],
          abi: this.profile.prefixCacheAbi,
          checkpoint: tokens.length,
          tokens: [...tokens],
        }
        ;(
          this.prefixCache as unknown as {
            currentModelIdentityMatches: () => boolean
          }
        ).currentModelIdentityMatches = () => true
      }

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        calls.push(packet)
        const nReqs = packet.nReqs ?? packet.slotIds.length
        if (packet.op === MULTIREQ_OP_RESTORE_SHARED_SLOT0) {
          return {
            magic: MULTIREQ_PERSISTENT_SENTINEL,
            version: 1,
            op: packet.op,
            status: restoreSlot0Status,
            nReqs,
            sharedPrefixLen: packet.sharedPrefixLen ?? 0,
            totalTokens: 0,
            nanMask: 0,
            slotIds: [...packet.slotIds],
            basePositions: [],
            tokenCounts: [],
            tokens: [],
            argmaxOut: [],
            waveCycles: 100,
          }
        }
        const tokens = packet.tokens ?? []
        const argmaxOut =
          packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC
            ? tokens.map(tok => tok + 1)
            : []
        return {
          magic: MULTIREQ_PERSISTENT_SENTINEL,
          version: 1,
          op: packet.op,
          status: MULTIREQ_STATUS_DONE,
          nReqs,
          sharedPrefixLen: packet.sharedPrefixLen ?? 0,
          totalTokens: packet.totalTokens ?? tokens.length,
          nanMask: 0,
          slotIds: [...packet.slotIds],
          basePositions: [...(packet.basePositions ?? [])],
          tokenCounts: [...(packet.tokenCounts ?? [])],
          tokens: [...tokens],
          argmaxOut,
          waveCycles: 2000,
        }
      }
    }

    const promptMap: Record<string, number[]> = {
      U1: [...shared160, 901, 902],
      U2: [...shared160, 951, 952],
    }
    const adapter = registerAdapter(
      new Slot0AndChunk96Adapter({
        guestDir: 'unused',
        env: { AIAH_METAL_BATCH_CONCURRENCY: '4' },
        batchCoalesceWindowMs: 5,
        stdoutWrite: () => {},
        stderrWrite: () => {},
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const msgs = payload['messages'] as Array<{
              readonly content: string
            }>
            const key = msgs[0]?.content ?? 'U1'
            return { prompt: key, tokens: [...(promptMap[key] ?? [])] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            if (toks[0] === 2002) {
              return {
                content: '{"severity":"high","file":"src/auth.ts"}',
              }
            }
            return { content: toks.join(',') }
          }
          return { ready: true }
        },
      }),
    )

    const [u1, u2] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'U1' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'U2' }],
        max_tokens: 2,
      }),
    ])
    expect(u1.text).toBe('903,904')
    expect(u2.text).toBe('953,954')
    const uncachedPrefills = calls.filter(
      c => c.op === MULTIREQ_OP_PREFILL_SHARED,
    )
    expect(uncachedPrefills.map(c => c.totalTokens)).toEqual([96, 64])
    expect(uncachedPrefills.map(c => c.basePositions?.[0])).toEqual([0, 96])

    // 2. Seed persisted Slot 0 at exact 160 tokens -> OP_RESTORE_SHARED_SLOT0 runs & 0 OP_PREFILL_SHARED!
    calls.length = 0
    adapter.seedSlot0Cache(shared160)
    const [s1, s2] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'U1' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'U2' }],
        max_tokens: 2,
      }),
    ])
    expect(s1.text).toBe('903,904')
    expect(s2.text).toBe('953,954')
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_RESTORE_SHARED_SLOT0),
    ).toHaveLength(1)
    expect(calls.filter(c => c.op === MULTIREQ_OP_PREFILL_SHARED)).toHaveLength(
      0,
    )

    // 3. Seed persisted Slot 0 at 128 tokens -> restores 128 + delta-prefills ONLY 32 tokens from base=128!
    calls.length = 0
    adapter.seedSlot0Cache(shared160.slice(0, 128))
    await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'U1' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'U2' }],
        max_tokens: 2,
      }),
    ])
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_RESTORE_SHARED_SLOT0),
    ).toHaveLength(1)
    const deltaPrefills = calls.filter(c => c.op === MULTIREQ_OP_PREFILL_SHARED)
    expect(deltaPrefills).toHaveLength(1)
    expect(deltaPrefills[0]).toMatchObject({
      totalTokens: 32,
      basePositions: [128],
    })

    // 4. Fallback when OP_RESTORE_SHARED_SLOT0 returns STATUS_ERROR -> prefills full 160 in [96, 64]!
    calls.length = 0
    restoreSlot0Status = MULTIREQ_STATUS_ERROR
    adapter.seedSlot0Cache(shared160)
    await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'U1' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'U2' }],
        max_tokens: 2,
      }),
    ])
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_RESTORE_SHARED_SLOT0),
    ).toHaveLength(1)
    expect(
      calls
        .filter(c => c.op === MULTIREQ_OP_PREFILL_SHARED)
        .map(c => c.totalTokens),
    ).toEqual([96, 64])
  })

  it('executes fused OP_DRAFT_AND_RUN_LOCKSTEP with adaptive k=7 and per-slot diff_trie Priority 1.5 ahead of MTP while preserving 4/4 proofs', async () => {
    const sharedPrefix = Array.from({ length: 16 }, (_, i) => 100 + i)
    const schemaFormat = {
      type: 'json_schema' as const,
      json_schema: {
        name: 'finding',
        strict: true,
        schema: {
          type: 'object',
          required: ['severity', 'file'],
          properties: {
            severity: { type: 'string', enum: ['high', 'low'] },
            file: { type: 'string' },
          },
        },
      },
    }

    // Slot 1 & 2 get JSON schema + diff prompt with exact 2-token key (2001, 2002) -> [2003, 2004, 2005]
    // in their per-slot diff_trie; Slot 3 & 4 get novel prompts needing fused MTP k=7!
    const diffPrompt =
      'diff --git a/src/auth.ts b/src/auth.ts\n--- a/src/auth.ts\n+++ b/src/auth.ts\n@@ -1,2 +1,2 @@\n+const token = verifyToken()\n'
    const calls: MultiReqWaveInput[] = []
    let failFusedOnce = false

    const simulateFusedDraftRun = (
      packet: MultiReqWaveInput,
      nReqs: number,
    ): MultiReqWaveOutput => {
      const inCounts = packet.tokenCounts ?? []
      const inTokens = packet.tokens ?? []
      const outCounts: number[] = []
      const outTokens: number[] = []
      let inOff = 0
      for (let r = 0; r < nReqs; r++) {
        const raw = inCounts[r] ?? 1
        if ((raw & MULTIREQ_DRAFT_FLAG_MTP) !== 0) {
          const cap = raw & 0xff_ff
          const root = inTokens[inOff++]!
          const dk = Math.min(cap, 7)
          outCounts.push(1 + dk)
          outTokens.push(root)
          for (let d = 1; d <= dk; d++) {
            outTokens.push(root + d)
          }
        } else {
          outCounts.push(raw)
          for (let j = 0; j < raw; j++) {
            outTokens.push(inTokens[inOff++]!)
          }
        }
      }
      const argmaxOut = outTokens.map(tok => (tok === 2009 ? 248_044 : tok + 1))
      return {
        magic: MULTIREQ_PERSISTENT_SENTINEL,
        version: 1,
        op: packet.op,
        status: MULTIREQ_STATUS_DONE,
        nReqs,
        sharedPrefixLen: packet.sharedPrefixLen ?? 0,
        totalTokens: outTokens.length,
        nanMask: 0,
        slotIds: [...packet.slotIds],
        basePositions: [...(packet.basePositions ?? [])],
        tokenCounts: outCounts,
        tokens: outTokens,
        argmaxOut,
        waveCycles: 6000,
      }
    }

    class FusedAndTrieBatchAdapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      protected override canUseWarmMultiReqMtp(): boolean {
        return true
      }

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        calls.push(packet)
        const nReqs = packet.nReqs ?? packet.slotIds.length
        if (packet.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP) {
          if (failFusedOnce) {
            failFusedOnce = false
            return {
              magic: MULTIREQ_PERSISTENT_SENTINEL,
              version: 1,
              op: packet.op,
              status: MULTIREQ_STATUS_ERROR,
              nReqs,
              sharedPrefixLen: packet.sharedPrefixLen ?? 0,
              totalTokens: 0,
              nanMask: 0,
              slotIds: [...packet.slotIds],
              basePositions: [],
              tokenCounts: [],
              tokens: [],
              argmaxOut: [],
              waveCycles: 0,
            }
          }
          return simulateFusedDraftRun(packet, nReqs)
        }
        const tokens = packet.tokens ?? []
        const argmaxOut =
          packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC
            ? tokens.map(tok => tok + 1)
            : []
        return {
          magic: MULTIREQ_PERSISTENT_SENTINEL,
          version: 1,
          op: packet.op,
          status: MULTIREQ_STATUS_DONE,
          nReqs,
          sharedPrefixLen: packet.sharedPrefixLen ?? 0,
          totalTokens: packet.totalTokens ?? tokens.length,
          nanMask: 0,
          slotIds: [...packet.slotIds],
          basePositions: [...(packet.basePositions ?? [])],
          tokenCounts: [...(packet.tokenCounts ?? [])],
          tokens: [...tokens],
          argmaxOut,
          waveCycles: 4000,
        }
      }
    }

    const adapter = registerAdapter(
      new FusedAndTrieBatchAdapter({
        guestDir: 'unused',
        elfSha256: SAMPLE_ELF_SHA,
        modelSha256: SAMPLE_MODEL_SHA,
        mtpSha256: SAMPLE_MTP_SHA,
        env: {
          AIAH_METAL_BATCH_CONCURRENCY: '4',
          AIAH_METAL_FUSED_MULTIREQ_DRAFT: '1',
        },
        batchCoalesceWindowMs: 5,
        stdoutWrite: () => {},
        stderrWrite: () => {},
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const msgs = payload['messages'] as Array<{
              readonly role?: string
              readonly content: string
            }>
            const content =
              msgs.find(m => m.role === 'user')?.content ??
              msgs[0]?.content ??
              ''
            if (content.startsWith('diff --git')) {
              return { prompt: content, tokens: [...sharedPrefix, 2000, 2001] }
            }
            const tag = content === 'NOVEL_A' ? 3000 : 4000
            return { prompt: content, tokens: [...sharedPrefix, tag, tag + 1] }
          }
          if (op === 'tokenize') {
            const text = String(payload['content'] ?? '')
            // Map schema/diff fragments so diff_trie contains (2001, 2002) -> [2003, 2004, 2005, 2006]
            if (text.includes('severity') || text.includes('src/auth.ts')) {
              return { tokens: [2001, 2002, 2003, 2004, 2005, 2006] }
            }
            return { tokens: [5001, 5002, 5003] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            if (toks[0] === 2002) {
              return {
                content: '{"severity":"high","file":"src/auth.ts"}',
              }
            }
            return { content: toks.join(',') }
          }
          return { ready: true }
        },
      }),
    )

    const [d1, d2, n1, n2] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: diffPrompt }],
        response_format: schemaFormat,
        max_tokens: 9,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: diffPrompt }],
        response_format: schemaFormat,
        max_tokens: 9,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'NOVEL_A' }],
        max_tokens: 9,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'NOVEL_B' }],
        max_tokens: 9,
      }),
    ])

    // Exact 0-ULP 9-token outputs across all 4 slots!
    expect(d1.text).toBe('{"severity":"high","file":"src/auth.ts"}')
    expect(d2.text).toBe('{"severity":"high","file":"src/auth.ts"}')
    expect(n1.text).toBe('3002,3003,3004,3005,3006,3007,3008,3009,3010')
    expect(n2.text).toBe('4002,4003,4004,4005,4006,4007,4008,4009,4010')

    // Zero separate OP_DRAFT_MTP_BATCH round-trips: fused OP_DRAFT_AND_RUN_LOCKSTEP handled decode!
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_DRAFT_MTP_BATCH),
    ).toHaveLength(0)
    const fusedCalls = calls.filter(
      c => c.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP,
    )
    expect(fusedCalls.length).toBeGreaterThanOrEqual(1)
    // Wave 1 mixed: Slots 1 & 2 hit per-slot diff_trie (raw cnt=5, NO MTP flag!),
    // while Slots 3 & 4 requested adaptive k=7 MTP (MULTIREQ_DRAFT_FLAG_MTP | 7)!
    expect(fusedCalls[0]!.tokenCounts).toEqual([
      5,
      5,
      MULTIREQ_DRAFT_FLAG_MTP | 7,
      MULTIREQ_DRAFT_FLAG_MTP | 7,
    ])
    expect(adapter.getBatchDiffTrieStats().hits).toBeGreaterThanOrEqual(2)
    expect(adapter.getBatchDiffTrieStats().drafted).toBeGreaterThanOrEqual(8)

    // All 4 concurrent receipts verify deterministically!
    for (const [res, prompt, expectedToks] of [
      [
        d1,
        diffPrompt,
        [2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 248_044],
      ],
      [
        d2,
        diffPrompt,
        [2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 248_044],
      ],
      [n1, 'NOVEL_A', [3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010]],
      [n2, 'NOVEL_B', [4002, 4003, 4004, 4005, 4006, 4007, 4008, 4009, 4010]],
    ] as const) {
      expect(res.proof).toBeDefined()
      expect(
        verifyInferenceReceipt(res.proof!, {
          elfSha256: SAMPLE_ELF_SHA,
          modelSha256: SAMPLE_MODEL_SHA,
          mtpSha256: SAMPLE_MTP_SHA,
          isa: res.proof!.isa,
          prompt,
          output: res.text,
          outputTokens: expectedToks,
          zeroUlp: true,
        }),
      ).toBe(true)
    }

    // Also verify graceful fallback to 2-step OP_DRAFT_MTP_BATCH when fused op returns STATUS_ERROR!
    calls.length = 0
    failFusedOnce = true
    const [fb1, fb2] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'NOVEL_A' }],
        max_tokens: 3,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'NOVEL_B' }],
        max_tokens: 3,
      }),
    ])
    expect(fb1.text).toBe('3002,3003,3004')
    expect(fb2.text).toBe('4002,4003,4004')
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP),
    ).toHaveLength(1)
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_DRAFT_MTP_BATCH).length,
    ).toBeGreaterThanOrEqual(1)
  })

  it('throws guest_error when fused OP_DRAFT_AND_RUN_LOCKSTEP returns STATUS_DONE with non-zero nanMask (no silent retry)', async () => {
    const calls: MultiReqWaveInput[] = []
    const sharedPrefix = Array.from({ length: 16 }, (_v, idx) => 200 + idx)
    const promptByKey: Record<string, number[]> = {
      N1: [...sharedPrefix, 501, 502],
      N2: [...sharedPrefix, 601, 602],
    }

    class NanFusedMultiReqAdapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      protected override canUseWarmMultiReqMtp(): boolean {
        return true
      }

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        calls.push(packet)
        const nReqs = packet.nReqs ?? packet.slotIds.length
        const tokens = [...(packet.tokens ?? [])]
        const base = {
          magic: MULTIREQ_PERSISTENT_SENTINEL,
          version: 1,
          op: packet.op,
          status: MULTIREQ_STATUS_DONE,
          nReqs,
          sharedPrefixLen: packet.sharedPrefixLen ?? 0,
          slotIds: [...packet.slotIds],
          basePositions: [...(packet.basePositions ?? [])],
          tokens,
          waveCycles: 2500,
        }
        if (packet.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP) {
          return {
            ...base,
            totalTokens: tokens.length,
            nanMask: 1,
            tokenCounts: Array.from({ length: nReqs }, () => 1),
            argmaxOut: Array.from({ length: nReqs }, () => 0),
          }
        }
        return {
          ...base,
          totalTokens: packet.totalTokens ?? tokens.length,
          nanMask: 0,
          tokenCounts: [...(packet.tokenCounts ?? [])],
          argmaxOut:
            packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC
              ? tokens.map(tok => tok + 1)
              : [],
        }
      }
    }

    const adapter = registerAdapter(
      new NanFusedMultiReqAdapter({
        guestDir: 'unused',
        env: {
          AIAH_METAL_BATCH_CONCURRENCY: '4',
          AIAH_METAL_FUSED_MULTIREQ_DRAFT: '1',
        },
        batchCoalesceWindowMs: 5,
        stdoutWrite: () => {},
        stderrWrite: () => {},
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const messages = payload['messages'] as Array<{
              readonly content: string
            }>
            const key = messages[0]?.content ?? 'N1'
            return { prompt: key, tokens: [...(promptByKey[key] ?? [])] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            return { content: toks.join(',') }
          }
          return { ready: true }
        },
      }),
    )

    const results = await Promise.allSettled([
      adapter.completion({
        messages: [{ role: 'user', content: 'N1' }],
        max_tokens: 4,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'N2' }],
        max_tokens: 4,
      }),
    ])
    expect(results.every(r => r.status === 'rejected')).toBe(true)
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP),
    ).toHaveLength(1)
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_DRAFT_MTP_BATCH),
    ).toHaveLength(0)
  })

  it('skips OP_RESTORE_SHARED_SLOT0 for non-16-aligned cached checkpoints and hydrates pending deferredMtpBin', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'aiah-slot0-align-'))
    cleanupDirs.push(dir)
    const modelPath = join(dir, 'model.gguf')
    writeFileSync(modelPath, Buffer.alloc(4096, 3))

    const calls: MultiReqWaveInput[] = []
    const unalignedSlot0 = Array.from({ length: 20 }, (_v, idx) => 300 + idx)
    const promptByKey: Record<string, number[]> = {
      U1: [...unalignedSlot0, 901, 902],
      U2: [...unalignedSlot0, 951, 952],
    }
    let hydratedMtp = false

    class UnalignedSlot0Adapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        calls.push(packet)
        const nReqs = packet.nReqs ?? packet.slotIds.length
        return {
          magic: MULTIREQ_PERSISTENT_SENTINEL,
          version: 1,
          op: packet.op,
          status: MULTIREQ_STATUS_DONE,
          nReqs,
          sharedPrefixLen: packet.sharedPrefixLen ?? 0,
          totalTokens: packet.totalTokens ?? packet.tokens?.length ?? 0,
          nanMask: 0,
          slotIds: [...packet.slotIds],
          basePositions: [...(packet.basePositions ?? [])],
          tokenCounts: [...(packet.tokenCounts ?? [])],
          tokens: [...(packet.tokens ?? [])],
          argmaxOut:
            packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC
              ? (packet.tokens ?? []).map(tok => tok + 1)
              : [],
          waveCycles: 1000,
        }
      }
    }

    const adapter = registerAdapter(
      new UnalignedSlot0Adapter({
        guestDir: dir,
        modelPath,
        context: 1024,
        env: { AIAH_METAL_BATCH_CONCURRENCY: '4' },
        batchCoalesceWindowMs: 5,
        stdoutWrite: () => {},
        stderrWrite: () => {},
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const messages = payload['messages'] as Array<{
              readonly content: string
            }>
            const key = messages[0]?.content ?? 'U1'
            return { prompt: key, tokens: [...(promptByKey[key] ?? [])] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as readonly number[]
            return { content: toks.join(',') }
          }
          return { ready: true }
        },
      }),
    )

    adapter.prefixCache.prefixCacheEnabled = true
    adapter.prefixCache.prefixModelIdentity = ['mock-model', 0, 1024]
    adapter.prefixCache.machine.cache = {
      model: ['mock-model', 0, 1024],
      context: 1024,
      abi: adapter.profile.prefixCacheAbi,
      checkpoint: 20,
      tokens: unalignedSlot0,
    }
    ;(
      adapter.prefixCache as unknown as {
        currentModelIdentityMatches: () => boolean
      }
    ).currentModelIdentityMatches = () => true
    adapter.prefixCache.deferredPrefixBin = null
    adapter.prefixCache.deferredMtpBin = {
      binPath: join(dir, 'mtp.bin'),
      checkpoint: 20,
    }
    ;(
      adapter as unknown as {
        _ensureWarmGuest: () => Promise<void>
      }
    )._ensureWarmGuest = async () => {}
    adapter.prefixCache.hydrateWarmGuest = async () => {
      hydratedMtp = true
      adapter.prefixCache.deferredMtpBin = null
    }

    const [u1, u2] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'U1' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'U2' }],
        max_tokens: 2,
      }),
    ])
    expect(u1.text).toBe('903,904')
    expect(u2.text).toBe('953,954')
    expect(hydratedMtp).toBe(true)
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_RESTORE_SHARED_SLOT0),
    ).toHaveLength(0)
    expect(calls.filter(c => c.op === MULTIREQ_OP_PREFILL_SHARED)).toHaveLength(
      1,
    )
  })

  it('encodes/decodes MultiReqAutoCommitExt (96 B) and skips OP_COMMIT_SPEC when fused wave returns autoCommitted=true (including Gemma 4 & MoE)', async () => {
    // 1. Wire-format round-trip for MultiReqAutoCommitExt (ACM1 -> ACD1).
    const encodedRaw = encodeMultiReqAutoCommitExt({
      endThinkTok: 248_069,
      reasoningRem: [12, MULTIREQ_REASONING_INACTIVE, 0, 5],
      remainingBudget: [32, 0, 8, 16],
      stopTokens: [1, 50, 106, 248_044],
    })
    const encoded = Buffer.from(
      encodedRaw.buffer,
      encodedRaw.byteOffset,
      encodedRaw.byteLength,
    )
    expect(encoded.byteLength).toBe(MULTIREQ_AUTOCOMMIT_EXT_BYTES)
    expect(encoded.readUInt32LE(0)).toBe(MULTIREQ_AUTOCOMMIT_MAGIC)
    expect(encoded.readUInt32LE(8)).toBe(248_069)
    expect(encoded.readUInt32LE(12)).toBe(4)
    expect(encoded.readUInt32LE(16)).toBe(12)
    expect(encoded.readUInt32LE(20)).toBe(MULTIREQ_REASONING_INACTIVE)
    expect(encoded.readUInt32LE(32)).toBe(32)
    expect(encoded.readUInt32LE(48)).toBe(1)
    expect(encoded.readUInt32LE(60)).toBe(248_044)
    // Simulate guest auto-commit writeback: magic = ACD1 + accept_counts_out = [4, 2, 1, 3].
    encoded.writeUInt32LE(MULTIREQ_AUTOCOMMIT_DONE_MAGIC, 0)
    encoded.writeUInt32LE(4, 80)
    encoded.writeUInt32LE(2, 84)
    encoded.writeUInt32LE(1, 88)
    encoded.writeUInt32LE(3, 92)
    const decoded = decodeMultiReqAutoCommitExt(encoded, 4)
    expect(decoded.autoCommitted).toBe(true)
    expect(decoded.acceptCountsOut).toEqual([4, 2, 1, 3])

    // 2. All families (qwen35 without MTP, gemma4, moe) use fused
    //    OP_DRAFT_AND_RUN_LOCKSTEP with autoCommit and skip OP_COMMIT_SPEC when
    //    autoCommitted=true (1 IPC round-trip per decode wave).
    for (const family of ['qwen35', 'gemma4', 'moe'] as const) {
      const seenOps: number[] = []
      const seenFlags: number[] = []
      const seenAutoCommit: boolean[] = []

      class MockFamilyAutoCommitAdapter extends MetalAdapter {
        override canUseWarmGuest(): boolean {
          return true
        }

        override async runWarmMultiReqWave(
          packet: MultiReqWaveInput,
        ): Promise<MultiReqWaveOutput> {
          seenOps.push(packet.op)
          seenFlags.push(packet.draftFlags ?? 0)
          seenAutoCommit.push(packet.autoCommit !== undefined)
          const nReqs = packet.nReqs ?? packet.slotIds.length
          const totalTokens = packet.totalTokens ?? packet.tokens?.length ?? 0
          const argmaxOut = (packet.tokens ?? []).map(t => t + 1)
          const isFused =
            packet.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP &&
            packet.autoCommit !== undefined
          return {
            magic: MULTIREQ_PERSISTENT_SENTINEL,
            version: 1,
            op: packet.op,
            status: MULTIREQ_STATUS_DONE,
            nReqs,
            sharedPrefixLen: packet.sharedPrefixLen ?? 0,
            totalTokens,
            nanMask: 0,
            slotIds: [...packet.slotIds],
            basePositions: [...(packet.basePositions ?? [])],
            tokenCounts: [...(packet.tokenCounts ?? [])],
            tokens: [...(packet.tokens ?? [])],
            argmaxOut,
            waveCycles: 4200,
            autoCommitted: isFused,
            autoAcceptCounts: isFused ? (packet.tokenCounts ?? [1, 1]) : [],
          }
        }
      }

      const adapter = registerAdapter(
        new MockFamilyAutoCommitAdapter({
          guestDir: 'unused',
          modelFamily: family,
          env: {
            AIAH_METAL_BATCH_CONCURRENCY: '4',
            AIAH_METAL_FUSED_MULTIREQ_DRAFT: '1',
          },
          batchCoalesceWindowMs: 5,
          stdoutWrite: () => {},
          stderrWrite: () => {},
          tokenizer: (op, payload) => {
            if (op === 'apply-template') {
              const messages = payload['messages'] as Array<{
                readonly content: string
              }>
              const key = messages[0]?.content ?? 'A'
              return {
                prompt: key,
                tokens: key === 'A' ? [10, 20, 30, 100] : [10, 20, 30, 200],
              }
            }
            if (op === 'detokenize') {
              const toks = payload['tokens'] as readonly number[]
              return { content: toks.join(',') }
            }
            return { ready: true }
          },
        }),
      )

      const [a, b] = await Promise.all([
        adapter.completion({
          messages: [{ role: 'user', content: 'A' }],
          max_tokens: 3,
        }),
        adapter.completion({
          messages: [{ role: 'user', content: 'B' }],
          max_tokens: 3,
        }),
      ])
      expect(a.text).toBe('101,102,103')
      expect(b.text).toBe('201,202,203')
      // Decode waves used OP_DRAFT_AND_RUN_LOCKSTEP with autoCommit and WITHOUT MTP flag.
      const fusedIndices = seenOps
        .map((op, idx) =>
          op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP ? idx : -1,
        )
        .filter(idx => idx >= 0)
      expect(fusedIndices.length).toBeGreaterThanOrEqual(2)
      for (const idx of fusedIndices) {
        expect(seenAutoCommit[idx]).toBe(true)
        expect((seenFlags[idx]! & MULTIREQ_DRAFT_FLAG_MTP) === 0).toBe(true)
      }
      // Only the initial suffix-prefill wave issued OP_COMMIT_SPEC; zero after fused waves!
      expect(seenOps.filter(op => op === MULTIREQ_OP_COMMIT_SPEC)).toHaveLength(
        1,
      )
    }
  })

  it('uses 64-token (4x16) direct-commit OP_RUN_LOCKSTEP_SPEC with PREFILL_EXT/ARGMAX_EXT, falls back cleanly on 32-cap and legacy ELFs, and throws on nanMask', async () => {
    // ABI constants match scripts/boot/metal/kernel/batch_slots.h
    expect(MULTIREQ_TOK_COUNT_MASK).toBe(0x00_00_ff_ff)
    expect(MULTIREQ_TOK_FLAG_SKIP_LM).toBe(0x00_02_00_00)
    expect(MULTIREQ_TOK_FLAG_LM_LAST_ONLY).toBe(0x00_04_00_00)
    expect(MULTIREQ_TOK_FLAG_DIRECT_COMMIT).toBe(0x00_08_00_00)
    expect(MULTIREQ_MAX_DIRECT_TOKENS).toBe(64)
    expect(MULTIREQ_MAX_DIRECT_PER_REQ).toBe(16)
    expect(MULTIREQ_ARGMAX_EXT_OFFSET).toBe(768)

    // Verify 64-token DIRECT_COMMIT SHM round-trip keeps MultiReqShmPacket at
    // exact 344 B while placing tokens 32..63 at +352 B and argmax 32..63 at +768 B.
    const shm = new Uint8Array(
      SAMPLER_MULTIREQ_OFFSET + MULTIREQ_ARGMAX_EXT_OFFSET + 32 * 4,
    )
    const tokens64 = Array.from({ length: 64 }, (_v, i) => 2000 + i)
    const argmax64 = Array.from({ length: 64 }, (_v, i) => 9000 + i)
    const directPkt64: MultiReqWaveInput = {
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      status: MULTIREQ_STATUS_DONE,
      nReqs: 4,
      sharedPrefixLen: 16,
      totalTokens: 64,
      slotIds: [1, 2, 3, 4],
      basePositions: [16, 16, 16, 16],
      tokenCounts: [
        16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
        16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
        16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
        16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
      ],
      tokens: tokens64,
      argmaxOut: argmax64,
    }
    expect(encodeMultiReqPacket(directPkt64).byteLength).toBe(
      SAMPLER_MULTIREQ_PACKET_BYTES,
    )
    expect(encodeMultiReqArgmaxExt(argmax64).byteLength).toBe(32 * 4)
    writeMultiReqPacketToShm(shm, 0, directPkt64)
    const decoded64 = readMultiReqPacketFromShm(shm, 0)
    expect(decoded64.tokens).toEqual(tokens64)
    expect(decoded64.argmaxOut).toEqual(argmax64)

    const calls: MultiReqWaveInput[] = []
    let emulateLegacyElf = false
    let emulate32CapDirectElf = false
    let returnNanOnDirect = false
    const sharedPrefix = Array.from({ length: 16 }, (_v, idx) => 100 + idx)

    const handleDirectSpecMock = (
      base: Omit<
        MultiReqWaveOutput,
        'totalTokens' | 'nanMask' | 'tokenCounts' | 'argmaxOut'
      >,
      rawCounts: readonly number[],
      maskedCounts: readonly number[],
      tokens: readonly number[],
    ): MultiReqWaveOutput => {
      const legacyReject = emulateLegacyElf && rawCounts.some(c => c > 8)
      const cap32Reject =
        emulate32CapDirectElf &&
        (tokens.length > 32 || maskedCounts.some(c => c > 8))
      if (legacyReject || cap32Reject) {
        return {
          ...base,
          status: MULTIREQ_STATUS_ERROR,
          totalTokens: tokens.length,
          nanMask: 0,
          tokenCounts: [...rawCounts],
          argmaxOut: [],
        }
      }
      return {
        ...base,
        totalTokens: tokens.length,
        nanMask: returnNanOnDirect ? 1 : 0,
        tokenCounts: returnNanOnDirect ? [...rawCounts] : [...maskedCounts],
        argmaxOut: tokens.map(t => t + 1),
      }
    }

    class DirectSuffixPrefillAdapter extends MetalAdapter {
      override canUseWarmGuest(): boolean {
        return true
      }

      // Intentionally leave canUseWarmMultiReqMtp() false to verify direct
      // suffix prefill works on Qwen3.5 even when MTP is disabled.

      override async runWarmMultiReqWave(
        packet: MultiReqWaveInput,
      ): Promise<MultiReqWaveOutput> {
        calls.push(packet)
        const nReqs = packet.nReqs ?? packet.slotIds.length
        const rawCounts = packet.tokenCounts ?? []
        const maskedCounts = rawCounts.map(c => c & MULTIREQ_TOK_COUNT_MASK)
        const tokens = [...(packet.tokens ?? [])]
        const base = {
          magic: MULTIREQ_PERSISTENT_SENTINEL,
          version: 1,
          op: packet.op,
          status: MULTIREQ_STATUS_DONE,
          nReqs,
          sharedPrefixLen: packet.sharedPrefixLen ?? 0,
          slotIds: [...packet.slotIds],
          basePositions: [...(packet.basePositions ?? [])],
          tokens,
          waveCycles: 1200,
        }
        const isDirectSpec =
          packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC &&
          rawCounts.some(c => (c & MULTIREQ_TOK_FLAG_DIRECT_COMMIT) !== 0)
        if (isDirectSpec) {
          return handleDirectSpecMock(base, rawCounts, maskedCounts, tokens)
        }
        if (packet.op === MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP) {
          // Return exact 1-token lockstep auto-commit outputs during decode.
          return {
            ...base,
            totalTokens: tokens.length,
            nanMask: 0,
            tokenCounts: maskedCounts.map(() => 1),
            argmaxOut: tokens.map(t => t + 1),
            autoCommitted: true,
            autoAcceptCounts: maskedCounts.map(() => 1),
          }
        }
        return {
          ...base,
          totalTokens:
            packet.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC
              ? tokens.length
              : (packet.totalTokens ?? tokens.length),
          nanMask: 0,
          tokenCounts: [...maskedCounts],
          argmaxOut: tokens.map(t => t + 1),
        }
      }
    }

    const makeAdapter = (modelFamily?: string) =>
      registerAdapter(
        new DirectSuffixPrefillAdapter({
          guestDir: 'unused',
          modelFamily,
          env: {
            AIAH_METAL_BATCH_CONCURRENCY: '4',
            AIAH_METAL_DIRECT_SUFFIX_PREFILL: '1',
            AIAH_METAL_FUSED_MULTIREQ_DRAFT: '1',
          },
          batchCoalesceWindowMs: 5,
          stdoutWrite: () => {},
          stderrWrite: () => {},
          tokenizer: (op, payload) => {
            if (op === 'apply-template') {
              const msgs = payload['messages'] as Array<{
                readonly content: string
              }>
              const key = msgs[0]?.content ?? 'R0'
              if (key === 'MIX_LONG') {
                return {
                  prompt: key,
                  tokens: [
                    ...sharedPrefix,
                    ...Array.from({ length: 18 }, (_v, i) => 500 + i),
                  ],
                }
              }
              if (key === 'MIX_SHORT') {
                return {
                  prompt: key,
                  tokens: [
                    ...sharedPrefix,
                    ...Array.from({ length: 4 }, (_v, i) => 600 + i),
                  ],
                }
              }
              const idx = Number(key.slice(1))
              return {
                prompt: key,
                tokens: [
                  ...sharedPrefix,
                  ...Array.from(
                    { length: 17 },
                    (_v, i) => 1000 * (idx + 1) + i,
                  ),
                ],
              }
            }
            if (op === 'detokenize') {
              const toks = payload['tokens'] as readonly number[]
              return { content: toks.join(',') }
            }
            return { ready: true }
          },
        }),
      )

    const isDirectCall = (c: MultiReqWaveInput): boolean =>
      c.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC &&
      (c.tokenCounts ?? []).some(
        cnt => (cnt & MULTIREQ_TOK_FLAG_DIRECT_COMMIT) !== 0,
      )

    // 1) 4-way 17-token private suffixes: 2 direct-commit OP_RUN_LOCKSTEP_SPEC
    //    waves (16+1 -> 64+4 tokens), 0 OP_COMMIT_SPEC, and recentWaves recorded!
    const adapter = makeAdapter()
    const [r0, r1, r2, r3] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'R0' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'R1' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'R2' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'R3' }],
        max_tokens: 2,
      }),
    ])
    expect(r0.text).toBe('1017,1018')
    expect(r1.text).toBe('2017,2018')
    expect(r2.text).toBe('3017,3018')
    expect(r3.text).toBe('4017,4018')

    const directWaves = calls.filter(isDirectCall)
    expect(directWaves).toHaveLength(2)
    expect(directWaves[0]!.totalTokens).toBe(64)
    expect(directWaves[0]!.tokenCounts).toEqual([
      16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_SKIP_LM,
      16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_SKIP_LM,
      16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_SKIP_LM,
      16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_SKIP_LM,
    ])
    expect(directWaves[1]!.tokenCounts).toEqual([
      1 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
      1 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
      1 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
      1 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
    ])
    expect(calls.filter(c => c.op === MULTIREQ_OP_COMMIT_SPEC)).toHaveLength(0)
    const batchTelemetry = adapter.getBatchTelemetry()
    expect(batchTelemetry?.recentWaves?.length).toBeGreaterThanOrEqual(2)
    expect(batchTelemetry?.recentWaves?.[0]?.batchSize).toBe(4)

    // 2) Mixed suffix lengths (18 vs 4): wave 1 mixes SKIP_LM (16) and LM_LAST_ONLY (4), wave 2 runs 1 req (2).
    calls.length = 0
    const [ml, ms] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'MIX_LONG' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'MIX_SHORT' }],
        max_tokens: 2,
      }),
    ])
    expect(ml.text).toBe('518,519')
    expect(ms.text).toBe('604,605')
    const mixedWaves = calls.filter(isDirectCall)
    expect(mixedWaves).toHaveLength(2)
    expect(mixedWaves[0]!.tokenCounts).toEqual([
      16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_SKIP_LM,
      4 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
    ])
    expect(mixedWaves[1]!.tokenCounts).toEqual([
      2 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
    ])
    expect(calls.filter(c => c.op === MULTIREQ_OP_COMMIT_SPEC)).toHaveLength(0)

    // 3) Graceful downgrade from 64-token (4x16) -> 32-token (4x8) DIRECT_COMMIT on older 32-cap ELF.
    calls.length = 0
    emulate32CapDirectElf = true
    const adapter32 = makeAdapter()
    const [capA, capB] = await Promise.all([
      adapter32.completion({
        messages: [{ role: 'user', content: 'MIX_LONG' }],
        max_tokens: 2,
      }),
      adapter32.completion({
        messages: [{ role: 'user', content: 'MIX_SHORT' }],
        max_tokens: 2,
      }),
    ])
    emulate32CapDirectElf = false
    expect(capA.text).toBe('518,519')
    expect(capB.text).toBe('604,605')
    const capDirectWaves = calls.filter(isDirectCall)
    // Wave 0 probes 16+4 (rejected), then waves 1..3 run 8+4, 8, 2 in DIRECT_COMMIT with 0 OP_COMMIT_SPEC!
    expect(capDirectWaves).toHaveLength(4)
    expect(capDirectWaves[1]!.tokenCounts).toEqual([
      8 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_SKIP_LM,
      4 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
    ])
    expect(calls.filter(c => c.op === MULTIREQ_OP_COMMIT_SPEC)).toHaveLength(0)

    // 4) Gemma 4 caps direct-commit suffix prefill at 32 (4x8) without probing 64.
    calls.length = 0
    const adapterGemma = makeAdapter('gemma4')
    const [gmA, gmB] = await Promise.all([
      adapterGemma.completion({
        messages: [{ role: 'user', content: 'MIX_LONG' }],
        max_tokens: 2,
      }),
      adapterGemma.completion({
        messages: [{ role: 'user', content: 'MIX_SHORT' }],
        max_tokens: 2,
      }),
    ])
    expect(gmA.text).toBe('518,519')
    expect(gmB.text).toBe('604,605')
    const gemmaDirectWaves = calls.filter(isDirectCall)
    expect(gemmaDirectWaves).toHaveLength(3)
    expect(gemmaDirectWaves[0]!.tokenCounts).toEqual([
      8 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_SKIP_LM,
      4 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
    ])

    // 5) Graceful zero-corruption fallback on legacy pre-flag ELF (raw cnt > 8 -> STATUS_ERROR).
    calls.length = 0
    emulateLegacyElf = true
    const [fbA, fbB] = await Promise.all([
      adapter.completion({
        messages: [{ role: 'user', content: 'MIX_LONG' }],
        max_tokens: 2,
      }),
      adapter.completion({
        messages: [{ role: 'user', content: 'MIX_SHORT' }],
        max_tokens: 2,
      }),
    ])
    emulateLegacyElf = false
    expect(fbA.text).toBe('518,519')
    expect(fbB.text).toBe('604,605')
    // Probes 16+4 (rejected -> ext disabled), probes 8+4 (rejected -> direct disabled), then legacy spec+commit.
    expect(calls.filter(isDirectCall)).toHaveLength(2)
    expect(
      calls.filter(
        c => c.op === MULTIREQ_OP_RUN_LOCKSTEP_SPEC && !isDirectCall(c),
      ).length,
    ).toBeGreaterThanOrEqual(3)
    expect(
      calls.filter(c => c.op === MULTIREQ_OP_COMMIT_SPEC).length,
    ).toBeGreaterThanOrEqual(3)

    // 6) Non-zero nanMask on direct-commit OP_RUN_LOCKSTEP_SPEC throws guest_error immediately.
    const adapterNan = makeAdapter()
    returnNanOnDirect = true
    await expect(
      Promise.all([
        adapterNan.completion({
          messages: [{ role: 'user', content: 'MIX_LONG' }],
          max_tokens: 2,
        }),
        adapterNan.completion({
          messages: [{ role: 'user', content: 'MIX_SHORT' }],
          max_tokens: 2,
        }),
      ]),
    ).rejects.toMatchObject({
      code: 'guest_error',
      message: expect.stringMatching(
        /OP_RUN_LOCKSTEP_SPEC direct suffix prefill failed.*nanMask=1/,
      ),
    })
  })

  it('streams 64-token DIRECT_COMMIT OP_RUN_LOCKSTEP_SPEC PREFILL_EXT and ARGMAX_EXT over a real samplerFd', async () => {
    const fixture = createWarmGuestFixture()
    let samplerPath = ''
    let guestSawTokens: number[] = []
    const tokens64 = Array.from({ length: 64 }, (_v, i) => 3000 + i)
    const expectedArgmax64 = tokens64.map(t => t + 100)

    const spawnImpl: SpawnLike = (_cmd, args) => {
      const idx = args.indexOf('--sampler-file')
      samplerPath = idx >= 0 ? (args[idx + 1] ?? '') : ''
      const proc = new FakeWarmGuestProc(
        'SMP workers ready: 4\nISA: avx2-f16c\nguest-ready\n',
        (data, self) => {
          if (data !== 'go\n') {
            return
          }
          const fd = openSync(samplerPath, 'r+')
          try {
            const rawReq = preadExactSync(
              fd,
              SAMPLER_MULTIREQ_PACKET_BYTES,
              SAMPLER_SYNC_BYTES + SAMPLER_MULTIREQ_OFFSET,
            )
            const decoded = decodeMultiReqPacket(rawReq)
            const extraCount = decoded.totalTokens - 32
            const extRaw = preadExactSync(
              fd,
              extraCount * 4,
              SAMPLER_SYNC_BYTES +
                SAMPLER_MULTIREQ_OFFSET +
                MULTIREQ_PREFILL_EXT_OFFSET,
            )
            const extView = new DataView(
              extRaw.buffer,
              extRaw.byteOffset,
              extRaw.byteLength,
            )
            const extraToks: number[] = []
            for (let i = 0; i < extraCount; i++) {
              extraToks.push(extView.getUint32(i * 4, true))
            }
            guestSawTokens = [...decoded.tokens, ...extraToks]
            const argmaxAll = guestSawTokens.map(t => t + 100)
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
              tokens: guestSawTokens,
              argmaxOut: argmaxAll,
              waveCycles: 99_000n,
            })
            pwriteAllSync(
              fd,
              encodeMultiReqArgmaxExt(argmaxAll),
              SAMPLER_SYNC_BYTES +
                SAMPLER_MULTIREQ_OFFSET +
                MULTIREQ_ARGMAX_EXT_OFFSET,
            )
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
        stdoutWrite: () => {},
        stderrWrite: () => {},
      }),
    )

    const out = await adapter.runWarmMultiReqWave({
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      nReqs: 4,
      sharedPrefixLen: 16,
      totalTokens: 64,
      slotIds: [1, 2, 3, 4],
      basePositions: [16, 16, 16, 16],
      tokenCounts: [
        16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
        16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
        16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
        16 | MULTIREQ_TOK_FLAG_DIRECT_COMMIT | MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
      ],
      tokens: tokens64,
    })

    expect(guestSawTokens).toEqual(tokens64)
    expect(out.status).toBe(MULTIREQ_STATUS_DONE)
    expect(out.totalTokens).toBe(64)
    expect(out.tokens).toEqual(tokens64)
    expect(out.argmaxOut).toEqual(expectedArgmax64)
    expect(out.argmaxOut[63]).toBe(tokens64[63]! + 100)
  })
})
