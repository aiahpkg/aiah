import type { ChildProcess, SpawnOptions } from 'node:child_process'
import { EventEmitter } from 'node:events'
import {
  closeSync,
  existsSync,
  fstatSync,
  ftruncateSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough, Writable } from 'node:stream'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  parseRestoreCacheJobs,
  runRestoreCacheJobs,
} from '../../../../../scripts/boot/metal/restore-caches.mts'
import { writePidfile } from '../../../../../scripts/boot/metal/serve.mts'
import { MetalAdapter } from '../../../../../scripts/boot/metal/serve/adapter.mts'
import type { SpawnLike } from '../../../../../scripts/boot/metal/serve/adapter.mts'
import {
  DEFAULT_CONTEXT,
  ENDOFTEXT_TOKEN_ID,
  MAX_SPEC_DRAFT_LEAD,
  PERSISTENT_REQ_BYTES,
  preadExactSync,
  SAMPLER_HINT_CLEAR_SENTINEL,
  SAMPLER_HINT_COUNT_BYTES,
  SAMPLER_HINT_TOKENS_BYTES,
  SAMPLER_SYNC_BYTES,
  TOKEN_BASE_BYTES,
} from '../../../../../scripts/boot/metal/serve/constants.mts'
import { AdapterError } from '../../../../../scripts/boot/metal/serve/state.mts'
import {
  LineReader,
  TokenizerProcess,
} from '../../../../../scripts/boot/metal/serve/tokenizer.mts'
import type {
  TokenizerChildProcess,
  TokenizerClient,
} from '../../../../../scripts/boot/metal/serve/tokenizer.mts'

function makeRange(length: number, start = 0): number[] {
  return Array.from({ length }, (_, index) => start + index)
}

function makeNoopTokenizer(): TokenizerClient {
  return {
    request: async payload =>
      payload['op'] === 'apply-template'
        ? { prompt: 'rendered' }
        : { ready: true },
    sampleFast: async () => 1,
    sampleSpecFast: async () => [1],
    close: async () => {},
  }
}

interface FakeProcessOptions {
  readonly initialStdout?: string
  readonly onWrite?: (data: string, proc: FakeChildProcess) => void
  readonly onStdinEnd?: (proc: FakeChildProcess) => void
  readonly exitOnKill?: boolean
  readonly exitCodeOnEnd?: number
}

class FakeChildProcess extends EventEmitter implements TokenizerChildProcess {
  readonly stdin: Writable
  readonly stdout: PassThrough
  readonly writes: string[] = []
  readonly killSignals: Array<NodeJS.Signals | number | undefined> = []
  exitCode: number | null = null
  signalCode: NodeJS.Signals | null = null
  killed = false
  // Intentionally undefined so killChildGroup() calls child.kill() instead of process.kill(-pid).
  readonly pid: number | undefined = undefined

  private readonly _exitOnKill: boolean

  constructor(options: FakeProcessOptions = {}) {
    super()
    this._exitOnKill = options.exitOnKill ?? true
    this.stdout = new PassThrough()
    this.stdin = new Writable({
      write: (chunk, _encoding, callback) => {
        const text = Buffer.isBuffer(chunk)
          ? chunk.toString('utf8')
          : String(chunk)
        this.writes.push(text)
        try {
          options.onWrite?.(text, this)
        } catch (error) {
          callback(error instanceof Error ? error : new Error(String(error)))
          return
        }
        callback()
      },
      final: callback => {
        options.onStdinEnd?.(this)
        callback()
      },
    })
    if (
      options.initialStdout !== undefined &&
      options.initialStdout.length > 0
    ) {
      this.stdout.write(options.initialStdout)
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
    this.killSignals.push(signal)
    if (this._exitOnKill) {
      const sig: NodeJS.Signals =
        typeof signal === 'string' ? signal : 'SIGTERM'
      this.finish(null, sig)
    }
    return true
  }
}

function asChildProcess(fake: FakeChildProcess): ChildProcess {
  return fake as unknown as ChildProcess
}

function readSamplerU32Array(
  samplerPath: string,
  offset: number,
  count: number,
): number[] {
  const fd = openSync(samplerPath, 'r')
  try {
    const buf = preadExactSync(fd, count * 4, offset)
    const out: number[] = []
    for (let i = 0; i < count; i++) {
      out.push(buf.readUInt32LE(i * 4))
    }
    return out
  } finally {
    closeSync(fd)
  }
}

function readSamplerBytes(
  samplerPath: string,
  offset: number,
  length: number,
): Buffer {
  const fd = openSync(samplerPath, 'r')
  try {
    return preadExactSync(fd, length, offset)
  } finally {
    closeSync(fd)
  }
}

function parseTelemetryLines(
  stdoutChunks: readonly string[],
): Array<Record<string, unknown>> {
  return stdoutChunks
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
}

interface GuestFixture {
  readonly guestDir: string
  readonly modelPath: string
  readonly cacheDir: string
}

const cleanupPaths: string[] = []
const cleanupAdapters: MetalAdapter[] = []

function createGuestFixture(
  prefix: string,
  modelBytes = 8 * 1024 * 1024,
): GuestFixture {
  const root = mkdtempSync(join(tmpdir(), `aiah-${prefix}-`))
  cleanupPaths.push(root)
  const guestDir = join(root, 'guest')
  const cacheDir = join(root, 'cache')
  const modelPath = join(root, 'model.gguf')
  writeFileSync(modelPath, '')
  const fd = openSync(modelPath, 'r+')
  try {
    ftruncateSync(fd, modelBytes)
  } finally {
    closeSync(fd)
  }
  const elfDir = guestDir
  rmSync(elfDir, { recursive: true, force: true })
  const createdGuestDir = mkdtempSync(join(root, 'guest-'))
  writeFileSync(join(createdGuestDir, 'aiah-metal.elf'), Buffer.from('\x7fELF'))
  return { guestDir: createdGuestDir, modelPath, cacheDir }
}

function registerAdapter(adapter: MetalAdapter): MetalAdapter {
  cleanupAdapters.push(adapter)
  return adapter
}

describe('Metal serve warm guest, telemetry, and tokenizer', () => {
  afterEach(async () => {
    vi.restoreAllMocks()
    while (cleanupAdapters.length > 0) {
      const adapter = cleanupAdapters.pop()
      if (adapter !== undefined) {
        try {
          await adapter.close()
        } catch {}
      }
    }
    while (cleanupPaths.length > 0) {
      const target = cleanupPaths.pop()
      if (target !== undefined) {
        rmSync(target, { recursive: true, force: true })
      }
    }
  })

  it('forwards persistent operation-based tokenizer requests and merges single system message', async () => {
    const calls: Array<readonly [string, Record<string, unknown>]> = []
    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: (op, payload) => {
          calls.push([op, payload])
          return op === 'apply-template'
            ? { prompt: 'rendered' }
            : { tokens: [2, 3] }
        },
      }),
    )

    const tokResp = await adapter.tokenizerRequest('tokenize', { content: 'x' })
    expect(tokResp).toEqual({ tokens: [2, 3] })
    expect(calls).toEqual([['tokenize', { content: 'x' }]])

    calls.length = 0
    const messages = [
      { role: 'system', content: 'Review changes.' },
      { role: 'user', content: 'diff' },
    ]
    const fmt = {
      type: 'json_schema',
      json_schema: { schema: { type: 'object' } },
    }
    const tokens = await adapter.tokenizePrompt(messages, fmt)
    expect(tokens).toEqual([2, 3])
    const prepared = calls[0]![1]['messages'] as Array<Record<string, unknown>>
    expect(prepared.map(m => m['role'])).toEqual(['system', 'user'])
    expect(String(prepared[0]!['content'])).toContain('JSON Schema:')
    expect(messages[0]!['content']).toBe('Review changes.')
    expect(calls[1]).toEqual(['prompt-tokens', {}])
  })

  it('supports LineReader chunking, limits, abort, and TokenizerProcess fast paths + O(1) incremental decode', async () => {
    // 1. LineReader chunked reads, CRLF handling, trailing EOF line, maxBytes, abort, and close.
    const stream = new PassThrough()
    const reader = new LineReader(stream)
    stream.write('first\r\nseg')
    expect(await reader.readLine()).toBe('first')

    const secondPromise = reader.readLine()
    stream.write('ment\nlast-without-nl')
    expect(await secondPromise).toBe('segment')
    stream.end()
    expect(await reader.readLine()).toBe('last-without-nl')
    expect(await reader.readLine()).toBeNull()
    reader.close()

    const limitStream = new PassThrough()
    const limitReader = new LineReader(limitStream)
    limitStream.write('0123456789\n')
    await expect(limitReader.readLine(5)).rejects.toThrow(/maximum length/)
    limitReader.close()

    const abortStream = new PassThrough()
    const abortReader = new LineReader(abortStream)
    const ac = new AbortController()
    const abortedRead = abortReader.readLine(undefined, ac.signal)
    ac.abort(new Error('reader cancelled'))
    await expect(abortedRead).rejects.toThrow('reader cancelled')

    const closePending = abortReader.readLine()
    abortReader.close()
    expect(await closePending).toBeNull()

    // 2. TokenizerProcess spawn, JSON RPC, sampleFast (S\n), and sampleSpecFast (P\n).
    const fakeTokChild = new FakeChildProcess({
      onWrite: (data, proc) => {
        for (const rawLine of data.split('\n')) {
          if (rawLine.length === 0) {
            continue
          }
          if (rawLine === 'S') {
            proc.pushStdout('42\n')
          } else if (rawLine === 'P') {
            proc.pushStdout('10,20,30\n')
          } else {
            const req = JSON.parse(rawLine) as Record<string, unknown>
            if (req['op'] === 'ready') {
              proc.pushStdout('{"ready":true}\n')
            } else if (req['op'] === 'echo') {
              proc.pushStdout(
                `${JSON.stringify({ ok: true, got: req['v'] })}\n`,
              )
            } else if (req['op'] === 'bad') {
              proc.pushStdout('{"error":"boom"}\n')
            }
          }
        }
      },
    })
    const tokProc = await TokenizerProcess.spawn('/bin/tok', '/model.gguf', {
      spawnImpl: () => fakeTokChild,
    })
    try {
      expect(await tokProc.request({ op: 'echo', v: 7 })).toEqual({
        ok: true,
        got: 7,
      })
      await expect(tokProc.request({ op: 'bad' })).rejects.toThrow(AdapterError)
      expect(await tokProc.sampleFast()).toBe(42)
      expect(await tokProc.sampleSpecFast()).toEqual([10, 20, 30])
      expect(fakeTokChild.writes.join('')).toContain('S\nP\n')
    } finally {
      await tokProc.close()
    }
    expect(fakeTokChild.killed).toBe(true)

    // 3. O(1) incremental streaming detokenize produces exact full-decode text without O(N^2) calls.
    const vocabMap = new Map<number, string>()
    for (let i = 1; i < 30; i++) {
      vocabMap.set(i, `w${i} `)
    }
    const decodeLens: number[] = []
    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir: '/tmp/guest',
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            return { prompt: 'user' }
          }
          if (op === 'prompt-tokens') {
            return { tokens: [1, 2, 3] }
          }
          if (op === 'detokenize') {
            const toks = payload['tokens'] as number[]
            decodeLens.push(toks.length)
            return { content: toks.map(t => vocabMap.get(t) ?? '').join('') }
          }
          throw new Error(`unexpected op ${op}`)
        },
      }),
    )

    const outToks = makeRange(16, 10)
    vi.spyOn(adapter, 'generate').mockImplementation(
      async (_tokens, _count, options) => {
        for (let i = 0; i < outToks.length; i++) {
          await options?.onToken?.(outToks.slice(0, i + 1))
        }
        return outToks
      },
    )

    const chunks: string[] = []
    const res = await adapter.completion(
      { messages: [{ role: 'user', content: 'hi' }], stream: true },
      {
        onText: delta => {
          chunks.push(delta)
        },
      },
    )
    const expected = outToks.map(t => vocabMap.get(t) ?? '').join('')
    expect(chunks.join('')).toBe(expected)
    expect(res.text).toBe(expected)
    expect(decodeLens.some(len => len <= 5)).toBe(true)
  })

  it('dedupes repeat templates, caches static probes, and batches draft hint tokenization via <|endoftext|>', async () => {
    const ops: string[] = []
    const initPayloads: Array<Record<string, unknown>> = []

    const fakeTokClient: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        ops.push(op)
        if (op === 'apply-template') {
          return { prompt: '<|im_start|>assistant\n<think>\n' }
        }
        if (op === 'prompt-tokens') {
          return { tokens: [10, 20, 30, 40, 50] }
        }
        if (op === 'tokenize') {
          const parts = String(payload['content']).split('<|endoftext|>')
          const out: number[] = []
          parts.forEach((_part, idx) => {
            if (idx > 0) {
              out.push(ENDOFTEXT_TOKEN_ID)
            }
            out.push(100 + idx, 200 + idx, 300 + idx)
          })
          return { tokens: out }
        }
        if (op === 'init-sampler') {
          initPayloads.push(payload)
          return { ready: true }
        }
        if (op === 'detokenize') {
          return { content: '</think>\n{"v":"a"}' }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => 248_046,
      sampleSpecFast: async () => [248_046],
      close: async () => {},
    }

    const fakeColdSpawn: SpawnLike = () =>
      asChildProcess(
        new FakeChildProcess({
          onStdinEnd: proc => {
            proc.pushStdout('sample\ntoken 248046\n')
            proc.finish(0)
          },
        }),
      )

    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir: '/tmp/guest',
        tokenizer: fakeTokClient,
        spawnImpl: fakeColdSpawn,
        stdoutWrite: () => {},
      }),
    )

    const msgs = [
      { role: 'system', content: 'sys' },
      { role: 'user', content: 'hi' },
    ]
    // First tokenizePrompt issues apply-template + prompt-tokens (2 IPCs).
    expect(await adapter.tokenizePrompt(msgs)).toEqual([10, 20, 30, 40, 50])
    expect(adapter.lastPromptOpensThink).toBe(true)
    expect(ops).toEqual(['apply-template', 'prompt-tokens'])

    // Exact repeat runs 0 IPCs!
    expect(await adapter.tokenizePrompt(msgs)).toEqual([10, 20, 30, 40, 50])
    expect(adapter.lastPromptOpensThink).toBe(true)
    expect(ops).toEqual(['apply-template', 'prompt-tokens'])

    // Static probe caches probe tokens so second call uses 0 IPCs.
    ops.length = 0
    await adapter.staticPrefixCheckpoint(
      msgs,
      null,
      null,
      null,
      true,
      makeRange(40),
    )
    expect(ops).toEqual(['apply-template', 'prompt-tokens'])
    ops.length = 0
    await adapter.staticPrefixCheckpoint(
      msgs,
      null,
      null,
      null,
      true,
      makeRange(40),
    )
    expect(ops).toEqual([])

    // Batch hint tokenization runs 1 tokenize IPC for multiple fragments and passes >= 2 hints!
    ops.length = 0
    const fmt = {
      type: 'json_schema',
      json_schema: {
        name: 'r',
        schema: {
          type: 'object',
          properties: { v: { enum: ['a', 'b'] } },
        },
      },
    }
    await adapter.completion({
      messages: [{ role: 'user', content: 'pick one' }],
      response_format: fmt,
      max_tokens: 4,
    })
    expect(ops.filter(op => op === 'tokenize')).toEqual(['tokenize'])
    expect(initPayloads).toHaveLength(1)
    const hints = initPayloads[0]!['draft_hints'] as number[][]
    expect(Array.isArray(hints)).toBe(true)
    expect(hints.length).toBeGreaterThanOrEqual(2)
  })

  it('records vcpus, isa, PROFILE metrics, and STOPPED_BY_CALLBACK stickiness in telemetry', async () => {
    const cases: Array<{
      stdoutLines: string[]
      expectedVcpus: number
      expectedIsa: string
    }> = [
      {
        stdoutLines: [
          'Gemma weights ready\n',
          'SMP workers ready: 4\n',
          'ISA: avx512-vnni\n',
          'token 7\n',
        ],
        expectedVcpus: 4,
        expectedIsa: 'avx512-vnni',
      },
      {
        stdoutLines: [
          'Gemma weights ready\n',
          'SMP unavailable; using one CPU\n',
          'ISA: avx2-f16c\n',
          'token 7\n',
        ],
        expectedVcpus: 1,
        expectedIsa: 'avx2-f16c',
      },
    ]

    for (const testCase of cases) {
      const stdoutChunks: string[] = []
      const adapter = registerAdapter(
        new MetalAdapter({
          guestDir: 'unused',
          tokenizer: () => ({}),
          stdoutWrite: s => {
            stdoutChunks.push(s)
          },
          spawnImpl: () =>
            asChildProcess(
              new FakeChildProcess({
                onStdinEnd: proc => {
                  proc.pushStdout(testCase.stdoutLines.join(''))
                  proc.finish(0)
                },
              }),
            ),
        }),
      )

      const result = await adapter.generate([1, 2], 1)
      expect(result).toEqual([7])
      const telemetry = parseTelemetryLines(stdoutChunks)
      expect(telemetry).toHaveLength(1)
      expect(telemetry[0]!['vcpus']).toBe(testCase.expectedVcpus)
      expect(telemetry[0]!['isa']).toBe(testCase.expectedIsa)
      expect(telemetry[0]).not.toHaveProperty('profile')
    }

    // PROFILE: parsing converts tenths-of-ms integers to 1-decimal numbers.
    const profileOut: string[] = []
    const profileAdapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: () => ({}),
        stdoutWrite: s => {
          profileOut.push(s)
        },
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                proc.pushStdout(
                  'Gemma weights ready\n' +
                    'SMP workers ready: 4\n' +
                    'ISA: avx512-vnni\n' +
                    'PROFILE: matvec=521 global=284 local=92 prep=43 gelu=31 norm=18\n' +
                    'token 7\n',
                )
                proc.finish(0)
              },
            }),
          ),
      }),
    )
    expect(await profileAdapter.generate([1, 2], 1)).toEqual([7])
    const profileTelemetry = parseTelemetryLines(profileOut)
    expect(profileTelemetry).toHaveLength(1)
    expect(profileTelemetry[0]!['profile']).toEqual({
      matvec: 52.1,
      global: 28.4,
      local: 9.2,
      prep: 4.3,
      gelu: 3.1,
      norm: 1.8,
    })

    // STOPPED_BY_CALLBACK stays sticky even when cold child exits via SIGTERM.
    const stopAdapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: () => ({}),
        stdoutWrite: () => {},
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                proc.pushStdout('token 7\ntoken 8\n')
              },
            }),
          ),
      }),
    )
    const stoppedTokens = await stopAdapter.generate([1, 2], 2, {
      onToken: generated => generated.length === 1,
    })
    expect(stoppedTokens).toEqual([7])

    // prefix_mismatch_at is logged in metal-generation telemetry on miss and omitted on hit.
    const mismatchOut: string[] = []
    const mismatchFixture = createGuestFixture('telemetry-mismatch', 4096)
    const mismatchAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: mismatchFixture.guestDir,
        model: mismatchFixture.modelPath,
        prefixCacheDir: mismatchFixture.cacheDir,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        stdoutWrite: s => {
          mismatchOut.push(s)
        },
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                proc.pushStdout('cache saved: 160\ntoken 7\n')
                proc.finish(0)
              },
            }),
          ),
      }),
    )
    mismatchAdapter.prefixCache.machine.setCache({
      abi: 'qwen35-4b-q6_k-prefix-v5',
      context: DEFAULT_CONTEXT,
      model: mismatchAdapter.prefixCache.prefixModelIdentity,
      checkpoint: 288,
      tokens: makeRange(288),
    })
    const diverged = [...makeRange(173), 8888, ...makeRange(226, 174)]
    const missPlan = mismatchAdapter.prefixCache.plan(diverged, 128)
    expect(missPlan.reuseCheckpoint).toBe(0)
    expect(missPlan.saveCheckpoint).toBe(160)
    await mismatchAdapter.generate(diverged, 1, {
      reuseCheckpoint: missPlan.reuseCheckpoint,
      saveCheckpoint: missPlan.saveCheckpoint,
    })
    const missTelemetry = parseTelemetryLines(mismatchOut)
    expect(missTelemetry).toHaveLength(1)
    expect(missTelemetry[0]!['prefix_mismatch_at']).toBe(173)
  })

  it('reuses persistent warm guest VM, writes TOKEN_BASE/PERSISTENT_REQ layout, and drains early stop', async () => {
    const fixture = createGuestFixture('warm-reuse')
    const writes: string[] = []
    let samplerPath = ''
    let spawnCount = 0
    let reqNum = 0

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      spawnCount += 1
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            writes.push(data)
            if (data === 'go\n') {
              reqNum += 1
              if (reqNum === 1) {
                proc.pushStdout('token 11\ntoken 22\nrequest-done\n')
              } else {
                proc.pushStdout('token 33\ntoken 44\nrequest-done\n')
              }
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: fakeSpawn,
        stdoutWrite: () => {},
      }),
    )

    const out1 = await adapter.generate([1, 2, 3], 2)
    expect(out1).toEqual([11, 22])
    expect(readSamplerBytes(samplerPath, TOKEN_BASE_BYTES, 6)).toEqual(
      Buffer.from('1,2,3\0', 'ascii'),
    )
    expect(readSamplerU32Array(samplerPath, PERSISTENT_REQ_BYTES, 6)).toEqual([
      2, 0, 0, 0, 0, 0,
    ])

    // Second request triggers early stop after token 33 and keeps the warm VM alive.
    const out2 = await adapter.generate([4, 5], 5, {
      onToken: toks => toks.length >= 1,
    })
    expect(out2).toEqual([33])
    expect(spawnCount).toBe(1)
    expect(writes).toEqual(['go\n', 'go\n'])
    expect(
      readSamplerU32Array(samplerPath, PERSISTENT_REQ_BYTES + 20, 1)[0],
    ).toBe(1)
    expect(adapter.warmGuestAlive).toBe(true)

    await adapter.close()
    expect(writes).toContain('quit\n')
    expect(adapter.warmGuestAlive).toBe(false)
  })

  it('handles sample-spec batch accept and mid-batch early stop drain with SAMPLER_SYNC_BYTES', async () => {
    const fixture = createGuestFixture('spec-batch')
    const tokCalls: string[] = []
    let samplerPath = ''
    let reqNum = 0

    const fakeTok: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        tokCalls.push(op)
        if (op === 'init-sampler') {
          return { ready: true }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => {
        tokCalls.push('sample')
        return 10
      },
      sampleSpecFast: async () => {
        tokCalls.push('sample-spec')
        return [20, 30, 40]
      },
      close: async () => {},
    }

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              reqNum += 1
              if (reqNum === 1) {
                proc.pushStdout(
                  'sample\ntoken 10\nsample-spec\ntoken 20\ntoken 30\ntoken 40\nrequest-done\n',
                )
              } else {
                proc.pushStdout(
                  'sample-spec\ntoken 20\ntoken 30\nsample-spec\nrequest-done\n',
                )
              }
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: fakeTok,
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: fakeSpawn,
        stdoutWrite: () => {},
      }),
    )

    const sampler = {
      temperature: 0,
      top_p: 1,
      top_k: 1,
      seed: 0,
      prompt_tokens: [1, 2],
    }
    const out1 = await adapter.generate([1, 2, 3], 4, { sampler })
    expect(out1).toEqual([10, 20, 30, 40])
    expect(tokCalls).toEqual(['init-sampler', 'sample', 'sample-spec'])

    // Second request stops mid-spec-batch after token 20 and drains a follow-up sample-spec cleanly.
    const out2 = await adapter.generate([1, 2, 3], 4, {
      sampler,
      onToken: toks => toks.length >= 1,
    })
    expect(out2).toEqual([20])
    expect(readSamplerU32Array(samplerPath, SAMPLER_SYNC_BYTES, 1)[0]).toBe(1)
    expect(
      readSamplerU32Array(samplerPath, SAMPLER_SYNC_BYTES + 128, 1)[0],
    ).toBe(0)
    expect(adapter.warmGuestAlive).toBe(true)
  })

  it('enforces the MAX_SPEC_DRAFT_LEAD (+63) early-stop sample-spec excess guard', async () => {
    const runEarlyStopWithSpecCount = async (specBatchLen: number) => {
      const fixture = createGuestFixture(`spec-guard-${specBatchLen}`)
      const specTokens = makeRange(specBatchLen, 20)
      const fakeTok: TokenizerClient = {
        request: async payload => {
          if (payload['op'] === 'init-sampler') {
            return { ready: true }
          }
          throw new Error(`unexpected op ${String(payload['op'])}`)
        },
        sampleFast: async () => 10,
        sampleSpecFast: async () => specTokens,
        close: async () => {},
      }
      const fakeSpawn: SpawnLike = () =>
        asChildProcess(
          new FakeChildProcess({
            initialStdout:
              'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
            onWrite: (data, proc) => {
              if (data === 'go\n') {
                proc.pushStdout('sample-spec\ntoken 20\nrequest-done\n')
              } else if (data === 'quit\n') {
                proc.finish(0)
              }
            },
          }),
        )
      const adapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          tokenizer: fakeTok,
          context: DEFAULT_CONTEXT,
          kvmBin: process.execPath,
          devKvmPath: null,
          spawnImpl: fakeSpawn,
          stdoutWrite: () => {},
        }),
      )
      return adapter.generate([1, 2, 3], 128, {
        sampler: {
          temperature: 0,
          top_p: 1,
          top_k: 1,
          seed: 0,
          prompt_tokens: [1, 2],
        },
        onToken: toks => toks.length >= 1,
      })
    }

    expect(MAX_SPEC_DRAFT_LEAD).toBe(63)
    // 64 accepted tokens in a single sample-spec batch, callback stops after 1 -> excess = 63 (allowed).
    expect(await runEarlyStopWithSpecCount(MAX_SPEC_DRAFT_LEAD + 1)).toEqual([
      20,
    ])

    // 65 accepted tokens with 1 emitted -> excess = 64 > 63 (must reject).
    await expect(
      runEarlyStopWithSpecCount(MAX_SPEC_DRAFT_LEAD + 2),
    ).rejects.toThrow('Guest and native sampler token counts differ')
  })

  it('seeds warm guest SAMPLER_HINT_COUNT_BYTES and passes draft_hints to init-sampler on cold warm start', async () => {
    const fixture = createGuestFixture('warm-hints')
    const initPayloads: Array<Record<string, unknown>> = []
    let samplerPath = ''

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              proc.pushStdout('sample\ntoken 248046\nrequest-done\n')
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            return { prompt: 'user' }
          }
          if (op === 'prompt-tokens') {
            return { tokens: [1, 2, 3] }
          }
          if (op === 'tokenize') {
            return { tokens: [10, 20, 30, 40] }
          }
          if (op === 'init-sampler') {
            initPayloads.push(payload)
            return { ready: true }
          }
          if (op === 'sample') {
            return { token: 248_046 }
          }
          if (op === 'detokenize') {
            return { content: '{"verdict":"no finding"}' }
          }
          throw new Error(`unexpected op ${op}`)
        },
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: fakeSpawn,
        stdoutWrite: () => {},
      }),
    )

    const fmt = {
      type: 'json_schema',
      json_schema: {
        name: 'review',
        schema: {
          oneOf: [
            {
              type: 'object',
              properties: { verdict: { const: 'no finding' } },
            },
            {
              type: 'object',
              properties: {
                verdict: { const: 'finding' },
                line: { type: 'integer' },
              },
            },
          ],
        },
      },
    }

    const result = await adapter.completion({
      messages: [{ role: 'user', content: 'review' }],
      response_format: fmt,
      max_tokens: 4,
    })
    expect(result.parsed).toEqual({ verdict: 'no finding' })
    expect(initPayloads).toHaveLength(1)
    expect(initPayloads[0]).toHaveProperty('draft_hints')
    expect(
      (initPayloads[0]!['draft_hints'] as number[][]).length,
    ).toBeGreaterThan(0)

    const hintCount = readSamplerU32Array(
      samplerPath,
      SAMPLER_HINT_COUNT_BYTES,
      1,
    )[0]!
    expect(hintCount).toBeGreaterThan(0)
    const firstHintTokens = readSamplerU32Array(
      samplerPath,
      SAMPLER_HINT_TOKENS_BYTES,
      4,
    )
    expect(firstHintTokens).toEqual([10, 20, 30, 40])
  })

  it('re-writes cached SAMPLER_HINT_TOKENS when returning to a previous hint key after intervening requests', async () => {
    const fixture = createGuestFixture('warm-hint-staleness')
    let samplerPath = ''
    let tokenizeCalls = 0
    let activeOutput = '{"alpha":"yes"}'
    let emitSampleLine = true
    const observedHintCounts: number[] = []
    const observedHintStarts: number[][] = []

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              const count = readSamplerU32Array(
                samplerPath,
                SAMPLER_HINT_COUNT_BYTES,
                1,
              )[0]!
              observedHintCounts.push(count)
              observedHintStarts.push(
                readSamplerU32Array(samplerPath, SAMPLER_HINT_TOKENS_BYTES, 4),
              )
              proc.pushStdout(
                emitSampleLine
                  ? 'sample\ntoken 248046\nrequest-done\n'
                  : 'token 248046\nrequest-done\n',
              )
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            return { prompt: 'user' }
          }
          if (op === 'prompt-tokens') {
            return { tokens: [1, 2, 3] }
          }
          if (op === 'tokenize') {
            tokenizeCalls++
            const content = String(payload['content'] ?? '')
            return {
              tokens: content.includes('"alpha"')
                ? [101, 102, 103, 104]
                : [201, 202, 203, 204],
            }
          }
          if (op === 'init-sampler') {
            return { ready: true }
          }
          if (op === 'sample') {
            return { token: 248_046 }
          }
          if (op === 'detokenize') {
            return { content: activeOutput }
          }
          throw new Error(`unexpected op ${op}`)
        },
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: fakeSpawn,
        stdoutWrite: () => {},
      }),
    )

    const fmtA = {
      type: 'json_schema',
      json_schema: {
        name: 'schema_a',
        schema: {
          type: 'object',
          properties: { alpha: { const: 'yes' } },
          required: ['alpha'],
        },
      },
    }
    const fmtB = {
      type: 'json_schema',
      json_schema: {
        name: 'schema_b',
        schema: {
          type: 'object',
          properties: { beta: { const: 'no' } },
          required: ['beta'],
        },
      },
    }

    // Call 1: Schema A -> tokenizes A and seeds SAMPLER_HINT_TOKENS with A.
    await adapter.completion({
      messages: [{ role: 'user', content: 'req 1' }],
      response_format: fmtA,
      max_tokens: 4,
    })
    const callsAfterA = tokenizeCalls
    expect(callsAfterA).toBeGreaterThan(0)
    expect(observedHintCounts[0]).toBeGreaterThan(0)
    expect(observedHintStarts[0]).toEqual([101, 102, 103, 104])

    // Call 2: Same Schema A -> cache hit, skips re-writing SAMPLER_HINT_TOKENS (count=0) and 0 IPC.
    await adapter.completion({
      messages: [{ role: 'user', content: 'req 2' }],
      response_format: fmtA,
      max_tokens: 4,
    })
    expect(tokenizeCalls).toBe(callsAfterA)
    expect(observedHintCounts[1]).toBe(0)

    // Call 3: Different Schema B -> overwrites SAMPLER_HINT_TOKENS with B.
    activeOutput = '{"beta":"no"}'
    await adapter.completion({
      messages: [{ role: 'user', content: 'req 3' }],
      response_format: fmtB,
      max_tokens: 4,
    })
    const callsAfterB = tokenizeCalls
    expect(callsAfterB).toBeGreaterThan(callsAfterA)
    expect(observedHintCounts[2]).toBeGreaterThan(0)
    expect(observedHintStarts[2]).toEqual([201, 202, 203, 204])

    // Call 4: Back to Schema A -> re-writes cached A into SAMPLER_HINT_TOKENS with 0 extra tokenize IPC!
    activeOutput = '{"alpha":"yes"}'
    await adapter.completion({
      messages: [{ role: 'user', content: 'req 4' }],
      response_format: fmtA,
      max_tokens: 4,
    })
    expect(tokenizeCalls).toBe(callsAfterB)
    expect(observedHintCounts[3]).toBeGreaterThan(0)
    expect(observedHintStarts[3]).toEqual([101, 102, 103, 104])

    // Call 5: Empty hints (plain chat) after hinted request -> writes SAMPLER_HINT_CLEAR_SENTINEL to clear kernel draft_hint_count.
    activeOutput = 'hello'
    emitSampleLine = false
    await adapter.completion({
      messages: [{ role: 'user', content: 'plain chat without hints' }],
      max_tokens: 4,
    })
    expect(tokenizeCalls).toBe(callsAfterB)
    expect(observedHintCounts[4]).toBe(SAMPLER_HINT_CLEAR_SENTINEL)

    // Call 6: Consecutive empty hints -> already cleared, writes 0 (no redundant clear).
    await adapter.completion({
      messages: [{ role: 'user', content: 'another plain chat' }],
      max_tokens: 4,
    })
    expect(tokenizeCalls).toBe(callsAfterB)
    expect(observedHintCounts[5]).toBe(0)

    // Call 7: Schema A again after empty hints -> re-writes cached A with 0 extra tokenize IPC!
    activeOutput = '{"alpha":"yes"}'
    emitSampleLine = true
    await adapter.completion({
      messages: [{ role: 'user', content: 'req 7' }],
      response_format: fmtA,
      max_tokens: 4,
    })
    expect(tokenizeCalls).toBe(callsAfterB)
    expect(observedHintCounts[6]).toBeGreaterThan(0)
    expect(observedHintStarts[6]).toEqual([101, 102, 103, 104])
  })

  it('skips Slot 0 checkpoint on RAM slot hit (guestSaveCheckpoint=0) and parses spec-stats', async () => {
    const fixture = createGuestFixture('skip-slot0')
    const stdoutChunks: string[] = []
    let samplerPath = ''

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              proc.pushStdout(
                'cache restored: 288\nspec-stats 4 9\ntoken 11\ntoken 22\nrequest-done\n',
              )
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: fakeSpawn,
        stdoutWrite: s => {
          stdoutChunks.push(s)
        },
      }),
    )

    const toksA = makeRange(300, 100)
    // > 1024 tokens so B lands in Slot 0 (not a RAM slot), letting us verify skipSlot0Save preserves Slot 0.
    const toksB = makeRange(1056, 2000)

    // Populate RAM slot 1 with A, and Slot 0 with B.
    adapter.prefixCache.plan(toksA)
    adapter.prefixCache.machine.markStarted()
    adapter.prefixCache.machine.markSaved()
    await adapter.prefixCache.commitPrefixCache()

    adapter.prefixCache.plan(toksB)
    adapter.prefixCache.machine.markStarted()
    adapter.prefixCache.machine.markSaved()
    await adapter.prefixCache.commitPrefixCache()

    // Hit RAM slot 1 with exact aligned length (288) -> must pass guestSaveCheckpoint=0 to guest!
    const queryA = [...toksA.slice(0, 288), 999, 998]
    const plan = adapter.prefixCache.plan(queryA)
    expect(plan.reuseCheckpoint).toBe(288)
    expect(plan.saveCheckpoint).toBe(288)
    expect(plan.reuseSlot).toBe(1)
    expect(plan.skipSlot0Save).toBe(true)
    expect(plan.skipSlot0).toBe(false)

    const out = await adapter.generate(queryA, 2, {
      reuseCheckpoint: plan.reuseCheckpoint,
      saveCheckpoint: plan.saveCheckpoint,
    })
    expect(out).toEqual([11, 22])

    const req = readSamplerU32Array(samplerPath, PERSISTENT_REQ_BYTES, 14)
    // Field 3: reuseCheckpoint (288), Field 4: guestSaveCheckpoint (0), Field 6: reuseSlot (1), Field 13: skipSlot0 (0).
    expect(req[3]).toBe(288)
    expect(req[4]).toBe(0)
    expect(req[6]).toBe(1)
    expect(req[13]).toBe(0)

    const telemetry = parseTelemetryLines(stdoutChunks)
    expect(telemetry).toHaveLength(1)
    expect(telemetry[0]!['saved_prefix_tokens']).toBe(288)
    expect(telemetry[0]!['spec_events']).toBe(4)
    expect(telemetry[0]!['spec_accepted_drafts']).toBe(9)
    expect(telemetry[0]!['reuse_slot']).toBe(1)

    adapter.prefixCache.machine.markStarted()
    adapter.prefixCache.machine.markSaved()
    await adapter.prefixCache.commitPrefixCache()
    // Slot 0 still holds B because guest skipped model_checkpoint(0).
    expect(adapter.prefixCache.cache?.tokens).toEqual(toksB.slice(0, 1040))
  })

  it('packs skipSlot0=1 at PersistentRequest+52 for RAM-slot-only saves and invalidates Slot 0 on commit', async () => {
    const fixture = createGuestFixture('skip-slot0-wire')
    let samplerPath = ''

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              const req = readSamplerU32Array(
                samplerPath,
                PERSISTENT_REQ_BYTES,
                14,
              )
              const reuse = req[3]!
              const save = req[4]!
              let out = ''
              if (reuse > 0) {
                out += `cache restored: ${reuse}\n`
              }
              if (save > 0) {
                out += `cache saved: ${save}\n`
              }
              out += 'token 7\nrequest-done\n'
              proc.pushStdout(out)
            } else if (data.startsWith('sync-file-out ')) {
              const lines = data.trimEnd().split('\n')
              const outPath = lines[0]!.slice('sync-file-out '.length)
              let totalBytes = 0
              for (let i = 1; i < lines.length - 1; i++) {
                const parts = lines[i]!.split(' ')
                totalBytes += Number.parseInt(parts[1]!, 10)
              }
              writeFileSync(outPath, Buffer.alloc(totalBytes, 0x11))
              proc.pushStdout('synced\n')
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        prefixCacheDir: fixture.cacheDir,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: fakeSpawn,
        stdoutWrite: () => {},
      }),
    )

    // Seed Slot 0 at 544 tokens (persistNextCommit=true -> skipSlot0=0).
    const reviewToks = makeRange(560, 100)
    const pSeed = adapter.prefixCache.plan(reviewToks)
    expect(pSeed.skipSlot0).toBe(false)
    await adapter.generate(reviewToks, 1, {
      reuseCheckpoint: pSeed.reuseCheckpoint,
      saveCheckpoint: pSeed.saveCheckpoint,
    })
    const reqSeed = readSamplerU32Array(samplerPath, PERSISTENT_REQ_BYTES, 14)
    expect(reqSeed[4]).toBe(544)
    expect(reqSeed[13]).toBe(0)
    adapter.prefixCache.machine.markStarted()
    adapter.prefixCache.machine.markSaved()
    await adapter.prefixCache.commitPrefixCache()

    // Clear RAM slots to simulate fresh warm boot that hydrated Slot 0 from disk.
    adapter.prefixCache.ramPrefixSlots.clear()

    // Call 1: exact Slot 0 hit (reuse=544, save=544, reuseSlot=0) -> saveRamSlot=0, skipSlot0=0.
    const pCall1 = adapter.prefixCache.plan([
      ...reviewToks.slice(0, 544),
      901,
      902,
    ])
    expect(pCall1.reuseSlot).toBe(0)
    expect(pCall1.saveRamSlot).toBe(0)
    expect(pCall1.skipSlot0).toBe(false)
    await adapter.generate([...reviewToks.slice(0, 544), 901, 902], 1, {
      reuseCheckpoint: pCall1.reuseCheckpoint,
      saveCheckpoint: pCall1.saveCheckpoint,
    })
    const reqCall1 = readSamplerU32Array(samplerPath, PERSISTENT_REQ_BYTES, 14)
    expect(reqCall1[3]).toBe(544)
    expect(reqCall1[4]).toBe(544)
    expect(reqCall1[7]).toBe(0)
    expect(reqCall1[13]).toBe(0)
    adapter.prefixCache.machine.markStarted()
    adapter.prefixCache.machine.markSaved()
    await adapter.prefixCache.commitPrefixCache()
    expect(adapter.prefixCache.cache?.checkpoint).toBe(544)

    // Call 2: RAM-slot-only save (save=240, saveRamSlot=1, !persistNextCommit) -> guestSaveCheckpoint=240, skipSlot0=1.
    const call2Toks = makeRange(250, 4000)
    const pCall2 = adapter.prefixCache.plan(call2Toks)
    expect(pCall2.saveCheckpoint).toBe(240)
    expect(pCall2.saveRamSlot).toBe(1)
    expect(pCall2.skipSlot0).toBe(true)
    await adapter.generate(call2Toks, 1, {
      reuseCheckpoint: pCall2.reuseCheckpoint,
      saveCheckpoint: pCall2.saveCheckpoint,
    })
    const reqCall2 = readSamplerU32Array(samplerPath, PERSISTENT_REQ_BYTES, 14)
    expect(reqCall2[4]).toBe(240)
    expect(reqCall2[7]).toBe(1)
    expect(reqCall2[13]).toBe(1)
    adapter.prefixCache.machine.markStarted()
    adapter.prefixCache.machine.markSaved()
    await adapter.prefixCache.commitPrefixCache()
    expect(adapter.prefixCache.cache).toBeNull()
    expect(adapter.prefixCache.ramPrefixSlots.get(1)?.checkpoint).toBe(240)
  })

  it('streams sync-file-out with async persist, joins on close(), and hydrates sync-file-in on preboot', async () => {
    const fixture = createGuestFixture('batch-sync')
    const writesOut: string[] = []

    const spawnOut: SpawnLike = () =>
      asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'quit\n') {
              proc.finish(0)
              return
            }
            writesOut.push(data)
            if (data.startsWith('sync-file-out ')) {
              const lines = data.trimEnd().split('\n')
              const outPath = lines[0]!.slice('sync-file-out '.length)
              let totalBytes = 0
              for (let i = 1; i < lines.length - 1; i++) {
                const parts = lines[i]!.split(' ')
                totalBytes += Number.parseInt(parts[1]!, 10)
              }
              writeFileSync(outPath, Buffer.alloc(totalBytes, 0x33))
              proc.pushStdout('synced\n')
            }
          },
        }),
      )

    const adapter1 = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
        asyncPersist: true,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: spawnOut,
      }),
    )

    // Boot warm guest so sync-file-out runs against live warm proc.
    const preboot1 = adapter1.startWarmGuestBackground()
    expect(preboot1).not.toBeNull()
    await preboot1
    expect(adapter1.warmGuestAlive).toBe(true)

    const tokens = makeRange(160, 100)
    adapter1.prefixCache.plan(tokens)
    adapter1.prefixCache.machine.markStarted()
    adapter1.prefixCache.machine.markSaved()
    await adapter1.prefixCache.commitPrefixCache()

    // Single direct sync-file-out command into a temp file (skipping high-ram double copy).
    expect(writesOut).toHaveLength(1)
    expect(writesOut[0]!.startsWith('sync-file-out ')).toBe(true)
    expect(writesOut[0]!.includes('.prefix-cache.bin.')).toBe(true)
    expect(writesOut[0]!.endsWith('\nend\n')).toBe(true)

    // close() must join the background flush promise before returning.
    await adapter1.close()
    const metaPath = join(fixture.cacheDir, 'prefix-cache.json')
    const binPath = join(fixture.cacheDir, 'prefix-cache.bin')
    expect(existsSync(metaPath)).toBe(true)
    expect(existsSync(binPath)).toBe(true)

    // Second adapter defers binary load for warm guest and uses sync-file-in during background preboot.
    const writesIn: string[] = []
    const spawnIn: SpawnLike = () =>
      asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'quit\n') {
              proc.finish(0)
              return
            }
            writesIn.push(data)
            if (data.startsWith('sync-file-in ')) {
              proc.pushStdout('synced\n')
            }
          },
        }),
      )

    const adapter2 = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: spawnIn,
      }),
    )

    expect(adapter2.prefixCache.deferredPrefixBin).not.toBeNull()
    const bootPromise = adapter2.startWarmGuestBackground()
    expect(bootPromise).not.toBeNull()
    await bootPromise
    expect(adapter2.warmGuestAlive).toBe(true)
    expect(adapter2.prefixCache.deferredPrefixBin).toBeNull()
    expect(writesIn).toHaveLength(1)
    expect(writesIn[0]!.startsWith(`sync-file-in 144 ${binPath}\n`)).toBe(true)
    expect(writesIn[0]!.endsWith('\nend\n')).toBe(true)
  })

  it('auto-detects draft.gguf, wires --draft-fd/--draft-bytes/draft_bytes=, parses draft-stats, and honors disable override', async () => {
    const fixture = createGuestFixture('draft-detect')
    const draftPath = join(fixture.guestDir, 'draft.gguf')
    const draftBytes = 123_456
    writeFileSync(draftPath, Buffer.alloc(draftBytes))

    // 1. Auto-detects <guestDir>/draft.gguf and passes --draft-fd, --draft-bytes, stdio fds, and draft_bytes=.
    let capturedArgs: string[] = []
    let capturedFds: number[] = []
    const stdout1: string[] = []

    const spawnWithDraft: SpawnLike = (_cmd, args, options: SpawnOptions) => {
      capturedArgs = [...args]
      const stdio = Array.isArray(options.stdio) ? options.stdio : []
      capturedFds = stdio
        .slice(3)
        .filter((entry): entry is number => typeof entry === 'number')
      // Both host fds must be open during spawn().
      for (const fd of capturedFds) {
        expect(fstatSync(fd).size).toBeGreaterThanOrEqual(0)
      }
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              proc.pushStdout(
                'spec-stats 2 5\ndraft-stats 7 14 21\ntoken 11\ntoken 22\nrequest-done\n',
              )
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: spawnWithDraft,
        stdoutWrite: s => {
          stdout1.push(s)
        },
        env: {},
      }),
    )

    expect(adapter.draftModelPath).toBe(draftPath)
    expect(await adapter.generate([1, 2, 3], 2)).toEqual([11, 22])

    expect(capturedArgs).toContain('--draft-fd')
    expect(capturedArgs).toContain('--draft-bytes')
    expect(capturedArgs[capturedArgs.indexOf('--draft-fd') + 1]).toBe('4')
    expect(
      Number(capturedArgs[capturedArgs.indexOf('--draft-bytes') + 1]),
    ).toBe(draftBytes)
    expect(capturedFds).toHaveLength(2)
    const cmdline = capturedArgs[capturedArgs.indexOf('--cmdline') + 1]!
    expect(cmdline.split(' ')).toContain(`draft_bytes=${draftBytes}`)
    // Verify draft fd was closed cleanly in finally after spawn().
    expect(() => fstatSync(capturedFds[1]!)).toThrow()

    const telemetry1 = parseTelemetryLines(stdout1)
    expect(telemetry1).toHaveLength(1)
    expect(telemetry1[0]!['draft_events']).toBe(7)
    expect(telemetry1[0]!['draft_accepted']).toBe(14)
    expect(telemetry1[0]!['draft_drafted']).toBe(21)
    expect(telemetry1[0]!['spec_events']).toBe(2)
    expect(telemetry1[0]!['spec_accepted_drafts']).toBe(5)
    await adapter.close()

    // 2. AIAH_METAL_DISABLE_DRAFT=true disables auto-detection and omits draft flags/cmdline/telemetry.
    let disabledArgs: string[] = []
    let disabledFds: number[] = []
    const stdout2: string[] = []

    const spawnDisabled: SpawnLike = (_cmd, args, options: SpawnOptions) => {
      disabledArgs = [...args]
      const stdio = Array.isArray(options.stdio) ? options.stdio : []
      disabledFds = stdio
        .slice(3)
        .filter((entry): entry is number => typeof entry === 'number')
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              proc.pushStdout('token 11\nrequest-done\n')
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const disabledAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: spawnDisabled,
        stdoutWrite: s => {
          stdout2.push(s)
        },
        env: { AIAH_METAL_DISABLE_DRAFT: 'true' },
      }),
    )

    expect(disabledAdapter.draftModelPath).toBeNull()
    expect(await disabledAdapter.generate([1, 2, 3], 1)).toEqual([11])
    expect(disabledArgs).not.toContain('--draft-fd')
    expect(disabledArgs).not.toContain('--draft-bytes')
    expect(disabledFds).toHaveLength(1)
    const cmdline2 = disabledArgs[disabledArgs.indexOf('--cmdline') + 1]!
    expect(cmdline2).not.toContain('draft_bytes=')

    const telemetry2 = parseTelemetryLines(stdout2)
    expect(telemetry2).toHaveLength(1)
    expect(telemetry2[0]).not.toHaveProperty('draft_events')
    expect(telemetry2[0]).not.toHaveProperty('draft_accepted')
    expect(telemetry2[0]).not.toHaveProperty('draft_drafted')
  })

  it('parses draft-stats during early-stop drain', async () => {
    const fixture = createGuestFixture('draft-drain')
    const stdoutChunks: string[] = []

    const fakeSpawn: SpawnLike = () =>
      asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              proc.pushStdout('token 11\ndraft-stats 3 6 9\nrequest-done\n')
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: fakeSpawn,
        stdoutWrite: s => {
          stdoutChunks.push(s)
        },
      }),
    )

    const out = await adapter.generate([1, 2, 3], 4, {
      onToken: toks => toks.length >= 1,
    })
    expect(out).toEqual([11])

    const telemetry = parseTelemetryLines(stdoutChunks)
    expect(telemetry).toHaveLength(1)
    expect(telemetry[0]!['draft_events']).toBe(3)
    expect(telemetry[0]!['draft_accepted']).toBe(6)
    expect(telemetry[0]!['draft_drafted']).toBe(9)
  })

  it('gives mtp.bin precedence over draft.gguf and respects AIAH_METAL_DISABLE_DRAFT', async () => {
    const fixture = createGuestFixture('mtp-precedence')
    const mtpPath = join(fixture.guestDir, 'mtp.bin')
    const draftPath = join(fixture.guestDir, 'draft.gguf')
    const mtpBytes = 65_536
    const draftBytes = 123_456
    writeFileSync(
      mtpPath,
      Buffer.concat([Buffer.from('MTP1'), Buffer.alloc(mtpBytes - 4)]),
    )
    writeFileSync(
      draftPath,
      Buffer.concat([Buffer.from('GGUF'), Buffer.alloc(draftBytes - 4)]),
    )

    // 1. mtp.bin takes precedence over draft.gguf.
    let capturedArgs: string[] = []
    const fakeSpawn: SpawnLike = (_cmd, args) => {
      capturedArgs = [...args]
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              proc.pushStdout('token 11\nrequest-done\n')
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: fakeSpawn,
        stdoutWrite: () => {},
        env: {},
      }),
    )

    expect(adapter.draftModelPath).toBe(mtpPath)
    expect(adapter.isMtpActive()).toBe(true)
    expect(await adapter.generate([1, 2, 3], 1)).toEqual([11])
    expect(
      Number(capturedArgs[capturedArgs.indexOf('--draft-bytes') + 1]),
    ).toBe(mtpBytes)
    const cmdline = capturedArgs[capturedArgs.indexOf('--cmdline') + 1]!
    expect(cmdline.split(' ')).toContain(`draft_bytes=${mtpBytes}`)
    await adapter.close()

    // 2. AIAH_METAL_DISABLE_DRAFT=true disables mtp.bin auto-detection.
    const disabled = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        env: { AIAH_METAL_DISABLE_DRAFT: 'true' },
      }),
    )
    expect(disabled.draftModelPath).toBeNull()
    expect(disabled.isMtpActive()).toBe(false)
    await disabled.close()

    // 3. Falls back to draft.gguf when mtp.bin is absent.
    unlinkSync(mtpPath)
    const fallback = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        env: {},
      }),
    )
    expect(fallback.draftModelPath).toBe(draftPath)
    expect(fallback.isMtpActive()).toBe(false)
  })

  it('sets write_logits=0 for pure greedy sampler and 1 for non-greedy or penalized samplers', async () => {
    const fixture = createGuestFixture('write-logits')
    let samplerPath = ''
    let nextWithSampler = false

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              proc.pushStdout(
                nextWithSampler
                  ? 'sample\ntoken 42\nrequest-done\n'
                  : 'token 42\nrequest-done\n',
              )
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: op => (op === 'sample' ? { token: 42 } : { ready: true }),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: fakeSpawn,
        stdoutWrite: () => {},
      }),
    )

    const cases: Array<readonly [Record<string, unknown> | null, number]> = [
      [null, 0],
      [
        {
          temperature: 0,
          top_k: 1,
          presence_penalty: 0,
          frequency_penalty: 0,
        },
        0,
      ],
      [
        {
          temperature: 0.7,
          top_k: 40,
          presence_penalty: 0,
          frequency_penalty: 0,
        },
        1,
      ],
      [
        {
          temperature: 0,
          top_k: 1,
          presence_penalty: 0.5,
          frequency_penalty: 0,
        },
        1,
      ],
    ]

    for (const [samplerCfg, expectedWriteLogits] of cases) {
      nextWithSampler = samplerCfg !== null
      expect(
        await adapter.generate([1, 2, 3], 1, { sampler: samplerCfg }),
      ).toEqual([42])
      const req = readSamplerU32Array(samplerPath, PERSISTENT_REQ_BYTES, 13)
      expect(req[12]).toBe(expectedWriteLogits)
    }
  })

  it('overlaps startWarmGuestBackground with TokenizerProcess initialization', async () => {
    const fixture = createGuestFixture('overlap-init', 4096)
    const events: string[] = []

    vi.spyOn(
      MetalAdapter.prototype,
      'startWarmGuestBackground',
    ).mockImplementation(() => {
      events.push('warm-start')
      return null
    })

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizerBin: 'unused-tokenizer',
        tokenizerFactory: async () => {
          events.push('tokenizer-init')
          return makeNoopTokenizer()
        },
        context: DEFAULT_CONTEXT,
        startWarmGuest: true,
      }),
    )

    expect(events).toEqual(['warm-start', 'tokenizer-init'])
    await adapter.close()
  })

  it('orders tokenizer before stage-file wait, refreshes mtp.bin and model identity, enforces timeout, and writes pidfile atomically', async () => {
    const fixture = createGuestFixture('stage-wait')
    const stageFile = join(fixture.guestDir, '.staged-ready')
    const pidFile = join(fixture.guestDir, 'nested', 'serve.pid')

    // 1. Atomic writePidfile creates parent dirs and leaves no temp files.
    writePidfile(pidFile)
    expect(readFileSync(pidFile, 'utf8')).toBe(`${process.pid}\n`)
    expect(readdirSync(join(fixture.guestDir, 'nested'))).toEqual(['serve.pid'])

    // 2. Stage-file ordering: tokenizer starts BEFORE stage file, then mtp.bin & model.gguf update, then warm guest starts.
    const initialModelStat = statSync(fixture.modelPath, { bigint: true })
    const events: Array<readonly [string, boolean]> = []
    let stageTimer: ReturnType<typeof setTimeout> | null = null

    vi.spyOn(
      MetalAdapter.prototype,
      'startWarmGuestBackground',
    ).mockImplementation(function (this: MetalAdapter) {
      events.push(['warm_started', this.isMtpActive()])
      return null
    })

    try {
      const adapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          tokenizerBin: 'unused-tokenizer',
          tokenizerFactory: async () => {
            events.push(['tokenizer_started', existsSync(stageFile)])
            stageTimer = setTimeout(() => {
              writeFileSync(
                join(fixture.guestDir, 'mtp.bin'),
                Buffer.concat([Buffer.from('MTP1'), Buffer.alloc(60)]),
              )
              // Grow model.gguf to simulate download-model updating ranges 1..N.
              const fd = openSync(fixture.modelPath, 'r+')
              try {
                ftruncateSync(fd, Number(initialModelStat.size) + 4096)
              } finally {
                closeSync(fd)
              }
              events.push(['stage_written', true])
              writeFileSync(stageFile, 'ok\n', 'utf8')
            }, 40)
            return makeNoopTokenizer()
          },
          context: DEFAULT_CONTEXT,
          startWarmGuest: true,
          waitForStageFile: stageFile,
          stageWaitTimeoutMs: 5000,
          env: {},
        }),
      )

      expect(events).toEqual([
        ['tokenizer_started', false],
        ['stage_written', true],
        ['warm_started', true],
      ])
      expect(adapter.draftModelPath).toBe(join(fixture.guestDir, 'mtp.bin'))
      expect(adapter.isMtpActive()).toBe(true)
      const refreshedIdentity = adapter.prefixCache.prefixModelIdentity
      expect(Array.isArray(refreshedIdentity)).toBe(true)
      expect((refreshedIdentity as readonly bigint[])[2]).toBe(
        initialModelStat.size + 4096n,
      )
      await adapter.close()
    } finally {
      if (stageTimer !== null) {
        clearTimeout(stageTimer)
      }
    }

    // 3. Timeout path rejects cleanly when stage file never appears.
    const missingStage = join(fixture.guestDir, '.never-created')
    await expect(
      MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizerBin: 'unused-tokenizer',
        tokenizerFactory: async () => makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        waitForStageFile: missingStage,
        stageWaitTimeoutMs: 50,
      }),
    ).rejects.toThrow(/Timed out waiting for stage file/)
  })

  it('computes aligned staticPrefixCheckpoint with empty user probe, saves static checkpoint, and preserves disk on hit', async () => {
    // 1. staticPrefixCheckpoint aligned LCP + Qwen3.5 empty user turn probe.
    const staticPrefix = makeRange(300)
    const staticTokens = [...staticPrefix, 9001, 9002, 9003]
    const fullTokens = [...staticPrefix, ...makeRange(200, 5000)]
    const seen: Array<Array<Record<string, unknown>>> = []

    const probeAdapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            const msgs = payload['messages'] as Array<Record<string, unknown>>
            if (!msgs.some(m => m['role'] === 'user')) {
              throw new AdapterError(
                'No user query found in messages.',
                502,
                'tokenizer_error',
              )
            }
            seen.push(msgs)
            return { prompt: 'rendered' }
          }
          const last = seen[seen.length - 1]!
          const lastMsg = last[last.length - 1]!
          if (lastMsg['role'] === 'user' && lastMsg['content'] === '') {
            return { tokens: staticTokens }
          }
          return { tokens: fullTokens }
        },
      }),
    )

    const messages = [
      { role: 'system', content: 'static system instructions' },
      { role: 'user', content: 'PR diff' },
    ]
    // 300 common tokens rounds down to 288 (18 * 16).
    expect(
      await probeAdapter.staticPrefixCheckpoint(
        messages,
        null,
        null,
        null,
        true,
        fullTokens,
      ),
    ).toBe(288)
    expect(seen[seen.length - 1]).toEqual([
      { role: 'system', content: 'static system instructions' },
      { role: 'user', content: '' },
    ])

    // Exact multiple of 16 across entire prompt still leaves >= 1 suffix token.
    const exactMultiple = makeRange(256)
    expect(
      await probeAdapter.staticPrefixCheckpoint(
        [{ role: 'system', content: 'only system' }],
        null,
        null,
        null,
        true,
        exactMultiple,
      ),
    ).toBe(240)

    // User-only prompt without tools or response_format has no static prefix.
    expect(
      await probeAdapter.staticPrefixCheckpoint(
        [{ role: 'user', content: 'hello' }],
        null,
        null,
        null,
        true,
        fullTokens,
      ),
    ).toBe(0)

    // User-only prompt WITH tools probes with a synthetic empty user turn.
    const tools = [
      {
        type: 'function' as const,
        function: {
          name: 'read_file',
          description: 'Read',
          parameters: {},
          strict: false,
        },
      },
    ]
    seen.length = 0
    expect(
      await probeAdapter.staticPrefixCheckpoint(
        [{ role: 'user', content: 'hello' }],
        null,
        tools,
        null,
        true,
        fullTokens,
      ),
    ).toBe(288)
    expect(seen[seen.length - 1]).toEqual([{ role: 'user', content: '' }])

    // 2. End-to-end completion() threads staticPrefixCheckpoint on cold miss and preserves disk on hit.
    const fixture = createGuestFixture('static-cp', 4096)
    const run1Tokens = makeRange(500)
    const run2Tokens = [...makeRange(288), ...makeRange(490 - 288, 7000)]

    const adapter1 = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
      }),
    )
    vi.spyOn(adapter1, 'tokenizePrompt').mockImplementation(async msgs => {
      const list = msgs as Array<Record<string, unknown>>
      const last = list[list.length - 1]
      if (last?.['role'] === 'user' && last['content'] === '') {
        return [...makeRange(300), 9999]
      }
      return run1Tokens
    })
    const plans1: Array<readonly [number, number]> = []
    vi.spyOn(adapter1, 'generate').mockImplementation(
      async (_tokens, _count, options) => {
        plans1.push([
          options?.reuseCheckpoint ?? 0,
          options?.saveCheckpoint ?? 0,
        ])
        return [7, 1]
      },
    )
    vi.spyOn(adapter1, 'decode').mockResolvedValue('ok')

    await adapter1.completion({
      messages: [
        { role: 'system', content: 'sys' },
        { role: 'user', content: 'diff 1' },
      ],
      max_tokens: 4,
    })
    expect(plans1).toEqual([[0, 288]])
    await adapter1.close()

    const metaPath = join(fixture.cacheDir, 'prefix-cache.json')
    const binPath = join(fixture.cacheDir, 'prefix-cache.bin')
    const meta1 = JSON.parse(readFileSync(metaPath, 'utf8')) as Record<
      string,
      unknown
    >
    expect(meta1['checkpoint']).toBe(288)
    expect(meta1['tokens']).toEqual(run1Tokens.slice(0, 288))
    const binMtimeBefore = statSync(binPath, { bigint: true }).mtimeNs

    // Second fresh adapter hits 288 from disk, advances RAM checkpoint to 480, and preserves disk at 288.
    const adapter2 = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
      }),
    )
    vi.spyOn(adapter2, 'tokenizePrompt').mockResolvedValue(run2Tokens)
    const plans2: Array<readonly [number, number]> = []
    vi.spyOn(adapter2, 'generate').mockImplementation(
      async (_tokens, _count, options) => {
        plans2.push([
          options?.reuseCheckpoint ?? 0,
          options?.saveCheckpoint ?? 0,
        ])
        return [7, 1]
      },
    )
    vi.spyOn(adapter2, 'decode').mockResolvedValue('ok')

    await adapter2.completion({
      messages: [
        { role: 'system', content: 'sys' },
        { role: 'user', content: 'diff 2' },
      ],
      max_tokens: 4,
    })
    expect(plans2).toEqual([[288, 480]])
    expect(adapter2.prefixCache.cache?.checkpoint).toBe(480)
    const metaAfter = JSON.parse(readFileSync(metaPath, 'utf8')) as Record<
      string,
      unknown
    >
    expect(metaAfter['checkpoint']).toBe(288)
    expect(metaAfter['tokens']).toEqual(run1Tokens.slice(0, 288))
    expect(statSync(binPath, { bigint: true }).mtimeNs).toBe(binMtimeBefore)
  })

  it('decouples warm guest boot from AIAH_METAL_PREFIX_READY_FILE and waits right before hydration', async () => {
    const fixture = createGuestFixture('prefix-ready')
    const prefixReadyFile = join(fixture.cacheDir, '.prefix-ready')

    // First persist a valid prefix-cache.bin + prefix-cache.json to fixture.cacheDir.
    const seedAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
      }),
    )
    const cachedTokens = makeRange(160, 100)
    seedAdapter.prefixCache.plan(cachedTokens)
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()
    await seedAdapter.close()

    const events: string[] = []
    const syncWrites: string[] = []
    let releaseTimer: ReturnType<typeof setTimeout> | null = null

    const spawnWarm: SpawnLike = () => {
      events.push(`warm-spawned:ready=${existsSync(prefixReadyFile)}`)
      releaseTimer = setTimeout(() => {
        events.push('prefix-ready-written')
        writeFileSync(prefixReadyFile, 'ok\n', 'utf8')
      }, 45)
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'quit\n') {
              proc.finish(0)
              return
            }
            syncWrites.push(data)
            if (data.startsWith('sync-file-in ')) {
              events.push(`sync-file-in:ready=${existsSync(prefixReadyFile)}`)
              proc.pushStdout('synced\n')
            }
          },
        }),
      )
    }

    try {
      const adapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          tokenizer: makeNoopTokenizer(),
          context: DEFAULT_CONTEXT,
          prefixCacheDir: fixture.cacheDir,
          startWarmGuest: true,
          stageWaitTimeoutMs: 5000,
          kvmBin: process.execPath,
          devKvmPath: null,
          spawnImpl: spawnWarm,
          env: { AIAH_METAL_PREFIX_READY_FILE: prefixReadyFile },
        }),
      )

      // Warm guest started BEFORE prefixReadyFile appeared!
      expect(events[0]).toBe('warm-spawned:ready=false')

      const bootPromise = adapter.startWarmGuestBackground()
      if (bootPromise !== null) {
        await bootPromise
      }

      expect(events).toEqual([
        'warm-spawned:ready=false',
        'prefix-ready-written',
        'sync-file-in:ready=true',
      ])
      expect(syncWrites).toHaveLength(1)
      expect(
        syncWrites[0]!.startsWith(
          `sync-file-in 144 ${join(fixture.cacheDir, 'prefix-cache.bin')}\n`,
        ),
      ).toBe(true)
      expect(adapter.prefixCache.persistentCheckpoint).toBe(144)
      expect(adapter.prefixCache.deferredPrefixBin).toBeNull()
      await adapter.close()
    } finally {
      if (releaseTimer !== null) {
        clearTimeout(releaseTimer)
      }
    }

    // Timeout path rejects cleanly when prefixReadyFile never appears.
    const missingReady = join(fixture.cacheDir, '.never-ready')
    const stderrLogs: string[] = []
    const timeoutAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
        prefixReadyFile: missingReady,
        stageWaitTimeoutMs: 50,
        kvmBin: process.execPath,
        devKvmPath: null,
        stderrWrite: s => {
          stderrLogs.push(s)
        },
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              initialStdout: 'guest-ready\n',
              onWrite: (data, proc) => {
                if (data === 'quit\n') {
                  proc.finish(0)
                }
              },
            }),
          ),
      }),
    )
    const failedBoot = timeoutAdapter.startWarmGuestBackground()
    expect(failedBoot).not.toBeNull()
    await failedBoot
    expect(stderrLogs.join('')).toContain('Timed out waiting for prefix ready')
    await timeoutAdapter.close()
  })

  it('uses combined apply-template return_tokens + preserve_state to skip prompt-tokens and restore, with legacy fallback', async () => {
    const fixture = createGuestFixture('combined-template', 4096)
    const calls: Array<{
      op: string
      returnTokens?: unknown
      preserveState?: unknown
    }> = []

    const combinedTok: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        calls.push({
          op,
          returnTokens: payload['return_tokens'],
          preserveState: payload['preserve_state'],
        })
        if (op === 'apply-template') {
          const msgs = payload['messages'] as Array<Record<string, unknown>>
          const isProbe =
            msgs.length > 0 &&
            msgs[msgs.length - 1]!['role'] === 'user' &&
            msgs[msgs.length - 1]!['content'] === ''
          const tokens = isProbe
            ? [...makeRange(160), 9999]
            : [...makeRange(160), ...makeRange(40, 5000)]
          const res: Record<string, unknown> = {
            prompt: isProbe ? 'probe-no-think' : '<think>\n',
          }
          if (payload['return_tokens'] === true) {
            res['tokens'] = tokens
          }
          if (payload['preserve_state'] === true) {
            res['state_preserved'] = true
          }
          return res
        }
        if (op === 'detokenize') {
          return { content: '</think>\n\nok' }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => 248_046,
      sampleSpecFast: async () => [248_046],
      close: async () => {},
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        prefixCacheDir: fixture.cacheDir,
        tokenizer: combinedTok,
        context: DEFAULT_CONTEXT,
        stdoutWrite: () => {},
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                proc.pushStdout('cache saved: 160\ntoken 7\ntoken 248046\n')
                proc.finish(0)
              },
            }),
          ),
      }),
    )

    const result = await adapter.completion({
      messages: [
        { role: 'system', content: 'static system' },
        { role: 'user', content: 'hello' },
      ],
      max_tokens: 4,
    })
    expect(result.text).toBe('ok')
    // Preserved lastPromptOpensThink from full prompt despite probe returning 'probe-no-think'.
    expect(adapter.lastPromptOpensThink).toBe(true)
    // Only 2 apply-template IPCs (full + stateless probe), ZERO prompt-tokens, ZERO 3rd restore apply-template!
    const templateCalls = calls.filter(
      c => c.op === 'apply-template' || c.op === 'prompt-tokens',
    )
    expect(templateCalls).toEqual([
      { op: 'apply-template', returnTokens: true, preserveState: undefined },
      { op: 'apply-template', returnTokens: true, preserveState: true },
    ])
    await adapter.close()

    // Legacy tokenizer omitting `tokens` and `state_preserved` falls back cleanly to prompt-tokens + restore.
    const legacyOps: string[] = []
    let lastWasProbe = false
    const legacyTok: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        legacyOps.push(op)
        if (op === 'apply-template') {
          const msgs = payload['messages'] as Array<Record<string, unknown>>
          lastWasProbe =
            msgs.length > 0 &&
            msgs[msgs.length - 1]!['role'] === 'user' &&
            msgs[msgs.length - 1]!['content'] === ''
          return { prompt: lastWasProbe ? 'probe' : '<think>\n' }
        }
        if (op === 'prompt-tokens') {
          return {
            tokens: lastWasProbe
              ? [...makeRange(160), 9999]
              : [...makeRange(160), ...makeRange(40, 5000)],
          }
        }
        if (op === 'detokenize') {
          return { content: '</think>\n\nok' }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => 248_046,
      sampleSpecFast: async () => [248_046],
      close: async () => {},
    }

    const fixture2 = createGuestFixture('legacy-template', 4096)
    const legacyAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture2.guestDir,
        model: fixture2.modelPath,
        prefixCacheDir: fixture2.cacheDir,
        tokenizer: legacyTok,
        context: DEFAULT_CONTEXT,
        stdoutWrite: () => {},
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                proc.pushStdout('cache saved: 160\ntoken 7\ntoken 248046\n')
                proc.finish(0)
              },
            }),
          ),
      }),
    )

    const legacyResult = await legacyAdapter.completion({
      messages: [
        { role: 'system', content: 'static system' },
        { role: 'user', content: 'hello' },
      ],
      max_tokens: 4,
    })
    expect(legacyResult.text).toBe('ok')
    expect(
      legacyOps.filter(op => op === 'apply-template' || op === 'prompt-tokens'),
    ).toEqual([
      'apply-template',
      'prompt-tokens',
      'apply-template',
      'prompt-tokens',
      'apply-template',
    ])
    await legacyAdapter.close()
  })

  it('batch-drains consecutive buffered token lines in completion streaming without per-token detokenize/parse-chat', async () => {
    const pieceMap: Record<number, string> = {
      10: 'hel',
      11: 'lo ',
      12: 'wor',
      13: 'ld',
      14: '!',
      15: 'STOP',
      16: 'ignored',
    }
    const decodeCalls: number[][] = []
    const parseChatCalls: number[][] = []

    const batchTok: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        if (op === 'apply-template') {
          return { prompt: 'user:', tokens: [1, 2, 3], state_preserved: true }
        }
        if (op === 'detokenize') {
          const toks = payload['tokens'] as number[]
          decodeCalls.push([...toks])
          return { content: toks.map(id => pieceMap[id] ?? '').join('') }
        }
        if (op === 'parse-chat') {
          const toks = (payload['tokens'] as number[] | undefined) ?? []
          parseChatCalls.push([...toks])
          const raw = toks.map(id => pieceMap[id] ?? '').join('')
          return {
            message: {
              role: 'assistant',
              content: raw,
              tool_calls: [],
            },
          }
        }
        if (op === 'init-sampler') {
          return { ready: true }
        }
        if (op === 'tokenize') {
          return { tokens: [10, 11, 12] }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => 248_046,
      sampleSpecFast: async () => [10, 11, 12, 13, 14, 248_046],
      close: async () => {},
    }

    // 1. Streaming text burst of 5 tokens in one stdout chunk -> 1 streaming detokenize (not 5!).
    const streamedDeltas: string[] = []
    const adapterText = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: batchTok,
        stdoutWrite: () => {},
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                proc.pushStdout(
                  'token 10\ntoken 11\ntoken 12\ntoken 13\ntoken 14\ntoken 248046\n',
                )
                proc.finish(0)
              },
            }),
          ),
      }),
    )

    const textRes = await adapterText.completion(
      { messages: [{ role: 'user', content: 'hi' }], max_tokens: 10 },
      {
        onText: delta => {
          streamedDeltas.push(delta)
        },
      },
    )
    expect(textRes.text).toBe('hello world!')
    expect(streamedDeltas.join('')).toBe('hello world!')
    // 1 streaming batch decode + cached final assemble reuse = 1 total (would be 6+ without batch drain!).
    expect(decodeCalls).toHaveLength(1)
    expect(decodeCalls[0]).toEqual([10, 11, 12, 13, 14])

    // 2. Stop sequence inside a multi-token burst truncates cleanly and never emits post-stop text.
    decodeCalls.length = 0
    const stopDeltas: string[] = []
    const adapterStop = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: batchTok,
        stdoutWrite: () => {},
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                proc.pushStdout('token 10\ntoken 11\ntoken 15\ntoken 16\n')
                proc.finish(0)
              },
            }),
          ),
      }),
    )
    const stopRes = await adapterStop.completion(
      {
        messages: [{ role: 'user', content: 'hi' }],
        stop: ['STOP'],
        max_tokens: 10,
      },
      {
        onText: delta => {
          stopDeltas.push(delta)
        },
      },
    )
    expect(stopRes.text).toBe('hello ')
    expect(stopRes.finishReason).toBe('stop')
    expect(stopDeltas.join('')).toBe('hello ')
    expect(decodeCalls).toHaveLength(1)

    // 3. Tool streaming burst invokes parse-chat once for the 5-token batch (plus 1 final parse-chat) and 0 detokenize IPCs.
    decodeCalls.length = 0
    parseChatCalls.length = 0
    const adapterTool = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: batchTok,
        stdoutWrite: () => {},
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                proc.pushStdout(
                  'sample-spec\ntoken 10\ntoken 11\ntoken 12\ntoken 13\ntoken 14\ntoken 248046\n',
                )
                proc.finish(0)
              },
            }),
          ),
      }),
    )
    const toolRes = await adapterTool.completion(
      {
        messages: [{ role: 'user', content: 'hi' }],
        tools: [
          {
            type: 'function',
            function: {
              name: 'ping',
              parameters: { type: 'object', properties: {} },
            },
          },
        ],
        tool_choice: 'auto',
        max_tokens: 10,
      },
      { onTool: () => {} },
    )
    expect(toolRes.text).toBe('hello world!')
    // Single final batch parse-chat reused by _parseFinalChatResponse (1 IPC instead of 2!), and 0 detokenize IPCs.
    expect(parseChatCalls).toHaveLength(1)
    expect(parseChatCalls[0]).toEqual([10, 11, 12, 13, 14])
    expect(decodeCalls).toEqual([])
  })

  it('overlaps init-sampler with _ensureWarmGuest(), records warm_wait_ms/init_sampler_ms, and re-runs on respawn', async () => {
    // 1. Overlap case: background preboot spawns warm guest and stalls before guest-ready.
    // Call 1 must launch init-sampler concurrently BEFORE guest-ready arrives.
    const fixture = createGuestFixture('overlap-init-sampler')
    const events: string[] = []
    const initPaths: string[] = []
    const stdoutChunks: string[] = []
    let warmProcRef: FakeChildProcess | null = null
    let samplerPath1 = ''

    const spawnStalled: SpawnLike = (_cmd, args) => {
      samplerPath1 = args[args.indexOf('--sampler-file') + 1]!
      const proc = new FakeChildProcess({
        onWrite: (data, p) => {
          if (data === 'go\n') {
            p.pushStdout('sample\ntoken 42\nrequest-done\n')
          } else if (data === 'quit\n') {
            p.finish(0)
          }
        },
      })
      warmProcRef = proc
      return asChildProcess(proc)
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: {
          request: async payload => {
            if (payload['op'] === 'init-sampler') {
              events.push('init-sampler-start')
              initPaths.push(String(payload['logits_path']))
              // Release guest-ready ONLY after init-sampler has already started!
              // If _prepareWarmRun awaited _ensureWarmGuest() first, this would deadlock.
              warmProcRef?.pushStdout(
                'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
              )
              events.push('guest-ready-pushed')
              return { ready: true }
            }
            return { ready: true }
          },
          sampleFast: async () => 42,
          sampleSpecFast: async () => [42],
          close: async () => {},
        },
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: spawnStalled,
        stdoutWrite: s => {
          stdoutChunks.push(s)
        },
      }),
    )

    const preboot = adapter.startWarmGuestBackground()
    expect(preboot).not.toBeNull()
    await new Promise(resolveTick => setImmediate(resolveTick))
    expect(warmProcRef).not.toBeNull()

    try {
      const out = await adapter.generate([1, 2, 3], 1, {
        sampler: { temperature: 0.5, top_p: 1, top_k: 40 },
      })
      expect(out).toEqual([42])
      expect(events).toEqual(['init-sampler-start', 'guest-ready-pushed'])
      expect(initPaths).toEqual([samplerPath1])

      const telemetry = parseTelemetryLines(stdoutChunks)
      expect(telemetry).toHaveLength(1)
      expect(typeof telemetry[0]!['warm_wait_ms']).toBe('number')
      expect(typeof telemetry[0]!['init_sampler_ms']).toBe('number')
      expect(telemetry[0]!['warm_wait_ms'] as number).toBeGreaterThanOrEqual(0)
      expect(telemetry[0]!['init_sampler_ms'] as number).toBeGreaterThanOrEqual(
        0,
      )
    } finally {
      warmProcRef?.finish(0)
      await adapter.close()
    }

    // 2. Respawn fallback: first prebooted guest fails mid-boot after init-sampler started on
    // its sampler path; _ensureWarmGuest() respawns a second VM with a new sampler path, and
    // _prepareWarmRun() must re-run init-sampler on the new path!
    const respawnFixture = createGuestFixture('overlap-init-respawn')
    const respawnInitPaths: string[] = []
    const spawnedSamplerPaths: string[] = []
    let firstProc: FakeChildProcess | null = null
    let spawnCount = 0

    const spawnRespawn: SpawnLike = (_cmd, args) => {
      spawnCount += 1
      const pathArg = args[args.indexOf('--sampler-file') + 1]!
      spawnedSamplerPaths.push(pathArg)
      if (spawnCount === 1) {
        firstProc = new FakeChildProcess()
        return asChildProcess(firstProc)
      }
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, p) => {
            if (data === 'go\n') {
              p.pushStdout('sample\ntoken 77\nrequest-done\n')
            } else if (data === 'quit\n') {
              p.finish(0)
            }
          },
        }),
      )
    }

    const respawnAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: respawnFixture.guestDir,
        model: respawnFixture.modelPath,
        tokenizer: {
          request: async payload => {
            if (payload['op'] === 'init-sampler') {
              const logitsPath = String(payload['logits_path'])
              respawnInitPaths.push(logitsPath)
              if (respawnInitPaths.length === 1) {
                // Crash the first prebooting VM so _ensureWarmGuest() closes it and respawns #2!
                firstProc?.finish(1)
              }
              return { ready: true }
            }
            return { ready: true }
          },
          sampleFast: async () => 77,
          sampleSpecFast: async () => [77],
          close: async () => {},
        },
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: spawnRespawn,
        stdoutWrite: () => {},
        stderrWrite: () => {},
      }),
    )

    respawnAdapter.startWarmGuestBackground()
    await new Promise(resolveTick => setImmediate(resolveTick))
    expect(spawnCount).toBe(1)

    try {
      const respawnOut = await respawnAdapter.generate([1, 2, 3], 1, {
        sampler: { temperature: 0.5, top_p: 1, top_k: 40 },
      })
      expect(respawnOut).toEqual([77])
      expect(spawnCount).toBe(2)
      expect(spawnedSamplerPaths).toHaveLength(2)
      expect(spawnedSamplerPaths[0]).not.toBe(spawnedSamplerPaths[1])
      expect(respawnInitPaths).toEqual([
        spawnedSamplerPaths[0],
        spawnedSamplerPaths[1],
      ])
    } finally {
      firstProc?.finish(1)
      await respawnAdapter.close()
    }
  })

  it('pre-loads MTP shortlist via write-shortlist before warm guest spawn with silent fallback on older tokenizers', async () => {
    const fixture = createGuestFixture('warm-shortlist')
    const mtpPath = join(fixture.guestDir, 'mtp.bin')
    writeFileSync(
      mtpPath,
      Buffer.concat([Buffer.from('MTP1'), Buffer.alloc(65_532)]),
    )

    // 1. When MTP is active, write-shortlist runs BEFORE aiah-kvm spawn with exact sampler path.
    const order: string[] = []
    const shortlistPayloads: Array<Record<string, unknown>> = []
    let spawnedSamplerPath = ''

    const spawnMtp: SpawnLike = (_cmd, args) => {
      spawnedSamplerPath = args[args.indexOf('--sampler-file') + 1]!
      order.push('spawn-kvm')
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              proc.pushStdout('token 11\nrequest-done\n')
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: {
          request: async payload => {
            if (payload['op'] === 'write-shortlist') {
              order.push('write-shortlist')
              shortlistPayloads.push(payload)
              return { ok: true }
            }
            return { ready: true }
          },
          sampleFast: async () => 11,
          sampleSpecFast: async () => [11],
          close: async () => {},
        },
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: spawnMtp,
        stdoutWrite: () => {},
        env: {},
      }),
    )

    expect(adapter.isMtpActive()).toBe(true)
    expect(await adapter.generate([1, 2, 3], 1)).toEqual([11])
    expect(order).toEqual(['write-shortlist', 'spawn-kvm'])
    expect(shortlistPayloads).toEqual([
      { op: 'write-shortlist', logits_path: spawnedSamplerPath },
    ])
    await adapter.close()

    // 2. Older tokenizer rejecting write-shortlist falls back silently without blocking spawn.
    const fallbackOps: string[] = []
    const fallbackAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: {
          request: async payload => {
            const op = String(payload['op'])
            fallbackOps.push(op)
            if (op === 'write-shortlist') {
              throw new AdapterError(
                'unknown op: write-shortlist',
                502,
                'tokenizer_error',
              )
            }
            return { ready: true }
          },
          sampleFast: async () => 11,
          sampleSpecFast: async () => [11],
          close: async () => {},
        },
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: spawnMtp,
        stdoutWrite: () => {},
        env: {},
      }),
    )
    expect(await fallbackAdapter.generate([1, 2, 3], 1)).toEqual([11])
    expect(fallbackOps).toContain('write-shortlist')
    await fallbackAdapter.close()

    // 3. When MTP is inactive (disabled), write-shortlist is NOT called.
    const disabledOps: string[] = []
    const disabledAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: {
          request: async payload => {
            disabledOps.push(String(payload['op']))
            return { ready: true }
          },
          sampleFast: async () => 11,
          sampleSpecFast: async () => [11],
          close: async () => {},
        },
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: spawnMtp,
        stdoutWrite: () => {},
        env: { AIAH_METAL_DISABLE_DRAFT: 'true' },
      }),
    )
    expect(disabledAdapter.isMtpActive()).toBe(false)
    expect(await disabledAdapter.generate([1, 2, 3], 1)).toEqual([11])
    expect(disabledOps).not.toContain('write-shortlist')
    await disabledAdapter.close()
  })

  it('restores multiple caches concurrently in restore-caches.mts, touching ready files immediately per job', async () => {
    const root = mkdtempSync(join(tmpdir(), 'aiah-restore-caches-'))
    cleanupPaths.push(root)

    const prefixDir = join(root, 'prefix')
    const tokDir = join(root, 'tok')
    const errDir = join(root, 'err')
    const prefixReady = join(root, 'prefix.ready')
    const prefixSig = join(root, 'prefix.sig')
    const tokReady = join(root, 'tok.ready')
    const tokHit = join(root, 'tok.hit')
    const errReady = join(root, 'err.ready')
    const errHit = join(root, 'err.hit')

    const jobs = parseRestoreCacheJobs([
      '--job',
      '--key',
      'metal-prefix-v5-123',
      '--restore-key',
      'metal-prefix-v5-',
      '--path',
      prefixDir,
      '--sig-file',
      prefixSig,
      '--ready-file',
      prefixReady,
      '--job',
      '--key',
      'aiah-metal-tok-v1-abc',
      '--path',
      tokDir,
      '--ensure-dir',
      '--hit-file',
      tokHit,
      '--ready-file',
      tokReady,
      '--job',
      '--key',
      'aiah-kvm-v1-xyz',
      '--path',
      errDir,
      '--ensure-dir',
      '--hit-file',
      errHit,
      '--ready-file',
      errReady,
    ])
    expect(jobs).toHaveLength(3)

    let releasePrefix!: () => void
    const prefixGate = new Promise<void>(resolveGate => {
      releasePrefix = resolveGate
    })
    let tokReadyWhilePrefixBlocked = false

    const logs: string[] = []
    const runPromise = runRestoreCacheJobs(
      jobs,
      async (paths, key) => {
        if (key === 'metal-prefix-v5-123') {
          await prefixGate
          const dir = paths[0]!
          mkdirSync(dir, { recursive: true })
          writeFileSync(join(dir, 'prefix-cache.bin'), 'bytes')
          return 'metal-prefix-v5-100'
        }
        if (key === 'aiah-metal-tok-v1-abc') {
          return 'aiah-metal-tok-v1-abc'
        }
        throw new Error('simulated cache timeout')
      },
      line => {
        logs.push(line)
      },
    )

    // Wait for fast jobs (tok & err) to complete while prefix is still blocked!
    for (
      let i = 0;
      i < 50 && (!existsSync(tokReady) || !existsSync(errReady));
      i++
    ) {
      await new Promise(resolveWait => setTimeout(resolveWait, 5))
    }
    tokReadyWhilePrefixBlocked =
      existsSync(tokReady) && existsSync(errReady) && !existsSync(prefixReady)
    expect(tokReadyWhilePrefixBlocked).toBe(true)
    expect(readFileSync(tokHit, 'utf8').trim()).toBe('true')
    expect(readFileSync(errHit, 'utf8').trim()).toBe('false')
    expect(existsSync(tokDir)).toBe(true)
    expect(existsSync(errDir)).toBe(true)

    releasePrefix()
    const results = await runPromise
    expect(results).toEqual([
      {
        key: 'metal-prefix-v5-123',
        matchedKey: 'metal-prefix-v5-100',
        exactHit: false,
      },
      {
        key: 'aiah-metal-tok-v1-abc',
        matchedKey: 'aiah-metal-tok-v1-abc',
        exactHit: true,
      },
      {
        key: 'aiah-kvm-v1-xyz',
        matchedKey: undefined,
        exactHit: false,
      },
    ])
    expect(existsSync(prefixReady)).toBe(true)
    // On Linux with GNU find, prefixSig has a 64-hex sha256; on BSD find, empty/skipped safely.
    if (existsSync(prefixSig)) {
      expect(readFileSync(prefixSig, 'utf8').trim()).toMatch(/^[0-9a-f]{64}$/)
    }
    expect(logs.some(line => line.includes('simulated cache timeout'))).toBe(
      true,
    )
  })

  it('wires --sampler-ipc-sock across tokenizer and aiah-kvm, parses sampler-stats, omits --tail, and falls back for legacy tokenizers', async () => {
    const fixture = createGuestFixture('direct-sampler-ipc', 5000)
    const devKvmFake = join(fixture.guestDir, 'fake-dev-kvm')
    writeFileSync(devKvmFake, 'ok')

    const tokSpawnArgs: Array<readonly string[]> = []
    const kvmSpawnArgs: Array<readonly string[]> = []
    const stdoutChunks: string[] = []

    const fakeSpawn: SpawnLike = (cmd, args) => {
      if (cmd === '/fake/aiah-metal-tokenizer') {
        tokSpawnArgs.push(args)
        const sockIdx = args.indexOf('--sampler-ipc-sock')
        if (sockIdx >= 0) {
          // Simulate tokenizer binding its Unix socket before reporting ready.
          writeFileSync(args[sockIdx + 1]!, '')
        }
        return asChildProcess(
          new FakeChildProcess({
            onWrite: (data, proc) => {
              for (const rawLine of data.split('\n')) {
                if (!rawLine) {
                  continue
                }
                const req = JSON.parse(rawLine) as Record<string, unknown>
                if (req['op'] === 'ready') {
                  proc.pushStdout('{"ready":true}\n')
                } else if (req['op'] === 'init-sampler') {
                  proc.pushStdout('{"ready":true}\n')
                }
              }
            },
          }),
        )
      }
      kvmSpawnArgs.push(args)
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'go\n') {
              // Direct IPC emits tokens + sampler-stats without UART sample/sample-spec lines!
              proc.pushStdout(
                'token 101\ntoken 102\ntoken 103\n' +
                  'sampler-stats 3 1 2 4500 12300\n' +
                  'request-done\n',
              )
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizerBin: '/fake/aiah-metal-tokenizer',
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: devKvmFake,
        spawnImpl: fakeSpawn,
        stdoutWrite: s => {
          stdoutChunks.push(s)
        },
        env: {},
      }),
    )

    expect(tokSpawnArgs).toHaveLength(1)
    expect(tokSpawnArgs[0]).toContain('--sampler-ipc-sock')
    const sockPath = adapter.samplerIpcSockPath
    expect(sockPath).not.toBeNull()
    expect(existsSync(sockPath!)).toBe(true)

    const out = await adapter.generate([1, 2, 3], 3, {
      sampler: { temperature: 0.7, top_p: 0.9, top_k: 40 },
    })
    expect(out).toEqual([101, 102, 103])

    // Verify aiah-kvm received --sampler-ipc-sock, page-aligned --mapped-bytes (8192 for 5000B), and NO --tail!
    expect(kvmSpawnArgs).toHaveLength(1)
    const kArgs = kvmSpawnArgs[0]!
    expect(kArgs).toContain('--sampler-ipc-sock')
    expect(kArgs[kArgs.indexOf('--sampler-ipc-sock') + 1]).toBe(sockPath)
    expect(kArgs).not.toContain('--tail')
    expect(kArgs[kArgs.indexOf('--mapped-bytes') + 1]).toBe('8192')

    const telemetry = parseTelemetryLines(stdoutChunks)
    expect(telemetry).toHaveLength(1)
    expect(telemetry[0]!['sample_events']).toBe(3)
    expect(telemetry[0]!['spec_events']).toBe(1)
    expect(telemetry[0]!['spec_accepted_drafts']).toBe(2)
    expect(telemetry[0]!['sample_ms']).toBe(4.5)
    expect(telemetry[0]!['first_sample_ms']).toBe(12.3)

    // close() cleans up the Unix socket file.
    await adapter.close()
    expect(adapter.samplerIpcSockPath).toBeNull()
    expect(existsSync(sockPath!)).toBe(false)

    // Legacy tokenizer rejecting --sampler-ipc-sock falls back cleanly to plain --model spawn.
    const legacyTokArgs: Array<readonly string[]> = []
    const legacyAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizerBin: '/fake/legacy-tokenizer',
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: devKvmFake,
        spawnImpl: (_cmd, args) => {
          legacyTokArgs.push(args)
          if (args.includes('--sampler-ipc-sock')) {
            const failChild = new FakeChildProcess({})
            failChild.finish(2)
            return asChildProcess(failChild)
          }
          return asChildProcess(
            new FakeChildProcess({
              onWrite: (data, proc) => {
                if (data.includes('"ready"')) {
                  proc.pushStdout('{"ready":true}\n')
                }
              },
            }),
          )
        },
        env: {},
      }),
    )
    expect(legacyTokArgs).toHaveLength(2)
    expect(legacyTokArgs[0]).toContain('--sampler-ipc-sock')
    expect(legacyTokArgs[1]).not.toContain('--sampler-ipc-sock')
    expect(legacyAdapter.samplerIpcSockPath).toBeNull()
    await legacyAdapter.close()

    // AIAH_METAL_DIRECT_SAMPLER_IPC=0 disables direct IPC socket entirely.
    const disabledTokArgs: Array<readonly string[]> = []
    const disabledAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizerBin: '/fake/aiah-metal-tokenizer',
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: devKvmFake,
        spawnImpl: (_cmd, args) => {
          disabledTokArgs.push(args)
          return asChildProcess(
            new FakeChildProcess({
              onWrite: (data, proc) => {
                if (data.includes('"ready"')) {
                  proc.pushStdout('{"ready":true}\n')
                }
              },
            }),
          )
        },
        env: { AIAH_METAL_DIRECT_SAMPLER_IPC: '0' },
      }),
    )
    expect(disabledTokArgs).toHaveLength(1)
    expect(disabledTokArgs[0]).not.toContain('--sampler-ipc-sock')
    expect(disabledAdapter.samplerIpcSockPath).toBeNull()
    await disabledAdapter.close()
  })

  it('defers warm sync-file-out past completion() and joins before next _prepareWarmRun() and on close()', async () => {
    const fixture = createGuestFixture('defer-warm-commit', 8 * 1024 * 1024)
    const prompt1 = makeRange(160, 100)
    const prompt2 = makeRange(160, 100)
    const kvmCommands: string[] = []
    let releaseSyncOut!: () => void
    let syncOutInFlight = false
    let reqIndex = 0

    const fakeTok: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        if (op === 'apply-template') {
          return {
            prompt: 'user',
            tokens: reqIndex === 0 ? prompt1 : prompt2,
          }
        }
        if (op === 'detokenize') {
          return { content: 'ok' }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => 248_046,
      sampleSpecFast: async () => [248_046],
      close: async () => {},
    }

    const fakeSpawn: SpawnLike = () =>
      asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            const firstLine = data.split('\n')[0]!
            if (firstLine.startsWith('sync-file-out ')) {
              kvmCommands.push('sync-file-out')
              syncOutInFlight = true
              const destPath = firstLine.slice('sync-file-out '.length)
              releaseSyncOut = () => {
                syncOutInFlight = false
                writeFileSync(destPath, Buffer.alloc(64, 0x77))
                proc.pushStdout('synced\n')
              }
            } else if (data === 'go\n') {
              kvmCommands.push('go')
              expect(syncOutInFlight).toBe(false)
              reqIndex += 1
              if (reqIndex === 1) {
                proc.pushStdout(
                  'cache saved: 144\ntoken 248046\nrequest-done\n',
                )
              } else {
                proc.pushStdout(
                  'cache restored: 144\ncache saved: 144\ntoken 248046\nrequest-done\n',
                )
              }
            } else if (data === 'quit\n') {
              kvmCommands.push('quit')
              expect(syncOutInFlight).toBe(false)
              proc.finish(0)
            }
          },
        }),
      )

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        prefixCacheDir: fixture.cacheDir,
        tokenizer: fakeTok,
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        asyncPersist: true,
        spawnImpl: fakeSpawn,
        stdoutWrite: () => {},
      }),
    )

    // Completion 1 returns BEFORE sync-file-out finishes!
    const res1 = await adapter.completion({
      messages: [{ role: 'user', content: 'first' }],
      max_tokens: 4,
    })
    expect(res1.text).toBe('ok')
    await Promise.resolve()
    expect(syncOutInFlight).toBe(true)
    expect(kvmCommands).toEqual(['go', 'sync-file-out'])

    // Completion 2 starts while sync-file-out is still in flight; _prepareWarmRun() MUST wait for it before sending 'go\n'!
    const res2Promise = adapter.completion({
      messages: [{ role: 'user', content: 'second' }],
      max_tokens: 4,
    })
    await new Promise(resolveWait => setTimeout(resolveWait, 20))
    expect(kvmCommands).toEqual(['go', 'sync-file-out'])

    releaseSyncOut()
    const res2 = await res2Promise
    expect(res2.text).toBe('ok')
    expect(res2.cachedTokens).toBe(144)
    expect(kvmCommands).toEqual(['go', 'sync-file-out', 'go'])
    expect(existsSync(join(fixture.cacheDir, 'prefix-cache.json'))).toBe(true)

    await adapter.close()
    expect(kvmCommands).toEqual(['go', 'sync-file-out', 'go', 'quit'])
  })

  it('uses 1 detokenize IPC per steady-state token in _incrementalDecode and preserves BPE leading-space and UTF-8 boundaries', async () => {
    // 1. Steady-state rolling window: 48 tokens arriving 1-by-1 use 1 IPC per step
    // (only 1 extra IPC when sliding the window at token 33) and 0 duplicate final decode IPC.
    const vocab = new Map<number, Buffer>()
    for (let i = 1000; i <= 1080; i++) {
      vocab.set(i, Buffer.from(` t${i}`, 'utf8'))
    }
    // Special tokens: pure space token (BPE add_space_prefix torture test) and 4-byte emoji UTF-8 byte tokens.
    const SPACE_TOK = 2000
    const EMOJI_B0 = 2001
    const EMOJI_B1 = 2002
    const EMOJI_B2 = 2003
    const EMOJI_B3 = 2004
    vocab.set(SPACE_TOK, Buffer.from(' ', 'utf8'))
    vocab.set(EMOJI_B0, Buffer.from([0xf0]))
    vocab.set(EMOJI_B1, Buffer.from([0x9f]))
    vocab.set(EMOJI_B2, Buffer.from([0x98]))
    vocab.set(EMOJI_B3, Buffer.from([0x80]))

    // Simulate llama_detokenize with add_space_prefix=true: strip one leading ASCII space on tokens[0].
    const decodeLikeLlama = (toks: readonly number[]): string => {
      const pieces: Buffer[] = []
      for (let i = 0; i < toks.length; i++) {
        let piece = vocab.get(toks[i]!) ?? Buffer.alloc(0)
        if (i === 0 && piece.length > 0 && piece[0] === 0x20) {
          piece = piece.subarray(1)
        }
        pieces.push(piece)
      }
      return Buffer.concat(pieces).toString('utf8')
    }

    const decodeCalls: number[][] = []
    const makeStreamAdapter = (outToks: readonly number[]): MetalAdapter => {
      const adapter = registerAdapter(
        new MetalAdapter({
          guestDir: '/tmp/guest',
          tokenizer: (op, payload) => {
            if (op === 'apply-template') {
              return { prompt: 'user' }
            }
            if (op === 'prompt-tokens') {
              return { tokens: [1, 2, 3] }
            }
            if (op === 'detokenize') {
              const toks = payload['tokens'] as number[]
              decodeCalls.push([...toks])
              return { content: decodeLikeLlama(toks) }
            }
            throw new Error(`unexpected op ${op}`)
          },
        }),
      )
      vi.spyOn(adapter, 'generate').mockImplementation(
        async (_tokens, _count, options) => {
          for (let i = 0; i < outToks.length; i++) {
            await options?.onToken?.(outToks.slice(0, i + 1))
          }
          return [...outToks]
        },
      )
      return adapter
    }

    // 48 tokens with consecutive SPACE_TOK right across the window-slide boundary (indices 28..33).
    const steadyToks = [
      ...makeRange(28, 1000),
      SPACE_TOK,
      SPACE_TOK,
      SPACE_TOK,
      SPACE_TOK,
      SPACE_TOK,
      SPACE_TOK,
      ...makeRange(14, 1040),
    ]
    const adapterSteady = makeStreamAdapter(steadyToks)
    const steadyChunks: string[] = []
    const steadyRes = await adapterSteady.completion(
      { messages: [{ role: 'user', content: 'hi' }], stream: true },
      {
        onText: delta => {
          steadyChunks.push(delta)
        },
      },
    )
    const expectedSteady = decodeLikeLlama(steadyToks)
    expect(steadyChunks.join('')).toBe(expectedSteady)
    expect(steadyRes.text).toBe(expectedSteady)
    // 32 steps (1 IPC each) + 1 re-anchor at token 33 (2 IPCs) + 15 steady-state steps (1 IPC each) + 0 final dup = 49 IPCs
    // (previously 8 + 40*2 + 1 = 89 IPCs!).
    expect(decodeCalls).toHaveLength(49)
    expect(
      Math.max(...decodeCalls.map(call => call.length)),
    ).toBeLessThanOrEqual(32)

    // 2. Multi-byte UTF-8 split across 4 byte-fallback tokens BOTH inside initial window (indices 10..13)
    // and after sliding window (indices 38..41): never emits U+FFFD, emits exact emoji on final byte.
    decodeCalls.length = 0
    const utf8Toks = [
      ...makeRange(10, 1000),
      EMOJI_B0,
      EMOJI_B1,
      EMOJI_B2,
      EMOJI_B3,
      ...makeRange(24, 1020),
      EMOJI_B0,
      EMOJI_B1,
      EMOJI_B2,
      EMOJI_B3,
      ...makeRange(5, 1050),
    ]
    const adapterUtf8 = makeStreamAdapter(utf8Toks)
    const utf8Chunks: string[] = []
    const utf8Res = await adapterUtf8.completion(
      { messages: [{ role: 'user', content: 'emoji' }], stream: true },
      {
        onText: delta => {
          expect(delta).not.toContain('\ufffd')
          utf8Chunks.push(delta)
        },
      },
    )
    const expectedUtf8 = decodeLikeLlama(utf8Toks)
    expect(expectedUtf8).toContain('😀')
    expect(utf8Chunks.join('')).toBe(expectedUtf8)
    expect(utf8Res.text).toBe(expectedUtf8)

    // 3. Trailing incomplete UTF-8 at end of stream still fails closed even when cached decode is reused.
    decodeCalls.length = 0
    const truncatedUtf8Toks = [...makeRange(10, 1000), EMOJI_B0, EMOJI_B1]
    const adapterTruncated = makeStreamAdapter(truncatedUtf8Toks)
    await expect(
      adapterTruncated.completion(
        { messages: [{ role: 'user', content: 'cut' }], stream: true },
        { onText: () => {} },
      ),
    ).rejects.toMatchObject({
      status: 502,
      code: 'invalid_model_output',
      message: 'Guest output contains an incomplete UTF-8 sequence',
    })
    // Reused cached decode from streaming without a duplicate final detokenize IPC.
    expect(decodeCalls).toHaveLength(truncatedUtf8Toks.length)
  })

  it('skips redundant detokenize IPC on tool completions without stop sequences and reuses cached decode otherwise', async () => {
    const tools = [
      {
        type: 'function',
        function: {
          name: 'get_weather',
          parameters: {
            type: 'object',
            properties: { city: { type: 'string' } },
            required: ['city'],
          },
        },
      },
    ]

    const detokenizeCalls: number[][] = []
    const parseChatRequests: Array<Record<string, unknown>> = []
    let parseChatResponse: Record<string, unknown> = {
      message: {
        role: 'assistant',
        content: '',
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: { name: 'get_weather', arguments: '{"city":"NYC"}' },
          },
        ],
      },
    }

    const makeToolAdapter = (outToks: readonly number[]): MetalAdapter => {
      const adapter = registerAdapter(
        new MetalAdapter({
          guestDir: '/tmp/guest',
          tokenizer: (op, payload) => {
            if (op === 'apply-template') {
              return { prompt: 'user' }
            }
            if (op === 'prompt-tokens') {
              return { tokens: [1, 2, 3] }
            }
            if (op === 'detokenize') {
              const toks = payload['tokens'] as number[]
              detokenizeCalls.push([...toks])
              return { content: toks.map(id => `tok${id}`).join(' ') }
            }
            if (op === 'parse-chat') {
              parseChatRequests.push({ ...payload })
              return parseChatResponse
            }
            throw new Error(`unexpected op ${op}`)
          },
        }),
      )
      vi.spyOn(adapter, 'generate').mockImplementation(
        async (_tokens, _count, options) => {
          if (options?.onToken !== undefined) {
            await options.onToken([...outToks])
          }
          return [...outToks]
        },
      )
      return adapter
    }

    // 1. Non-streaming tool call without stop sequences: 0 detokenize IPCs, parse-chat receives tokens directly.
    const adapter1 = makeToolAdapter([10, 11, 12, 248_046])
    const res1 = await adapter1.completion({
      messages: [{ role: 'user', content: 'weather?' }],
      tools,
      tool_choice: 'auto',
    })
    expect(detokenizeCalls).toEqual([])
    expect(parseChatRequests).toEqual([{ tokens: [10, 11, 12] }])
    expect(res1.finishReason).toBe('tool_calls')
    expect(res1.toolCalls).toHaveLength(1)
    expect(res1.toolCalls[0]!.name).toBe('get_weather')
    expect(res1.toolCalls[0]!.arguments).toEqual({ city: 'NYC' })

    // 2. Tool call WITH stop sequence still detokenizes, trims at stop sequence, and passes content to parse-chat.
    detokenizeCalls.length = 0
    parseChatRequests.length = 0
    parseChatResponse = {
      message: { role: 'assistant', content: 'tok10 ', tool_calls: [] },
    }
    const adapter2 = makeToolAdapter([10, 11, 12, 248_046])
    const res2 = await adapter2.completion({
      messages: [{ role: 'user', content: 'weather?' }],
      tools,
      tool_choice: 'auto',
      stop: ['tok11'],
    })
    expect(detokenizeCalls).toEqual([[10, 11, 12]])
    expect(parseChatRequests).toEqual([
      { tokens: [10, 11, 12], partial: true },
      { content: 'tok10 ' },
    ])
    expect(res2.text).toBe('tok10 ')
    expect(res2.finishReason).toBe('stop')

    // 3. tool_choice='none' with streaming onText reuses cached streaming decode (1 detokenize IPC total, not 2).
    detokenizeCalls.length = 0
    parseChatRequests.length = 0
    parseChatResponse = {
      message: {
        role: 'assistant',
        content: 'tok10 tok11 tok12',
        tool_calls: [],
      },
    }
    const streamedNone: string[] = []
    const adapter3 = makeToolAdapter([10, 11, 12, 248_046])
    const res3 = await adapter3.completion(
      {
        messages: [{ role: 'user', content: 'plain text' }],
        tools,
        tool_choice: 'none',
        stream: true,
      },
      {
        onText: delta => {
          streamedNone.push(delta)
        },
      },
    )
    expect(detokenizeCalls).toEqual([[10, 11, 12]])
    expect(parseChatRequests).toEqual([{ tokens: [10, 11, 12] }])
    expect(streamedNone.join('')).toBe('tok10 tok11 tok12')
    expect(res3.text).toBe('tok10 tok11 tok12')

    // 4. Incomplete UTF-8 returned by parse-chat when skipping detokenize still fails closed.
    detokenizeCalls.length = 0
    parseChatRequests.length = 0
    parseChatResponse = {
      message: { role: 'assistant', content: 'broken\ufffd', tool_calls: [] },
    }
    const adapter4 = makeToolAdapter([10, 11, 248_046])
    await expect(
      adapter4.completion({
        messages: [{ role: 'user', content: 'bad utf8' }],
        tools,
        tool_choice: 'auto',
      }),
    ).rejects.toMatchObject({
      status: 502,
      code: 'invalid_model_output',
      message: 'Guest output contains an incomplete UTF-8 sequence',
    })
    expect(detokenizeCalls).toEqual([])
  })

  it('passes --sampler-ipc-sock unconditionally before socket exists and sets prewarm_grammar in promptTokens()', async () => {
    const fixture = createGuestFixture('ipc-unconditional-and-prewarm', 4096)
    const devKvmFake = join(fixture.guestDir, 'fake-dev-kvm')
    writeFileSync(devKvmFake, 'ok')

    let releaseTokenizerReady!: () => void
    const kvmSpawnArgs: Array<readonly string[]> = []
    const tokSpawnArgs: Array<readonly string[]> = []
    let sockExistedAtKvmSpawn: boolean | null = null

    const fakeSpawn: SpawnLike = (cmd, args) => {
      if (cmd === '/fake/delayed-tokenizer') {
        tokSpawnArgs.push(args)
        const sockIdx = args.indexOf('--sampler-ipc-sock')
        const sockPath = sockIdx >= 0 ? args[sockIdx + 1]! : null
        return asChildProcess(
          new FakeChildProcess({
            onWrite: (data, proc) => {
              if (data.includes('"ready"')) {
                releaseTokenizerReady = () => {
                  if (sockPath !== null) {
                    writeFileSync(sockPath, '')
                  }
                  proc.pushStdout('{"ready":true}\n')
                }
              }
            },
          }),
        )
      }
      kvmSpawnArgs.push(args)
      const sockIdx = args.indexOf('--sampler-ipc-sock')
      sockExistedAtKvmSpawn =
        sockIdx >= 0 ? existsSync(args[sockIdx + 1]!) : null
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const createPromise = MetalAdapter.create({
      guestDir: fixture.guestDir,
      model: fixture.modelPath,
      tokenizerBin: '/fake/delayed-tokenizer',
      context: DEFAULT_CONTEXT,
      kvmBin: process.execPath,
      devKvmPath: devKvmFake,
      startWarmGuest: true,
      spawnImpl: fakeSpawn,
      stdoutWrite: () => {},
      env: {},
    })

    // Wait a tick for warm guest and tokenizer to spawn in parallel before tokenizer binds socket.
    await new Promise(resolveWait => setTimeout(resolveWait, 20))
    expect(kvmSpawnArgs).toHaveLength(1)
    expect(tokSpawnArgs).toHaveLength(1)
    expect(sockExistedAtKvmSpawn).toBe(false)
    const kvmSockIdx = kvmSpawnArgs[0]!.indexOf('--sampler-ipc-sock')
    const tokSockIdx = tokSpawnArgs[0]!.indexOf('--sampler-ipc-sock')
    expect(kvmSockIdx).toBeGreaterThanOrEqual(0)
    expect(tokSockIdx).toBeGreaterThanOrEqual(0)
    expect(kvmSpawnArgs[0]![kvmSockIdx + 1]).toBe(
      tokSpawnArgs[0]![tokSockIdx + 1],
    )

    releaseTokenizerReady()
    const adapter = registerAdapter(await createPromise)
    await adapter.close()

    // promptTokens() passes prewarm_grammar: true when response_format or tools are present,
    // and omits it for plain chat prompts.
    const applyPayloads: Array<Record<string, unknown>> = []
    const tokAdapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: (op, payload) => {
          if (op === 'apply-template') {
            applyPayloads.push({ ...payload })
            return { prompt: 'rendered', tokens: [1, 2, 3, 4] }
          }
          throw new Error(`unexpected op ${op}`)
        },
      }),
    )

    expect(
      await tokAdapter.promptTokens({
        messages: [{ role: 'user', content: 'plain chat' }],
      }),
    ).toBe(4)
    expect(applyPayloads[0]).not.toHaveProperty('prewarm_grammar')

    expect(
      await tokAdapter.promptTokens({
        messages: [{ role: 'user', content: 'json schema' }],
        response_format: {
          type: 'json_schema',
          json_schema: { name: 'a', schema: { type: 'object' } },
        },
      }),
    ).toBe(4)
    expect(applyPayloads[1]!['prewarm_grammar']).toBe(true)

    expect(
      await tokAdapter.promptTokens({
        messages: [{ role: 'user', content: 'with tools' }],
        tools: [
          {
            type: 'function',
            function: {
              name: 'ping',
              parameters: { type: 'object', properties: {} },
            },
          },
        ],
      }),
    ).toBe(4)
    expect(applyPayloads[2]!['prewarm_grammar']).toBe(true)
  })

  it('defers warm guest spawn during init() when deferWarmGuest is true until startWarmGuestBackground() is invoked', async () => {
    // 1. With waitForStageFile + MetalAdapter.create({ deferWarmGuest: true }).
    const stageFixture = createGuestFixture('defer-warm-stage', 4096)
    const stageFile = join(stageFixture.guestDir, '.stage-ready')
    writeFileSync(stageFile, 'ok\n', 'utf8')
    const stageSpawns: string[] = []
    const stageSpawn: SpawnLike = (cmd, _args) => {
      stageSpawns.push(cmd)
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const stageAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: stageFixture.guestDir,
        model: stageFixture.modelPath,
        tokenizerBin: 'unused-tokenizer',
        tokenizerFactory: async () => makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        startWarmGuest: true,
        deferWarmGuest: true,
        waitForStageFile: stageFile,
        spawnImpl: stageSpawn,
        stdoutWrite: () => {},
        env: {},
      }),
    )

    expect(stageSpawns).toEqual([])
    expect(stageAdapter.warmGuestAlive).toBe(false)

    const stageBoot = stageAdapter.startWarmGuestBackground()
    expect(stageBoot).not.toBeNull()
    await stageBoot
    expect(stageSpawns).toHaveLength(1)
    expect(stageAdapter.warmGuestAlive).toBe(true)
    await stageAdapter.close()

    // 2. Without stage file via direct adapter.init({ deferWarmGuest: true }).
    const directFixture = createGuestFixture('defer-warm-direct', 4096)
    const directSpawns: string[] = []
    const directSpawn: SpawnLike = (cmd, _args) => {
      directSpawns.push(cmd)
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const directAdapter = registerAdapter(
      new MetalAdapter({
        guestDir: directFixture.guestDir,
        model: directFixture.modelPath,
        tokenizerBin: 'unused-tokenizer',
        tokenizerFactory: async () => makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        startWarmGuest: true,
        spawnImpl: directSpawn,
        stdoutWrite: () => {},
        env: {},
      }),
    )

    await directAdapter.init({ deferWarmGuest: true })
    expect(directSpawns).toEqual([])
    expect(directAdapter.warmGuestAlive).toBe(false)

    const directBoot = directAdapter.startWarmGuestBackground()
    expect(directBoot).not.toBeNull()
    await directBoot
    expect(directSpawns).toHaveLength(1)
    expect(directAdapter.warmGuestAlive).toBe(true)

    // 3. After close(), startWarmGuestBackground() is a no-op.
    await directAdapter.close()
    expect(directAdapter.startWarmGuestBackground()).toBeNull()
    expect(directSpawns).toHaveLength(1)
  })

  it('hydrates persisted RAM slots lazily on first reuse and records prefix_wait_ms in telemetry', async () => {
    const fixture = createGuestFixture('lazy-ram-and-prefix-wait')
    const prefixReadyFile = join(fixture.cacheDir, '.prefix-ready')

    const slot0Toks = makeRange(560, 100)
    const ramStatic = makeRange(240, 5000)
    const ramToks = [...ramStatic, ...makeRange(16, 7000)]

    // Seed persistent Slot 0 (544) and distinct static RAM slot (240) to fixture.cacheDir.
    const seedAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              initialStdout:
                'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
              onWrite: (data, proc) => {
                if (data.startsWith('sync-file-out ')) {
                  const lines = data.trimEnd().split('\n')
                  const outPath = lines[0]!.slice('sync-file-out '.length)
                  let totalBytes = 0
                  for (let i = 1; i < lines.length - 1; i++) {
                    totalBytes += Number.parseInt(lines[i]!.split(' ')[1]!, 10)
                  }
                  writeFileSync(outPath, Buffer.alloc(totalBytes, 0x22))
                  proc.pushStdout('synced\n')
                } else if (data === 'quit\n') {
                  proc.finish(0)
                }
              },
            }),
          ),
        stdoutWrite: () => {},
      }),
    )
    const seedBoot = seedAdapter.startWarmGuestBackground()
    expect(seedBoot).not.toBeNull()
    await seedBoot
    seedAdapter.prefixCache.plan(slot0Toks, 496)
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()

    const ramPlan = seedAdapter.prefixCache.plan(ramToks, 240)
    const ramSlotId = ramPlan.staticRamSlot
    expect(ramSlotId).toBeGreaterThan(0)
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()
    await seedAdapter.close()

    const slot0Query = [...slot0Toks.slice(0, 544), 901, 902]
    const ramQuery1 = [...ramStatic, 903, 904]
    const ramQuery2 = [...ramStatic, 905, 906]
    const promptQueue = [slot0Query, ramQuery1, ramQuery2]
    let promptIdx = 0

    const syncInFiles: string[] = []
    const commandLog: string[] = []
    const stdoutChunks: string[] = []
    let samplerPath = ''
    let readyTimer: ReturnType<typeof setTimeout> | null = null

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data.startsWith('sync-file-in ')) {
              const firstLine = data.split('\n')[0]!
              const filePath = firstLine.split(' ')[2]!
              syncInFiles.push(filePath)
              commandLog.push(
                filePath.includes('prefix-slot-')
                  ? 'sync-ram-slot'
                  : 'sync-slot0',
              )
              if (filePath.includes('prefix-slot-')) {
                setTimeout(() => {
                  proc.pushStdout('synced\n')
                }, 25)
              } else {
                proc.pushStdout('synced\n')
              }
            } else if (data === 'go\n') {
              commandLog.push('go')
              const req = readSamplerU32Array(
                samplerPath,
                PERSISTENT_REQ_BYTES,
                14,
              )
              const reuse = req[3]!
              const save = req[4]!
              let out = ''
              if (reuse > 0) {
                out += `cache restored: ${reuse}\n`
              }
              if (save > 0) {
                out += `cache saved: ${save}\n`
              }
              out += 'token 248046\nrequest-done\n'
              proc.pushStdout(out)
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const fakeTok: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        if (op === 'apply-template') {
          const toks = promptQueue[promptIdx++]!
          return { prompt: 'user', tokens: toks }
        }
        if (op === 'detokenize') {
          return { content: 'ok' }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => 248_046,
      sampleSpecFast: async () => [248_046],
      close: async () => {},
    }

    try {
      const adapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          prefixCacheDir: fixture.cacheDir,
          prefixReadyFile,
          stageWaitTimeoutMs: 5000,
          tokenizer: fakeTok,
          context: DEFAULT_CONTEXT,
          kvmBin: process.execPath,
          devKvmPath: null,
          spawnImpl: fakeSpawn,
          stdoutWrite: s => {
            stdoutChunks.push(s)
          },
        }),
      )

      readyTimer = setTimeout(() => {
        writeFileSync(prefixReadyFile, 'ok\n', 'utf8')
      }, 35)

      // Call 1 hits Slot 0: waits for prefixReadyFile -> prefix_wait_ms > 0, hydrates ONLY Slot 0 (0 RAM-slot sync-file-in).
      const res1 = await adapter.completion({
        messages: [{ role: 'user', content: 'call 1' }],
        max_tokens: 4,
      })
      expect(res1.cachedTokens).toBe(544)
      expect(syncInFiles).toEqual([join(fixture.cacheDir, 'prefix-cache.bin')])
      expect(commandLog).toEqual(['sync-slot0', 'go'])
      expect(adapter.prefixCache.hasPendingRamSlotHydration(ramSlotId)).toBe(
        true,
      )

      // Call 2 hits persisted RAM slot: lazily hydrates prefix-slot-<id>.bin BEFORE go\n and records prefix_wait_ms > 0.
      const res2 = await adapter.completion({
        messages: [{ role: 'user', content: 'call 2' }],
        max_tokens: 4,
      })
      expect(res2.cachedTokens).toBe(240)
      expect(syncInFiles).toEqual([
        join(fixture.cacheDir, 'prefix-cache.bin'),
        join(fixture.cacheDir, `prefix-slot-${ramSlotId}.bin`),
      ])
      expect(commandLog).toEqual(['sync-slot0', 'go', 'sync-ram-slot', 'go'])
      expect(adapter.prefixCache.hasPendingRamSlotHydration(ramSlotId)).toBe(
        false,
      )

      // Call 3 reuses the same RAM slot: 0 additional sync-file-in calls, prefix_wait_ms === 0.
      const res3 = await adapter.completion({
        messages: [{ role: 'user', content: 'call 3' }],
        max_tokens: 4,
      })
      expect(res3.cachedTokens).toBe(240)
      expect(syncInFiles).toHaveLength(2)
      expect(commandLog).toEqual([
        'sync-slot0',
        'go',
        'sync-ram-slot',
        'go',
        'go',
      ])

      const telemetry = parseTelemetryLines(stdoutChunks)
      expect(telemetry).toHaveLength(3)
      expect(typeof telemetry[0]!['prefix_wait_ms']).toBe('number')
      expect(telemetry[0]!['prefix_wait_ms'] as number).toBeGreaterThan(0)
      expect(telemetry[1]!['reuse_slot']).toBe(ramSlotId)
      expect(typeof telemetry[1]!['prefix_wait_ms']).toBe('number')
      expect(telemetry[1]!['prefix_wait_ms'] as number).toBeGreaterThan(0)
      expect(telemetry[2]!['reuse_slot']).toBe(ramSlotId)
      expect(telemetry[2]!['prefix_wait_ms']).toBe(0)
    } finally {
      if (readyTimer !== null) {
        clearTimeout(readyTimer)
      }
    }
  })

  it('decouples Slot 0 ready from async RAM-slots ready across split cache directories', async () => {
    const fixture = createGuestFixture('split-prefix-ready')
    const slotsCacheDir = join(fixture.cacheDir, '..', 'slots-cache')
    mkdirSync(slotsCacheDir, { recursive: true })
    const prefixReadyFile = join(fixture.cacheDir, '.prefix-ready')
    const slotsReadyFile = join(slotsCacheDir, '.slots-ready')

    const slot0Toks = makeRange(560, 100)
    const ramStatic = makeRange(240, 5000)
    const ramToks = [...ramStatic, ...makeRange(16, 7000)]

    // Seed split cacheDir (Slot 0) and slotsCacheDir (RAM slot).
    const seedAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
        prefixSlotsCacheDir: slotsCacheDir,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              initialStdout:
                'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
              onWrite: (data, proc) => {
                if (data.startsWith('sync-file-out ')) {
                  const lines = data.trimEnd().split('\n')
                  const outPath = lines[0]!.slice('sync-file-out '.length)
                  let totalBytes = 0
                  for (let i = 1; i < lines.length - 1; i++) {
                    totalBytes += Number.parseInt(lines[i]!.split(' ')[1]!, 10)
                  }
                  writeFileSync(outPath, Buffer.alloc(totalBytes, 0x33))
                  proc.pushStdout('synced\n')
                } else if (data === 'quit\n') {
                  proc.finish(0)
                }
              },
            }),
          ),
        stdoutWrite: () => {},
      }),
    )
    const seedBoot = seedAdapter.startWarmGuestBackground()
    await seedBoot
    seedAdapter.prefixCache.plan(slot0Toks, 496)
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()

    const ramPlan = seedAdapter.prefixCache.plan(ramToks, 240)
    const ramSlotId = ramPlan.staticRamSlot
    expect(ramSlotId).toBeGreaterThan(0)
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()
    await seedAdapter.close()

    // Slot 0 is ready immediately; RAM slots ready file does NOT exist yet during Call 1.
    writeFileSync(prefixReadyFile, 'ok\n', 'utf8')
    expect(existsSync(slotsReadyFile)).toBe(false)

    const slot0Query = [...slot0Toks.slice(0, 544), 901, 902]
    const ramQuery = [...ramStatic, 903, 904]
    const promptQueue = [slot0Query, ramQuery]
    let promptIdx = 0
    let samplerPath = ''
    const syncInFiles: string[] = []
    let slotsTimer: ReturnType<typeof setTimeout> | null = null

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data.startsWith('sync-file-in ')) {
              const firstLine = data.split('\n')[0]!
              syncInFiles.push(firstLine.split(' ')[2]!)
              proc.pushStdout('synced\n')
            } else if (data === 'go\n') {
              const req = readSamplerU32Array(
                samplerPath,
                PERSISTENT_REQ_BYTES,
                14,
              )
              const reuse = req[3]!
              const save = req[4]!
              let out = ''
              if (reuse > 0) {
                out += `cache restored: ${reuse}\n`
              }
              if (save > 0) {
                out += `cache saved: ${save}\n`
              }
              out += 'token 248046\nrequest-done\n'
              proc.pushStdout(out)
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const fakeTok: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        if (op === 'apply-template') {
          return { prompt: 'user', tokens: promptQueue[promptIdx++]! }
        }
        if (op === 'detokenize') {
          return { content: 'ok' }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => 248_046,
      sampleSpecFast: async () => [248_046],
      close: async () => {},
    }

    try {
      const adapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          prefixCacheDir: fixture.cacheDir,
          prefixSlotsCacheDir: slotsCacheDir,
          prefixReadyFile,
          prefixSlotsReadyFile: slotsReadyFile,
          stageWaitTimeoutMs: 5000,
          tokenizer: fakeTok,
          context: DEFAULT_CONTEXT,
          kvmBin: process.execPath,
          devKvmPath: null,
          spawnImpl: fakeSpawn,
          stdoutWrite: () => {},
        }),
      )

      // Call 1 matches Slot 0 and completes immediately WITHOUT waiting on slotsReadyFile!
      const res1 = await adapter.completion({
        messages: [{ role: 'user', content: 'call 1' }],
        max_tokens: 4,
      })
      expect(res1.cachedTokens).toBe(544)
      expect(existsSync(slotsReadyFile)).toBe(false)
      expect(syncInFiles).toEqual([join(fixture.cacheDir, 'prefix-cache.bin')])

      // Now RAM slots arrive asynchronously right as Call 3 arrives.
      slotsTimer = setTimeout(() => {
        writeFileSync(slotsReadyFile, 'ok\n', 'utf8')
      }, 30)

      const res3 = await adapter.completion({
        messages: [{ role: 'user', content: 'call 3' }],
        max_tokens: 4,
      })
      expect(res3.cachedTokens).toBe(240)
      expect(syncInFiles).toEqual([
        join(fixture.cacheDir, 'prefix-cache.bin'),
        join(slotsCacheDir, `prefix-slot-${ramSlotId}.bin`),
      ])
    } finally {
      if (slotsTimer !== null) {
        clearTimeout(slotsTimer)
      }
    }
  })

  it('hydrates deferred RAM slots in the background between idle calls and awaits in-flight hydration cleanly', async () => {
    const fixture = createGuestFixture('bg-ram-hydrate')
    const slot0Toks = makeRange(560, 100)
    const ramStatic = makeRange(240, 5000)
    const ramToks = [...ramStatic, ...makeRange(16, 7000)]

    const seedAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              initialStdout:
                'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
              onWrite: (data, proc) => {
                if (data.startsWith('sync-file-out ')) {
                  const lines = data.trimEnd().split('\n')
                  const outPath = lines[0]!.slice('sync-file-out '.length)
                  let totalBytes = 0
                  for (let i = 1; i < lines.length - 1; i++) {
                    totalBytes += Number.parseInt(lines[i]!.split(' ')[1]!, 10)
                  }
                  writeFileSync(outPath, Buffer.alloc(totalBytes, 0x44))
                  proc.pushStdout('synced\n')
                } else if (data === 'quit\n') {
                  proc.finish(0)
                }
              },
            }),
          ),
        stdoutWrite: () => {},
      }),
    )
    await seedAdapter.startWarmGuestBackground()
    seedAdapter.prefixCache.plan(slot0Toks, 496)
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()
    const ramPlan = seedAdapter.prefixCache.plan(ramToks, 240)
    const ramSlotId = ramPlan.staticRamSlot
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()
    await seedAdapter.close()

    const runScenario = async (
      ramSyncDelayMs: number,
      gapBeforeCall2Ms: number,
    ) => {
      const slot0Query = [...slot0Toks.slice(0, 544), 901, 902]
      const ramQuery = [...ramStatic, 903, 904]
      const prompts = [slot0Query, ramQuery]
      let promptIdx = 0
      let samplerPath = ''
      const commandLog: string[] = []
      const stdoutChunks: string[] = []

      const fakeSpawn: SpawnLike = (_cmd, args) => {
        samplerPath = args[args.indexOf('--sampler-file') + 1]!
        return asChildProcess(
          new FakeChildProcess({
            initialStdout:
              'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
            onWrite: (data, proc) => {
              if (data.startsWith('sync-file-in ')) {
                const filePath = data.split('\n')[0]!.split(' ')[2]!
                if (filePath.includes('prefix-slot-')) {
                  commandLog.push('sync-ram-slot-start')
                  setTimeout(() => {
                    commandLog.push('sync-ram-slot-done')
                    proc.pushStdout('synced\n')
                  }, ramSyncDelayMs)
                } else {
                  commandLog.push('sync-slot0')
                  proc.pushStdout('synced\n')
                }
              } else if (data === 'go\n') {
                commandLog.push('go')
                const req = readSamplerU32Array(
                  samplerPath,
                  PERSISTENT_REQ_BYTES,
                  14,
                )
                const reuse = req[3]!
                const save = req[4]!
                let out = ''
                if (reuse > 0) {
                  out += `cache restored: ${reuse}\n`
                }
                if (save > 0) {
                  out += `cache saved: ${save}\n`
                }
                out += 'token 248046\nrequest-done\n'
                proc.pushStdout(out)
              } else if (data === 'quit\n') {
                proc.finish(0)
              }
            },
          }),
        )
      }

      const fakeTok: TokenizerClient = {
        request: async payload => {
          const op = String(payload['op'])
          if (op === 'apply-template') {
            return { prompt: 'user', tokens: prompts[promptIdx++]! }
          }
          if (op === 'detokenize') {
            return { content: 'ok' }
          }
          throw new Error(`unexpected op ${op}`)
        },
        sampleFast: async () => 248_046,
        sampleSpecFast: async () => [248_046],
        close: async () => {},
      }

      const adapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          prefixCacheDir: fixture.cacheDir,
          tokenizer: fakeTok,
          context: DEFAULT_CONTEXT,
          kvmBin: process.execPath,
          devKvmPath: null,
          spawnImpl: fakeSpawn,
          stdoutWrite: s => {
            stdoutChunks.push(s)
          },
        }),
      )

      const res1 = await adapter.completion({
        messages: [{ role: 'user', content: 'call 1' }],
        max_tokens: 4,
      })
      expect(res1.cachedTokens).toBe(544)

      await new Promise(resolveWait => {
        setTimeout(resolveWait, gapBeforeCall2Ms)
      })

      const res2 = await adapter.completion({
        messages: [{ role: 'user', content: 'call 2' }],
        max_tokens: 4,
      })
      expect(res2.cachedTokens).toBe(240)
      await adapter.close()

      return { commandLog, telemetry: parseTelemetryLines(stdoutChunks) }
    }

    // 1. Idle gap finishes background hydration BEFORE Call 2 arrives -> prefix_wait_ms === 0!
    const idleResult = await runScenario(10, 45)
    expect(idleResult.commandLog).toEqual([
      'sync-slot0',
      'go',
      'sync-ram-slot-start',
      'sync-ram-slot-done',
      'go',
    ])
    expect(idleResult.telemetry[1]!['reuse_slot']).toBe(ramSlotId)
    expect(idleResult.telemetry[1]!['prefix_wait_ms']).toBe(0)

    // 2. Call 2 arrives MID-background-hydration -> cleanly awaits in-flight sync-file-in without racing or duplicating!
    const overlapResult = await runScenario(45, 10)
    expect(overlapResult.commandLog).toEqual([
      'sync-slot0',
      'go',
      'sync-ram-slot-start',
      'sync-ram-slot-done',
      'go',
    ])
    expect(overlapResult.telemetry[1]!['reuse_slot']).toBe(ramSlotId)
    expect(
      overlapResult.telemetry[1]!['prefix_wait_ms'] as number,
    ).toBeGreaterThan(0)
  })

  it('falls back to cold prefill on adaptive prefix_wait_ms ceiling and recovers Slot 0 asynchronously', async () => {
    const fixture = createGuestFixture('adaptive-prefix-wait')
    const prefixReadyFile = join(fixture.cacheDir, '.slow-prefix-ready')

    const slot0Toks = makeRange(160, 100)
    const seedAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
      }),
    )
    seedAdapter.prefixCache.plan(slot0Toks)
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()
    await seedAdapter.close()

    const shortColdPrompt = makeRange(12, 500)
    const slot0Query = [...slot0Toks.slice(0, 144), 901, 902]
    const prompts = [shortColdPrompt, slot0Query]
    let promptIdx = 0
    let samplerPath = ''
    const stderrLogs: string[] = []
    let readyTimer: ReturnType<typeof setTimeout> | null = null

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (
              data.startsWith('sync-file-in ') ||
              data.startsWith('sync-file-out ')
            ) {
              proc.pushStdout('synced\n')
            } else if (data === 'go\n') {
              const req = readSamplerU32Array(
                samplerPath,
                PERSISTENT_REQ_BYTES,
                14,
              )
              const reuse = req[3]!
              const save = req[4]!
              let out = ''
              if (reuse > 0) {
                out += `cache restored: ${reuse}\n`
              }
              if (save > 0) {
                out += `cache saved: ${save}\n`
              }
              out += 'token 248046\nrequest-done\n'
              proc.pushStdout(out)
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const fakeTok: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        if (op === 'apply-template') {
          return { prompt: 'user', tokens: prompts[promptIdx++]! }
        }
        if (op === 'detokenize') {
          return { content: 'ok' }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => 248_046,
      sampleSpecFast: async () => [248_046],
      close: async () => {},
    }

    try {
      const adapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          prefixCacheDir: fixture.cacheDir,
          prefixReadyFile,
          prefixWaitMaxMs: 40,
          stageWaitTimeoutMs: 5000,
          tokenizer: fakeTok,
          context: DEFAULT_CONTEXT,
          kvmBin: process.execPath,
          devKvmPath: null,
          spawnImpl: fakeSpawn,
          stdoutWrite: () => {},
          stderrWrite: s => {
            stderrLogs.push(s)
          },
        }),
      )

      readyTimer = setTimeout(() => {
        writeFileSync(prefixReadyFile, 'ok\n', 'utf8')
      }, 90)

      // Call 1 trips the 40ms adaptive ceiling and falls back to cold prefill with cache_prompt=true (too short to overwrite Slot 0).
      const started = performance.now()
      const res1 = await adapter.completion({
        messages: [{ role: 'user', content: 'cold call 1' }],
        max_tokens: 4,
      })
      const elapsed1 = performance.now() - started
      expect(res1.cachedTokens).toBe(0)
      expect(elapsed1).toBeLessThan(200)
      expect(stderrLogs.join('')).toContain(
        'metal-prefix-wait-ceiling-exceeded',
      )
      expect(adapter.warmGuestAlive).toBe(true)

      // Wait for background watcher to observe prefixReadyFile and recover Slot 0.
      await new Promise(resolveWait => {
        setTimeout(resolveWait, 120)
      })

      // Call 2 hits asynchronously recovered Slot 0 cleanly!
      const res2 = await adapter.completion({
        messages: [{ role: 'user', content: 'warm call 2' }],
        max_tokens: 4,
      })
      expect(res2.cachedTokens).toBe(144)
    } finally {
      if (readyTimer !== null) {
        clearTimeout(readyTimer)
      }
    }
  })

  it('deduplicates Call 5 streamed tool-call parse-chat IPC while preserving multi-chunk and max_tokens behavior', async () => {
    const tools = [
      {
        type: 'function',
        function: {
          name: 'read_file',
          parameters: {
            type: 'object',
            properties: { path: { type: 'string' } },
            required: ['path'],
          },
        },
      },
    ]

    const runToolStream = async (chunks: ReadonlyArray<readonly number[]>) => {
      const parseChatRequests: Array<Record<string, unknown>> = []
      const emittedTools: Array<{
        nameDelta: string
        argumentsDelta: string
      }> = []
      const adapter = registerAdapter(
        new MetalAdapter({
          guestDir: '/tmp/guest',
          tokenizer: (op, payload) => {
            if (op === 'apply-template') {
              return { prompt: 'user' }
            }
            if (op === 'prompt-tokens') {
              return { tokens: [1, 2, 3] }
            }
            if (op === 'parse-chat') {
              parseChatRequests.push({ ...payload })
              const toks = (payload['tokens'] as number[] | undefined) ?? []
              const args =
                toks.length <= 2 ? '{"path":"RE' : '{"path":"README.md"}'
              return {
                message: {
                  role: 'assistant',
                  content: '',
                  tool_calls: [
                    {
                      id: 'call_1',
                      type: 'function',
                      function: { name: 'read_file', arguments: args },
                    },
                  ],
                },
              }
            }
            throw new Error(`unexpected op ${op}`)
          },
        }),
      )
      vi.spyOn(adapter, 'generate').mockImplementation(
        async (_tokens, _count, options) => {
          const all: number[] = []
          for (const chunk of chunks) {
            all.push(...chunk)
            await options?.onToken?.([...all])
          }
          return all
        },
      )
      const res = await adapter.completion(
        {
          messages: [{ role: 'user', content: 'read README.md' }],
          tools,
          tool_choice: 'auto',
          stream: true,
        },
        {
          onTool: (_index, _id, nameDelta, argumentsDelta) => {
            emittedTools.push({ nameDelta, argumentsDelta })
          },
        },
      )
      return { res, parseChatRequests, emittedTools }
    }

    // 1. Single final streamed batch ending with stop token: exact 1 parse-chat IPC (reused by _parseFinalChatResponse).
    const single = await runToolStream([[10, 11, 12, 248_046]])
    expect(single.parseChatRequests).toEqual([{ tokens: [10, 11, 12] }])
    expect(single.res.finishReason).toBe('tool_calls')
    expect(single.res.toolCalls).toHaveLength(1)
    expect(single.res.toolCalls[0]!.arguments).toEqual({ path: 'README.md' })

    // 2. Multi-chunk stream ending with stop token: 1 partial + 1 final (NOT 3!).
    const multi = await runToolStream([
      [10, 11],
      [12, 248_046],
    ])
    expect(multi.parseChatRequests).toEqual([
      { tokens: [10, 11], partial: true },
      { tokens: [10, 11, 12] },
    ])
    expect(multi.res.finishReason).toBe('tool_calls')
    expect(multi.res.toolCalls[0]!.arguments).toEqual({ path: 'README.md' })
    expect(multi.emittedTools.map(item => item.argumentsDelta).join('')).toBe(
      '{"path":"README.md"}',
    )

    // 3. Truncated without stop token (max_tokens hit): streaming uses partial: true, final still invokes parse-chat.
    await expect(runToolStream([[10, 11]])).rejects.toMatchObject({
      code: 'incomplete_completion',
    })
  })

  it('uses a 4-entry LRU template cache for plain chat without skipping grammar or tool state updates', async () => {
    const applyCalls: Array<Record<string, unknown>> = []
    let seq = 100
    const fakeTok: TokenizerClient = {
      request: async payload => {
        if (payload['op'] === 'apply-template') {
          applyCalls.push({ ...payload })
          seq += 1
          return { prompt: 'rendered', tokens: [seq, seq + 1] }
        }
        throw new Error(`unexpected op ${String(payload['op'])}`)
      },
      sampleFast: async () => 1,
      sampleSpecFast: async () => [1],
      close: async () => {},
    }

    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir: '/tmp/guest',
        tokenizer: fakeTok,
      }),
    )

    const p1 = [{ role: 'user', content: 'p1' }]
    const p2 = [{ role: 'user', content: 'p2' }]
    const p3 = [{ role: 'user', content: 'p3' }]
    const p4 = [{ role: 'user', content: 'p4' }]
    const p5 = [{ role: 'user', content: 'p5' }]

    // Fill 4-entry LRU with P1..P4.
    const t1 = await adapter.tokenizePrompt(p1)
    const t2 = await adapter.tokenizePrompt(p2)
    const t3 = await adapter.tokenizePrompt(p3)
    const t4 = await adapter.tokenizePrompt(p4)
    expect(applyCalls).toHaveLength(4)

    // Repeating all 4 plain-chat prompts hits the 4-entry LRU with 0 IPCs!
    expect(await adapter.tokenizePrompt(p1)).toEqual(t1)
    expect(await adapter.tokenizePrompt(p2)).toEqual(t2)
    expect(await adapter.tokenizePrompt(p3)).toEqual(t3)
    expect(await adapter.tokenizePrompt(p4)).toEqual(t4)
    expect(applyCalls).toHaveLength(4)

    // Adding P5 evicts LRU (P1); P2..P5 still hit, P1 misses.
    const t5 = await adapter.tokenizePrompt(p5)
    expect(applyCalls).toHaveLength(5)
    expect(await adapter.tokenizePrompt(p2)).toEqual(t2)
    expect(await adapter.tokenizePrompt(p5)).toEqual(t5)
    expect(applyCalls).toHaveLength(5)
    await adapter.tokenizePrompt(p1)
    expect(applyCalls).toHaveLength(6)

    // Switching to a JSON schema prompt sets active grammar state -> returning to plain chat P1 MUST call apply-template to clear grammar!
    const fmt = {
      type: 'json_schema',
      json_schema: { name: 's', schema: { type: 'object' } },
    }
    const fmtToks = await adapter.tokenizePrompt(p2, fmt)
    expect(applyCalls).toHaveLength(7)
    // Immediate exact repeat of same grammar prompt hits active tokenizer state (0 IPCs).
    expect(await adapter.tokenizePrompt(p2, fmt)).toEqual(fmtToks)
    expect(applyCalls).toHaveLength(7)

    // Switching back to plain chat P1 MUST invoke apply-template so tokenizer clears active grammar_state!
    await adapter.tokenizePrompt(p1)
    expect(applyCalls).toHaveLength(8)

    // Switching between two distinct tool prompts MUST invoke apply-template so parser_state/grammar_state never go stale!
    const toolA = [
      {
        type: 'function' as const,
        function: {
          name: 'tool_a',
          parameters: { type: 'object', properties: {} },
        },
      },
    ]
    const toolB = [
      {
        type: 'function' as const,
        function: {
          name: 'tool_b',
          parameters: { type: 'object', properties: {} },
        },
      },
    ]
    await adapter.tokenizePrompt(p1, null, toolA, 'auto', true)
    expect(applyCalls).toHaveLength(9)
    await adapter.tokenizePrompt(p1, null, toolB, 'auto', true)
    expect(applyCalls).toHaveLength(10)
    await adapter.tokenizePrompt(p1, null, toolA, 'auto', true)
    expect(applyCalls).toHaveLength(11)
  })

  it('skips blocking on pending prefixSlotsReadyFile for short < 64-token prompts while awaiting for >= 64-token prompts', async () => {
    const fixture = createGuestFixture('short-prompt-skip-slots-wait')
    const slotsCacheDir = join(fixture.cacheDir, '..', 'slots-cache')
    mkdirSync(slotsCacheDir, { recursive: true })
    const prefixReadyFile = join(fixture.cacheDir, '.prefix-ready')
    const slotsReadyFile = join(slotsCacheDir, '.slots-ready')

    const slot0Toks = makeRange(560, 100)
    const ramStatic = makeRange(240, 5000)
    const ramToks = [...ramStatic, ...makeRange(16, 7000)]

    const seedAdapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizer: makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        prefixCacheDir: fixture.cacheDir,
        prefixSlotsCacheDir: slotsCacheDir,
        kvmBin: process.execPath,
        devKvmPath: null,
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              initialStdout:
                'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
              onWrite: (data, proc) => {
                if (data.startsWith('sync-file-out ')) {
                  const lines = data.trimEnd().split('\n')
                  const outPath = lines[0]!.slice('sync-file-out '.length)
                  let totalBytes = 0
                  for (let i = 1; i < lines.length - 1; i++) {
                    totalBytes += Number.parseInt(lines[i]!.split(' ')[1]!, 10)
                  }
                  writeFileSync(outPath, Buffer.alloc(totalBytes, 0x33))
                  proc.pushStdout('synced\n')
                } else if (data === 'quit\n') {
                  proc.finish(0)
                }
              },
            }),
          ),
        stdoutWrite: () => {},
      }),
    )
    await seedAdapter.startWarmGuestBackground()
    seedAdapter.prefixCache.plan(slot0Toks, 496)
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()

    const ramPlan = seedAdapter.prefixCache.plan(ramToks, 240)
    const ramSlotId = ramPlan.staticRamSlot
    expect(ramSlotId).toBeGreaterThan(0)
    seedAdapter.prefixCache.machine.markStarted()
    seedAdapter.prefixCache.machine.markSaved()
    await seedAdapter.prefixCache.commitPrefixCache()
    await seedAdapter.close()

    writeFileSync(prefixReadyFile, 'ok\n', 'utf8')
    expect(existsSync(slotsReadyFile)).toBe(false)

    const slot0Query = [...slot0Toks.slice(0, 544), 901, 902]
    const shortQuery = makeRange(17, 9000)
    const ramQuery = [...ramStatic, 903, 904]
    const promptQueue = [slot0Query, shortQuery, ramQuery]
    let promptIdx = 0
    let samplerPath = ''
    const stdoutChunks: string[] = []
    let slotsTimer: ReturnType<typeof setTimeout> | null = null

    const fakeSpawn: SpawnLike = (_cmd, args) => {
      samplerPath = args[args.indexOf('--sampler-file') + 1]!
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data.startsWith('sync-file-in ')) {
              proc.pushStdout('synced\n')
            } else if (data === 'go\n') {
              const req = readSamplerU32Array(
                samplerPath,
                PERSISTENT_REQ_BYTES,
                14,
              )
              const reuse = req[3]!
              const save = req[4]!
              let out = ''
              if (reuse > 0) {
                out += `cache restored: ${reuse}\n`
              }
              if (save > 0) {
                out += `cache saved: ${save}\n`
              }
              out += 'token 248046\nrequest-done\n'
              proc.pushStdout(out)
            } else if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const fakeTok: TokenizerClient = {
      request: async payload => {
        const op = String(payload['op'])
        if (op === 'apply-template') {
          return { prompt: 'user', tokens: promptQueue[promptIdx++]! }
        }
        if (op === 'detokenize') {
          return { content: 'OK' }
        }
        throw new Error(`unexpected op ${op}`)
      },
      sampleFast: async () => 248_046,
      sampleSpecFast: async () => [248_046],
      close: async () => {},
    }

    try {
      const adapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          prefixCacheDir: fixture.cacheDir,
          prefixSlotsCacheDir: slotsCacheDir,
          prefixReadyFile,
          prefixSlotsReadyFile: slotsReadyFile,
          stageWaitTimeoutMs: 5000,
          tokenizer: fakeTok,
          context: DEFAULT_CONTEXT,
          kvmBin: process.execPath,
          devKvmPath: null,
          spawnImpl: fakeSpawn,
          stdoutWrite: s => {
            stdoutChunks.push(s)
          },
        }),
      )

      // Call 1 hits Slot 0 while slotsReadyFile is still pending.
      const res1 = await adapter.completion({
        messages: [{ role: 'user', content: 'call 1' }],
        max_tokens: 4,
      })
      expect(res1.cachedTokens).toBe(544)
      expect(existsSync(slotsReadyFile)).toBe(false)

      // Call 2 is a 17-token (< 64) prompt: MUST NOT block on pending slotsReadyFile (prefix_wait_ms === 0).
      const call2Start = performance.now()
      const res2 = await adapter.completion({
        messages: [{ role: 'user', content: 'Reply with only the word OK.' }],
        max_tokens: 4,
      })
      const call2ElapsedMs = performance.now() - call2Start
      expect(res2.cachedTokens).toBe(0)
      expect(existsSync(slotsReadyFile)).toBe(false)
      expect(call2ElapsedMs).toBeLessThan(200)

      // Call 3 is a 242-token (>= 64) prompt: MUST await slotsReadyFile and reuse the RAM slot.
      slotsTimer = setTimeout(() => {
        writeFileSync(slotsReadyFile, 'ok\n', 'utf8')
      }, 35)
      const res3 = await adapter.completion({
        messages: [{ role: 'user', content: 'call 3' }],
        max_tokens: 4,
      })
      expect(res3.cachedTokens).toBe(240)

      const telemetry = parseTelemetryLines(stdoutChunks)
      expect(telemetry).toHaveLength(3)
      expect(telemetry[1]!['prefix_wait_ms']).toBe(0)
      expect(telemetry[2]!['prefix_wait_ms'] as number).toBeGreaterThan(0)
      expect(telemetry[2]!['reuse_slot']).toBe(ramSlotId)

      // Non-blocking merge check: when slotsReadyFile ALREADY exists before a short < 64-token prompt,
      // _tryLoadPersistentRamSlotsNonBlocking merges RAM slots immediately with prefix_wait_ms === 0.
      const readySlotsFile = join(slotsCacheDir, '.slots-ready-2')
      const readyOut: string[] = []
      let readyPromptIdx = 0
      const readyPrompts = [slot0Query, shortQuery]
      const readyAdapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          prefixCacheDir: fixture.cacheDir,
          prefixSlotsCacheDir: slotsCacheDir,
          prefixReadyFile,
          prefixSlotsReadyFile: readySlotsFile,
          stageWaitTimeoutMs: 5000,
          tokenizer: {
            request: async payload => {
              const op = String(payload['op'])
              if (op === 'apply-template') {
                return {
                  prompt: 'user',
                  tokens: readyPrompts[readyPromptIdx++]!,
                }
              }
              if (op === 'detokenize') {
                return { content: 'OK' }
              }
              throw new Error(`unexpected op ${op}`)
            },
            sampleFast: async () => 248_046,
            sampleSpecFast: async () => [248_046],
            close: async () => {},
          },
          context: DEFAULT_CONTEXT,
          kvmBin: process.execPath,
          devKvmPath: null,
          spawnImpl: fakeSpawn,
          stdoutWrite: s => {
            readyOut.push(s)
          },
        }),
      )
      await readyAdapter.completion({
        messages: [{ role: 'user', content: 'call 1 slot0' }],
        max_tokens: 4,
      })
      expect(readyAdapter.prefixCache.ramPrefixSlots.has(ramSlotId)).toBe(false)
      writeFileSync(readySlotsFile, 'ok\n', 'utf8')
      await readyAdapter.completion({
        messages: [{ role: 'user', content: 'short after ready' }],
        max_tokens: 4,
      })
      expect(readyAdapter.prefixCache.ramPrefixSlots.has(ramSlotId)).toBe(true)
      const readyTelemetry = parseTelemetryLines(readyOut)
      expect(readyTelemetry).toHaveLength(2)
      expect(readyTelemetry[1]!['prefix_wait_ms']).toBe(0)
    } finally {
      if (slotsTimer !== null) {
        clearTimeout(slotsTimer)
      }
    }
  })

  it('spawns aiah-kvm --snapshot-cow in parallel with tokenizer initialization before tokenizer resolves', async () => {
    const fixture = createGuestFixture('parallel-cow-tok', 4096)
    const snapshotPath = join(fixture.guestDir, 'warm.snap')
    writeFileSync(snapshotPath, 'SNAP')
    const events: string[] = []
    let resolveTokenizer:
      | ((tok: ReturnType<typeof makeNoopTokenizer>) => void)
      | null = null
    const tokPromise = new Promise<ReturnType<typeof makeNoopTokenizer>>(
      resolve => {
        resolveTokenizer = resolve
      },
    )

    const cowSpawn: SpawnLike = (cmd, args) => {
      events.push(`kvm-spawn:${cmd}:${args.includes('--snapshot-cow')}`)
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const createPromise = MetalAdapter.create({
      guestDir: fixture.guestDir,
      model: fixture.modelPath,
      tokenizerBin: 'unused-tokenizer',
      tokenizerFactory: async () => {
        events.push('tok-start')
        const tok = await tokPromise
        events.push('tok-done')
        return tok
      },
      context: DEFAULT_CONTEXT,
      kvmBin: process.execPath,
      devKvmPath: null,
      startWarmGuest: true,
      snapshotCowPath: snapshotPath,
      spawnImpl: cowSpawn,
      stdoutWrite: () => {},
      env: {},
    })

    // Give microtasks/event loop a tick so both tokenizerFactory and KVM boot launch.
    await new Promise(resolve => setTimeout(resolve, 25))
    expect(events).toContain('tok-start')
    expect(
      events.some(e => e.startsWith('kvm-spawn:') && e.endsWith(':true')),
    ).toBe(true)
    expect(events).not.toContain('tok-done')

    resolveTokenizer!(makeNoopTokenizer())
    const adapter = registerAdapter(await createPromise)
    expect(adapter.warmGuestAlive).toBe(true)
    expect(events.indexOf('tok-done')).toBeGreaterThan(
      events.findIndex(e => e.startsWith('kvm-spawn:')),
    )
    await adapter.close()
  })

  it('aborts in-flight parallel aiah-kvm --snapshot-cow boot cleanly without deadlock when tokenizerFactory rejects', async () => {
    const fixture = createGuestFixture('parallel-cow-tok-fail', 4096)
    const snapshotPath = join(fixture.guestDir, 'warm.snap')
    writeFileSync(snapshotPath, 'SNAP')
    let spawnedProc: FakeChildProcess | null = null

    const hangingCowSpawn: SpawnLike = () => {
      // Never emits guest-ready, simulating an in-flight CoW boot when
      // tokenizer initialization rejects.
      spawnedProc = new FakeChildProcess({ initialStdout: '' })
      return asChildProcess(spawnedProc)
    }

    const t0 = Date.now()
    await expect(
      MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizerBin: 'unused-tokenizer',
        tokenizerFactory: async () => {
          await new Promise(resolve => setTimeout(resolve, 20))
          throw new Error('synthetic tokenizer init failure')
        },
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        startWarmGuest: true,
        snapshotCowPath: snapshotPath,
        spawnImpl: hangingCowSpawn,
        stdoutWrite: () => {},
        env: {},
      }),
    ).rejects.toThrow('synthetic tokenizer init failure')

    const elapsedMs = Date.now() - t0
    expect(spawnedProc).not.toBeNull()
    expect(spawnedProc!.killed).toBe(true)
    expect(elapsedMs).toBeLessThan(1500)
  })

  it('honors explicit deferWarmGuest: true constructor option even when snapshotCowPath is set', async () => {
    const fixture = createGuestFixture('defer-cow-explicit', 4096)
    const snapshotPath = join(fixture.guestDir, 'warm.snap')
    writeFileSync(snapshotPath, 'SNAP')
    let spawnCount = 0

    const cowSpawn: SpawnLike = () => {
      spawnCount += 1
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const adapter = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizerBin: 'unused-tokenizer',
        tokenizerFactory: async () => makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        startWarmGuest: true,
        deferWarmGuest: true,
        snapshotCowPath: snapshotPath,
        spawnImpl: cowSpawn,
        stdoutWrite: () => {},
        env: {},
      }),
    )
    expect(spawnCount).toBe(0)
    await adapter.close()
  })

  it('enables warm MTP batching when --snapshot-cow ready banner includes Draft model ready (Qwen3.5-4B-MTP) and keeps it off when absent', async () => {
    const fixture = createGuestFixture('cow-mtp-banner', 4096)
    const snapshotPath = join(fixture.guestDir, 'warm.snap')
    writeFileSync(snapshotPath, 'SNAP')

    const makeCowSpawn = (includeMtpBanner: boolean): SpawnLike => {
      return () =>
        asChildProcess(
          new FakeChildProcess({
            initialStdout: includeMtpBanner
              ? 'SMP workers ready: 4\nISA: avx512-vnni\nDraft model ready (Qwen3.5-4B-MTP)\nguest-ready\n'
              : 'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
            onWrite: (data, proc) => {
              if (data === 'quit\n') {
                proc.finish(0)
              }
            },
          }),
        )
    }

    const withMtp = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizerBin: 'unused-tokenizer',
        tokenizerFactory: async () => makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        startWarmGuest: true,
        snapshotCowPath: snapshotPath,
        spawnImpl: makeCowSpawn(true),
        stdoutWrite: () => {},
        env: {},
      }),
    )
    await withMtp.startWarmGuestBackground()
    expect(
      (
        withMtp as unknown as { canUseWarmMultiReqMtp: () => boolean }
      ).canUseWarmMultiReqMtp(),
    ).toBe(true)
    await withMtp.close()

    const withoutMtp = registerAdapter(
      await MetalAdapter.create({
        guestDir: fixture.guestDir,
        model: fixture.modelPath,
        tokenizerBin: 'unused-tokenizer',
        tokenizerFactory: async () => makeNoopTokenizer(),
        context: DEFAULT_CONTEXT,
        kvmBin: process.execPath,
        devKvmPath: null,
        startWarmGuest: true,
        snapshotCowPath: snapshotPath,
        spawnImpl: makeCowSpawn(false),
        stdoutWrite: () => {},
        env: {},
      }),
    )
    await withoutMtp.startWarmGuestBackground()
    expect(
      (
        withoutMtp as unknown as { canUseWarmMultiReqMtp: () => boolean }
      ).canUseWarmMultiReqMtp(),
    ).toBe(false)
    await withoutMtp.close()
  })

  it('preserves Draft model ready (Qwen3.5-4B-MTP) in aiah-kvm.c snap_v2_warm_ready banner and gates MoE self-spec off by default', async () => {
    const kvmSource = readFileSync(
      new URL('../../../../../scripts/boot/metal/aiah-kvm.c', import.meta.url),
      'utf8',
    )
    expect(kvmSource).toContain('AIAH_MTP_MAGIC')
    expect(kvmSource).toContain('SNAPSHOT_V2_FLAG_HAS_DRAFT_CACHE')
    expect(kvmSource).toContain('SNAPSHOT_V2_FLAG_MTP_READY')
    expect(kvmSource).toContain('SNAPSHOT_V2_FLAG_MTP_KNOWN')
    expect(kvmSource).toContain('snapshot_v2_should_emit_mtp_ready')
    expect(kvmSource).toContain('g_guest_mtp_ready')
    expect(kvmSource).toContain('Draft model ready (Qwen3.5-4B-MTP)')
    expect(kvmSource).toMatch(/snap_mtp_ready[\s\S]*?ready_banner/)

    const kernelMain = readFileSync(
      new URL(
        '../../../../../scripts/boot/metal/kernel/main.c',
        import.meta.url,
      ),
      'utf8',
    )
    expect(kernelMain).toContain('moe_self_spec_enabled = 0u;')
    expect(kernelMain).toContain('"moe_self_spec"')
    expect(kernelMain).toMatch(/if\s*\(\s*moe_self_spec_enabled\s*&&/)

    const moeCheckSource = readFileSync(
      new URL(
        '../../../../../scripts/boot/metal/check/moe.mts',
        import.meta.url,
      ),
      'utf8',
    )
    expect(moeCheckSource).toContain('AIAH_METAL_MOE_SELF_SPEC')
    expect(moeCheckSource).toContain("moeSelfSpec ? ' moe_self_spec=1' : ''")

    // Warm guest cmdline omits moe_self_spec by default (and for '0'/'false')
    // and forwards moe_self_spec=1 only when explicitly opted in ('1'/'true').
    const fixture = createGuestFixture('moe-self-spec-flag', 4096)
    const capturedCmdlines: string[] = []
    const captureSpawn: SpawnLike = (_cmd, args) => {
      const idx = args.indexOf('--cmdline')
      if (idx >= 0 && typeof args[idx + 1] === 'string') {
        capturedCmdlines.push(args[idx + 1]!)
      }
      return asChildProcess(
        new FakeChildProcess({
          initialStdout:
            'SMP workers ready: 4\nISA: avx512-vnni\nguest-ready\n',
          onWrite: (data, proc) => {
            if (data === 'quit\n') {
              proc.finish(0)
            }
          },
        }),
      )
    }

    const cases: ReadonlyArray<{
      readonly env: NodeJS.ProcessEnv
      readonly expectOptIn: boolean
    }> = [
      { env: {}, expectOptIn: false },
      { env: { AIAH_METAL_MOE_SELF_SPEC: '0' }, expectOptIn: false },
      { env: { AIAH_METAL_MOE_SELF_SPEC: 'false' }, expectOptIn: false },
      { env: { AIAH_METAL_MOE_SELF_SPEC: '1' }, expectOptIn: true },
      { env: { AIAH_METAL_MOE_SELF_SPEC: 'TRUE' }, expectOptIn: true },
    ]
    for (const tc of cases) {
      const adapter = registerAdapter(
        await MetalAdapter.create({
          guestDir: fixture.guestDir,
          model: fixture.modelPath,
          tokenizerBin: 'unused-tokenizer',
          tokenizerFactory: async () => makeNoopTokenizer(),
          context: DEFAULT_CONTEXT,
          kvmBin: process.execPath,
          devKvmPath: null,
          startWarmGuest: true,
          spawnImpl: captureSpawn,
          stdoutWrite: () => {},
          env: tc.env,
        }),
      )
      await adapter.startWarmGuestBackground()
      await adapter.close()
    }

    expect(capturedCmdlines.length).toBe(cases.length)
    for (let i = 0; i < cases.length; i++) {
      if (cases[i]!.expectOptIn) {
        expect(capturedCmdlines[i]!.split(' ')).toContain('moe_self_spec=1')
      } else {
        expect(capturedCmdlines[i]).not.toContain('moe_self_spec=')
      }
    }
  })
})
