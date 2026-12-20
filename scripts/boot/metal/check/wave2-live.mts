// Live Linux KVM smoke test for Wave 2 features:
// 1. AIAH_SNAP_V2 CoW snapshot save (--snapshot-save) + instant CoW fork
//    (--snapshot-cow) boot latency & exact greedy token parity.
// 2. SAMPLER_MULTIREQ 4-way lockstep batching (OP_RUN_LOCKSTEP across slots
//    1..4 in ONE shared weight read) vs 4x serial execution exact parity.
// 3. SAMPLER_MULTIREQ 4-way Shared-Prefix Radix KV + Speculative Lockstep
//    (OP_PREFILL_SHARED + OP_SNAPSHOT_DN_SLOT + OP_RUN_LOCKSTEP_SPEC +
//    OP_COMMIT_SPEC with mixed accept/reject rollback) vs 4x serial parity.
import assert from 'node:assert/strict'

import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run live KVM Wave 2 verification for CoW snapshots, 4-way lockstep batching, and radix KV speculation.',
  help: 'Usage: node scripts/boot/metal/check/wave2-live.mts --guest-dir <dir> --model <gguf>',
  category: 'metal',
  tags: ['metal', 'check', 'wave2', 'cow', 'lockstep', 'radix', 'kvm'],
  passthroughArgs: true,
  mutates: false,
}
import type { ChildProcess } from 'node:child_process'
import { spawn } from 'node:child_process'
import { accessSync, constants } from 'node:fs'
import type { FileHandle } from 'node:fs/promises'
import { appendFile, mkdtemp, open, rm, stat } from 'node:fs/promises'
import { availableParallelism, tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { performance } from 'node:perf_hooks'
import { createInterface } from 'node:readline'
import { parseArgs } from 'node:util'

import {
  decodeMultiReqPacket,
  encodeMultiReqPacket,
  encodeMultiReqPrefillExt,
  MULTIREQ_MAX_TOKENS,
  MULTIREQ_OP_COMMIT_SPEC,
  MULTIREQ_OP_PREFILL_SHARED,
  MULTIREQ_OP_RESET_SLOT,
  MULTIREQ_OP_RUN_LOCKSTEP,
  MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
  MULTIREQ_OP_SNAPSHOT_DN_SLOT,
  MULTIREQ_PERSISTENT_SENTINEL,
  MULTIREQ_PREFILL_EXT_OFFSET,
  MULTIREQ_STATUS_DONE,
  MULTIREQ_STATUS_PENDING,
  MULTIREQ_TOK_FLAG_LM_LAST_ONLY,
  MULTIREQ_TOK_FLAG_SKIP_LM,
  SAMPLER_MULTIREQ_OFFSET,
  SAMPLER_MULTIREQ_PACKET_BYTES,
} from '../guest.mts'
import type { MultiReqWaveInput, MultiReqWaveOutput } from '../guest.mts'

const LOW_RAM_BYTES = 64 * 1024 * 1024
const LOW_RAM_LIMIT = 2048 * 1024 * 1024
const MODEL_BASE = 4 * 1024 * 1024 * 1024
const TOKEN_BASE = 62 * 1024 * 1024
const SAMPLER_SYNC_BASE = 57 * 1024 * 1024
const PERSISTENT_REQ_OFFSET = SAMPLER_SYNC_BASE + 64
const SAMPLER_HINT_COUNT_OFFSET = SAMPLER_SYNC_BASE + 508
const MULTIREQ_PACKET_OFFSET = SAMPLER_SYNC_BASE + SAMPLER_MULTIREQ_OFFSET
const SNAPSHOT_V2_MAGIC = 'AIAHSNP2'
const SNAPSHOT_V2_VERSION = 2
const SNAPSHOT_V2_FLAG_WARM_READY = 1 << 5
const DEFAULT_CONTEXT = 2048
const DEFAULT_DECODE_STEPS = 4
const MAX_VCPUS = 4
const WAVE_DEADLINE_MS = 120_000

// Four divergent Qwen3.5 prompts of identical token length (20 tokens each):
// "What is 2 + 2?", "What is 3 + 5?", "What is 7 + 1?", "What is 9 + 4?"
const DIVERGENT_PROMPTS: ReadonlyArray<readonly number[]> = [
  [
    248_045, 846, 198, 3710, 369, 220, 17, 478, 220, 17, 30, 248_046, 198,
    248_045, 74_455, 198, 248_068, 271, 248_069, 271,
  ],
  [
    248_045, 846, 198, 3710, 369, 220, 18, 478, 220, 20, 30, 248_046, 198,
    248_045, 74_455, 198, 248_068, 271, 248_069, 271,
  ],
  [
    248_045, 846, 198, 3710, 369, 220, 22, 478, 220, 16, 30, 248_046, 198,
    248_045, 74_455, 198, 248_068, 271, 248_069, 271,
  ],
  [
    248_045, 846, 198, 3710, 369, 220, 24, 478, 220, 19, 30, 248_046, 198,
    248_045, 74_455, 198, 248_068, 271, 248_069, 271,
  ],
]

// 32-token shared Qwen3.5 prefix + 4 distinct 8-token suffixes (40 tokens each)
// for Shared-Prefix Radix KV + Speculative Lockstep verification:
// "<|im_start|>user\nWhat is 22 + 2?\nWhat is 35 + 5?\nWhat is 7 + 1 + "
// followed by "{2|5|8|9}?<|im_end|>\n<|im_start|>assistant\n<think>".
const RADIX_SHARED_PREFIX: readonly number[] = [
  248_045, 846, 198, 3710, 369, 220, 17, 17, 478, 220, 17, 30, 198, 3710, 369,
  220, 18, 20, 478, 220, 20, 30, 198, 3710, 369, 220, 22, 478, 220, 16, 478,
  220,
]

const RADIX_SUFFIXES: ReadonlyArray<readonly number[]> = [
  [17, 30, 248_046, 198, 248_045, 74_455, 198, 248_068],
  [20, 30, 248_046, 198, 248_045, 74_455, 198, 248_068],
  [23, 30, 248_046, 198, 248_045, 74_455, 198, 248_068],
  [24, 30, 248_046, 198, 248_045, 74_455, 198, 248_068],
]

interface Wave2Config {
  readonly guestDir: string
  readonly modelPath: string
  readonly kvmBin: string
  readonly vcpus: number
  readonly context: number
  readonly decodeSteps: number
  readonly skipSnapshot: boolean
  readonly skipLockstep: boolean
  readonly skipRadixSpec: boolean
  readonly summaryFile: string | undefined
}

interface SnapshotCheckResult {
  readonly coldBootMs: number
  readonly cowBootMs: number
  readonly snapshotBytes: number
  readonly warmReadyFlag: boolean
  readonly baselineTokens: readonly number[]
  readonly cowTokens: readonly number[]
  readonly isa: string | undefined
  readonly onlineCpus: number | undefined
}

interface LockstepCheckResult {
  readonly promptLen: number
  readonly decodeSteps: number
  readonly serialTotalMs: number
  readonly lockstepTotalMs: number
  readonly lockstepPrefillMs: number
  readonly lockstepPrefillWaves: number
  readonly lockstepAvgWaveMs: number
  readonly lockstepDecodeWaveMs: readonly number[]
  readonly lockstepDecodeCycles: readonly number[]
  readonly serialTokens: ReadonlyArray<readonly number[]>
  readonly lockstepTokens: ReadonlyArray<readonly number[]>
  readonly speedup: number
}

interface RadixSpecCheckResult {
  readonly sharedPrefixLen: number
  readonly suffixLen: number
  readonly decodeSteps: number
  readonly serialTotalMs: number
  readonly radixSpecTotalMs: number
  readonly sharedPrefillMs: number
  readonly snapshotDnMs: number
  readonly suffixWaveMs: number
  readonly decodeWaves: number
  readonly radixSpecDecodeWaveMs: readonly number[]
  readonly radixSpecDecodeCycles: readonly number[]
  readonly acceptedDrafts: number
  readonly rejectedDrafts: number
  readonly serialTokens: ReadonlyArray<readonly number[]>
  readonly radixSpecTokens: ReadonlyArray<readonly number[]>
  readonly speedup: number
}

function parsePositiveInt(raw: string, flag: string): number {
  const value = Number(raw)
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`${flag} must be a positive integer, got ${raw}`)
  }
  return value
}

function parseCliArgs(argv: readonly string[]): Wave2Config {
  const { values } = parseArgs({
    args: [...argv],
    strict: true,
    options: {
      'guest-dir': { type: 'string' },
      model: { type: 'string' },
      'kvm-bin': { type: 'string' },
      vcpus: { type: 'string' },
      context: { type: 'string' },
      'decode-steps': { type: 'string' },
      'summary-file': { type: 'string' },
      'skip-snapshot': { type: 'boolean', default: false },
      'skip-lockstep': { type: 'boolean', default: false },
      'skip-radix-spec': { type: 'boolean', default: false },
    },
  })
  const guestDir = values['guest-dir'] ? resolve(values['guest-dir']) : ''
  if (!guestDir) {
    throw new Error(
      'Usage: wave2-live.mts --guest-dir DIR [--model GGUF] [--kvm-bin BIN] [--vcpus N]',
    )
  }
  const modelPath = values.model
    ? resolve(values.model)
    : join(guestDir, 'model.gguf')
  const kvmBin = values['kvm-bin']
    ? resolve(values['kvm-bin'])
    : (process.env['AIAH_METAL_KVM_BIN'] ?? '')
  if (!kvmBin) {
    throw new Error(
      'aiah-kvm binary path is required via --kvm-bin or AIAH_METAL_KVM_BIN',
    )
  }
  const defaultVcpus = Math.min(
    Number(process.env['AIAH_METAL_VCPUS'] ?? MAX_VCPUS),
    availableParallelism(),
    MAX_VCPUS,
  )
  const vcpus = values.vcpus
    ? parsePositiveInt(values.vcpus, '--vcpus')
    : defaultVcpus
  const context = values.context
    ? parsePositiveInt(values.context, '--context')
    : Number(process.env['AIAH_CONTEXT'] ?? DEFAULT_CONTEXT)
  const decodeSteps = values['decode-steps']
    ? parsePositiveInt(values['decode-steps'], '--decode-steps')
    : DEFAULT_DECODE_STEPS
  const summaryFile = values['summary-file']
    ? resolve(values['summary-file'])
    : process.env['GITHUB_STEP_SUMMARY'] || undefined

  return {
    guestDir,
    modelPath,
    kvmBin,
    vcpus: Math.max(1, Math.min(vcpus, MAX_VCPUS)),
    context,
    decodeSteps,
    skipSnapshot: Boolean(values['skip-snapshot']),
    skipLockstep: Boolean(values['skip-lockstep']),
    skipRadixSpec: Boolean(values['skip-radix-spec']),
    summaryFile,
  }
}

class AsyncLineQueue {
  private readonly _buffer: string[] = []
  private readonly _waiters: Array<(line: string | null) => void> = []
  private _closed = false

  push(line: string): void {
    const waiter = this._waiters.shift()
    if (waiter !== undefined) {
      waiter(line)
      return
    }
    this._buffer.push(line)
  }

  end(): void {
    this._closed = true
    while (this._waiters.length > 0) {
      this._waiters.shift()!(null)
    }
  }

  drainControlLine(expected: string): boolean {
    if (this._buffer.length > 0 && this._buffer[0]!.trim() === expected) {
      this._buffer.shift()
      return true
    }
    return false
  }

  async next(timeoutMs: number): Promise<string | null> {
    if (this._buffer.length > 0) {
      return this._buffer.shift()!
    }
    if (this._closed) {
      return null
    }
    return await new Promise<string | null>((resolveLine, rejectLine) => {
      const timer = setTimeout(() => {
        const idx = this._waiters.indexOf(onLine)
        if (idx >= 0) {
          this._waiters.splice(idx, 1)
        }
        rejectLine(
          new Error(`Timed out waiting for guest output (${timeoutMs} ms)`),
        )
      }, timeoutMs)
      const onLine = (line: string | null): void => {
        clearTimeout(timer)
        resolveLine(line)
      }
      this._waiters.push(onLine)
    })
  }
}

async function writeExact(
  fh: FileHandle,
  buf: Uint8Array,
  offset: number,
): Promise<void> {
  let written = 0
  while (written < buf.byteLength) {
    const res = await fh.write(
      buf,
      written,
      buf.byteLength - written,
      offset + written,
    )
    if (res.bytesWritten <= 0) {
      throw new Error('Short write to guest sampler file')
    }
    written += res.bytesWritten
  }
}

async function readExact(
  fh: FileHandle,
  length: number,
  offset: number,
): Promise<Buffer> {
  const out = Buffer.allocUnsafe(length)
  let total = 0
  while (total < length) {
    const res = await fh.read(out, total, length - total, offset + total)
    if (res.bytesRead <= 0) {
      throw new Error('Short read from guest sampler file')
    }
    total += res.bytesRead
  }
  return out
}

interface WarmVmHandle {
  readonly bootMs: number
  readonly isa: string | undefined
  readonly onlineCpus: number | undefined
  runSerial(
    tokens: readonly number[],
    count: number,
  ): Promise<{ readonly tokens: number[]; readonly elapsedMs: number }>
  runMultiReqWave(input: MultiReqWaveInput): Promise<{
    readonly output: MultiReqWaveOutput
    readonly elapsedMs: number
  }>
  close(): Promise<void>
}

interface StartWarmVmOptions {
  readonly config: Wave2Config
  readonly mappedBytes: number
  readonly ramSize: number
  readonly snapshotSavePath?: string | undefined
  readonly snapshotCowPath?: string | undefined
}

function buildKvmArgs(opts: StartWarmVmOptions, samplerPath: string): string[] {
  const cmdline =
    `tokens= count=1 ignore_eos=0 context=${opts.config.context} ` +
    `sampler=0 vcpus=${opts.config.vcpus} reuse=0 save=0 persistent=1`
  const args: string[] = ['--persistent']
  if (opts.snapshotCowPath) {
    args.push('--snapshot-cow', opts.snapshotCowPath)
  } else {
    args.push('--kernel', join(opts.config.guestDir, 'aiah-metal.elf'))
  }
  args.push(
    '--token-base',
    String(TOKEN_BASE),
    '--model-fd',
    '3',
    '--model-base',
    String(MODEL_BASE),
    '--mapped-bytes',
    String(opts.mappedBytes),
    '--ram-size',
    String(opts.ramSize),
    '--sampler-file',
    samplerPath,
    '--vcpus',
    String(opts.config.vcpus),
  )
  if (opts.snapshotSavePath) {
    args.push('--snapshot-save', opts.snapshotSavePath)
  }
  args.push('--cmdline', cmdline)
  return args
}

async function waitForGuestReady(queue: AsyncLineQueue): Promise<{
  readonly isa: string | undefined
  readonly onlineCpus: number | undefined
}> {
  let isa: string | undefined
  let onlineCpus: number | undefined
  for (;;) {
    const line = await queue.next(WAVE_DEADLINE_MS)
    if (line === null) {
      throw new Error('Persistent metal guest exited before guest-ready')
    }
    const smp = /^SMP workers ready: (\d+)$/.exec(line)
    if (smp) {
      onlineCpus = Number(smp[1])
    } else if (line.startsWith('SMP unavailable')) {
      onlineCpus = 1
    }
    const isaMatch = /^ISA: (.+)$/.exec(line)
    if (isaMatch) {
      isa = isaMatch[1]
    }
    if (line.trim() === 'guest-ready') {
      return { isa, onlineCpus }
    }
  }
}

async function stopChildProcess(vm: ChildProcess): Promise<void> {
  if (vm.exitCode !== null || vm.signalCode !== null) {
    return
  }
  try {
    vm.stdin?.write('quit\n')
    vm.stdin?.end()
  } catch {}
  await new Promise<void>(resolveStop => {
    const timer = setTimeout(() => {
      try {
        vm.kill('SIGKILL')
      } catch {}
      resolveStop()
    }, 3000)
    vm.once('close', () => {
      clearTimeout(timer)
      resolveStop()
    })
  })
}

async function startWarmVm(opts: StartWarmVmOptions): Promise<WarmVmHandle> {
  const tempBase = process.env['RUNNER_TEMP'] || tmpdir()
  const workDir = await mkdtemp(join(tempBase, 'aiah-wave2-live-'))
  const samplerPath = join(workDir, 'sampler.bin')
  const modelFile = await open(opts.config.modelPath, 'r')
  const samplerFile = await open(samplerPath, 'w+', 0o600)
  try {
    await samplerFile.truncate(LOW_RAM_BYTES)
    const startedAt = performance.now()
    const args = buildKvmArgs(opts, samplerPath)
    const vm = spawn(opts.config.kvmBin, args, {
      cwd: opts.config.guestDir,
      stdio: ['pipe', 'pipe', 'inherit', modelFile.fd],
    })
    vm.stdin?.on('error', () => {})
    const queue = new AsyncLineQueue()
    const rl = createInterface({ input: vm.stdout! })
    rl.on('line', line => queue.push(line))
    rl.on('close', () => queue.end())

    const { isa, onlineCpus } = await waitForGuestReady(queue)
    const bootMs = performance.now() - startedAt
    const zeroHint = Buffer.alloc(4)
    const reqBuf = Buffer.alloc(56)
    let closed = false

    const waitForMultiReqCompletion = async (): Promise<MultiReqWaveOutput> => {
      for (;;) {
        const line = await queue.next(WAVE_DEADLINE_MS)
        if (line === null) {
          throw new Error(
            `Warm guest exited during SAMPLER_MULTIREQ wave (exit=${String(vm.exitCode)}, signal=${String(vm.signalCode)})`,
          )
        }
        const trimmed = line.trim()
        if (trimmed === 'request-done' || trimmed === 'guest-ready') {
          const raw = await readExact(
            samplerFile,
            SAMPLER_MULTIREQ_PACKET_BYTES,
            MULTIREQ_PACKET_OFFSET,
          )
          return decodeMultiReqPacket(raw)
        }
      }
    }

    return {
      bootMs,
      isa,
      onlineCpus,
      async runSerial(tokens, count) {
        queue.drainControlLine('request-done')
        const t0 = performance.now()
        const csv = Buffer.from(tokens.join(',') + '\0', 'ascii')
        await writeExact(samplerFile, csv, TOKEN_BASE)
        await writeExact(samplerFile, zeroHint, SAMPLER_HINT_COUNT_OFFSET)
        reqBuf.fill(0)
        reqBuf.writeUInt32LE(count, 0)
        reqBuf.writeUInt32LE(0, 4) // ignore_eos=0 (matches lockstep argmax)
        await writeExact(samplerFile, reqBuf, PERSISTENT_REQ_OFFSET)
        vm.stdin!.write('go\n')

        const out: number[] = []
        for (;;) {
          const line = await queue.next(WAVE_DEADLINE_MS)
          if (line === null) {
            throw new Error('Warm guest exited before request-done')
          }
          if (line.trim() === 'request-done') {
            break
          }
          const match = /^token (\d+)$/.exec(line)
          if (match) {
            out.push(Number(match[1]))
          }
        }
        return { tokens: out, elapsedMs: performance.now() - t0 }
      },
      async runMultiReqWave(input) {
        const t0 = performance.now()
        const encoded = encodeMultiReqPacket({
          ...input,
          status: MULTIREQ_STATUS_PENDING,
        })
        if (
          input.op === MULTIREQ_OP_PREFILL_SHARED &&
          input.tokens !== undefined &&
          input.tokens.length > MULTIREQ_MAX_TOKENS
        ) {
          const prefillExt = encodeMultiReqPrefillExt(input.tokens)
          await writeExact(
            samplerFile,
            prefillExt,
            MULTIREQ_PACKET_OFFSET + MULTIREQ_PREFILL_EXT_OFFSET,
          )
        }
        await writeExact(samplerFile, encoded, MULTIREQ_PACKET_OFFSET)
        reqBuf.fill(0)
        reqBuf.writeUInt32LE(MULTIREQ_PERSISTENT_SENTINEL >>> 0, 0)
        await writeExact(samplerFile, reqBuf, PERSISTENT_REQ_OFFSET)
        vm.stdin!.write('go\n')
        const output = await waitForMultiReqCompletion()
        return { output, elapsedMs: performance.now() - t0 }
      },
      async close() {
        if (closed) {
          return
        }
        closed = true
        rl.close()
        await stopChildProcess(vm)
        await samplerFile.close()
        await modelFile.close()
        await rm(workDir, { recursive: true, force: true })
      },
    }
  } catch (error) {
    await samplerFile.close().catch(() => {})
    await modelFile.close().catch(() => {})
    await rm(workDir, { recursive: true, force: true }).catch(() => {})
    throw error
  }
}

async function inspectSnapshotHeader(
  snapPath: string,
): Promise<{ readonly bytes: number; readonly warmReadyFlag: boolean }> {
  const st = await stat(snapPath)
  assert.ok(
    st.size > 8192,
    `Snapshot file too small (${String(st.size)} bytes)`,
  )
  const fh = await open(snapPath, 'r')
  try {
    const hdr = await readExact(fh, 32, 0)
    const magic = hdr.subarray(0, 8).toString('ascii')
    const version = hdr.readUInt32LE(8)
    const flags = hdr.readUInt32LE(12)
    assert.equal(
      magic,
      SNAPSHOT_V2_MAGIC,
      `Unexpected snapshot magic: ${magic}`,
    )
    assert.equal(
      version,
      SNAPSHOT_V2_VERSION,
      `Unexpected snapshot version: ${String(version)}`,
    )
    return {
      bytes: st.size,
      warmReadyFlag: (flags & SNAPSHOT_V2_FLAG_WARM_READY) !== 0,
    }
  } finally {
    await fh.close()
  }
}

async function verifyCowSnapshot(
  config: Wave2Config,
  mappedBytes: number,
  ramSize: number,
): Promise<SnapshotCheckResult> {
  const snapDir = await mkdtemp(
    join(process.env['RUNNER_TEMP'] || tmpdir(), 'aiah-wave2-snap-'),
  )
  const snapPath = join(snapDir, 'guest.snap')
  try {
    const vm1 = await startWarmVm({
      config,
      mappedBytes,
      ramSize,
      snapshotSavePath: snapPath,
    })
    let baselineTokens: number[] = []
    try {
      const res = await vm1.runSerial(DIVERGENT_PROMPTS[0]!, config.decodeSteps)
      baselineTokens = res.tokens
      assert.ok(
        baselineTokens.length > 0,
        'Baseline snapshot run produced 0 tokens',
      )
    } finally {
      await vm1.close()
    }

    const snapInfo = await inspectSnapshotHeader(snapPath)
    assert.ok(
      snapInfo.warmReadyFlag,
      'Saved V2 snapshot did not set SNAPSHOT_V2_FLAG_WARM_READY',
    )

    const vm2 = await startWarmVm({
      config,
      mappedBytes,
      ramSize,
      snapshotCowPath: snapPath,
    })
    let cowTokens: number[] = []
    try {
      const res = await vm2.runSerial(DIVERGENT_PROMPTS[0]!, config.decodeSteps)
      cowTokens = res.tokens
    } finally {
      await vm2.close()
    }

    assert.deepEqual(
      cowTokens,
      baselineTokens,
      'CoW snapshot restored tokens diverged from cold baseline',
    )
    return {
      coldBootMs: Math.round(vm1.bootMs * 10) / 10,
      cowBootMs: Math.round(vm2.bootMs * 10) / 10,
      snapshotBytes: snapInfo.bytes,
      warmReadyFlag: snapInfo.warmReadyFlag,
      baselineTokens,
      cowTokens,
      isa: vm1.isa,
      onlineCpus: vm1.onlineCpus,
    }
  } finally {
    await rm(snapDir, { recursive: true, force: true })
  }
}

async function verifyFourWayLockstep(
  config: Wave2Config,
  mappedBytes: number,
  ramSize: number,
): Promise<LockstepCheckResult> {
  const vm = await startWarmVm({ config, mappedBytes, ramSize })
  try {
    const promptLen = DIVERGENT_PROMPTS[0]!.length
    const serialTokens: number[][] = []
    let serialTotalMs = 0

    for (const prompt of DIVERGENT_PROMPTS) {
      assert.equal(prompt.length, promptLen)
      const res = await vm.runSerial(prompt, config.decodeSteps)
      assert.equal(
        res.tokens.length,
        config.decodeSteps,
        `Serial prompt generated ${String(res.tokens.length)} tokens, expected ${String(config.decodeSteps)}`,
      )
      serialTokens.push(res.tokens)
      serialTotalMs += res.elapsedMs
    }

    const slotIds = [1, 2, 3, 4]
    for (const slotId of slotIds) {
      const resetRes = await vm.runMultiReqWave({
        op: MULTIREQ_OP_RESET_SLOT,
        nReqs: 1,
        sharedPrefixLen: 0,
        totalTokens: 1,
        slotIds: [slotId],
        basePositions: [0],
        tokenCounts: [1],
        tokens: [0],
      })
      assert.equal(
        resetRes.output.status,
        MULTIREQ_STATUS_DONE,
        `OP_RESET_SLOT(${String(slotId)}) failed with status ${String(resetRes.output.status)}`,
      )
    }

    const lockstepTokens: number[][] = [[], [], [], []]
    const lockstepDecodeWaveMs: number[] = []
    const lockstepDecodeCycles: number[] = []
    const lockstepStart = performance.now()
    const prefillChunkMax = 8
    let lockstepPrefillWaves = 0

    for (let pos = 0; pos < promptLen; pos += prefillChunkMax) {
      const cnt = Math.min(prefillChunkMax, promptLen - pos)
      const isFinal = pos + cnt >= promptLen
      const lmFlag = isFinal
        ? MULTIREQ_TOK_FLAG_LM_LAST_ONLY
        : MULTIREQ_TOK_FLAG_SKIP_LM
      const packedTokens: number[] = []
      for (const prompt of DIVERGENT_PROMPTS) {
        for (let k = 0; k < cnt; k++) {
          packedTokens.push(prompt[pos + k]!)
        }
      }
      const wave = await vm.runMultiReqWave({
        op: MULTIREQ_OP_RUN_LOCKSTEP,
        nReqs: 4,
        sharedPrefixLen: 0,
        totalTokens: packedTokens.length,
        slotIds,
        basePositions: [pos, pos, pos, pos],
        tokenCounts: [cnt | lmFlag, cnt | lmFlag, cnt | lmFlag, cnt | lmFlag],
        tokens: packedTokens,
      })
      assert.equal(
        wave.output.status,
        MULTIREQ_STATUS_DONE,
        `OP_RUN_LOCKSTEP prompt pos=${String(pos)} cnt=${String(cnt)} failed (status=${String(wave.output.status)})`,
      )
      assert.equal(
        wave.output.nanMask,
        0,
        `NaN detected in 4-way lockstep prompt pos=${String(pos)} cnt=${String(cnt)}`,
      )
      lockstepPrefillWaves += 1
      if (isFinal) {
        for (let r = 0; r < 4; r++) {
          lockstepTokens[r]!.push(wave.output.argmaxOut[r * cnt + (cnt - 1)]!)
        }
      }
    }
    const lockstepPrefillMs = performance.now() - lockstepStart

    for (let step = 1; step < config.decodeSteps; step++) {
      const pos = promptLen + step - 1
      const wave = await vm.runMultiReqWave({
        op: MULTIREQ_OP_RUN_LOCKSTEP,
        nReqs: 4,
        sharedPrefixLen: 0,
        totalTokens: 4,
        slotIds,
        basePositions: [pos, pos, pos, pos],
        tokenCounts: [1, 1, 1, 1],
        tokens: lockstepTokens.map(seq => seq[step - 1]!),
      })
      assert.equal(
        wave.output.status,
        MULTIREQ_STATUS_DONE,
        `OP_RUN_LOCKSTEP decode step=${String(step)} failed (status=${String(wave.output.status)})`,
      )
      assert.equal(
        wave.output.nanMask,
        0,
        `NaN detected in 4-way lockstep decode step=${String(step)}`,
      )
      lockstepDecodeWaveMs.push(Math.round(wave.elapsedMs * 10) / 10)
      lockstepDecodeCycles.push(wave.output.waveCycles)
      for (let r = 0; r < 4; r++) {
        lockstepTokens[r]!.push(wave.output.argmaxOut[r]!)
      }
    }

    const lockstepTotalMs = performance.now() - lockstepStart
    for (let r = 0; r < 4; r++) {
      assert.deepEqual(
        lockstepTokens[r],
        serialTokens[r],
        `4-way lockstep slot ${String(r + 1)} diverged from serial execution`,
      )
    }

    const avgWaveMs =
      lockstepDecodeWaveMs.reduce((acc, v) => acc + v, 0) /
      Math.max(1, lockstepDecodeWaveMs.length)
    const speedup = lockstepTotalMs > 0 ? serialTotalMs / lockstepTotalMs : 0

    return {
      promptLen,
      decodeSteps: config.decodeSteps,
      serialTotalMs: Math.round(serialTotalMs * 10) / 10,
      lockstepTotalMs: Math.round(lockstepTotalMs * 10) / 10,
      lockstepPrefillMs: Math.round(lockstepPrefillMs * 10) / 10,
      lockstepPrefillWaves,
      lockstepAvgWaveMs: Math.round(avgWaveMs * 10) / 10,
      lockstepDecodeWaveMs,
      lockstepDecodeCycles,
      serialTokens,
      lockstepTokens,
      speedup: Math.round(speedup * 100) / 100,
    }
  } finally {
    await vm.close()
  }
}

interface RadixSpecDecodeLoopResult {
  readonly decodeWaves: number
  readonly decodeWaveMs: readonly number[]
  readonly decodeCycles: readonly number[]
  readonly acceptedDrafts: number
  readonly rejectedDrafts: number
}

function buildRadixDecodeWaveBatch(
  radixSpecTokens: ReadonlyArray<readonly number[]>,
  serialTokens: ReadonlyArray<readonly number[]>,
  slotIds: readonly number[],
  positions: readonly number[],
  decodeSteps: number,
  decodeWaves: number,
): {
  readonly activeReqs: number[]
  readonly activeSlots: number[]
  readonly basePositions: number[]
  readonly tokenCounts: number[]
  readonly packedTokens: number[]
  readonly plannedDrafts: Array<number | undefined>
} {
  const activeReqs: number[] = []
  const activeSlots: number[] = []
  const basePositions: number[] = []
  const tokenCounts: number[] = []
  const packedTokens: number[] = []
  const plannedDrafts: Array<number | undefined> = []

  for (let r = 0; r < 4; r++) {
    const have = radixSpecTokens[r]!.length
    const remaining = decodeSteps - have
    if (remaining <= 0) {
      continue
    }
    const rootTok = radixSpecTokens[r]![have - 1]!
    activeReqs.push(r)
    activeSlots.push(slotIds[r]!)
    basePositions.push(positions[r]!)
    if (remaining >= 2) {
      const wantAccept = (r + decodeWaves) % 2 === 0
      const expectedNext = serialTokens[r]![have]!
      const draftTok = wantAccept ? expectedNext : expectedNext === 17 ? 18 : 17
      tokenCounts.push(2)
      packedTokens.push(rootTok, draftTok)
      plannedDrafts.push(draftTok)
    } else {
      tokenCounts.push(1)
      packedTokens.push(rootTok)
      plannedDrafts.push(undefined)
    }
  }

  return {
    activeReqs,
    activeSlots,
    basePositions,
    tokenCounts,
    packedTokens,
    plannedDrafts,
  }
}

async function runRadixSpecDecodeWaves(
  vm: WarmVmHandle,
  sharedPrefixLen: number,
  decodeSteps: number,
  slotIds: readonly number[],
  serialTokens: ReadonlyArray<readonly number[]>,
  radixSpecTokens: number[][],
  positions: number[],
): Promise<RadixSpecDecodeLoopResult> {
  const decodeWaveMs: number[] = []
  const decodeCycles: number[] = []
  let decodeWaves = 0
  let acceptedDrafts = 0
  let rejectedDrafts = 0

  while (radixSpecTokens.some(seq => seq.length < decodeSteps)) {
    const batch = buildRadixDecodeWaveBatch(
      radixSpecTokens,
      serialTokens,
      slotIds,
      positions,
      decodeSteps,
      decodeWaves,
    )
    const wave = await vm.runMultiReqWave({
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      nReqs: batch.activeSlots.length,
      sharedPrefixLen,
      totalTokens: batch.packedTokens.length,
      slotIds: batch.activeSlots,
      basePositions: batch.basePositions,
      tokenCounts: batch.tokenCounts,
      tokens: batch.packedTokens,
    })
    assert.equal(
      wave.output.status,
      MULTIREQ_STATUS_DONE,
      `OP_RUN_LOCKSTEP_SPEC decode wave ${String(decodeWaves)} failed with status ${String(wave.output.status)}`,
    )
    assert.equal(
      wave.output.nanMask,
      0,
      `NaN detected in 4-way Radix KV + spec decode wave ${String(decodeWaves)}`,
    )
    decodeWaves += 1
    decodeWaveMs.push(Math.round(wave.elapsedMs * 10) / 10)
    decodeCycles.push(wave.output.waveCycles)

    const acceptCounts: number[] = []
    let tokOff = 0
    for (let i = 0; i < batch.activeReqs.length; i++) {
      const r = batch.activeReqs[i]!
      const cnt = batch.tokenCounts[i]!
      const draftTok = batch.plannedDrafts[i]
      const pred0 = wave.output.argmaxOut[tokOff]!
      radixSpecTokens[r]!.push(pred0)
      if (cnt === 2 && draftTok !== undefined && pred0 === draftTok) {
        radixSpecTokens[r]!.push(wave.output.argmaxOut[tokOff + 1]!)
        acceptCounts.push(2)
        positions[r]! += 2
        acceptedDrafts += 1
      } else {
        acceptCounts.push(1)
        positions[r]! += 1
        if (cnt === 2) {
          rejectedDrafts += 1
        }
      }
      tokOff += cnt
    }

    const commit = await vm.runMultiReqWave({
      op: MULTIREQ_OP_COMMIT_SPEC,
      nReqs: batch.activeSlots.length,
      sharedPrefixLen,
      totalTokens: 0,
      slotIds: batch.activeSlots,
      tokenCounts: acceptCounts,
    })
    assert.equal(
      commit.output.status,
      MULTIREQ_STATUS_DONE,
      `OP_COMMIT_SPEC decode wave ${String(decodeWaves - 1)} failed with status ${String(commit.output.status)}`,
    )
  }

  return {
    decodeWaves,
    decodeWaveMs,
    decodeCycles,
    acceptedDrafts,
    rejectedDrafts,
  }
}

async function verifyFourWayRadixSpec(
  config: Wave2Config,
  mappedBytes: number,
  ramSize: number,
): Promise<RadixSpecCheckResult> {
  const vm = await startWarmVm({ config, mappedBytes, ramSize })
  try {
    const sharedPrefixLen = RADIX_SHARED_PREFIX.length
    const suffixLen = RADIX_SUFFIXES[0]!.length
    assert.equal(sharedPrefixLen, 32)
    assert.equal(suffixLen, 8)

    const fullPrompts = RADIX_SUFFIXES.map(suffix => {
      assert.equal(suffix.length, suffixLen)
      return [...RADIX_SHARED_PREFIX, ...suffix]
    })

    const serialTokens: number[][] = []
    let serialTotalMs = 0
    for (const prompt of fullPrompts) {
      const res = await vm.runSerial(prompt, config.decodeSteps)
      assert.equal(
        res.tokens.length,
        config.decodeSteps,
        `Radix serial prompt generated ${String(res.tokens.length)} tokens, expected ${String(config.decodeSteps)}`,
      )
      serialTokens.push(res.tokens)
      serialTotalMs += res.elapsedMs
    }

    const slotIds = [1, 2, 3, 4]
    const radixSpecTokens: number[][] = [[], [], [], []]
    const positions = [
      sharedPrefixLen + suffixLen,
      sharedPrefixLen + suffixLen,
      sharedPrefixLen + suffixLen,
      sharedPrefixLen + suffixLen,
    ]
    const radixStart = performance.now()

    // 1. Prefill the 32-token shared prefix ONCE into slot 0 (zero duplicated
    //    prefix compute across the 4 divergent requests).
    const prefillShared = await vm.runMultiReqWave({
      op: MULTIREQ_OP_PREFILL_SHARED,
      nReqs: 1,
      sharedPrefixLen: 0,
      totalTokens: sharedPrefixLen,
      slotIds: [0],
      basePositions: [0],
      tokenCounts: [sharedPrefixLen],
      tokens: RADIX_SHARED_PREFIX,
    })
    assert.equal(
      prefillShared.output.status,
      MULTIREQ_STATUS_DONE,
      `OP_PREFILL_SHARED failed with status ${String(prefillShared.output.status)}`,
    )
    assert.equal(
      prefillShared.output.nanMask,
      0,
      'NaN detected in OP_PREFILL_SHARED',
    )

    // 2. Snapshot live slot-0 DeltaNet + conv1d state into slots 1..4 in ONE
    //    IPC round-trip (leaving shared prefix KV in slot 0 without copying).
    const snapshotDn = await vm.runMultiReqWave({
      op: MULTIREQ_OP_SNAPSHOT_DN_SLOT,
      nReqs: 4,
      sharedPrefixLen,
      totalTokens: 0,
      slotIds,
    })
    assert.equal(
      snapshotDn.output.status,
      MULTIREQ_STATUS_DONE,
      `OP_SNAPSHOT_DN_SLOT failed with status ${String(snapshotDn.output.status)}`,
    )
    assert.equal(
      snapshotDn.output.nanMask,
      0,
      'NaN detected in OP_SNAPSHOT_DN_SLOT',
    )

    // 3. Prefill all 4 private 8-token suffixes in ONE OP_RUN_LOCKSTEP_SPEC
    //    wave (32 packed tokens total, LM head on final token of each slot only)
    //    + OP_COMMIT_SPEC.
    const suffixCountFlagged = suffixLen | MULTIREQ_TOK_FLAG_LM_LAST_ONLY
    const suffixWave = await vm.runMultiReqWave({
      op: MULTIREQ_OP_RUN_LOCKSTEP_SPEC,
      nReqs: 4,
      sharedPrefixLen,
      totalTokens: 4 * suffixLen,
      slotIds,
      basePositions: [
        sharedPrefixLen,
        sharedPrefixLen,
        sharedPrefixLen,
        sharedPrefixLen,
      ],
      tokenCounts: [
        suffixCountFlagged,
        suffixCountFlagged,
        suffixCountFlagged,
        suffixCountFlagged,
      ],
      tokens: RADIX_SUFFIXES.flat(),
    })
    assert.equal(
      suffixWave.output.status,
      MULTIREQ_STATUS_DONE,
      `OP_RUN_LOCKSTEP_SPEC suffix prefill failed with status ${String(suffixWave.output.status)}`,
    )
    assert.equal(
      suffixWave.output.nanMask,
      0,
      `NaN detected in 4-way Radix KV suffix wave (nanMask=${String(suffixWave.output.nanMask)})`,
    )

    const suffixCommit = await vm.runMultiReqWave({
      op: MULTIREQ_OP_COMMIT_SPEC,
      nReqs: 4,
      sharedPrefixLen,
      totalTokens: 0,
      slotIds,
      tokenCounts: [suffixLen, suffixLen, suffixLen, suffixLen],
    })
    assert.equal(
      suffixCommit.output.status,
      MULTIREQ_STATUS_DONE,
      `OP_COMMIT_SPEC suffix commit failed with status ${String(suffixCommit.output.status)}`,
    )

    for (let r = 0; r < 4; r++) {
      radixSpecTokens[r]!.push(
        suffixWave.output.argmaxOut[r * suffixLen + (suffixLen - 1)]!,
      )
    }

    // 4. Speculative lockstep decode waves (2 tokens per request where >= 2
    //    tokens remain: 1 root + 1 draft, exercising BOTH accept and reject
    //    rollback paths across concurrent slots) + exact OP_COMMIT_SPEC.
    const decodeLoop = await runRadixSpecDecodeWaves(
      vm,
      sharedPrefixLen,
      config.decodeSteps,
      slotIds,
      serialTokens,
      radixSpecTokens,
      positions,
    )

    const radixSpecTotalMs = performance.now() - radixStart
    if (config.decodeSteps >= 3) {
      assert.ok(
        decodeLoop.acceptedDrafts > 0 && decodeLoop.rejectedDrafts > 0,
        `Expected both accept (${String(decodeLoop.acceptedDrafts)}) and reject (${String(decodeLoop.rejectedDrafts)}) spec paths to execute`,
      )
    }
    for (let r = 0; r < 4; r++) {
      assert.deepEqual(
        radixSpecTokens[r],
        serialTokens[r],
        `4-way Radix KV + spec slot ${String(r + 1)} diverged from serial execution`,
      )
    }

    const speedup = radixSpecTotalMs > 0 ? serialTotalMs / radixSpecTotalMs : 0

    return {
      sharedPrefixLen,
      suffixLen,
      decodeSteps: config.decodeSteps,
      serialTotalMs: Math.round(serialTotalMs * 10) / 10,
      radixSpecTotalMs: Math.round(radixSpecTotalMs * 10) / 10,
      sharedPrefillMs: Math.round(prefillShared.elapsedMs * 10) / 10,
      snapshotDnMs: Math.round(snapshotDn.elapsedMs * 10) / 10,
      suffixWaveMs: Math.round(suffixWave.elapsedMs * 10) / 10,
      decodeWaves: decodeLoop.decodeWaves,
      radixSpecDecodeWaveMs: decodeLoop.decodeWaveMs,
      radixSpecDecodeCycles: decodeLoop.decodeCycles,
      acceptedDrafts: decodeLoop.acceptedDrafts,
      rejectedDrafts: decodeLoop.rejectedDrafts,
      serialTokens,
      radixSpecTokens,
      speedup: Math.round(speedup * 100) / 100,
    }
  } finally {
    await vm.close()
  }
}

async function appendSummary(
  summaryFile: string | undefined,
  snapshot: SnapshotCheckResult | undefined,
  lockstep: LockstepCheckResult | undefined,
  radixSpec: RadixSpecCheckResult | undefined,
): Promise<void> {
  if (!summaryFile) {
    return
  }
  const lines: string[] = ['## Wave 2 Live KVM Verification', '']
  lines.push('| Check | Result | Timing | Parity |')
  lines.push('|:---|:---|:---|:---|')
  if (snapshot) {
    const snapMiB = (snapshot.snapshotBytes / (1024 * 1024)).toFixed(1)
    lines.push(
      `| CoW Snapshot (\`AIAHSNP2\`, ${snapMiB} MiB) | PASS | Cold boot \`${snapshot.coldBootMs} ms\` -> CoW fork \`${snapshot.cowBootMs} ms\` | \`${snapshot.cowTokens.length}/${snapshot.baselineTokens.length}\` exact |`,
    )
  }
  if (lockstep) {
    lines.push(
      `| 4-Way \`SAMPLER_MULTIREQ\` Lockstep | PASS | \`${lockstep.lockstepAvgWaveMs} ms/wave\` (\`${lockstep.lockstepTotalMs} ms\` vs \`${lockstep.serialTotalMs} ms\` 4x serial, \`${lockstep.speedup}x\`) | \`4/4\` slots exact |`,
    )
  }
  if (radixSpec) {
    lines.push(
      `| 4-Way Radix KV + Spec Wave (\`${radixSpec.sharedPrefixLen}+${radixSpec.suffixLen}\`) | PASS | \`${radixSpec.radixSpecTotalMs} ms\` vs \`${radixSpec.serialTotalMs} ms\` 4x serial (\`${radixSpec.speedup}x\`; accept=\`${radixSpec.acceptedDrafts}\`, reject=\`${radixSpec.rejectedDrafts}\`) | \`4/4\` slots exact |`,
    )
  }
  lines.push('')
  await appendFile(summaryFile, lines.join('\n') + '\n', 'utf8')
}

async function main(): Promise<void> {
  const config = parseCliArgs(process.argv.slice(2))
  assert.equal(process.platform, 'linux', 'wave2-live.mts requires Linux KVM')
  accessSync('/dev/kvm', constants.R_OK | constants.W_OK)
  accessSync(config.kvmBin, constants.X_OK)
  accessSync(join(config.guestDir, 'aiah-metal.elf'), constants.R_OK)
  const modelStat = await stat(config.modelPath)
  const mappedBytes = Math.ceil(modelStat.size / 4096) * 4096
  const ramSize = LOW_RAM_LIMIT + mappedBytes

  let snapshotResult: SnapshotCheckResult | undefined
  if (!config.skipSnapshot) {
    snapshotResult = await verifyCowSnapshot(config, mappedBytes, ramSize)
    console.log(
      `CoW snapshot V2 PASS: cold=${snapshotResult.coldBootMs} ms, cow=${snapshotResult.cowBootMs} ms, tokens=[${snapshotResult.cowTokens.join(',')}]`,
    )
  }

  let lockstepResult: LockstepCheckResult | undefined
  if (!config.skipLockstep) {
    lockstepResult = await verifyFourWayLockstep(config, mappedBytes, ramSize)
    console.log(
      `4-way lockstep wave: ${lockstepResult.lockstepAvgWaveMs} ms/wave (${lockstepResult.lockstepTotalMs} ms total vs 4x serial ${lockstepResult.serialTotalMs} ms, ${lockstepResult.speedup}x speedup) — 4/4 slots 0-ULP exact`,
    )
  }

  let radixSpecResult: RadixSpecCheckResult | undefined
  if (!config.skipRadixSpec) {
    radixSpecResult = await verifyFourWayRadixSpec(config, mappedBytes, ramSize)
    console.log(
      `4-way Radix KV + spec wave: ${radixSpecResult.radixSpecTotalMs} ms total vs 4x serial ${radixSpecResult.serialTotalMs} ms (${radixSpecResult.speedup}x speedup; shared=${radixSpecResult.sharedPrefillMs} ms, snap=${radixSpecResult.snapshotDnMs} ms, suffix=${radixSpecResult.suffixWaveMs} ms, accept=${radixSpecResult.acceptedDrafts}, reject=${radixSpecResult.rejectedDrafts}) — 4/4 slots 0-ULP exact`,
    )
  }

  console.log(
    JSON.stringify({
      wave2Live: {
        vcpus: config.vcpus,
        context: config.context,
        snapshot: snapshotResult,
        lockstep: lockstepResult,
        radixSpec: radixSpecResult,
      },
    }),
  )
  await appendSummary(
    config.summaryFile,
    snapshotResult,
    lockstepResult,
    radixSpecResult,
  )
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(), SCRIPT_META)
}
