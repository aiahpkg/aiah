// Shared live 4-way SAMPLER_MULTIREQ 0-ULP verification + repack storage
// helpers for bare-metal Gemma 4 and MoE check harnesses.
import assert from 'node:assert/strict'
import type { FileHandle } from 'node:fs/promises'
import { open } from 'node:fs/promises'
import { performance } from 'node:perf_hooks'
import type { Writable } from 'node:stream'

import {
  decodeMultiReqAutoCommitExt,
  decodeMultiReqPacket,
  encodeMultiReqAutoCommitExt,
  encodeMultiReqPacket,
  encodeMultiReqPrefillExt,
  MULTIREQ_AUTOCOMMIT_EXT_BYTES,
  MULTIREQ_AUTOCOMMIT_EXT_OFFSET,
  MULTIREQ_MAX_TOKENS,
  MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP,
  MULTIREQ_OP_PREFILL_SHARED,
  MULTIREQ_OP_RESET_SLOT,
  MULTIREQ_OP_RUN_LOCKSTEP,
  MULTIREQ_OP_SNAPSHOT_DN_SLOT,
  MULTIREQ_PERSISTENT_SENTINEL,
  MULTIREQ_PREFILL_EXT_OFFSET,
  MULTIREQ_REASONING_INACTIVE,
  MULTIREQ_STATUS_DONE,
  MULTIREQ_STATUS_PENDING,
  SAMPLER_MULTIREQ_OFFSET,
  SAMPLER_MULTIREQ_PACKET_BYTES,
} from '../guest.mts'
import type { MultiReqWaveInput, MultiReqWaveOutput } from '../guest.mts'

const TOKEN_BASE = 62 * 1024 * 1024
const SAMPLER_SYNC_BASE = 57 * 1024 * 1024
const PERSISTENT_REQ_OFFSET = SAMPLER_SYNC_BASE + 64
const SAMPLER_HINT_COUNT_OFFSET = SAMPLER_SYNC_BASE + 508
const MULTIREQ_PACKET_OFFSET = SAMPLER_SYNC_BASE + SAMPLER_MULTIREQ_OFFSET

export interface RepackStorageOptions {
  readonly modelPath: string
  readonly repackInPlace?: boolean | undefined
  readonly repackCache?: string | undefined
  readonly llamaServer?: string | undefined
  readonly env?: NodeJS.ProcessEnv | undefined
}

export interface RepackStorageResolution {
  readonly args: readonly string[]
  readonly repackInPlace: boolean
  readonly repackCache: string | undefined
}

export function resolveRepackStorageArgs(
  options: RepackStorageOptions,
): RepackStorageResolution {
  const env = options.env ?? process.env
  const repackCache = (
    options.repackCache ?? env['AIAH_METAL_REPACK_CACHE']
  )?.trim()
  if (repackCache) {
    return {
      args: ['--repack-cache', repackCache],
      repackInPlace: false,
      repackCache,
    }
  }
  const externalLlamaUrl =
    options.llamaServer !== undefined &&
    /^https?:\/\//.test(options.llamaServer)
  // Keep --repack-in-place strictly opt-in (explicit flag or
  // AIAH_METAL_REPACK_IN_PLACE=1): auto-enabling on /dev/shm left sparse MoE
  // weights on 4 KiB tmpfs EPT pages instead of 2 MiB anonymous THPs.
  const repackInPlace =
    !externalLlamaUrl &&
    (options.repackInPlace ?? env['AIAH_METAL_REPACK_IN_PLACE'] === '1')
  return {
    args: repackInPlace ? ['--repack-in-place'] : [],
    repackInPlace,
    repackCache: undefined,
  }
}

export async function openModelForKvm(
  modelPath: string,
  wantWritable: boolean,
): Promise<{ readonly file: FileHandle; readonly writable: boolean }> {
  if (wantWritable) {
    try {
      return { file: await open(modelPath, 'r+'), writable: true }
    } catch {
      // Automatic read-only fallback when file or mount is not writable.
    }
  }
  return { file: await open(modelPath, 'r'), writable: false }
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
      throw new Error('Short write updating sampler shared memory')
    }
    written += res.bytesWritten
  }
}

async function readExact(
  fh: FileHandle,
  length: number,
  offset: number,
): Promise<Buffer> {
  const buf = Buffer.allocUnsafe(length)
  let total = 0
  while (total < length) {
    const res = await fh.read(buf, total, length - total, offset + total)
    if (res.bytesRead <= 0) {
      throw new Error('Short read from sampler shared memory')
    }
    total += res.bytesRead
  }
  return buf
}

export interface FourWayMultiReqResult {
  readonly passed: boolean
  readonly slots: number
  readonly decodeSteps: number
  readonly acceptedDrafts: number
  readonly rejectedDrafts: number
  readonly serialMs: number
  readonly multireqMs: number
}

function pickDistinctVariantTokens(
  promptTokens: readonly number[],
  sampleTokens: readonly number[],
): readonly [number, number, number, number] {
  const seen = new Set<number>()
  const picked: number[] = []
  for (const tok of [...sampleTokens, ...promptTokens, 10, 11, 12, 13, 14]) {
    if (Number.isInteger(tok) && tok > 0 && !seen.has(tok)) {
      seen.add(tok)
      picked.push(tok)
      if (picked.length === 4) {
        return [picked[0]!, picked[1]!, picked[2]!, picked[3]!]
      }
    }
  }
  return [10, 11, 12, 13]
}

async function runSerialOnWarmVm(
  vmStdin: Writable,
  iter: AsyncIterator<string>,
  samplerFile: FileHandle,
  tokens: readonly number[],
  count: number,
): Promise<number[]> {
  const csv = Buffer.from(tokens.join(',') + '\0', 'ascii')
  await writeExact(samplerFile, csv, TOKEN_BASE)
  await writeExact(samplerFile, Buffer.alloc(4), SAMPLER_HINT_COUNT_OFFSET)
  const reqBuf = Buffer.alloc(56)
  reqBuf.writeUInt32LE(count, 0)
  reqBuf.writeUInt32LE(0, 4)
  await writeExact(samplerFile, reqBuf, PERSISTENT_REQ_OFFSET)
  vmStdin.write('go\n')

  const out: number[] = []
  for (;;) {
    const next = await iter.next()
    if (next.done) {
      throw new Error('Warm guest exited before serial request-done')
    }
    const line = next.value.trim()
    if (line === 'request-done') {
      return out
    }
    const match = /^token (\d+)$/.exec(line)
    if (match) {
      out.push(Number(match[1]))
    }
  }
}

async function runMultiReqWaveOnWarmVm(
  vmStdin: Writable,
  iter: AsyncIterator<string>,
  samplerFile: FileHandle,
  input: Omit<MultiReqWaveInput, 'status'>,
): Promise<{
  readonly output: MultiReqWaveOutput
  readonly autoCommitted: boolean
  readonly acceptCountsOut: readonly number[]
}> {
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
  const acBuf = input.autoCommit
    ? encodeMultiReqAutoCommitExt(input.autoCommit)
    : Buffer.alloc(MULTIREQ_AUTOCOMMIT_EXT_BYTES)
  await writeExact(
    samplerFile,
    acBuf,
    MULTIREQ_PACKET_OFFSET + MULTIREQ_AUTOCOMMIT_EXT_OFFSET,
  )
  await writeExact(samplerFile, encoded, MULTIREQ_PACKET_OFFSET)

  const reqBuf = Buffer.alloc(56)
  reqBuf.writeUInt32LE(MULTIREQ_PERSISTENT_SENTINEL >>> 0, 0)
  await writeExact(samplerFile, reqBuf, PERSISTENT_REQ_OFFSET)
  vmStdin.write('go\n')

  for (;;) {
    const next = await iter.next()
    if (next.done) {
      throw new Error('Warm guest exited during SAMPLER_MULTIREQ wave')
    }
    const line = next.value.trim()
    if (line === 'request-done' || line === 'guest-ready') {
      const raw = await readExact(
        samplerFile,
        SAMPLER_MULTIREQ_PACKET_BYTES,
        MULTIREQ_PACKET_OFFSET,
      )
      const acRaw = await readExact(
        samplerFile,
        MULTIREQ_AUTOCOMMIT_EXT_BYTES,
        MULTIREQ_PACKET_OFFSET + MULTIREQ_AUTOCOMMIT_EXT_OFFSET,
      )
      const acDecoded = decodeMultiReqAutoCommitExt(
        acRaw,
        input.nReqs ?? input.slotIds.length,
      )
      return {
        output: decodeMultiReqPacket(raw),
        autoCommitted: acDecoded.autoCommitted,
        acceptCountsOut: acDecoded.acceptCountsOut,
      }
    }
  }
}

async function initFourWaySlotsOnWarmVm(
  vmStdin: Writable,
  iter: AsyncIterator<string>,
  samplerFile: FileHandle,
  sharedPrefix: readonly number[],
  slotIds: readonly number[],
): Promise<void> {
  const prefillRes = await runMultiReqWaveOnWarmVm(vmStdin, iter, samplerFile, {
    op: MULTIREQ_OP_PREFILL_SHARED,
    nReqs: 1,
    sharedPrefixLen: sharedPrefix.length,
    totalTokens: sharedPrefix.length,
    slotIds: [1],
    basePositions: [0],
    tokenCounts: [sharedPrefix.length],
    tokens: sharedPrefix,
  })
  assert.equal(prefillRes.output.status, MULTIREQ_STATUS_DONE)

  for (const slotId of slotIds) {
    const resetRes = await runMultiReqWaveOnWarmVm(vmStdin, iter, samplerFile, {
      op: MULTIREQ_OP_RESET_SLOT,
      nReqs: 1,
      sharedPrefixLen: sharedPrefix.length,
      totalTokens: 1,
      slotIds: [slotId],
      basePositions: [0],
      tokenCounts: [1],
      tokens: [0],
    })
    assert.equal(resetRes.output.status, MULTIREQ_STATUS_DONE)
    const snapRes = await runMultiReqWaveOnWarmVm(vmStdin, iter, samplerFile, {
      op: MULTIREQ_OP_SNAPSHOT_DN_SLOT,
      nReqs: 1,
      sharedPrefixLen: sharedPrefix.length,
      totalTokens: 1,
      slotIds: [slotId],
      basePositions: [0],
      tokenCounts: [1],
      tokens: [0],
    })
    assert.equal(snapRes.output.status, MULTIREQ_STATUS_DONE)
  }
}

async function runSpeculativeMultiReqWaves(params: {
  readonly vmStdin: Writable
  readonly iter: AsyncIterator<string>
  readonly samplerFile: FileHandle
  readonly sharedPrefixLen: number
  readonly slotIds: readonly number[]
  readonly variants: readonly [number, number, number, number]
  readonly serialTokens: ReadonlyArray<readonly number[]>
  readonly batchTokens: number[][]
  readonly positions: number[]
}): Promise<{ acceptedDrafts: number; rejectedDrafts: number }> {
  let acceptedDrafts = 0
  let rejectedDrafts = 0
  let waveIdx = 0
  while (
    params.batchTokens.some(
      (seq, r) => seq.length < params.serialTokens[r]!.length,
    )
  ) {
    const activeReqs: number[] = []
    const activeSlots: number[] = []
    const basePositions: number[] = []
    const tokenCounts: number[] = []
    const packedTokens: number[] = []
    const plannedDrafts: Array<number | undefined> = []
    const remainingBudgets: number[] = []

    for (let r = 0; r < 4; r++) {
      const targetLen = params.serialTokens[r]!.length
      const have = params.batchTokens[r]!.length
      const rem = targetLen - have
      if (rem <= 0) {
        continue
      }
      const rootTok = params.batchTokens[r]![have - 1]!
      activeReqs.push(r)
      activeSlots.push(params.slotIds[r]!)
      basePositions.push(params.positions[r]!)
      remainingBudgets.push(rem)
      if (rem >= 2) {
        const wantAccept = (r + waveIdx) % 2 === 0
        const expectedNext = params.serialTokens[r]![have]!
        const wrongTok =
          expectedNext === params.variants[0]
            ? params.variants[1]
            : params.variants[0]
        const draftTok = wantAccept ? expectedNext : wrongTok
        tokenCounts.push(2)
        packedTokens.push(rootTok, draftTok)
        plannedDrafts.push(draftTok)
      } else {
        tokenCounts.push(1)
        packedTokens.push(rootTok)
        plannedDrafts.push(undefined)
      }
    }

    const wave = await runMultiReqWaveOnWarmVm(
      params.vmStdin,
      params.iter,
      params.samplerFile,
      {
        op: MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP,
        nReqs: activeReqs.length,
        sharedPrefixLen: params.sharedPrefixLen,
        totalTokens: packedTokens.length,
        slotIds: activeSlots,
        basePositions,
        tokenCounts,
        tokens: packedTokens,
        autoCommit: {
          endThinkTok: 0,
          stopTokens: [],
          reasoningRem: activeReqs.map(() => MULTIREQ_REASONING_INACTIVE),
          remainingBudget: remainingBudgets,
        },
      },
    )
    assert.equal(wave.output.status, MULTIREQ_STATUS_DONE)
    assert.equal(wave.output.nanMask, 0)
    assert.equal(
      wave.autoCommitted,
      true,
      'Expected guest autoCommit + B3 per-slot suffix pruning to complete',
    )

    let off = 0
    for (let i = 0; i < activeReqs.length; i++) {
      const r = activeReqs[i]!
      const cnt = tokenCounts[i]!
      const acc = wave.acceptCountsOut[i]!
      const firstPred = wave.output.argmaxOut[off]!
      params.batchTokens[r]!.push(firstPred)
      if (cnt === 2) {
        if (firstPred === plannedDrafts[i]!) {
          assert.equal(acc, 2)
          params.batchTokens[r]!.push(wave.output.argmaxOut[off + 1]!)
          acceptedDrafts += 1
        } else {
          assert.equal(acc, 1)
          rejectedDrafts += 1
        }
      } else {
        assert.equal(acc, 1)
      }
      params.positions[r] = params.positions[r]! + acc
      off += cnt
    }
    waveIdx += 1
  }
  return { acceptedDrafts, rejectedDrafts }
}

export async function verifyFourWayMultiReqOnWarmVm(params: {
  readonly vmStdin: Writable
  readonly iter: AsyncIterator<string>
  readonly samplerFile: FileHandle
  readonly promptTokens: readonly number[]
  readonly sampleTokens: readonly number[]
  readonly decodeSteps?: number | undefined
}): Promise<FourWayMultiReqResult> {
  const decodeSteps = params.decodeSteps ?? 4
  const sharedPrefix =
    params.promptTokens.length > 1
      ? params.promptTokens.slice(0, params.promptTokens.length - 1)
      : params.promptTokens
  const anchorTok = params.promptTokens[params.promptTokens.length - 1] ?? 1
  const variants = pickDistinctVariantTokens(
    params.promptTokens,
    params.sampleTokens,
  )
  const suffixes = variants.map(v => [anchorTok, v] as const)
  const fullPrompts = suffixes.map(sfx => [...sharedPrefix, ...sfx])
  const slotIds = [1, 2, 3, 4] as const

  const serialStarted = performance.now()
  const serialTokens: number[][] = []
  for (let r = 0; r < 4; r++) {
    const out = await runSerialOnWarmVm(
      params.vmStdin,
      params.iter,
      params.samplerFile,
      fullPrompts[r]!,
      decodeSteps,
    )
    assert.ok(
      out.length > 0,
      `4-way serial reference slot ${String(r + 1)} produced 0 tokens`,
    )
    serialTokens.push(out)
  }
  const serialMs = performance.now() - serialStarted

  const mrStarted = performance.now()
  await initFourWaySlotsOnWarmVm(
    params.vmStdin,
    params.iter,
    params.samplerFile,
    sharedPrefix,
    slotIds,
  )

  const batchTokens: number[][] = [[], [], [], []]
  const positions = [
    sharedPrefix.length,
    sharedPrefix.length,
    sharedPrefix.length,
    sharedPrefix.length,
  ]
  for (let s = 0; s < 2; s++) {
    const wave = await runMultiReqWaveOnWarmVm(
      params.vmStdin,
      params.iter,
      params.samplerFile,
      {
        op: MULTIREQ_OP_RUN_LOCKSTEP,
        nReqs: 4,
        sharedPrefixLen: sharedPrefix.length,
        totalTokens: 4,
        slotIds: [...slotIds],
        basePositions: [...positions],
        tokenCounts: [1, 1, 1, 1],
        tokens: suffixes.map(sfx => sfx[s]!),
      },
    )
    assert.equal(wave.output.status, MULTIREQ_STATUS_DONE)
    assert.equal(wave.output.nanMask, 0)
    for (let r = 0; r < 4; r++) {
      positions[r] = positions[r]! + 1
      if (s === 1) {
        batchTokens[r]!.push(wave.output.argmaxOut[r]!)
      }
    }
  }

  const { acceptedDrafts, rejectedDrafts } = await runSpeculativeMultiReqWaves({
    vmStdin: params.vmStdin,
    iter: params.iter,
    samplerFile: params.samplerFile,
    sharedPrefixLen: sharedPrefix.length,
    slotIds,
    variants,
    serialTokens,
    batchTokens,
    positions,
  })
  const multireqMs = performance.now() - mrStarted

  for (let r = 0; r < 4; r++) {
    assert.deepEqual(
      batchTokens[r],
      serialTokens[r],
      `4-way SAMPLER_MULTIREQ slot ${String(r + 1)} diverged from serial 0-ULP reference`,
    )
  }

  return {
    passed: true,
    slots: 4,
    decodeSteps,
    acceptedDrafts,
    rejectedDrafts,
    serialMs: Math.round(serialMs * 10) / 10,
    multireqMs: Math.round(multireqMs * 10) / 10,
  }
}
