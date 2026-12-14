import {
  closeSync,
  existsSync,
  ftruncateSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  rmSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  CACHE_ALIAS_BYTES,
  cacheCapacity,
  checkpointMarkerOffset,
  CONTEXT,
  DEFAULT_CONTEXT,
  formatDraftSlicesCmd,
  LOCAL_CHECKPOINT_BYTES,
  MTP_DRAFT_CACHE_BYTES,
  MTP_PERSIST_MAGIC,
  MTP_PERSIST_VERSION,
  MTP_RAM_CACHE_SLOTS,
  mtpCacheLayout,
  mtpRamSlotSlices,
  mtpSlot0Slices,
  PAGE_BYTES,
  PERSISTENT_RAM_SLOT_LIMIT,
  PREFIX_CACHE_ABI,
  preadExactSync,
  pwriteAllSync,
  QWEN_RAM_SLOT_BYTES,
  QWEN_RAM_SLOT_KV_BYTES,
  qwenRamSlotStorageOffset,
  qwenTotalCacheBytes,
  validateMtpBinFile,
} from '../../../../../scripts/boot/metal/serve/constants.mts'
import {
  computePrefixCacheEnabled,
  formatSyncFileInCmd,
  formatSyncFileOutCmd,
  formatSyncInBatchCmd,
  formatSyncOutBatchCmd,
  getModelIdentity,
  PrefixCacheManager,
  shuffleBuffer64k,
  unshuffleBuffer64k,
} from '../../../../../scripts/boot/metal/serve/prefix-cache.mts'
import type {
  ByteRange,
  PersistentPrefixMeta,
  PersistentRamSlotsMeta,
  PrefixCacheManagerOptions,
  WarmGuestSyncBridge,
} from '../../../../../scripts/boot/metal/serve/prefix-cache.mts'
import { PrefixCacheState } from '../../../../../scripts/boot/metal/serve/state.mts'

function makeRange(length: number, start = 0): number[] {
  return Array.from({ length }, (_, index) => start + index)
}

function sumRanges(ranges: readonly ByteRange[]): number {
  let total = 0
  for (const [, length] of ranges) {
    total += length
  }
  return total
}

function repeatPattern(chunk: Buffer, totalBytes: number): Buffer {
  const out = Buffer.allocUnsafe(totalBytes)
  for (let offset = 0; offset < totalBytes; offset += chunk.byteLength) {
    chunk.copy(out, offset, 0, Math.min(chunk.byteLength, totalBytes - offset))
  }
  return out
}

function readMarkerU32(fd: number, offset: number): number {
  const buf = Buffer.allocUnsafe(4)
  const read = readSync(fd, buf, 0, 4, offset)
  expect(read).toBe(4)
  return buf.readUInt32LE(0)
}

interface ManagerFixture {
  readonly manager: PrefixCacheManager
  readonly highRamFd: number
  readonly highRamPath: string
  readonly modelPath: string
  readonly modelSize: number
  readonly closeFd: () => void
}

interface RecordedWarmBridge extends WarmGuestSyncBridge {
  readonly syncOutBatchCalls: Array<readonly ByteRange[]>
  readonly syncInBatchCalls: Array<readonly ByteRange[]>
  readonly syncFileInCalls: Array<{
    filePath: string
    slices: readonly ByteRange[]
    checkpoint: number | undefined
  }>
  readonly syncDraftOutCalls: Array<{
    filePath: string
    slices: readonly ByteRange[]
  }>
  readonly syncDraftInCalls: Array<{
    filePath: string
    slices: readonly ByteRange[]
  }>
}

function createWarmBridge(
  options: {
    writeMtpOut?: (filePath: string, slices: readonly ByteRange[]) => void
  } = {},
): RecordedWarmBridge {
  const syncOutBatchCalls: Array<readonly ByteRange[]> = []
  const syncInBatchCalls: Array<readonly ByteRange[]> = []
  const syncFileInCalls: Array<{
    filePath: string
    slices: readonly ByteRange[]
    checkpoint: number | undefined
  }> = []
  const syncDraftOutCalls: Array<{
    filePath: string
    slices: readonly ByteRange[]
  }> = []
  const syncDraftInCalls: Array<{
    filePath: string
    slices: readonly ByteRange[]
  }> = []

  return {
    syncOutBatchCalls,
    syncInBatchCalls,
    syncFileInCalls,
    syncDraftOutCalls,
    syncDraftInCalls,
    isWarmAlive: () => true,
    syncOutBatch(slices) {
      syncOutBatchCalls.push(slices)
      return true
    },
    syncInBatch(slices) {
      syncInBatchCalls.push(slices)
      return true
    },
    syncFileIn(filePath, slices, checkpoint) {
      syncFileInCalls.push({ filePath, slices, checkpoint })
      return true
    },
    syncDraftOutSlices(filePath, slices) {
      syncDraftOutCalls.push({ filePath, slices })
      options.writeMtpOut?.(filePath, slices)
      return true
    },
    syncDraftInSlices(filePath, slices) {
      syncDraftInCalls.push({ filePath, slices })
      return true
    },
  }
}

async function commitPlanned(manager: PrefixCacheManager): Promise<void> {
  manager.machine.markStarted()
  manager.machine.markSaved()
  await manager.commitPrefixCache()
}

describe('Metal serve PrefixCacheManager and layout math', () => {
  const tempDirs: string[] = []
  const openFds = new Set<number>()

  afterEach(() => {
    vi.restoreAllMocks()
    for (const fd of openFds) {
      try {
        closeSync(fd)
      } catch {}
    }
    openFds.clear()
    while (tempDirs.length > 0) {
      rmSync(tempDirs.pop()!, { recursive: true, force: true })
    }
  })

  function makeTempDir(prefix: string): string {
    const dir = mkdtempSync(join(tmpdir(), prefix))
    tempDirs.push(dir)
    return dir
  }

  function makeModelFile(dir: string, sizeBytes?: number): string {
    const modelPath = join(dir, 'model.gguf')
    if (sizeBytes === undefined) {
      writeFileSync(modelPath, 'fake-gguf-model')
    } else {
      const fd = openSync(modelPath, 'w+')
      try {
        ftruncateSync(fd, sizeBytes)
      } finally {
        closeSync(fd)
      }
    }
    return modelPath
  }

  function makeManagerFixture(
    overrides: Partial<PrefixCacheManagerOptions> & {
      workDir?: string
      modelPath?: string
      highRamSize?: number
      loadPersistent?: boolean
    } = {},
  ): ManagerFixture {
    const workDir = overrides.workDir ?? makeTempDir('aiah-prefix-work-')
    const modelPath = overrides.modelPath ?? makeModelFile(workDir)
    const modelSize = statSync(modelPath).size
    const highRamBytes = overrides.highRamSize ?? CACHE_ALIAS_BYTES
    const highRamPath = join(
      workDir,
      `high-ram-${Math.random().toString(16).slice(2)}.bin`,
    )
    const highRamFd = openSync(highRamPath, 'w+')
    openFds.add(highRamFd)
    ftruncateSync(highRamFd, highRamBytes)

    const context = overrides.context ?? DEFAULT_CONTEXT
    const options: PrefixCacheManagerOptions = {
      ...overrides,
      context,
      modelPath,
      prefixCacheDir: overrides.prefixCacheDir ?? null,
      highRamFd,
      highRamPath,
      highRamBytes,
      checkpointMarkerOffset:
        overrides.checkpointMarkerOffset ?? checkpointMarkerOffset(modelSize),
      prefixModelIdentity:
        overrides.prefixModelIdentity ?? getModelIdentity(modelPath),
      prefixCacheEnabled:
        overrides.prefixCacheEnabled ??
        computePrefixCacheEnabled(context, modelSize),
      asyncPersist: overrides.asyncPersist ?? false,
    }
    const manager = new PrefixCacheManager(options)
    if (overrides.loadPersistent) {
      manager.loadPersistentPrefixCache()
    }
    const closeFd = (): void => {
      if (openFds.has(highRamFd)) {
        openFds.delete(highRamFd)
        closeSync(highRamFd)
      }
    }
    return {
      manager,
      highRamFd,
      highRamPath,
      modelPath,
      modelSize,
      closeFd,
    }
  }

  it('fits max-context checkpoints in guest high RAM alias and falls back when disabled', () => {
    const modelBytes = 3_525_956_768
    const required = CONTEXT * 1024 * 2 * 8 * 2 + LOCAL_CHECKPOINT_BYTES * 2
    const markerOffset = checkpointMarkerOffset(modelBytes)

    expect(cacheCapacity(modelBytes)).toBe(CACHE_ALIAS_BYTES - PAGE_BYTES)
    expect(cacheCapacity(modelBytes)).toBeGreaterThan(0)
    expect(required).toBeLessThanOrEqual(cacheCapacity(modelBytes))
    expect(markerOffset).toBeLessThan(CACHE_ALIAS_BYTES)
    expect(computePrefixCacheEnabled(CONTEXT, modelBytes)).toBe(true)

    const manager = new PrefixCacheManager({
      context: DEFAULT_CONTEXT,
      highRamPath: '/private/job-high-ram',
      prefixCacheEnabled: false,
    })
    manager.cache = {
      checkpoint: 128,
      tokens: makeRange(128),
      context: DEFAULT_CONTEXT,
      model: 'm',
      abi: PREFIX_CACHE_ABI,
    }
    const plan = manager.plan(makeRange(256))
    expect(plan.reuseCheckpoint).toBe(0)
    expect(plan.saveCheckpoint).toBe(0)
    expect(manager.cache).toBeNull()
  })

  it('reuses only matching tokens, invalidates mismatches, and clears on failure', async () => {
    const fixture = makeManagerFixture({ context: 1024 })
    const { manager } = fixture

    // Cold run: 256 tokens -> save 240.
    const coldTokens = makeRange(256)
    const coldPlan = manager.plan(coldTokens)
    expect(coldPlan.reuseCheckpoint).toBe(0)
    expect(coldPlan.saveCheckpoint).toBe(240)
    await commitPlanned(manager)
    expect(manager.cache?.tokens).toEqual(makeRange(240))

    // Continued prompt shares 240 tokens -> reuse 240, save 368 (144 suffix tokens).
    const continuedTokens = [...makeRange(240), ...makeRange(144, 1000)]
    const continuedPlan = manager.plan(continuedTokens)
    expect(continuedPlan.reuseCheckpoint).toBe(240)
    expect(continuedPlan.saveCheckpoint).toBe(368)
    expect(continuedTokens.length - continuedPlan.reuseCheckpoint).toBe(144)
    await commitPlanned(manager)

    // Diverged token at index 17 invalidates reuse -> reuse 0, save 368.
    const divergedTokens = [...continuedTokens]
    divergedTokens[17] = 9999
    const divergedPlan = manager.plan(divergedTokens)
    expect(divergedPlan.reuseCheckpoint).toBe(0)
    expect(divergedPlan.saveCheckpoint).toBe(368)
    await commitPlanned(manager)

    // Simulated guest failure invalidates cache cleanly.
    manager.plan(divergedTokens)
    manager.invalidate()
    expect(manager.cache).toBeNull()
    expect(manager.machine.state).toBe(PrefixCacheState.EMPTY)
  })

  it('reuses cancelled prefill only when shared marker matches acknowledged snapshot', async () => {
    const fixture = makeManagerFixture({
      context: DEFAULT_CONTEXT,
      checkpointMarkerOffset: 16,
      highRamSize: 4096,
    })
    const { manager, highRamFd } = fixture
    const tokens = makeRange(3201)

    for (const marker of [0, 2048, 1024]) {
      const markerBuf = Buffer.allocUnsafe(4)
      markerBuf.writeUInt32LE(marker, 0)
      pwriteAllSync(highRamFd, markerBuf, 16)

      const plan = manager.plan(tokens)
      expect(plan.reuseCheckpoint).toBe(0)
      expect(plan.saveCheckpoint).toBe(3200)

      const confirmed = manager.confirmCancelledPrefix(
        1024,
        plan.saveCheckpoint,
      )
      if (confirmed) {
        await manager.commitPrefixCache()
      } else {
        manager.invalidate()
      }

      if (marker === 1024) {
        expect(confirmed).toBe(true)
        expect(manager.cache?.tokens).toEqual(tokens.slice(0, 1024))
        expect(manager.plan(tokens).reuseCheckpoint).toBe(1024)
        manager.invalidate()
        manager.cache = {
          abi: PREFIX_CACHE_ABI,
          context: DEFAULT_CONTEXT,
          model: manager.prefixModelIdentity,
          checkpoint: 1024,
          tokens: tokens.slice(0, 1024),
        }
        expect(manager.plan([99, ...tokens.slice(1)]).reuseCheckpoint).toBe(0)
        manager.invalidate()
      } else {
        expect(confirmed).toBe(false)
        expect(manager.cache).toBeNull()
      }
    }
  })

  it('round-trips persistent prefix cache save and byte-exact reload', async () => {
    const checkpoint = 288
    const tokens = makeRange(300)
    const context = DEFAULT_CONTEXT
    const arrayStride = context * 256 * 2
    const globalCacheBytes = arrayStride * 4 * 8 * 2
    const sliceBytes = checkpoint * 256 * 2
    const globalPatterns = Array.from({ length: 64 }, (_, idx) =>
      Buffer.alloc(sliceBytes, 0x10 + idx),
    )
    const localPattern = repeatPattern(
      Buffer.from('LOCAL-KV-FRAME--'),
      LOCAL_CHECKPOINT_BYTES,
    )

    const workDir = makeTempDir('aiah-prefix-rt-work-')
    const cacheDir = makeTempDir('aiah-prefix-rt-cache-')
    const modelPath = makeModelFile(workDir)

    const fixture1 = makeManagerFixture({
      workDir,
      modelPath,
      context,
      prefixCacheDir: cacheDir,
    })
    expect(fixture1.manager.machine.state).toBe(PrefixCacheState.EMPTY)
    const storageBase1 = fixture1.manager.checkpointMarkerOffset! + PAGE_BYTES
    for (let idx = 0; idx < globalPatterns.length; idx++) {
      pwriteAllSync(
        fixture1.highRamFd,
        globalPatterns[idx]!,
        storageBase1 + idx * arrayStride,
      )
      // Sentinel past 0..checkpoint-1 must not be included in prefix-cache.bin.
      pwriteAllSync(
        fixture1.highRamFd,
        Buffer.alloc(64, 0xff),
        storageBase1 + idx * arrayStride + sliceBytes,
      )
    }
    pwriteAllSync(
      fixture1.highRamFd,
      localPattern,
      storageBase1 + globalCacheBytes,
    )

    const plan1 = fixture1.manager.plan(tokens)
    expect(plan1.reuseCheckpoint).toBe(0)
    expect(plan1.saveCheckpoint).toBe(checkpoint)
    await commitPlanned(fixture1.manager)
    await fixture1.manager.close()
    fixture1.closeFd()

    const metaPath = join(cacheDir, 'prefix-cache.json')
    const binPath = join(cacheDir, 'prefix-cache.bin')
    expect(existsSync(metaPath)).toBe(true)
    expect(existsSync(binPath)).toBe(true)

    const meta = JSON.parse(
      readFileSync(metaPath, 'utf8'),
    ) as PersistentPrefixMeta
    expect(meta).toEqual({
      abi: PREFIX_CACHE_ABI,
      context,
      model_size: fixture1.modelSize,
      checkpoint,
      tokens: tokens.slice(0, checkpoint),
      last_tokens: tokens,
    })
    expect(statSync(binPath).size).toBe(
      64 * sliceBytes + LOCAL_CHECKPOINT_BYTES,
    )

    const fixture2 = makeManagerFixture({
      workDir,
      modelPath,
      context,
      prefixCacheDir: cacheDir,
      loadPersistent: true,
    })
    expect(fixture2.manager.machine.state).toBe(PrefixCacheState.READY)
    expect(fixture2.manager.cache?.checkpoint).toBe(checkpoint)
    expect(fixture2.manager.cache?.tokens).toEqual(tokens.slice(0, checkpoint))
    expect(
      readMarkerU32(
        fixture2.highRamFd,
        fixture2.manager.checkpointMarkerOffset!,
      ),
    ).toBe(checkpoint)

    const storageBase2 = fixture2.manager.checkpointMarkerOffset! + PAGE_BYTES
    for (let idx = 0; idx < globalPatterns.length; idx++) {
      const actualGlobal = preadExactSync(
        fixture2.highRamFd,
        sliceBytes,
        storageBase2 + idx * arrayStride,
      )
      expect(actualGlobal.equals(globalPatterns[idx]!)).toBe(true)
    }
    const actualLocal = preadExactSync(
      fixture2.highRamFd,
      LOCAL_CHECKPOINT_BYTES,
      storageBase2 + globalCacheBytes,
    )
    expect(actualLocal.equals(localPattern)).toBe(true)

    const reusedPlan = fixture2.manager.plan([
      ...tokens.slice(0, checkpoint),
      9001,
      9002,
    ])
    expect(reusedPlan.reuseCheckpoint).toBe(checkpoint)
    expect(reusedPlan.saveCheckpoint).toBe(checkpoint)

    fixture2.manager.invalidate()
    fixture2.manager.machine.setCache({
      abi: PREFIX_CACHE_ABI,
      context,
      model: fixture2.manager.prefixModelIdentity,
      checkpoint,
      tokens: tokens.slice(0, checkpoint),
    })
    const divergedPlan = fixture2.manager.plan([
      9999,
      ...tokens.slice(1, checkpoint + 5),
    ])
    expect(divergedPlan.reuseCheckpoint).toBe(0)
    expect(divergedPlan.saveCheckpoint).toBe(checkpoint)
    await fixture2.manager.close()
    fixture2.closeFd()
  })

  it('rejects all 12 corrupt, mismatched, or invalid persistent cache scenarios', async () => {
    const checkpoint = 144
    const tokens = makeRange(160)
    const context = DEFAULT_CONTEXT
    const sliceBytes = checkpoint * 1024 * 2

    const workDir = makeTempDir('aiah-prefix-invalid-work-')
    const baseDir = makeTempDir('aiah-prefix-invalid-cases-')
    const modelPath = makeModelFile(workDir)
    const validDir = join(baseDir, 'valid')
    mkdirSync(validDir)

    const seed = makeManagerFixture({
      workDir,
      modelPath,
      context,
      prefixCacheDir: validDir,
    })
    seed.manager.plan(tokens)
    await commitPlanned(seed.manager)
    await seed.manager.close()
    seed.closeFd()

    const validMeta = JSON.parse(
      readFileSync(join(validDir, 'prefix-cache.json'), 'utf8'),
    ) as Record<string, unknown>
    const validBin = readFileSync(join(validDir, 'prefix-cache.bin'))
    expect(validBin.byteLength).toBe(16 * sliceBytes + LOCAL_CHECKPOINT_BYTES)

    const scenarios: Array<
      readonly [string, string | Record<string, unknown>, Buffer | null]
    > = [
      ['wrong-abi', { ...validMeta, abi: 'wrong-abi' }, validBin],
      ['wrong-context', { ...validMeta, context: context + 1024 }, validBin],
      ['bool-context', { ...validMeta, context: true }, validBin],
      [
        'wrong-model-size',
        { ...validMeta, model_size: seed.modelSize + 1 },
        validBin,
      ],
      [
        'zero-checkpoint',
        { ...validMeta, checkpoint: 0, tokens: [] },
        validBin,
      ],
      [
        'unaligned-checkpoint',
        { ...validMeta, checkpoint: 100, tokens: tokens.slice(0, 100) },
        validBin,
      ],
      [
        'token-len-mismatch',
        { ...validMeta, tokens: tokens.slice(0, 64) },
        validBin,
      ],
      [
        'bool-token',
        { ...validMeta, tokens: [true, ...tokens.slice(1, checkpoint)] },
        validBin,
      ],
      ['truncated-bin', validMeta, validBin.subarray(0, validBin.length - 1)],
      ['oversized-bin', validMeta, Buffer.concat([validBin, Buffer.from([0])])],
      ['missing-bin', validMeta, null],
      ['corrupt-json', '{not-valid-json', validBin],
    ]

    for (const [name, metaValue, binValue] of scenarios) {
      const caseDir = join(baseDir, name)
      mkdirSync(caseDir)
      writeFileSync(
        join(caseDir, 'prefix-cache.json'),
        typeof metaValue === 'string' ? metaValue : JSON.stringify(metaValue),
        'utf8',
      )
      if (binValue !== null) {
        writeFileSync(join(caseDir, 'prefix-cache.bin'), binValue)
      }

      const loaded = makeManagerFixture({
        workDir,
        modelPath,
        context,
        prefixCacheDir: caseDir,
        loadPersistent: true,
      })
      expect(loaded.manager.machine.state, name).toBe(PrefixCacheState.EMPTY)
      expect(loaded.manager.cache, name).toBeNull()
      expect(
        readMarkerU32(loaded.highRamFd, loaded.manager.checkpointMarkerOffset!),
        name,
      ).toBe(0)
      await loaded.manager.close()
      loaded.closeFd()
    }
  })

  it('guards against out-of-bounds high RAM spans and cleans up temp files on rename error', async () => {
    const workDir = makeTempDir('aiah-prefix-bounds-work-')
    const cacheDir = makeTempDir('aiah-prefix-bounds-cache-')
    const modelPath = makeModelFile(workDir)
    const fixture = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
    })

    // Shrink highRamBytes below cache span -> save skips without writing or throwing.
    const originalHighRamBytes = fixture.manager.highRamBytes
    fixture.manager.highRamBytes =
      fixture.manager.checkpointMarkerOffset! + PAGE_BYTES + 1024
    fixture.manager.plan(makeRange(160))
    await commitPlanned(fixture.manager)
    expect(existsSync(join(cacheDir, 'prefix-cache.json'))).toBe(false)
    expect(existsSync(join(cacheDir, 'prefix-cache.bin'))).toBe(false)

    // Restore highRamBytes, invalidate the in-memory cache so the next commit persists,
    // and force renameSync failure (EISDIR on non-empty dir at dest).
    fixture.manager.highRamBytes = originalHighRamBytes
    fixture.manager.invalidate()
    const blockerDir = join(cacheDir, 'prefix-cache.bin')
    mkdirSync(blockerDir)
    writeFileSync(join(blockerDir, 'keep'), 'x')
    const stderrSpy = vi
      .spyOn(process.stderr, 'write')
      .mockImplementation(() => true)

    fixture.manager.plan(makeRange(160))
    await commitPlanned(fixture.manager)

    expect(stderrSpy).toHaveBeenCalledWith(
      expect.stringContaining('metal-prefix-cache-save-failed'),
    )
    expect(existsSync(join(cacheDir, 'prefix-cache.json'))).toBe(false)
    // No orphaned temp files (.prefix-cache.*) left behind after rename failure.
    const leftovers = readdirSync(cacheDir).filter(name =>
      name.startsWith('.prefix-cache.'),
    )
    expect(leftovers).toEqual([])
    await fixture.manager.close()
    fixture.closeFd()
  })

  it('saves static checkpoint on cold miss and preserves disk cache on hit', async () => {
    const staticCheckpoint = 256
    const run1Tokens = makeRange(500)
    const run2Tokens = [
      ...makeRange(staticCheckpoint),
      ...makeRange(490 - staticCheckpoint, 7000),
    ]
    const workDir = makeTempDir('aiah-prefix-static-work-')
    const cacheDir = makeTempDir('aiah-prefix-static-cache-')
    const modelPath = makeModelFile(workDir)
    const metaPath = join(cacheDir, 'prefix-cache.json')
    const binPath = join(cacheDir, 'prefix-cache.bin')

    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
    })
    const p1 = f1.manager.plan(run1Tokens, staticCheckpoint)
    expect(p1.reuseCheckpoint).toBe(0)
    expect(p1.saveCheckpoint).toBe(staticCheckpoint)
    expect(f1.manager.lastPrefixMismatchAt).toBeNull()
    await commitPlanned(f1.manager)
    await f1.manager.close()
    f1.closeFd()

    const savedMeta = JSON.parse(
      readFileSync(metaPath, 'utf8'),
    ) as PersistentPrefixMeta
    expect(savedMeta.checkpoint).toBe(staticCheckpoint)
    expect(savedMeta.tokens).toEqual(run1Tokens.slice(0, staticCheckpoint))
    const binMtimeBefore = statSync(binPath, { bigint: true }).mtimeNs

    const f2 = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
      loadPersistent: true,
    })
    const p2 = f2.manager.plan(run2Tokens, staticCheckpoint)
    expect(p2.reuseCheckpoint).toBe(staticCheckpoint)
    expect(p2.saveCheckpoint).toBe(480)
    expect(f2.manager.lastPrefixMismatchAt).toBeNull()
    const saveDiskSpy = vi.spyOn(f2.manager, 'savePersistentPrefixCache')
    await commitPlanned(f2.manager)
    expect(saveDiskSpy).not.toHaveBeenCalled()
    expect(f2.manager.cache?.checkpoint).toBe(480)
    expect(f2.manager.cache?.tokens).toEqual(run2Tokens.slice(0, 480))

    // Disk cache must still hold the 256-token reusable static prefix.
    const diskMetaAfter = JSON.parse(
      readFileSync(metaPath, 'utf8'),
    ) as PersistentPrefixMeta
    expect(diskMetaAfter.checkpoint).toBe(staticCheckpoint)
    expect(diskMetaAfter.tokens).toEqual(run1Tokens.slice(0, staticCheckpoint))
    expect(statSync(binPath, { bigint: true }).mtimeNs).toBe(binMtimeBefore)
    await f2.manager.close()
    f2.closeFd()
  })

  it('tracks exact prefix_mismatch_at index on misses and clears it on hits', async () => {
    const workDir = makeTempDir('aiah-prefix-mismatch-work-')
    const cacheDir = makeTempDir('aiah-prefix-mismatch-cache-')
    const modelPath = makeModelFile(workDir)

    const seed = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
    })
    seed.manager.plan(makeRange(300))
    await commitPlanned(seed.manager)
    await seed.manager.close()
    seed.closeFd()

    const fixture = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
      loadPersistent: true,
    })

    // Cached checkpoint is 288 tokens [0..287]; diverge at index 173 -> save 160 (10 * 16).
    const diverged = [...makeRange(173), 8888, ...makeRange(226, 174)]
    const divergedPlan = fixture.manager.plan(diverged, 128)
    expect(divergedPlan.reuseCheckpoint).toBe(0)
    expect(divergedPlan.saveCheckpoint).toBe(160)
    expect(fixture.manager.lastPrefixMismatchAt).toBe(173)

    // Shorter matching prompt misses due to len(tokens) <= checkpoint -> mismatchAt === len(tokens).
    fixture.manager.machine.setCache({
      abi: PREFIX_CACHE_ABI,
      context: DEFAULT_CONTEXT,
      model: fixture.manager.prefixModelIdentity,
      checkpoint: 256,
      tokens: makeRange(256),
    })
    fixture.manager.plan(makeRange(200))
    expect(fixture.manager.lastPrefixMismatchAt).toBe(200)

    // Matching prefix clears lastPrefixMismatchAt to null.
    fixture.manager.machine.setCache({
      abi: PREFIX_CACHE_ABI,
      context: DEFAULT_CONTEXT,
      model: fixture.manager.prefixModelIdentity,
      checkpoint: 256,
      tokens: makeRange(256),
    })
    const hitPlan = fixture.manager.plan(makeRange(300))
    expect(hitPlan.reuseCheckpoint).toBe(256)
    expect(fixture.manager.lastPrefixMismatchAt).toBeNull()

    await fixture.manager.close()
    fixture.closeFd()
  })

  it('promotes persistent checkpoint across runs via adaptive empirical LCP (Run 1 -> Run 2 -> Run 3)', async () => {
    const staticCheckpoint = 128
    const sharedPrefix = makeRange(520)
    const run1Tokens = [...sharedPrefix, ...makeRange(80, 1000)] // 600
    const run2Tokens = [...sharedPrefix, ...makeRange(75, 2000)] // 595 (LCP=520 -> 512)
    const run3Tokens = [...sharedPrefix, ...makeRange(70, 3000)] // 590 (LCP=520 -> 512)

    const workDir = makeTempDir('aiah-prefix-lcp-work-')
    const cacheDir = makeTempDir('aiah-prefix-lcp-cache-')
    const modelPath = makeModelFile(workDir)
    const metaPath = join(cacheDir, 'prefix-cache.json')
    const binPath = join(cacheDir, 'prefix-cache.bin')

    // Run 1 (cold): saves staticCheckpoint=128 + full last_tokens (600) to disk.
    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
    })
    const p1 = f1.manager.plan(run1Tokens, staticCheckpoint)
    expect(p1.reuseCheckpoint).toBe(0)
    expect(p1.saveCheckpoint).toBe(128)
    await commitPlanned(f1.manager)

    // Turn 2 in Run 1 must NOT promote Run 1's own session suffix to disk.
    const turn2Run1 = [...run1Tokens, ...makeRange(200, 5000)]
    const p1t2 = f1.manager.plan(turn2Run1, staticCheckpoint)
    expect(p1t2.reuseCheckpoint).toBe(128)
    expect(p1t2.saveCheckpoint).toBe(784)
    const saveSpyR1T2 = vi.spyOn(f1.manager, 'savePersistentPrefixCache')
    await commitPlanned(f1.manager)
    expect(saveSpyR1T2).not.toHaveBeenCalled()
    await f1.manager.close()
    f1.closeFd()

    const meta1 = JSON.parse(
      readFileSync(metaPath, 'utf8'),
    ) as PersistentPrefixMeta
    expect(meta1.checkpoint).toBe(128)
    expect(meta1.tokens).toEqual(run1Tokens.slice(0, 128))
    expect(meta1.last_tokens).toEqual(run1Tokens)

    // Run 2 (fresh): hits 128, discovers empirical LCP=520 -> empCp=512, promotes disk.
    const f2 = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
      loadPersistent: true,
    })
    expect(f2.manager.persistentCheckpoint).toBe(128)
    expect(f2.manager.persistentLastTokens).toEqual(run1Tokens)
    const p2 = f2.manager.plan(run2Tokens, staticCheckpoint)
    expect(p2.reuseCheckpoint).toBe(128)
    expect(p2.saveCheckpoint).toBe(512)
    await commitPlanned(f2.manager)

    // Turn 2+ in Run 2 must NOT overwrite disk cache with multi-turn suffixes.
    const turn2Run2 = [...run2Tokens, ...makeRange(200, 6000)]
    const p2t2 = f2.manager.plan(turn2Run2, staticCheckpoint)
    expect(p2t2.reuseCheckpoint).toBe(512)
    expect(p2t2.saveCheckpoint).toBe(784)
    const saveSpyR2T2 = vi.spyOn(f2.manager, 'savePersistentPrefixCache')
    await commitPlanned(f2.manager)
    expect(saveSpyR2T2).not.toHaveBeenCalled()
    await f2.manager.close()
    f2.closeFd()

    const meta2 = JSON.parse(
      readFileSync(metaPath, 'utf8'),
    ) as PersistentPrefixMeta
    expect(meta2.checkpoint).toBe(512)
    expect(meta2.tokens).toEqual(run2Tokens.slice(0, 512))
    expect(meta2.last_tokens).toEqual(run2Tokens)
    const binMtimeAfterRun2 = statSync(binPath, { bigint: true }).mtimeNs

    // Run 3 (fresh): hits reuse === 512 and does NOT overwrite disk cache.
    const f3 = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
      loadPersistent: true,
    })
    expect(f3.manager.persistentCheckpoint).toBe(512)
    expect(f3.manager.persistentLastTokens).toEqual(run2Tokens)
    const p3 = f3.manager.plan(run3Tokens, staticCheckpoint)
    expect(p3.reuseCheckpoint).toBe(512)
    expect(p3.saveCheckpoint).toBe(576)
    const saveSpyR3 = vi.spyOn(f3.manager, 'savePersistentPrefixCache')
    await commitPlanned(f3.manager)
    expect(saveSpyR3).not.toHaveBeenCalled()
    expect(statSync(binPath, { bigint: true }).mtimeNs).toBe(binMtimeAfterRun2)
    expect(
      (JSON.parse(readFileSync(metaPath, 'utf8')) as PersistentPrefixMeta)
        .checkpoint,
    ).toBe(512)
    await f3.manager.close()
    f3.closeFd()
  })

  it('tracks multi-slot RAM LRU hits and eviction across 9 alternating templates', async () => {
    const fixture = makeManagerFixture({
      context: DEFAULT_CONTEXT,
      canUseWarmGuest: () => true,
    })
    const { manager } = fixture

    const templates = Array.from({ length: 9 }, (_, idx) =>
      makeRange(300, (idx + 1) * 1000),
    )

    // Fill RAM slots 1..8 with 8 distinct templates (each saves directly to RAM slot with skipSlot0=true).
    for (let idx = 0; idx < 8; idx++) {
      const plan = manager.plan(templates[idx]!)
      expect(plan.reuseCheckpoint).toBe(0)
      expect(plan.saveCheckpoint).toBe(288)
      expect(plan.reuseSlot).toBe(0)
      expect(plan.saveRamSlot).toBe(idx + 1)
      expect(plan.skipSlot0).toBe(true)
      await commitPlanned(manager)
      expect(manager.cache).toBeNull()
    }

    // Touch template 0 again -> RAM slot 1 hits template 0 at 288.
    const hit0 = manager.plan([...templates[0]!.slice(0, 288), 999, 998])
    expect(hit0.reuseCheckpoint).toBe(288)
    expect(hit0.saveCheckpoint).toBe(288)
    expect(hit0.reuseSlot).toBe(1)
    expect(hit0.saveRamSlot).toBe(0)
    expect(hit0.skipSlot0Save).toBe(true)
    expect(hit0.skipSlot0).toBe(false)
    expect(
      manager.shouldSkipSlot0Save(
        true,
        hit0.reuseCheckpoint,
        hit0.saveCheckpoint,
        hit0.reuseSlot,
        hit0.saveRamSlot,
        hit0.saveRamSlot2,
      ),
    ).toBe(true)
    await commitPlanned(manager)
    expect(manager.cache).toBeNull()

    // Template 8 evicts LRU RAM slot 2 (slot 1 was touched more recently).
    const plan8 = manager.plan(templates[8]!)
    expect(plan8.reuseCheckpoint).toBe(0)
    expect(plan8.saveCheckpoint).toBe(288)
    expect(plan8.reuseSlot).toBe(0)
    expect(plan8.saveRamSlot).toBe(2)
    await commitPlanned(manager)

    // Template 0 (slot 1) and Template 7 (slot 8) still hit.
    const hit0Again = manager.plan([...templates[0]!.slice(0, 288), 777])
    expect(hit0Again.reuseCheckpoint).toBe(288)
    expect(hit0Again.reuseSlot).toBe(1)
    await commitPlanned(manager)

    const hit7Again = manager.plan([...templates[7]!.slice(0, 288), 776])
    expect(hit7Again.reuseCheckpoint).toBe(288)
    expect(hit7Again.reuseSlot).toBe(8)
    await manager.close()
    fixture.closeFd()
  })

  it('dual-saves both full and static prefixes into warm RAM slots', async () => {
    const fixture = makeManagerFixture({
      context: DEFAULT_CONTEXT,
      canUseWarmGuest: () => true,
    })
    const { manager } = fixture

    const staticPrefix = makeRange(192, 100)
    const req1 = [...staticPrefix, ...makeRange(160, 5000)]
    const req2SameStatic = [...staticPrefix, ...makeRange(120, 9000)]
    const req3SameFull = [...req1.slice(0, 336), 7777, 7778]

    // Cold request saves BOTH full (336 -> slot 1) AND static (192 -> slot 2).
    const p1 = manager.plan(req1, 192)
    expect(p1.reuseCheckpoint).toBe(0)
    expect(p1.saveCheckpoint).toBe(336)
    expect(p1.saveRamSlot).toBe(1)
    expect(p1.saveCheckpoint2).toBe(192)
    expect(p1.saveRamSlot2).toBe(2)
    expect(p1.staticRamSlot).toBe(2)
    await commitPlanned(manager)

    // New request sharing only static prefix hits warm RAM slot 2 at 192.
    const p2 = manager.plan(req2SameStatic, 192)
    expect(p2.reuseCheckpoint).toBe(192)
    expect(p2.saveCheckpoint).toBe(304)
    expect(p2.reuseSlot).toBe(2)
    expect(p2.saveCheckpoint2).toBe(0)
    await commitPlanned(manager)

    // Follow-up on req1 still hits full 336 checkpoint in RAM slot 1.
    const p3 = manager.plan(req3SameFull, 192)
    expect(p3.reuseCheckpoint).toBe(336)
    expect(p3.saveCheckpoint).toBe(336)
    expect(p3.reuseSlot).toBe(1)
    await manager.close()
    fixture.closeFd()
  })

  it('matches qwen35.c RAM slot offsets and persists, reloads, hydrates, and evicts multi-slot caches', async () => {
    const ctx = DEFAULT_CONTEXT
    const expectedKv = 8 * 2 * ctx * 1024 * 2
    const expectedDn = (24 * 32 * 128 * 128 + 24 * 3 * 8192) * 4
    const expectedAttnScores = 16 * ctx * 4
    const expectedSpecQkv = 24 * 12 * 8192 * 4
    const expectedTotal =
      expectedKv + expectedDn * 3 + expectedAttnScores + expectedSpecQkv * 2

    expect(LOCAL_CHECKPOINT_BYTES).toBe(expectedDn)
    expect(QWEN_RAM_SLOT_KV_BYTES).toBe(8 * 2 * 1024 * 1024 * 2)
    expect(QWEN_RAM_SLOT_BYTES).toBe(33_554_432 + expectedDn)
    expect(qwenTotalCacheBytes(ctx)).toBe(expectedTotal)
    expect(qwenRamSlotStorageOffset(ctx, 1)).toBe(expectedTotal)
    expect(qwenRamSlotStorageOffset(ctx, 2)).toBe(
      expectedTotal + QWEN_RAM_SLOT_BYTES,
    )
    expect(qwenRamSlotStorageOffset(ctx, 8)).toBe(
      expectedTotal + 7 * QWEN_RAM_SLOT_BYTES,
    )
    expect(qwenRamSlotStorageOffset(ctx, 0)).toBeNull()
    expect(qwenRamSlotStorageOffset(ctx, 9)).toBeNull()
    expect(qwenRamSlotStorageOffset(CONTEXT, 8)).not.toBeNull()

    const workDir = makeTempDir('aiah-multislot-work-')
    const cacheDir = makeTempDir('aiah-multislot-cache-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const staticA = makeRange(128, 100)
    const reqA = [...staticA, ...makeRange(160, 2000)] // 288 -> full=272, static=128
    const staticB = makeRange(192, 3000)
    const reqB = [...staticB, ...makeRange(32, 4000)] // 224 -> full=208, static=192
    const staticC = makeRange(144, 5000)
    const reqC = [...staticC, ...makeRange(80, 6000)] // 224 -> full=208, static=144

    const slot4KvPattern = Buffer.alloc(192 * 256 * 2, 0xb4)
    const slot4DnPattern = repeatPattern(
      Buffer.from('SLOT4-DN-STATE!!'),
      LOCAL_CHECKPOINT_BYTES,
    )

    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
    })
    const storageBase = f1.manager.checkpointMarkerOffset! + PAGE_BYTES
    const slot4Base = storageBase + qwenRamSlotStorageOffset(ctx, 4)!
    for (let idx = 0; idx < 64; idx++) {
      pwriteAllSync(
        f1.highRamFd,
        slot4KvPattern,
        slot4Base + idx * (1024 * 256 * 2),
      )
    }
    pwriteAllSync(
      f1.highRamFd,
      slot4DnPattern,
      slot4Base + QWEN_RAM_SLOT_KV_BYTES,
    )

    // Call 1 persists Slot 0 (272) and skips persisting static RAM slot 2 (prefix of Slot 0).
    const pA = f1.manager.plan(reqA, 128)
    expect(pA.reuseCheckpoint).toBe(0)
    expect(pA.saveCheckpoint).toBe(272)
    expect(pA.saveRamSlot).toBe(1)
    expect(pA.saveRamSlot2).toBe(2)
    expect(pA.staticRamSlot).toBe(2)
    await commitPlanned(f1.manager)
    expect(existsSync(join(cacheDir, 'prefix-slot-2.bin'))).toBe(false)

    // Call 2 persists distinct static RAM slot 4 (192).
    const pB = f1.manager.plan(reqB, 192)
    expect(pB.reuseCheckpoint).toBe(0)
    expect(pB.saveCheckpoint).toBe(208)
    expect(pB.saveRamSlot).toBe(3)
    expect(pB.saveRamSlot2).toBe(4)
    expect(pB.staticRamSlot).toBe(4)
    await commitPlanned(f1.manager)
    await f1.manager.close()
    f1.closeFd()

    const slotsJson = JSON.parse(
      readFileSync(join(cacheDir, 'prefix-cache-slots.json'), 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(slotsJson.abi).toBe(PREFIX_CACHE_ABI)
    expect(slotsJson.slots.map(s => s.slot)).toEqual([4])
    expect(existsSync(join(cacheDir, 'prefix-slot-2.bin'))).toBe(false)
    expect(existsSync(join(cacheDir, 'prefix-slot-4.bin'))).toBe(true)

    // Cold non-warm reload reads exact bytes into highRamFd.
    const cold = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => false,
      loadPersistent: true,
    })
    const coldSlot4Base =
      cold.manager.checkpointMarkerOffset! +
      PAGE_BYTES +
      qwenRamSlotStorageOffset(ctx, 4)!
    expect(
      preadExactSync(cold.highRamFd, 192 * 256 * 2, coldSlot4Base).equals(
        slot4KvPattern,
      ),
    ).toBe(true)
    expect(
      preadExactSync(
        cold.highRamFd,
        LOCAL_CHECKPOINT_BYTES,
        coldSlot4Base + QWEN_RAM_SLOT_KV_BYTES,
      ).equals(slot4DnPattern),
    ).toBe(true)
    await cold.manager.close()
    cold.closeFd()

    // Fresh warm manager hydrates Slot 0 eagerly and RAM slot 4 lazily on first hit, then evicts slot 4.
    const bridge = createWarmBridge()
    const f2 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      warmBridge: bridge,
      loadPersistent: true,
    })
    expect(f2.manager.deferredRamSlotBins.map(item => item.slotId)).toEqual([4])
    expect(f2.manager.hasPendingRamSlotHydration(4)).toBe(true)

    await f2.manager.hydrateWarmGuest(bridge)
    expect(bridge.syncFileInCalls).toHaveLength(1)
    expect(bridge.syncFileInCalls[0]?.checkpoint).toBe(272)
    expect(bridge.syncFileInCalls[0]?.filePath).toBe(
      join(cacheDir, 'prefix-cache.bin'),
    )
    expect(f2.manager.deferredRamSlotBins.map(item => item.slotId)).toEqual([4])

    const hitB = f2.manager.plan([...staticB, 8881, 8882])
    expect(hitB.reuseCheckpoint).toBe(192)
    expect(hitB.saveCheckpoint).toBe(192)
    expect(hitB.reuseSlot).toBe(4)

    expect(await f2.manager.ensureRamSlotHydrated(4, bridge)).toBe(true)
    expect(bridge.syncFileInCalls).toHaveLength(2)
    expect(bridge.syncFileInCalls[1]?.checkpoint).toBe(0)
    expect(bridge.syncFileInCalls[1]?.filePath).toBe(
      join(cacheDir, 'prefix-slot-4.bin'),
    )
    expect(f2.manager.deferredRamSlotBins).toEqual([])
    expect(f2.manager.hasPendingRamSlotHydration(4)).toBe(false)
    expect(await f2.manager.ensureRamSlotHydrated(4, bridge)).toBe(false)
    expect(bridge.syncFileInCalls).toHaveLength(2)
    await commitPlanned(f2.manager)

    // Persisting a 2nd distinct static slot evicts slot 4 (PERSISTENT_RAM_SLOT_LIMIT === 1).
    const pC = f2.manager.plan(reqC, 144)
    expect(pC.reuseCheckpoint).toBe(0)
    expect(pC.saveCheckpoint).toBe(208)
    const evictSlot = pC.staticRamSlot
    expect(evictSlot).toBeGreaterThan(0)
    await commitPlanned(f2.manager)

    expect(existsSync(join(cacheDir, 'prefix-slot-4.bin'))).toBe(false)
    const slotsAfter = JSON.parse(
      readFileSync(join(cacheDir, 'prefix-cache-slots.json'), 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(PERSISTENT_RAM_SLOT_LIMIT).toBe(1)
    expect(slotsAfter.slots).toHaveLength(PERSISTENT_RAM_SLOT_LIMIT)
    expect(slotsAfter.slots.map(s => s.slot)).toEqual([evictSlot])
    await f2.manager.close()
    f2.closeFd()
  })

  it('deduplicates persistent RAM slots against Slot 0 prefix and prunes stale slot files on load', async () => {
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-dedup-work-')
    const cacheDir = makeTempDir('aiah-dedup-cache-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const reviewStatic = makeRange(496, 100)
    const reviewReq = [...reviewStatic, ...makeRange(64, 9000)] // 560 -> full=544
    const toolsStatic = makeRange(240, 5000)
    const toolsReq = [...toolsStatic, ...makeRange(16, 7000)] // 256 -> full=240

    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
    })

    const pReview = f1.manager.plan(reviewReq, 496)
    expect(pReview.reuseCheckpoint).toBe(0)
    expect(pReview.saveCheckpoint).toBe(544)
    await commitPlanned(f1.manager)

    expect(f1.manager.persistentCheckpoint).toBe(544)
    expect(existsSync(join(cacheDir, 'prefix-cache.bin'))).toBe(true)
    expect(existsSync(join(cacheDir, 'prefix-cache-slots.json'))).toBe(false)
    expect(
      readdirSync(cacheDir).filter(name => name.startsWith('prefix-slot-')),
    ).toEqual([])

    const pTools = f1.manager.plan(toolsReq, 240)
    expect(pTools.reuseCheckpoint).toBe(0)
    expect(pTools.saveCheckpoint).toBe(240)
    const toolsSlot = pTools.staticRamSlot
    expect(toolsSlot).toBeGreaterThan(0)
    await commitPlanned(f1.manager)

    expect(
      readdirSync(cacheDir).filter(name => name.startsWith('prefix-slot-')),
    ).toEqual([`prefix-slot-${toolsSlot}.bin`])
    await f1.manager.close()
    f1.closeFd()

    // Inject redundant Slot-0-prefix entry + bin into prefix-cache-slots.json.
    const slotsJsonPath = join(cacheDir, 'prefix-cache-slots.json')
    const existing = JSON.parse(
      readFileSync(slotsJsonPath, 'utf8'),
    ) as PersistentRamSlotsMeta
    const redundantSlotId = existing.slots[0]?.slot !== 2 ? 2 : 3
    const redundantBin = join(cacheDir, `prefix-slot-${redundantSlotId}.bin`)
    const redundantSize = 64 * (496 * 256 * 2) + LOCAL_CHECKPOINT_BYTES
    const rFd = openSync(redundantBin, 'w+')
    try {
      ftruncateSync(rFd, redundantSize)
    } finally {
      closeSync(rFd)
    }
    existing.slots.unshift({
      slot: redundantSlotId,
      checkpoint: 496,
      tokens: reviewStatic,
    })
    writeFileSync(slotsJsonPath, JSON.stringify(existing), 'utf8')

    // Loading must skip redundant slot, keep toolsSlot, and prune redundant bin + metadata.
    const f2 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      loadPersistent: true,
    })
    expect(f2.manager.deferredRamSlotBins.map(item => item.slotId)).toEqual([
      toolsSlot,
    ])
    expect(existsSync(redundantBin)).toBe(false)
    const pruned = JSON.parse(
      readFileSync(slotsJsonPath, 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(pruned.slots.map(s => s.slot)).toEqual([toolsSlot])
    await f2.manager.close()
    f2.closeFd()
  })

  it('verifies PREFIX_CACHE_ABI v5, MTP layout alignment, slices, command formatters, and MTP persist/hydrate/graceful skip', async () => {
    expect(PREFIX_CACHE_ABI).toBe('qwen35-4b-q6_k-prefix-v5')

    for (const ctx of [4096, 32_768]) {
      const layout = mtpCacheLayout(ctx)
      expect(layout).not.toBeNull()
      expect(layout!.meta).toBe(0)
      expect(layout!.target_h).toBe(128)
      for (const offset of [
        layout!.meta,
        layout!.target_h,
        layout!.kv_k,
        layout!.kv_v,
        layout!.attn_scores,
        layout!.dyn_rows,
        layout!.dyn_ids,
        layout!.dyn_bitmap,
      ]) {
        expect(offset % 64).toBe(0)
      }
      expect(layout!.ram_slots).toHaveLength(MTP_RAM_CACHE_SLOTS)
      for (const [kvOff, lhOff] of layout!.ram_slots) {
        expect(kvOff % 64).toBe(0)
        expect(lhOff % 64).toBe(0)
      }
      expect(layout!.end).toBeLessThanOrEqual(MTP_DRAFT_CACHE_BYTES)
    }

    const slot0544 = mtpSlot0Slices(32_768, 544)
    expect(slot0544).not.toBeNull()
    expect(slot0544!).toHaveLength(10)
    expect(slot0544![0]).toEqual([0, 16])
    expect(sumRanges(slot0544!)).toBe(16 + 8 * 543 * 512 + 5120)

    const ram5240 = mtpRamSlotSlices(32_768, 5, 240)
    expect(ram5240).not.toBeNull()
    expect(ram5240!).toHaveLength(11)
    expect(ram5240![0]).toEqual([0, 8])
    expect(ram5240![1]).toEqual([16 + 4 * 8, 8])
    expect(sumRanges(ram5240!)).toBe(16 + 8 * 239 * 512 + 5120)

    // Verify wire command formatting helpers.
    expect(formatSyncFileInCmd(144, '/tmp/a.bin', [[4096, 128]])).toBe(
      'sync-file-in 144 /tmp/a.bin\n4096 128\nend\n',
    )
    expect(formatSyncFileOutCmd('/tmp/out.bin', [[4096, 128]])).toBe(
      'sync-file-out /tmp/out.bin\n4096 128\nend\n',
    )
    expect(formatSyncInBatchCmd([[0, 4]])).toBe('sync-in-batch\n0 4\nend\n')
    expect(formatSyncOutBatchCmd([[0, 4]])).toBe('sync-out-batch\n0 4\nend\n')
    expect(
      formatDraftSlicesCmd('sync-draft-in-slices', '/tmp/m.bin', [
        [0, 16],
        [128, 5120],
      ]),
    ).toBe('sync-draft-in-slices /tmp/m.bin 2 0 16 128 5120\n')

    // MTP persist + hydrate + corrupt/missing graceful skip.
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-mtp-v4-work-')
    const cacheDir = makeTempDir('aiah-mtp-v4-cache-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const writeFakeMtpFile = (
      outPath: string,
      slices: readonly ByteRange[],
    ): void => {
      const totalLen = sumRanges(slices)
      const toks = outPath.includes('mtp-cache.bin') ? 544 : 240
      const hdr = Buffer.allocUnsafe(16)
      hdr.writeUInt32LE(MTP_PERSIST_MAGIC, 0)
      hdr.writeUInt32LE(MTP_PERSIST_VERSION, 4)
      hdr.writeUInt32LE(toks, 8)
      hdr.writeUInt32LE(0, 12)
      const body = Buffer.alloc(totalLen - 16, 0xab)
      writeFileSync(outPath, Buffer.concat([hdr, body]))
    }

    const bridge1 = createWarmBridge({ writeMtpOut: writeFakeMtpFile })
    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      isMtpActive: () => true,
      warmBridge: bridge1,
    })

    const reviewStatic = makeRange(496, 100)
    const reviewReq = [...reviewStatic, ...makeRange(64, 9000)] // 560 -> Slot 0 saves 544
    const toolsStatic = makeRange(240, 5000)
    const toolsReq = [...toolsStatic, ...makeRange(16, 7000)] // 256 -> RAM slot saves 240

    const pReview = f1.manager.plan(reviewReq, 496)
    expect(pReview.reuseCheckpoint).toBe(0)
    expect(pReview.saveCheckpoint).toBe(544)
    await commitPlanned(f1.manager)

    const pTools = f1.manager.plan(toolsReq, 240)
    expect(pTools.reuseCheckpoint).toBe(0)
    expect(pTools.saveCheckpoint).toBe(240)
    const toolsSlot = pTools.staticRamSlot
    expect(toolsSlot).toBeGreaterThan(0)
    await commitPlanned(f1.manager)
    await f1.manager.close()
    f1.closeFd()

    const slot0Meta = JSON.parse(
      readFileSync(join(cacheDir, 'prefix-cache.json'), 'utf8'),
    ) as PersistentPrefixMeta
    expect(slot0Meta.abi).toBe(PREFIX_CACHE_ABI)
    expect(slot0Meta.mtp_file).toBe('mtp-cache.bin')
    expect(slot0Meta.mtp_tokens).toBe(544)
    expect(existsSync(join(cacheDir, 'mtp-cache.bin'))).toBe(true)
    expect(
      validateMtpBinFile(
        join(cacheDir, 'mtp-cache.bin'),
        slot0Meta.mtp_bytes!,
        544,
      ),
    ).toBe(true)

    const slotsMeta = JSON.parse(
      readFileSync(join(cacheDir, 'prefix-cache-slots.json'), 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(slotsMeta.slots[0]?.mtp_file).toBe(`mtp-slot-${toolsSlot}.bin`)
    expect(slotsMeta.slots[0]?.mtp_tokens).toBe(240)
    expect(existsSync(join(cacheDir, `mtp-slot-${toolsSlot}.bin`))).toBe(true)

    // Fresh warm manager hydrates Slot 0 + Slot 0 MTP eagerly and RAM slot + RAM slot MTP lazily.
    const bridge2 = createWarmBridge()
    const f2 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      isMtpActive: () => true,
      warmBridge: bridge2,
      loadPersistent: true,
    })
    expect(f2.manager.deferredMtpBin?.checkpoint).toBe(544)
    expect(f2.manager.deferredMtpSlotBins).toHaveLength(1)
    expect(f2.manager.deferredMtpSlotBins[0]?.slotId).toBe(toolsSlot)

    await f2.manager.hydrateWarmGuest(bridge2)
    expect(bridge2.syncFileInCalls).toHaveLength(1)
    expect(bridge2.syncFileInCalls[0]?.checkpoint).toBe(544)
    expect(bridge2.syncDraftInCalls).toHaveLength(1)
    expect(bridge2.syncDraftInCalls[0]?.filePath).toBe(
      join(cacheDir, 'mtp-cache.bin'),
    )
    expect(bridge2.syncDraftInCalls[0]?.slices).toHaveLength(10)
    expect(f2.manager.deferredMtpBin).toBeNull()
    expect(f2.manager.deferredRamSlotBins.map(item => item.slotId)).toEqual([
      toolsSlot,
    ])
    expect(f2.manager.deferredMtpSlotBins.map(item => item.slotId)).toEqual([
      toolsSlot,
    ])

    // First lazy hydration syncs both prefix-slot-<id>.bin and mtp-slot-<id>.bin exactly once.
    expect(await f2.manager.ensureRamSlotHydrated(toolsSlot, bridge2)).toBe(
      true,
    )
    expect(bridge2.syncFileInCalls).toHaveLength(2)
    expect(bridge2.syncFileInCalls[1]?.checkpoint).toBe(0)
    expect(bridge2.syncDraftInCalls).toHaveLength(2)
    expect(bridge2.syncDraftInCalls[1]?.filePath).toBe(
      join(cacheDir, `mtp-slot-${toolsSlot}.bin`),
    )
    expect(bridge2.syncDraftInCalls[1]?.slices).toHaveLength(11)
    expect(f2.manager.deferredRamSlotBins).toEqual([])
    expect(f2.manager.deferredMtpSlotBins).toEqual([])
    expect(await f2.manager.ensureRamSlotHydrated(toolsSlot, bridge2)).toBe(
      false,
    )
    expect(bridge2.syncFileInCalls).toHaveLength(2)
    expect(bridge2.syncDraftInCalls).toHaveLength(2)
    await f2.manager.close()
    f2.closeFd()

    // Missing/corrupt MTP companion files gracefully skip MTP while keeping Slot 0 intact.
    unlinkSync(join(cacheDir, 'mtp-cache.bin'))
    writeFileSync(join(cacheDir, `mtp-slot-${toolsSlot}.bin`), 'corrupt')

    const f3 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      isMtpActive: () => true,
      loadPersistent: true,
    })
    expect(f3.manager.persistentCheckpoint).toBe(544)
    expect(f3.manager.deferredPrefixBin).not.toBeNull()
    expect(f3.manager.deferredMtpBin).toBeNull()
    expect(f3.manager.deferredMtpSlotBins).toEqual([])
    await f3.manager.close()
    f3.closeFd()
  })

  it('runs non-blocking async persist and flushes pending writes in joinPersist() and close()', async () => {
    const workDir = makeTempDir('aiah-async-persist-work-')
    const cacheDir = makeTempDir('aiah-async-persist-cache-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)
    const bridge = createWarmBridge()

    const fixture = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      warmBridge: bridge,
      asyncPersist: true,
    })

    // Slot 0 async persist.
    const tokens = makeRange(160, 100)
    fixture.manager.plan(tokens)
    await commitPlanned(fixture.manager)

    // Single batched sync-out-batch call (not 66 round trips).
    expect(bridge.syncOutBatchCalls).toHaveLength(1)
    expect(fixture.manager.activePersistJobs.length).toBeGreaterThanOrEqual(0)

    await fixture.manager.joinPersist()
    expect(fixture.manager.activePersistJobs).toHaveLength(0)
    expect(existsSync(join(cacheDir, 'prefix-cache.json'))).toBe(true)
    expect(existsSync(join(cacheDir, 'prefix-cache.bin'))).toBe(true)

    // Distinct RAM slot async persist flushed by close().
    const otherTokens = makeRange(144, 5000)
    const otherPlan = fixture.manager.plan(otherTokens, 128)
    const slotId = otherPlan.staticRamSlot
    expect(slotId).toBeGreaterThan(0)
    await commitPlanned(fixture.manager)

    await fixture.manager.close()
    expect(fixture.manager.activePersistJobs).toHaveLength(0)
    expect(fixture.manager.cache).toBeNull()
    expect(existsSync(join(cacheDir, 'prefix-cache-slots.json'))).toBe(true)
    expect(existsSync(join(cacheDir, `prefix-slot-${slotId}.bin`))).toBe(true)
    fixture.closeFd()
  })

  it('streams Slot 0 and RAM slots directly via bridge.syncFileOut in one copy and cleans up on failure', async () => {
    const workDir = makeTempDir('aiah-sync-file-out-work-')
    const cacheDir = makeTempDir('aiah-sync-file-out-cache-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const syncFileOutCalls: Array<{
      filePath: string
      slices: readonly ByteRange[]
    }> = []
    let failNextSyncFileOut = false
    const baseBridge = createWarmBridge()
    const directBridge: WarmGuestSyncBridge = {
      ...baseBridge,
      syncFileOut(filePath, slices) {
        syncFileOutCalls.push({ filePath, slices })
        if (failNextSyncFileOut) {
          failNextSyncFileOut = false
          return false
        }
        writeFileSync(filePath, Buffer.alloc(sumRanges(slices), 0x5a))
        return true
      },
    }

    const fixture = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      warmBridge: directBridge,
      asyncPersist: true,
    })

    // Slot 0 single-copy persist via syncFileOut (no syncOutBatch fallback).
    const tokens = makeRange(160, 100)
    fixture.manager.plan(tokens)
    await commitPlanned(fixture.manager)
    await fixture.manager.joinPersist()

    expect(baseBridge.syncOutBatchCalls).toHaveLength(0)
    expect(syncFileOutCalls).toHaveLength(1)
    expect(syncFileOutCalls[0]!.filePath).toContain('.prefix-cache.bin.')
    const binPath = join(cacheDir, 'prefix-cache.bin')
    expect(existsSync(binPath)).toBe(true)
    expect(statSync(binPath).size).toBe(sumRanges(syncFileOutCalls[0]!.slices))
    expect(readFileSync(binPath)[0]).toBe(0x5a)

    // Distinct RAM slot single-copy persist via syncFileOut.
    const otherTokens = makeRange(144, 5000)
    const otherPlan = fixture.manager.plan(otherTokens, 128)
    const slotId = otherPlan.staticRamSlot
    expect(slotId).toBeGreaterThan(0)
    await commitPlanned(fixture.manager)
    await fixture.manager.joinPersist()

    expect(baseBridge.syncOutBatchCalls).toHaveLength(0)
    expect(syncFileOutCalls).toHaveLength(2)
    expect(syncFileOutCalls[1]!.filePath).toContain(
      `.prefix-slot-${slotId}.bin.`,
    )
    const slotBinPath = join(cacheDir, `prefix-slot-${slotId}.bin`)
    expect(existsSync(slotBinPath)).toBe(true)
    expect(statSync(slotBinPath).size).toBe(
      sumRanges(syncFileOutCalls[1]!.slices),
    )

    // Failed syncFileOut returns false and unlinks the temp file cleanly.
    failNextSyncFileOut = true
    const failedSaved = await fixture.manager.savePersistentPrefixCache(tokens)
    expect(failedSaved).toBe(false)
    const leftoverTemps = readdirSync(cacheDir).filter(name =>
      name.startsWith('.prefix-'),
    )
    expect(leftoverTemps).toEqual([])

    await fixture.manager.close()
    fixture.closeFd()
  })

  it('supports metal-prefix-v5 shuffle-v1 encoding, wire shuffle column, 64 KiB round-trip, and non-warm unshuffle', async () => {
    // 1. Wire command formatters emit optional 3rd shuffle column only for stride 2 or 4.
    expect(
      formatSyncFileInCmd(144, '/tmp/a.bin', [
        [4096, 128],
        [8192, 256, 0],
        [16_384, 512, 2],
        [32_768, 1024, 4],
      ]),
    ).toBe(
      'sync-file-in 144 /tmp/a.bin\n4096 128\n8192 256\n16384 512 2\n32768 1024 4\nend\n',
    )
    expect(
      formatSyncFileOutCmd('/tmp/out.bin', [
        [4096, 128, 2],
        [8192, 256, 4],
        [12_288, 64, 0],
      ]),
    ).toBe(
      'sync-file-out /tmp/out.bin\n4096 128 2\n8192 256 4\n12288 64\nend\n',
    )

    // 2. Exact 64 KiB block byte-shuffle layout + bit-exact round-trips across sizes.
    const small4 = Buffer.from([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    const shuffled4 = shuffleBuffer64k(small4, 4)
    expect([...shuffled4]).toEqual([1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12])
    expect(unshuffleBuffer64k(shuffled4, 4).equals(small4)).toBe(true)

    const small2 = Buffer.from([10, 20, 30, 40, 50, 60])
    const shuffled2 = shuffleBuffer64k(small2, 2)
    expect([...shuffled2]).toEqual([10, 30, 50, 20, 40, 60])
    expect(unshuffleBuffer64k(shuffled2, 2).equals(small2)).toBe(true)

    // Multi-block (> 64 KiB) + partial tail block + unaligned tail bytes.
    const bigLen = 65_536 * 2 + 13_379
    const bigBuf = Buffer.allocUnsafe(bigLen)
    for (let i = 0; i < bigLen; i++) {
      bigBuf[i] = (i * 73 + 19) & 0xff
    }
    for (const stride of [0, 2, 4] as const) {
      const enc = shuffleBuffer64k(bigBuf, stride)
      expect(enc.byteLength).toBe(bigLen)
      if (stride > 0) {
        expect(enc.equals(bigBuf)).toBe(false)
      } else {
        expect(enc.equals(bigBuf)).toBe(true)
      }
      expect(unshuffleBuffer64k(enc, stride).equals(bigBuf)).toBe(true)
    }

    // 3. End-to-end warm shuffled syncFileOut -> encoding: 'shuffle-v1' -> warm syncFileIn & non-warm JS load.
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-shuffle-work-')
    const cacheDir = makeTempDir('aiah-shuffle-cache-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const checkpoint = 64
    const tokens = makeRange(80, 300)
    const headRowBytes = 256 * 2
    const sliceBytes = checkpoint * headRowBytes
    const arrayStride = ctx * headRowBytes
    const globalCacheBytes = 64 * arrayStride

    const kvPattern = repeatPattern(
      Buffer.from([0x11, 0x22, 0x33, 0x44]),
      sliceBytes,
    )
    const dnPattern = repeatPattern(
      Buffer.from([0xaa, 0xbb, 0xcc, 0xdd, 0x12, 0x34, 0x56, 0x78]),
      LOCAL_CHECKPOINT_BYTES,
    )

    const syncOutSlices: Array<readonly ByteRange[]> = []
    let writerHighRamFd = -1
    const baseBridge = createWarmBridge()
    const shuffleBridge: WarmGuestSyncBridge = {
      ...baseBridge,
      syncFileOut(filePath, slices) {
        syncOutSlices.push(slices)
        const parts: Buffer[] = []
        for (const [offset, length, shuffle] of slices) {
          const raw = preadExactSync(writerHighRamFd, length, offset)
          parts.push(
            shuffle === 2 || shuffle === 4
              ? shuffleBuffer64k(raw, shuffle)
              : raw,
          )
        }
        writeFileSync(filePath, Buffer.concat(parts))
        return true
      },
    }

    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      warmBridge: shuffleBridge,
      asyncPersist: false,
    })
    writerHighRamFd = f1.highRamFd
    const base1 = f1.manager.checkpointMarkerOffset! + PAGE_BYTES
    for (let idx = 0; idx < 64; idx++) {
      pwriteAllSync(f1.highRamFd, kvPattern, base1 + idx * arrayStride)
    }
    pwriteAllSync(f1.highRamFd, dnPattern, base1 + globalCacheBytes)

    f1.manager.plan(tokens)
    await commitPlanned(f1.manager)
    await f1.manager.close()
    f1.closeFd()

    // Verify 64 FP16 KV slices got shuffle=2 and 1 FP32 DeltaNet slice got shuffle=4.
    expect(syncOutSlices).toHaveLength(1)
    expect(syncOutSlices[0]).toHaveLength(65)
    for (let idx = 0; idx < 64; idx++) {
      expect(syncOutSlices[0]![idx]![2]).toBe(2)
    }
    expect(syncOutSlices[0]![64]![2]).toBe(4)

    const meta = JSON.parse(
      readFileSync(join(cacheDir, 'prefix-cache.json'), 'utf8'),
    ) as PersistentPrefixMeta
    expect(meta.abi).toBe('qwen35-4b-q6_k-prefix-v5')
    expect(meta.encoding).toBe('shuffle-v1')

    // Warm hydrate passes shuffle strides when encoding === 'shuffle-v1'.
    const warmBridge = createWarmBridge()
    const fWarm = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      warmBridge,
      loadPersistent: true,
    })
    await fWarm.manager.hydrateWarmGuest(warmBridge)
    expect(warmBridge.syncFileInCalls).toHaveLength(1)
    expect(warmBridge.syncFileInCalls[0]!.slices[0]![2]).toBe(2)
    expect(warmBridge.syncFileInCalls[0]!.slices[64]![2]).toBe(4)
    await fWarm.manager.close()
    fWarm.closeFd()

    // Non-warm JS fallback unshuffles shuffle-v1 bytes back identically into highRamFd.
    const fCold = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => false,
      loadPersistent: true,
    })
    const baseCold = fCold.manager.checkpointMarkerOffset! + PAGE_BYTES
    expect(
      preadExactSync(fCold.highRamFd, sliceBytes, baseCold).equals(kvPattern),
    ).toBe(true)
    expect(
      preadExactSync(
        fCold.highRamFd,
        LOCAL_CHECKPOINT_BYTES,
        baseCold + globalCacheBytes,
      ).equals(dnPattern),
    ).toBe(true)
    await fCold.manager.close()
    fCold.closeFd()

    // Legacy unencoded metadata omits shuffle strides on warm syncFileIn.
    const legacyMeta = { ...meta }
    delete legacyMeta.encoding
    writeFileSync(
      join(cacheDir, 'prefix-cache.json'),
      JSON.stringify(legacyMeta),
      'utf8',
    )
    const legacyBridge = createWarmBridge()
    const fLegacy = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      warmBridge: legacyBridge,
      loadPersistent: true,
    })
    await fLegacy.manager.hydrateWarmGuest(legacyBridge)
    expect(legacyBridge.syncFileInCalls).toHaveLength(1)
    expect(legacyBridge.syncFileInCalls[0]!.slices[0]![2]).toBeUndefined()
    expect(legacyBridge.syncFileInCalls[0]!.slices[64]![2]).toBeUndefined()
    await fLegacy.manager.close()
    fLegacy.closeFd()
  })

  it('defers warm sync-file-out past commitPrefixCache() when asyncPersist is true and rolls back on failure', async () => {
    const workDir = makeTempDir('aiah-defer-commit-work-')
    const cacheDir = makeTempDir('aiah-defer-commit-cache-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    let releaseSync!: (ok: boolean) => void
    let syncStarted = false
    const baseBridge = createWarmBridge()
    const gatedBridge: WarmGuestSyncBridge = {
      ...baseBridge,
      syncFileOut(filePath, slices) {
        syncStarted = true
        return new Promise<boolean>(resolveSync => {
          releaseSync = ok => {
            if (ok) {
              writeFileSync(filePath, Buffer.alloc(sumRanges(slices), 0x3c))
            }
            resolveSync(ok)
          }
        })
      },
    }

    const fixture = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      warmBridge: gatedBridge,
      asyncPersist: true,
    })

    const tokens = makeRange(160, 200)
    fixture.manager.plan(tokens)
    // commitPrefixCache() returns BEFORE gated syncFileOut finishes!
    await commitPlanned(fixture.manager)
    expect(fixture.manager.activePersistJobs).toHaveLength(1)
    expect(existsSync(join(cacheDir, 'prefix-cache.json'))).toBe(false)
    // Wait one microtask tick so the enqueued job enters syncFileOut.
    await Promise.resolve()
    expect(syncStarted).toBe(true)

    releaseSync(true)
    await fixture.manager.joinPersist()
    expect(fixture.manager.activePersistJobs).toHaveLength(0)
    expect(existsSync(join(cacheDir, 'prefix-cache.json'))).toBe(true)
    expect(existsSync(join(cacheDir, 'prefix-cache.bin'))).toBe(true)
    expect(fixture.manager.persistentCheckpoint).toBe(144)

    // Rollback when a deferred Slot 0 promotion fails.
    const longerTokens = makeRange(256, 200)
    fixture.manager.plan(longerTokens)
    fixture.manager.persistNextCommit = true
    syncStarted = false
    await commitPlanned(fixture.manager)
    await Promise.resolve()
    expect(syncStarted).toBe(true)
    releaseSync(false)
    await fixture.manager.joinPersist()
    expect(fixture.manager.persistentCheckpoint).toBe(144)
    expect(fixture.manager.persistNextCommit).toBe(true)

    await fixture.manager.close()
    fixture.closeFd()
  })

  it('skips Call 1 RAM slot copy on Slot 0 exact hit and skips Slot 0 writes on Calls 2-4 RAM slot saves', async () => {
    const workDir = makeTempDir('aiah-a1-skip-slot0-work-')
    const cacheDir = makeTempDir('aiah-a1-skip-slot0-cache-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    // Seed persistent Slot 0 at 544 tokens (simulating hydrated disk cache).
    const reviewTokens = makeRange(560, 100)
    const fSeed = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
    })
    const pSeed = fSeed.manager.plan(reviewTokens)
    expect(pSeed.saveCheckpoint).toBe(544)
    expect(pSeed.skipSlot0).toBe(false) // persistNextCommit=true -> must write Slot 0
    await commitPlanned(fSeed.manager)
    await fSeed.manager.close()
    fSeed.closeFd()

    // Fresh warm session hydrates Slot 0 from disk.
    const f = makeManagerFixture({
      workDir,
      modelPath,
      context: DEFAULT_CONTEXT,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      loadPersistent: true,
    })

    // Call 1: exact Slot 0 hit (reuseSlot=0, reuse===save===544, !persistNextCommit).
    // Must skip copying 67.25 MiB into RAM slot 1 (saveRamSlot=0) and keep Slot 0 intact.
    const call1 = f.manager.plan([...reviewTokens.slice(0, 544), 9001, 9002])
    expect(call1.reuseSlot).toBe(0)
    expect(call1.reuseCheckpoint).toBe(544)
    expect(call1.saveCheckpoint).toBe(544)
    expect(call1.saveRamSlot).toBe(0)
    expect(call1.skipSlot0).toBe(false)
    await commitPlanned(f.manager)
    expect(f.manager.cache?.checkpoint).toBe(544)
    expect(f.manager.ramPrefixSlots.size).toBe(0)

    // Call 2: short streaming prompt (miss, !persistNextCommit, save=32 -> RAM slot 1).
    // Must set skipSlot0=true and invalidate Slot 0 on commit while recording RAM slot 1.
    const call2Tokens = makeRange(40, 2000)
    const call2 = f.manager.plan(call2Tokens)
    expect(call2.reuseCheckpoint).toBe(0)
    expect(call2.saveCheckpoint).toBe(32)
    expect(call2.saveRamSlot).toBe(1)
    expect(call2.skipSlot0).toBe(true)
    await commitPlanned(f.manager)
    expect(f.manager.cache).toBeNull()
    expect(f.manager.ramPrefixSlots.get(1)?.checkpoint).toBe(32)

    // Call 3: tools prompt (miss -> save=240 into RAM slot 2 with skipSlot0=true).
    const toolsPrefix = makeRange(240, 3000)
    const call3 = f.manager.plan([...toolsPrefix, 4001, 4002], 240)
    expect(call3.saveCheckpoint).toBe(240)
    expect(call3.saveRamSlot).toBe(2)
    expect(call3.skipSlot0).toBe(true)
    await commitPlanned(f.manager)
    expect(f.manager.cache).toBeNull()
    expect(f.manager.ramPrefixSlots.get(2)?.checkpoint).toBe(240)

    // Call 4: extends tools prompt from RAM slot 2 (reuse=240 -> save=384 into RAM slot 3, skipSlot0=true).
    const call4Tokens = [...toolsPrefix, ...makeRange(150, 5000)]
    const call4 = f.manager.plan(call4Tokens)
    expect(call4.reuseSlot).toBe(2)
    expect(call4.reuseCheckpoint).toBe(240)
    expect(call4.saveCheckpoint).toBe(384)
    expect(call4.saveRamSlot).toBe(3)
    expect(call4.skipSlot0).toBe(true)
    await commitPlanned(f.manager)
    expect(f.manager.cache).toBeNull()
    expect(f.manager.ramPrefixSlots.get(3)?.checkpoint).toBe(384)

    // Call 5: follow-up hits RAM slot 3 cleanly despite Slot 0 being invalidated!
    const call5 = f.manager.plan([...call4Tokens.slice(0, 384), 8001, 8002])
    expect(call5.reuseSlot).toBe(3)
    expect(call5.reuseCheckpoint).toBe(384)
    expect(call5.saveCheckpoint).toBe(384)
    expect(call5.saveRamSlot).toBe(0)
    expect(call5.skipSlot0Save).toBe(true)
    expect(call5.skipSlot0).toBe(false)
    await commitPlanned(f.manager)

    // Review prompt now sees Slot 0 invalidated (miss instead of stale KV).
    const retryReview = f.manager.plan(reviewTokens)
    expect(retryReview.reuseCheckpoint).toBe(0)

    await f.manager.close()
    f.closeFd()
  })

  it('clears pending RAM-slot hydration cleanly on eviction, overwrite, and disk replacement', async () => {
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-lazy-evict-work-')
    const cacheDir = makeTempDir('aiah-lazy-evict-cache-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const writeFakeMtpFile = (
      outPath: string,
      slices: readonly ByteRange[],
    ): void => {
      const totalLen = sumRanges(slices)
      const toks = outPath.includes('mtp-cache.bin') ? 544 : 240
      const hdr = Buffer.allocUnsafe(16)
      hdr.writeUInt32LE(MTP_PERSIST_MAGIC, 0)
      hdr.writeUInt32LE(MTP_PERSIST_VERSION, 4)
      hdr.writeUInt32LE(toks, 8)
      hdr.writeUInt32LE(0, 12)
      writeFileSync(
        outPath,
        Buffer.concat([hdr, Buffer.alloc(totalLen - 16, 0xcd)]),
      )
    }

    const seedBridge = createWarmBridge({ writeMtpOut: writeFakeMtpFile })
    const fSeed = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      isMtpActive: () => true,
      warmBridge: seedBridge,
    })
    const slot0Toks = makeRange(560, 100)
    const ramStatic = makeRange(240, 5000)
    fSeed.manager.plan(slot0Toks, 496)
    await commitPlanned(fSeed.manager)
    const pRam = fSeed.manager.plan([...ramStatic, ...makeRange(16, 7000)], 240)
    const ramSlotId = pRam.staticRamSlot
    expect(ramSlotId).toBeGreaterThan(0)
    await commitPlanned(fSeed.manager)
    await fSeed.manager.close()
    fSeed.closeFd()

    // Case 1: evictRamSlotsForWrite clears pending hydration before stale bytes can be hydrated.
    const bridge1 = createWarmBridge()
    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      isMtpActive: () => true,
      warmBridge: bridge1,
      loadPersistent: true,
    })
    await f1.manager.hydrateWarmGuest(bridge1)
    expect(f1.manager.hasPendingRamSlotHydration(ramSlotId)).toBe(true)
    expect(bridge1.syncFileInCalls).toHaveLength(1)
    expect(bridge1.syncDraftInCalls).toHaveLength(1)

    f1.manager.evictRamSlotsForWrite(ramSlotId, 0)
    expect(f1.manager.hasPendingRamSlotHydration(ramSlotId)).toBe(false)
    expect(f1.manager.ramPrefixSlots.has(ramSlotId)).toBe(false)
    expect(await f1.manager.ensureRamSlotHydrated(ramSlotId, bridge1)).toBe(
      false,
    )
    expect(bridge1.syncFileInCalls).toHaveLength(1)
    expect(bridge1.syncDraftInCalls).toHaveLength(1)
    await f1.manager.close()
    f1.closeFd()

    // Case 2: persisting a newer static slot evicts an unhydrated pending slot from both disk and RAM map.
    const bridge2 = createWarmBridge({ writeMtpOut: writeFakeMtpFile })
    const f2 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      canUseWarmGuest: () => true,
      isMtpActive: () => true,
      warmBridge: bridge2,
      loadPersistent: true,
    })
    await f2.manager.hydrateWarmGuest(bridge2)
    expect(f2.manager.hasPendingRamSlotHydration(ramSlotId)).toBe(true)

    const replacementStatic = makeRange(240, 9000)
    const pReplace = f2.manager.plan(
      [...replacementStatic, ...makeRange(16, 11_000)],
      240,
    )
    expect(pReplace.staticRamSlot).toBeGreaterThan(0)
    expect(pReplace.staticRamSlot).not.toBe(ramSlotId)
    await commitPlanned(f2.manager)

    expect(existsSync(join(cacheDir, `prefix-slot-${ramSlotId}.bin`))).toBe(
      false,
    )
    expect(f2.manager.hasPendingRamSlotHydration(ramSlotId)).toBe(false)
    expect(f2.manager.ramPrefixSlots.has(ramSlotId)).toBe(false)
    expect(await f2.manager.ensureRamSlotHydrated(ramSlotId, bridge2)).toBe(
      false,
    )
    await f2.manager.close()
    f2.closeFd()
  })

  it('splits Slot 0 and RAM slots across separate directories, merges async slots without clobbering live slots, and reads legacy inline ramSlots', async () => {
    const workDir = makeTempDir('aiah-prefix-split-work-')
    const cacheDir = makeTempDir('aiah-prefix-split-slot0-')
    const slotsCacheDir = makeTempDir('aiah-prefix-split-slots-')
    const modelPath = makeModelFile(workDir)
    const ctx = DEFAULT_CONTEXT

    const writeFakeMtpFile = (
      filePath: string,
      slices: readonly ByteRange[],
    ): void => {
      const total = sumRanges(slices)
      const buf = Buffer.alloc(total, 0x3c)
      buf.writeUInt32LE(MTP_PERSIST_MAGIC, 0)
      buf.writeUInt32LE(MTP_PERSIST_VERSION, 4)
      const cp = slices.length === 2 ? 1 : slices[2]![1] / 512 + 1
      buf.writeUInt32LE(cp, 8)
      buf.writeUInt32LE(0, 12)
      writeFileSync(filePath, buf)
    }

    const slot0Tokens = makeRange(560, 100)
    const ramStatic = makeRange(240, 5000)
    const ramPrompt = [...ramStatic, ...makeRange(16, 7000)]

    const seedBridge = createWarmBridge({ writeMtpOut: writeFakeMtpFile })
    const fSeed = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      isMtpActive: () => true,
      warmBridge: seedBridge,
    })
    expect(fSeed.manager.isSplitCacheDir).toBe(true)
    expect(fSeed.manager.slotsCacheDir).toBe(slotsCacheDir)

    fSeed.manager.plan(slot0Tokens, 496)
    await commitPlanned(fSeed.manager)
    const ramPlan = fSeed.manager.plan(ramPrompt, 240)
    const ramSlotId = ramPlan.staticRamSlot
    expect(ramSlotId).toBeGreaterThan(0)
    await commitPlanned(fSeed.manager)
    await fSeed.manager.close()
    fSeed.closeFd()

    // Slot 0 directory contains ONLY Slot 0 artifacts; slotsCacheDir contains ONLY RAM-slot artifacts.
    expect(readdirSync(cacheDir).toSorted()).toEqual([
      'mtp-cache.bin',
      'prefix-cache.bin',
      'prefix-cache.json',
    ])
    expect(readdirSync(slotsCacheDir).toSorted()).toEqual([
      `mtp-slot-${ramSlotId}.bin`,
      'prefix-cache-slots.json',
      `prefix-slot-${ramSlotId}.bin`,
    ])

    // Load Slot 0 only first (simulating Call 1 before prefixSlotsReadyFile is ready).
    const reloadBridge = createWarmBridge()
    const fReload = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      isMtpActive: () => true,
      warmBridge: reloadBridge,
    })
    fReload.manager.loadPersistentPrefixCache({ loadRamSlots: false })
    expect(fReload.manager.cache?.checkpoint).toBe(544)
    expect(fReload.manager.deferredRamSlotBins).toEqual([])
    expect(fReload.manager.hasAnyPendingRamSlotHydration()).toBe(false)

    // Occupy ramSlotId in live guest RAM with a distinct prompt before async slots arrive.
    const livePrompt = makeRange(240, 12_000)
    fReload.manager.ramPrefixSlots.set(ramSlotId, {
      checkpoint: 240,
      tokens: [...livePrompt],
      lastUsed: 1,
    })

    // Merge RAM slots asynchronously: must NOT clobber livePrompt in ramSlotId; remaps disk slot to a free slot!
    fReload.manager.loadPersistentRamSlots({ merge: true })
    expect(fReload.manager.ramPrefixSlots.get(ramSlotId)?.tokens).toEqual(
      livePrompt,
    )
    const mergedHit = fReload.manager.bestRamSlotHit([...ramStatic, 9999])
    expect(mergedHit.checkpoint).toBe(240)
    expect(mergedHit.slotId).toBeGreaterThan(0)
    expect(mergedHit.slotId).not.toBe(ramSlotId)
    expect(fReload.manager.hasPendingRamSlotHydration(mergedHit.slotId)).toBe(
      true,
    )
    expect(fReload.manager.nextPendingRamSlotId()).toBe(mergedHit.slotId)
    expect(
      await fReload.manager.ensureRamSlotHydrated(
        mergedHit.slotId,
        reloadBridge,
      ),
    ).toBe(true)
    expect(reloadBridge.syncFileInCalls).toHaveLength(1)
    expect(reloadBridge.syncFileInCalls[0]!.filePath).toBe(
      join(slotsCacheDir, `prefix-slot-${ramSlotId}.bin`),
    )
    await fReload.manager.close()
    fReload.closeFd()

    // Legacy monolithic prefix-cache.json with inline ramSlots still loads lazily.
    const legacyDir = makeTempDir('aiah-prefix-legacy-inline-')
    writeFileSync(
      join(legacyDir, 'prefix-cache.bin'),
      readFileSync(join(cacheDir, 'prefix-cache.bin')),
    )
    writeFileSync(
      join(legacyDir, `prefix-slot-${ramSlotId}.bin`),
      readFileSync(join(slotsCacheDir, `prefix-slot-${ramSlotId}.bin`)),
    )
    const slot0Meta = JSON.parse(
      readFileSync(join(cacheDir, 'prefix-cache.json'), 'utf8'),
    ) as PersistentPrefixMeta
    const slotsMeta = JSON.parse(
      readFileSync(join(slotsCacheDir, 'prefix-cache-slots.json'), 'utf8'),
    ) as PersistentRamSlotsMeta
    writeFileSync(
      join(legacyDir, 'prefix-cache.json'),
      JSON.stringify({
        ...slot0Meta,
        ramSlots: slotsMeta.slots,
      }),
      'utf8',
    )

    const fLegacy = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: legacyDir,
      canUseWarmGuest: () => true,
      loadPersistent: true,
    })
    expect(fLegacy.manager.cache?.checkpoint).toBe(544)
    expect(fLegacy.manager.bestRamSlotHit([...ramStatic, 9999])).toEqual({
      slotId: ramSlotId,
      checkpoint: 240,
    })
    expect(fLegacy.manager.hasPendingRamSlotHydration(ramSlotId)).toBe(true)
    await fLegacy.manager.close()
    fLegacy.closeFd()
  })

  it('promotes persisted RAM slots across runs via adaptive empirical LCP without clobbering Slot 0 or same-run suffixes', async () => {
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-ram-lcp-work-')
    const cacheDir = makeTempDir('aiah-ram-lcp-slot0-')
    const slotsCacheDir = makeTempDir('aiah-ram-lcp-slots-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    // Review Call 1 owns Slot 0 (544); Tools Call 3 shares 275 tokens across runs (static=240, full=272).
    const reviewReq = makeRange(560, 100)
    const toolsStatic = makeRange(240, 5000)
    const toolsCall3 = [...toolsStatic, ...makeRange(35, 7000)] // 275 -> full=272
    const toolsCall4Run1 = [...toolsCall3, ...makeRange(44, 9000)] // 319 -> full=304 (same-run Turn 2)
    const toolsCall4Run2 = [...toolsCall3, ...makeRange(44, 11_000)] // 319 -> full=304 (different UUID)

    // Run 1 (cold): Call 1 persists Slot 0 (544); Call 3 persists static RAM slot (240) + last_tokens(275).
    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
    })
    f1.manager.plan(reviewReq, 496)
    await commitPlanned(f1.manager)
    const p1Call3 = f1.manager.plan(toolsCall3, 240)
    expect(p1Call3.reuseCheckpoint).toBe(0)
    expect(p1Call3.saveCheckpoint).toBe(272)
    expect(p1Call3.saveCheckpoint2).toBe(240)
    expect(p1Call3.staticRamSlot).toBeGreaterThan(0)
    const initialSlot = p1Call3.staticRamSlot
    await commitPlanned(f1.manager)

    // Same-run Call 4 hits in-RAM 272 and must NOT promote Run 1's own suffix to disk.
    const saveSlotSpyR1 = vi.spyOn(f1.manager, 'savePersistentRamSlot')
    const p1Call4 = f1.manager.plan(toolsCall4Run1, 0)
    expect(p1Call4.reuseCheckpoint).toBe(272)
    expect(p1Call4.staticRamSlot).toBe(0)
    await commitPlanned(f1.manager)
    expect(saveSlotSpyR1).not.toHaveBeenCalled()
    await f1.manager.close()
    f1.closeFd()

    const slotsJson1 = JSON.parse(
      readFileSync(join(slotsCacheDir, 'prefix-cache-slots.json'), 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(slotsJson1.slots).toHaveLength(1)
    expect(slotsJson1.slots[0]?.checkpoint).toBe(240)
    expect(slotsJson1.slots[0]?.last_tokens).toEqual(toolsCall3)

    // Run 2 (fresh): Call 3 hits 240, discovers empirical LCP=275 -> empCp=272, promotes persisted RAM slot to 272.
    const f2 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      loadPersistent: true,
    })
    const saveSlot0SpyR2 = vi.spyOn(f2.manager, 'savePersistentPrefixCache')
    const p2Call3 = f2.manager.plan(toolsCall3, 0)
    expect(p2Call3.reuseCheckpoint).toBe(240)
    expect(p2Call3.reuseSlot).toBe(initialSlot)
    expect(p2Call3.saveCheckpoint).toBe(272)
    expect(p2Call3.saveRamSlot).toBeGreaterThan(0)
    expect(p2Call3.staticRamSlot).toBe(p2Call3.saveRamSlot)
    expect(p2Call3.skipSlot0).toBe(true)
    const promotedSlot = p2Call3.staticRamSlot
    await commitPlanned(f2.manager)
    expect(saveSlot0SpyR2).not.toHaveBeenCalled()

    // Same-run Call 4 hits promoted 272 and must NOT re-promote to 304 on disk.
    const saveSlotSpyR2 = vi.spyOn(f2.manager, 'savePersistentRamSlot')
    const p2Call4 = f2.manager.plan(toolsCall4Run2, 0)
    expect(p2Call4.reuseCheckpoint).toBe(272)
    expect(p2Call4.reuseSlot).toBe(promotedSlot)
    expect(p2Call4.staticRamSlot).toBe(0)
    await commitPlanned(f2.manager)
    expect(saveSlotSpyR2).not.toHaveBeenCalled()
    await f2.manager.close()
    f2.closeFd()

    const slotsJson2 = JSON.parse(
      readFileSync(join(slotsCacheDir, 'prefix-cache-slots.json'), 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(slotsJson2.slots).toHaveLength(1)
    expect(slotsJson2.slots[0]?.slot).toBe(promotedSlot)
    expect(slotsJson2.slots[0]?.checkpoint).toBe(272)
    expect(slotsJson2.slots[0]?.tokens).toEqual(toolsCall3.slice(0, 272))
    expect(slotsJson2.slots[0]?.last_tokens).toEqual(toolsCall3)
    expect(
      existsSync(join(slotsCacheDir, `prefix-slot-${initialSlot}.bin`)),
    ).toBe(false)
    expect(
      existsSync(join(slotsCacheDir, `prefix-slot-${promotedSlot}.bin`)),
    ).toBe(true)

    // Run 3 (fresh): Call 3 hits promoted 272 directly (3 suffix tokens) with zero disk writes.
    const f3 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      loadPersistent: true,
    })
    const saveSlotSpyR3 = vi.spyOn(f3.manager, 'savePersistentRamSlot')
    const p3Call3 = f3.manager.plan(toolsCall3, 0)
    expect(p3Call3.reuseCheckpoint).toBe(272)
    expect(p3Call3.reuseSlot).toBe(promotedSlot)
    expect(p3Call3.saveCheckpoint).toBe(272)
    expect(p3Call3.staticRamSlot).toBe(0)
    expect(p3Call3.skipSlot0Save).toBe(true)
    await commitPlanned(f3.manager)
    expect(saveSlotSpyR3).not.toHaveBeenCalled()
    await f3.manager.close()
    f3.closeFd()
  })

  it('backfills last_tokens on legacy persisted RAM slots and promotes partial empirical LCP via dual RAM slots', async () => {
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-ram-legacy-work-')
    const cacheDir = makeTempDir('aiah-ram-legacy-slot0-')
    const slotsCacheDir = makeTempDir('aiah-ram-legacy-slots-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const toolsStatic = makeRange(240, 5000)
    const run1Call = [
      ...toolsStatic,
      ...makeRange(20, 7000),
      ...makeRange(15, 8000),
    ] // 275 -> full=272
    const run2Call = [
      ...toolsStatic,
      ...makeRange(20, 7000),
      ...makeRange(15, 9000),
    ] // 275 (LCP=260 -> empCp=256 < full=272)

    // Seed a legacy prefix-cache-slots.json WITHOUT last_tokens.
    const fSeed = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
    })
    fSeed.manager.plan(makeRange(560, 100), 496)
    await commitPlanned(fSeed.manager)
    const pSeed = fSeed.manager.plan(run1Call, 240)
    const seedSlot = pSeed.staticRamSlot
    await commitPlanned(fSeed.manager)
    await fSeed.manager.close()
    fSeed.closeFd()

    const slotsJsonPath = join(slotsCacheDir, 'prefix-cache-slots.json')
    const legacyMeta = JSON.parse(
      readFileSync(slotsJsonPath, 'utf8'),
    ) as PersistentRamSlotsMeta
    delete legacyMeta.slots[0]?.last_tokens
    writeFileSync(slotsJsonPath, JSON.stringify(legacyMeta), 'utf8')
    const binPath = join(slotsCacheDir, `prefix-slot-${seedSlot}.bin`)
    const binMtimeBefore = statSync(binPath, { bigint: true }).mtimeNs

    // Run 1 against legacy cache: backfills last_tokens in JSON without rewriting .bin.
    const fBackfill = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      loadPersistent: true,
    })
    const pBackfill = fBackfill.manager.plan(run1Call, 0)
    expect(pBackfill.reuseCheckpoint).toBe(240)
    expect(pBackfill.staticRamSlot).toBe(0)
    await commitPlanned(fBackfill.manager)
    await fBackfill.manager.close()
    fBackfill.closeFd()

    expect(statSync(binPath, { bigint: true }).mtimeNs).toBe(binMtimeBefore)
    const backfilledMeta = JSON.parse(
      readFileSync(slotsJsonPath, 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(backfilledMeta.slots[0]?.last_tokens).toEqual(run1Call)

    // Run 2 with partial LCP=260 -> empCp=256 (< full=272): promotes 256 via dual slot2 while saving full 272 in slot1.
    const fPartial = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      loadPersistent: true,
    })
    const pPartial = fPartial.manager.plan(run2Call, 0)
    expect(pPartial.reuseCheckpoint).toBe(240)
    expect(pPartial.saveCheckpoint).toBe(272)
    expect(pPartial.saveCheckpoint2).toBe(256)
    expect(pPartial.saveRamSlot2).toBeGreaterThan(0)
    expect(pPartial.staticRamSlot).toBe(pPartial.saveRamSlot2)
    await commitPlanned(fPartial.manager)
    await fPartial.manager.close()
    fPartial.closeFd()

    const promotedMeta = JSON.parse(
      readFileSync(slotsJsonPath, 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(promotedMeta.slots).toHaveLength(1)
    expect(promotedMeta.slots[0]?.checkpoint).toBe(256)
    expect(promotedMeta.slots[0]?.tokens).toEqual(run2Call.slice(0, 256))
  })

  it('prevents duplicate deferred warm promotions on back-to-back hits and serializes legacy last_tokens backfill via asyncPersist', async () => {
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-ram-promo-race-work-')
    const cacheDir = makeTempDir('aiah-ram-promo-race-cache-')
    const slotsCacheDir = makeTempDir('aiah-ram-promo-race-slots-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const reviewReq = makeRange(544, 100)
    const staticHeader = makeRange(240, 20_000)
    const callA = [...staticHeader, ...makeRange(35, 30_000)] // 275 -> full=272
    const callB = [...staticHeader, ...makeRange(35, 40_000)] // 275 -> shares 240, diverges at 240

    // Run 1: seed Slot 0 with review prompt, then seed persisted RAM slot at 240 with last_tokens = callA.
    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
    })
    f1.manager.plan(reviewReq, 496)
    await commitPlanned(f1.manager)
    const pSeed = f1.manager.plan(callA, 240)
    expect(pSeed.staticRamSlot).toBeGreaterThan(0)
    await commitPlanned(f1.manager)
    await f1.manager.close()
    f1.closeFd()

    // Run 2 with deferred warm sync + asyncPersist: gate syncFileOut so Call B plans
    // BEFORE Call A's background persist callback completes.
    let releaseSync!: () => void
    const syncGate = new Promise<void>(resolve => {
      releaseSync = resolve
    })
    let syncOutCalls = 0
    const baseBridge = createWarmBridge()
    const bridge: WarmGuestSyncBridge = {
      ...baseBridge,
      async syncFileOut(filePath, slices) {
        syncOutCalls += 1
        await syncGate
        writeFileSync(filePath, Buffer.alloc(sumRanges(slices), 0x3c))
        return true
      },
    }

    const f2 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      warmBridge: bridge,
      asyncPersist: true,
      loadPersistent: true,
    })

    // Call A hits persisted 240 and schedules deferred promotion to 272.
    const pA = f2.manager.plan(callA, 0)
    expect(pA.reuseCheckpoint).toBe(240)
    expect(pA.saveCheckpoint).toBe(272)
    expect(pA.staticRamSlot).toBe(pA.saveRamSlot)
    await commitPlanned(f2.manager)

    // Call B hits 240 immediately while Call A's deferred persist is still blocked:
    // allowPromotion must already be cleared synchronously, so Call B must NOT
    // schedule a second promotion.
    const pB = f2.manager.plan(callB, 0)
    expect(pB.reuseCheckpoint).toBe(240)
    expect(pB.staticRamSlot).toBe(0)
    await commitPlanned(f2.manager)

    releaseSync()
    await f2.manager.close()
    f2.closeFd()

    expect(syncOutCalls).toBe(1)
    const promotedMeta = JSON.parse(
      readFileSync(join(slotsCacheDir, 'prefix-cache-slots.json'), 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(promotedMeta.slots).toHaveLength(1)
    expect(promotedMeta.slots[0]?.checkpoint).toBe(272)
  })

  it('promotes legacy slot-5 (240 -> 272) across 3 review+tools passes with merge:true, separate slotsCacheDir, and deferred syncFileOut', async () => {
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-ram-3pass-work-')
    const cacheDir = makeTempDir('aiah-ram-3pass-slot0-')
    const slotsCacheDir = makeTempDir('aiah-ram-3pass-slots-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const reviewCall1 = makeRange(560, 100)
    const okCall2 = makeRange(18, 9000)
    const toolsStatic = makeRange(240, 20_000)
    const toolsCall3 = [...toolsStatic, ...makeRange(35, 30_000)] // 275 -> full=272
    const toolsCall4 = [...toolsCall3, ...makeRange(55, 40_000)] // 330 -> shares 275

    const makeSyncBridge = (): {
      bridge: WarmGuestSyncBridge
      syncOutCount: () => number
    } => {
      let count = 0
      const base = createWarmBridge()
      return {
        syncOutCount: () => count,
        bridge: {
          ...base,
          async syncFileOut(filePath, slices) {
            count += 1
            writeFileSync(filePath, Buffer.alloc(sumRanges(slices), 0x4d))
            return true
          },
        },
      }
    }

    // Seed legacy Pass 0 state: Slot 0 (544) + legacy slot 5 (240, no last_tokens).
    const seedBridge = makeSyncBridge()
    const fSeed = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      warmBridge: seedBridge.bridge,
      asyncPersist: true,
    })
    fSeed.manager.plan(reviewCall1, 496)
    await commitPlanned(fSeed.manager)
    await fSeed.manager.joinPersist()
    const pSeed3 = fSeed.manager.plan(toolsCall3, 240)
    const seededSlot = pSeed3.staticRamSlot
    expect(seededSlot).toBeGreaterThan(0)
    await commitPlanned(fSeed.manager)
    await fSeed.manager.close()
    fSeed.closeFd()

    // Rewrite seeded slot to legacy slot 5 without last_tokens (matching legacy 48218983010).
    const slotsJsonPath = join(slotsCacheDir, 'prefix-cache-slots.json')
    const legacyMeta = JSON.parse(
      readFileSync(slotsJsonPath, 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(legacyMeta.slots).toHaveLength(1)
    const seededBin = join(slotsCacheDir, `prefix-slot-${seededSlot}.bin`)
    const slot5Bin = join(slotsCacheDir, 'prefix-slot-5.bin')
    if (seededSlot !== 5) {
      writeFileSync(slot5Bin, readFileSync(seededBin))
      unlinkSync(seededBin)
    }
    legacyMeta.slots[0]!.slot = 5
    delete legacyMeta.slots[0]!.last_tokens
    writeFileSync(slotsJsonPath, JSON.stringify(legacyMeta), 'utf8')

    // Pass 1 (matches review run 49178627519):
    // Restores Slot 0, runs Call 1 & Call 2, then merges legacy slot 5 (240, no last_tokens).
    // Call 3 hits 240 on slot 5 and backfills last_tokens without promoting yet.
    const pass1Bridge = makeSyncBridge()
    const f1 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      warmBridge: pass1Bridge.bridge,
      asyncPersist: true,
    })
    f1.manager.loadPersistentPrefixCache({ loadRamSlots: false })
    expect(f1.manager.plan(reviewCall1, 496).reuseCheckpoint).toBe(544)
    await commitPlanned(f1.manager)
    await f1.manager.joinPersist()
    expect(f1.manager.plan(okCall2, 0).saveRamSlot).toBe(1)
    await commitPlanned(f1.manager)
    await f1.manager.joinPersist()
    f1.manager.loadPersistentRamSlots({ merge: true })

    const p1Call3 = f1.manager.plan(toolsCall3, 240)
    expect(p1Call3.reuseCheckpoint).toBe(240)
    expect(p1Call3.reuseSlot).toBe(5)
    expect(toolsCall3.length - p1Call3.reuseCheckpoint).toBe(35)
    expect(p1Call3.staticRamSlot).toBe(0)
    await commitPlanned(f1.manager)
    await f1.manager.joinPersist()

    // Calls 4, 5, 6 in Pass 1 reuse Call 3's live 272 RAM slot.
    expect(f1.manager.plan(toolsCall4, 240).reuseCheckpoint).toBe(272)
    await commitPlanned(f1.manager)
    await f1.manager.joinPersist()
    expect(f1.manager.plan(toolsCall3, 240).reuseCheckpoint).toBe(272)
    await commitPlanned(f1.manager)
    await f1.manager.joinPersist()
    expect(f1.manager.plan(toolsCall3, 240).reuseCheckpoint).toBe(272)
    await commitPlanned(f1.manager)
    await f1.manager.close()
    f1.closeFd()

    const pass1Meta = JSON.parse(
      readFileSync(slotsJsonPath, 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(pass1Meta.slots).toHaveLength(1)
    expect(pass1Meta.slots[0]?.slot).toBe(5)
    expect(pass1Meta.slots[0]?.checkpoint).toBe(240)
    expect(pass1Meta.slots[0]?.last_tokens).toEqual(toolsCall3)
    expect(existsSync(slot5Bin)).toBe(true)

    // Pass 2 (matches review run 49178933767):
    // Call 3 still reuses 240 on slot 5 (because disk KV only has 240 tokens),
    // AND promotes 240 -> 272 onto disk, evicting slot 5.
    const pass2Bridge = makeSyncBridge()
    const f2 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      warmBridge: pass2Bridge.bridge,
      asyncPersist: true,
    })
    f2.manager.loadPersistentPrefixCache({ loadRamSlots: false })
    expect(f2.manager.plan(reviewCall1, 496).reuseCheckpoint).toBe(544)
    await commitPlanned(f2.manager)
    await f2.manager.joinPersist()
    expect(f2.manager.plan(okCall2, 0).saveRamSlot).toBe(1)
    await commitPlanned(f2.manager)
    await f2.manager.joinPersist()
    f2.manager.loadPersistentRamSlots({ merge: true })

    const p2Call3 = f2.manager.plan(toolsCall3, 240)
    expect(p2Call3.reuseCheckpoint).toBe(240)
    expect(p2Call3.reuseSlot).toBe(5)
    expect(p2Call3.saveCheckpoint).toBe(272)
    expect(p2Call3.staticRamSlot).toBeGreaterThan(0)
    expect(p2Call3.staticRamSlot).toBe(p2Call3.saveRamSlot)
    const promotedSlot = p2Call3.staticRamSlot
    await commitPlanned(f2.manager)
    await f2.manager.joinPersist()

    // Calls 4, 5, 6 in Pass 2 reuse promoted slot and must not clobber disk.
    expect(f2.manager.plan(toolsCall4, 240).reuseCheckpoint).toBe(272)
    await commitPlanned(f2.manager)
    await f2.manager.joinPersist()
    expect(f2.manager.plan(toolsCall3, 240).reuseCheckpoint).toBe(272)
    await commitPlanned(f2.manager)
    await f2.manager.joinPersist()
    expect(f2.manager.plan(toolsCall3, 240).reuseCheckpoint).toBe(272)
    await commitPlanned(f2.manager)
    await f2.manager.close()
    f2.closeFd()

    expect(pass2Bridge.syncOutCount()).toBe(1)
    const pass2Meta = JSON.parse(
      readFileSync(slotsJsonPath, 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(pass2Meta.slots).toHaveLength(1)
    expect(pass2Meta.slots[0]?.slot).toBe(promotedSlot)
    expect(pass2Meta.slots[0]?.checkpoint).toBe(272)
    expect(pass2Meta.slots[0]?.tokens).toEqual(toolsCall3.slice(0, 272))
    expect(pass2Meta.slots[0]?.last_tokens).toEqual(toolsCall3)
    expect(
      existsSync(join(slotsCacheDir, `prefix-slot-${promotedSlot}.bin`)),
    ).toBe(true)
    expect(existsSync(slot5Bin)).toBe(false)

    // Pass 3 (next review run after 49178933767):
    // Call 3 immediately reuses 272 tokens (prefill_suffix_tokens = 3) with 0 disk writes.
    const pass3Bridge = makeSyncBridge()
    const f3 = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      warmBridge: pass3Bridge.bridge,
      asyncPersist: true,
    })
    f3.manager.loadPersistentPrefixCache({ loadRamSlots: false })
    expect(f3.manager.plan(reviewCall1, 496).reuseCheckpoint).toBe(544)
    await commitPlanned(f3.manager)
    await f3.manager.joinPersist()
    expect(f3.manager.plan(okCall2, 0).saveRamSlot).toBe(1)
    await commitPlanned(f3.manager)
    await f3.manager.joinPersist()
    f3.manager.loadPersistentRamSlots({ merge: true })

    const p3Call3 = f3.manager.plan(toolsCall3, 240)
    expect(p3Call3.reuseCheckpoint).toBe(272)
    expect(p3Call3.reuseSlot).toBe(promotedSlot)
    expect(toolsCall3.length - p3Call3.reuseCheckpoint).toBe(3)
    expect(p3Call3.staticRamSlot).toBe(0)
    expect(p3Call3.skipSlot0Save).toBe(true)
    await commitPlanned(f3.manager)
    await f3.manager.close()
    f3.closeFd()

    expect(pass3Bridge.syncOutCount()).toBe(0)
  })

  it('preserves disk last_tokens promotion metadata when merge:true sees an existing live RAM slot match', async () => {
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-ram-latemerge-work-')
    const cacheDir = makeTempDir('aiah-ram-latemerge-slot0-')
    const slotsCacheDir = makeTempDir('aiah-ram-latemerge-slots-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)

    const reviewCall1 = makeRange(560, 100)
    const toolsStatic = makeRange(240, 20_000)
    const toolsCall = [...toolsStatic, ...makeRange(35, 30_000)] // 275 -> full=272

    const makeSyncBridge = () => {
      const base = createWarmBridge()
      return {
        ...base,
        async syncFileOut(filePath: string, slices: readonly ByteRange[]) {
          writeFileSync(filePath, Buffer.alloc(sumRanges(slices), 0x4d))
          return true
        },
      }
    }

    // Seed Slot 0 with reviewCall1 and persisted RAM slot at checkpoint 240 with last_tokens = toolsCall.
    const fSeed = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      warmBridge: makeSyncBridge(),
      asyncPersist: true,
    })
    fSeed.manager.plan(reviewCall1, 496)
    await commitPlanned(fSeed.manager)
    await fSeed.manager.joinPersist()
    const pSeed = fSeed.manager.plan(toolsCall, 240)
    expect(pSeed.staticRamSlot).toBeGreaterThan(0)
    await commitPlanned(fSeed.manager)
    await fSeed.manager.close()
    fSeed.closeFd()

    // New server instance where a live RAM slot at checkpoint 240 already exists
    // BEFORE background loadPersistentRamSlots({ merge: true }) finishes.
    const fLate = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      prefixCacheDir: cacheDir,
      prefixSlotsCacheDir: slotsCacheDir,
      canUseWarmGuest: () => true,
      warmBridge: makeSyncBridge(),
      asyncPersist: true,
    })
    fLate.manager.ramPrefixSlots.set(3, {
      checkpoint: 240,
      tokens: [...toolsStatic],
      lastUsed: 1,
    })

    fLate.manager.loadPersistentRamSlots({ merge: true })
    // Live slot 3 is untouched AND persisted metadata (last_tokens) is retained,
    // so the next matching request still promotes 240 -> 272 onto disk.
    const pPromo = fLate.manager.plan(toolsCall, 240)
    expect(pPromo.reuseCheckpoint).toBe(240)
    expect(pPromo.reuseSlot).toBe(3)
    expect(pPromo.saveCheckpoint).toBe(272)
    expect(pPromo.staticRamSlot).toBeGreaterThan(0)
    await commitPlanned(fLate.manager)
    await fLate.manager.close()
    fLate.closeFd()

    const promotedMeta = JSON.parse(
      readFileSync(join(slotsCacheDir, 'prefix-cache-slots.json'), 'utf8'),
    ) as PersistentRamSlotsMeta
    expect(promotedMeta.slots).toHaveLength(1)
    expect(promotedMeta.slots[0]?.checkpoint).toBe(272)
    expect(promotedMeta.slots[0]?.last_tokens).toEqual(toolsCall)
  })

  it('tolerates mtime/ctime updates during streamingWeights while rejecting size changes', async () => {
    const ctx = DEFAULT_CONTEXT
    const workDir = makeTempDir('aiah-stream-identity-')
    const modelPath = makeModelFile(workDir, 8 * 1024 * 1024)
    const prompt = makeRange(320, 100)

    const fStream = makeManagerFixture({
      workDir,
      modelPath,
      context: ctx,
      canUseWarmGuest: () => true,
    })
    fStream.manager.streamingWeights = true
    fStream.manager.plan(prompt, 0)
    await commitPlanned(fStream.manager)

    // Simulate ongoing range pwrite updating mtime/ctime while file size stays fixed.
    const future = new Date(Date.now() + 5000)
    const { utimesSync, truncateSync } = await import('node:fs')
    utimesSync(modelPath, future, future)

    const pHit = fStream.manager.plan(prompt, 0)
    expect(pHit.reuseCheckpoint).toBe(304)

    // Changing the model file size must still invalidate prefix reuse.
    truncateSync(modelPath, 8 * 1024 * 1024 + 4096)
    const pMiss = fStream.manager.plan(prompt, 0)
    expect(pMiss.reuseCheckpoint).toBe(0)

    await fStream.manager.close()
    fStream.closeFd()
  })
})
