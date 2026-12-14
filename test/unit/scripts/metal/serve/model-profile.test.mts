import { execFileSync } from 'node:child_process'
import { EventEmitter } from 'node:events'
import {
  closeSync,
  ftruncateSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { PassThrough, Writable } from 'node:stream'
import { fileURLToPath } from 'node:url'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  downloadOrFetchQuantGguf,
  downloadQwen35QuantGguf,
  resolveQwen35QuantGguf,
} from '../../../../../scripts/boot/metal/guest.mts'
import * as serveEntry from '../../../../../scripts/boot/metal/serve.mts'
import { MetalAdapter } from '../../../../../scripts/boot/metal/serve/adapter.mts'
import {
  applyQwen35MtpQuantProfile,
  DEFAULT_QWEN35_MTP_QUANT_ID,
  QWEN35_MTP_QUANT_PROFILES,
  resolveQwen35MtpQuantProfile,
  resolveQwen35QuantPinFilename,
  tryResolveQwen35MtpQuantProfile,
} from '../../../../../scripts/boot/metal/serve/model-profile.mts'
import {
  hasValidMtpBin,
  mtpMagic,
  mtpVersion,
  readQuantPinMetadata,
  resolveQwen35QuantPinPath,
} from '../../../../../scripts/boot/metal/stage.mts'
import {
  applyQwen35QuantProfile,
  CACHE_ALIAS_BYTES,
  computeRamResidentMoeBudget,
  CONTEXT,
  DEFAULT_MODEL_FAMILY_PROFILE,
  DEFAULT_QWEN35_QUANT_ID,
  DRAFT_CACHE_BASE_BYTES,
  DRAFT_MODEL_BASE_BYTES,
  GEMMA4_PROFILE,
  LOCAL_CHECKPOINT_BYTES,
  MODEL_BASE_BYTES,
  MODEL_FAMILY_PROFILES,
  MODEL_MAX_BYTES,
  MOE_PROFILE,
  mtpCacheLayout,
  mtpRamSlotSlices,
  mtpSlot0Slices,
  PERSISTENT_REQ_BYTES,
  preadExactSync,
  PREFIX_CACHE_ABI,
  profileRamSlotStorageOffset,
  profileTotalCacheBytes,
  QWEN35_PROFILE,
  QWEN35_QUANT_PROFILES,
  qwenRamSlotStorageOffset,
  qwenTotalCacheBytes,
  resolveModelFamilyProfile,
  resolveQwen35QuantProfile,
  tryResolveModelFamilyProfile,
  tryResolveQwen35QuantProfile,
  VOCAB,
} from '../../../../../scripts/boot/metal/serve/constants.mts'
import type {
  ModelFamilyProfile,
  MoeProfileConfig,
} from '../../../../../scripts/boot/metal/serve/constants.mts'
import {
  computePrefixCacheEnabled,
  getModelIdentity,
  PrefixCacheManager,
} from '../../../../../scripts/boot/metal/serve/prefix-cache.mts'
import {
  buildDraftHintFragments,
  stripThinking,
  validateCompletionBody,
} from '../../../../../scripts/boot/metal/serve/schema.mts'
import {
  parseTokenizerModelInfo,
  TokenizerProcess,
} from '../../../../../scripts/boot/metal/serve/tokenizer.mts'
import type {
  TokenizerChildProcess,
  TokenizerClient,
  TokenizerModelInfo,
} from '../../../../../scripts/boot/metal/serve/tokenizer.mts'

const REPO_ROOT = resolve(
  fileURLToPath(new URL('../../../../../', import.meta.url)),
)

class FakeTokenizerChild extends EventEmitter implements TokenizerChildProcess {
  readonly stdin: Writable
  readonly stdout: PassThrough
  readonly writes: string[] = []
  exitCode: number | null = null
  signalCode: NodeJS.Signals | null = null
  killed = false

  constructor(onWrite: (line: string, child: FakeTokenizerChild) => void) {
    super()
    this.stdout = new PassThrough()
    this.stdin = new Writable({
      write: (chunk, _encoding, callback) => {
        const text = Buffer.isBuffer(chunk)
          ? chunk.toString('utf8')
          : String(chunk)
        this.writes.push(text)
        for (const rawLine of text.split('\n')) {
          if (rawLine.length > 0) {
            onWrite(rawLine, this)
          }
        }
        callback()
      },
    })
  }

  pushStdout(text: string): void {
    if (!this.stdout.destroyed && !this.stdout.writableEnded) {
      this.stdout.write(text)
    }
  }

  kill(signal?: NodeJS.Signals | number): boolean {
    this.killed = true
    if (this.exitCode === null && this.signalCode === null) {
      this.signalCode = typeof signal === 'string' ? signal : 'SIGTERM'
      this.stdout.end()
      this.emit('exit', null, this.signalCode)
    }
    return true
  }
}

const cleanupPaths: string[] = []
const cleanupAdapters: MetalAdapter[] = []
const cleanupFds: number[] = []

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), `aiah-profile-${prefix}-`))
  cleanupPaths.push(dir)
  return dir
}

describe('ModelFamilyProfile registry, dynamic tokenizer info, and ABI stability', () => {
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
    while (cleanupFds.length > 0) {
      const fd = cleanupFds.pop()
      if (fd !== undefined) {
        try {
          closeSync(fd)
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

  it('defines frozen Qwen3.5 and Gemma 4 profiles with exact kernel layout dimensions and re-exports from serve.mts', () => {
    expect(Object.isFrozen(QWEN35_PROFILE)).toBe(true)
    expect(Object.isFrozen(QWEN35_PROFILE.cache)).toBe(true)
    expect(Object.isFrozen(QWEN35_PROFILE.mtp)).toBe(true)
    expect(Object.isFrozen(GEMMA4_PROFILE)).toBe(true)
    expect(Object.isFrozen(GEMMA4_PROFILE.cache)).toBe(true)
    expect(Object.isFrozen(MODEL_FAMILY_PROFILES)).toBe(true)
    expect(DEFAULT_MODEL_FAMILY_PROFILE).toBe(QWEN35_PROFILE)

    // Re-exports from serve.mts match constants.mts identity.
    expect(serveEntry.QWEN35_PROFILE).toBe(QWEN35_PROFILE)
    expect(serveEntry.GEMMA4_PROFILE).toBe(GEMMA4_PROFILE)
    expect(serveEntry.MOE_PROFILE).toBe(MOE_PROFILE)
    expect(serveEntry.MODEL_FAMILY_PROFILES).toBe(MODEL_FAMILY_PROFILES)
    expect(serveEntry.DEFAULT_MODEL_FAMILY_PROFILE).toBe(
      DEFAULT_MODEL_FAMILY_PROFILE,
    )
    expect(serveEntry.resolveModelFamilyProfile).toBe(resolveModelFamilyProfile)
    expect(serveEntry.tryResolveModelFamilyProfile).toBe(
      tryResolveModelFamilyProfile,
    )
    expect(serveEntry.profileTotalCacheBytes).toBe(profileTotalCacheBytes)
    expect(serveEntry.profileRamSlotStorageOffset).toBe(
      profileRamSlotStorageOffset,
    )
    expect(serveEntry.computeRamResidentMoeBudget).toBe(
      computeRamResidentMoeBudget,
    )
    expect(MODEL_BASE_BYTES).toBe(0x1_00_00_00_00)
    expect(MODEL_MAX_BYTES).toBe(12 * 1024 ** 3)
    expect(DRAFT_MODEL_BASE_BYTES).toBe(0x4_00_00_00_00)
    expect(DRAFT_CACHE_BASE_BYTES).toBe(0x4_40_00_00_00)
    expect(MODEL_BASE_BYTES + MODEL_MAX_BYTES).toBe(DRAFT_MODEL_BASE_BYTES)

    // Qwen3.5 profile dimensions.
    expect(QWEN35_PROFILE.id).toBe('qwen35')
    expect(QWEN35_PROFILE.kernelFamilyId).toBe(1)
    expect(QWEN35_PROFILE.vocabSize).toBe(248_320)
    expect(QWEN35_PROFILE.modelWindowBytes).toBe(12 * 1024 ** 3)
    expect(QWEN35_PROFILE.draftModelBase).toBe(0x4_00_00_00_00)
    expect(QWEN35_PROFILE.draftCacheBase).toBe(0x4_40_00_00_00)
    expect(QWEN35_PROFILE.moe).toBeNull()
    expect(QWEN35_PROFILE.prefixCacheAbi).toBe(PREFIX_CACHE_ABI)
    expect(QWEN35_PROFILE.cache.fullLayers).toBe(8)
    expect(QWEN35_PROFILE.cache.localLayers).toBe(24)
    expect(QWEN35_PROFILE.cache.localCheckpointBytes).toBe(
      LOCAL_CHECKPOINT_BYTES,
    )
    expect(QWEN35_PROFILE.cache.localStateCopies).toBe(3)
    expect(QWEN35_PROFILE.cache.ramCacheSlots).toBe(8)
    expect(QWEN35_PROFILE.cache.ramSlotIds).toEqual([1, 2, 3, 4, 5, 6, 7, 8])
    expect(QWEN35_PROFILE.cache.headSliceCount).toBe(64)
    expect(QWEN35_PROFILE.cache.headRowBytes).toBe(512)
    expect(QWEN35_PROFILE.mtp?.expectedBinBytes).toBe(98_975_744)
    expect(QWEN35_PROFILE.defaultEndThinkTokenId).toBe(248_069)
    expect(QWEN35_PROFILE.pinnedModelDigest).toBe(
      'fdedd781c9ce676ab66b018ca247ff78e8a33c98098a822c1e2d5075e7718f66',
    )

    // Gemma 4 profile dimensions matching kernel/gemma4.c.
    expect(GEMMA4_PROFILE.id).toBe('gemma4')
    expect(GEMMA4_PROFILE.kernelFamilyId).toBe(2)
    expect(GEMMA4_PROFILE.vocabSize).toBe(262_144)
    expect(GEMMA4_PROFILE.cache.fullLayers).toBe(3)
    expect(GEMMA4_PROFILE.cache.localLayers).toBe(12)
    expect(GEMMA4_PROFILE.cache.attnHeads).toBe(8)
    expect(GEMMA4_PROFILE.cache.kvHeads).toBe(1)
    expect(GEMMA4_PROFILE.cache.headDim).toBe(512)
    expect(GEMMA4_PROFILE.cache.kvDim).toBe(512)
    expect(GEMMA4_PROFILE.cache.localCheckpointBytes).toBe(
      2 * 12 * 512 * 256 * 4,
    )
    expect(GEMMA4_PROFILE.cache.localStateCopies).toBe(2)
    expect(GEMMA4_PROFILE.cache.specScratchBytes).toBe(0)
    expect(GEMMA4_PROFILE.cache.ramCacheSlots).toBe(0)
    expect(GEMMA4_PROFILE.cache.ramSlotIds).toEqual([])
    expect(GEMMA4_PROFILE.cache.headSliceCount).toBe(6)
    expect(GEMMA4_PROFILE.cache.headRowBytes).toBe(1024)
    expect(GEMMA4_PROFILE.mtp).toBeNull()
    expect([...GEMMA4_PROFILE.defaultStopTokenIds]).toEqual([1, 50, 106])
    expect(GEMMA4_PROFILE.defaultEndoftextTokenId).toBe(1)
    expect(GEMMA4_PROFILE.defaultEndoftextText).toBe('<eos>')
    expect(GEMMA4_PROFILE.thinkStartTag).toBeNull()
    expect(GEMMA4_PROFILE.thinkEndTag).toBeNull()
    expect(GEMMA4_PROFILE.defaultEndThinkTokenId).toBeNull()
    expect(GEMMA4_PROFILE.pinnedModelDigest).toBeNull()
    expect(GEMMA4_PROFILE.modelWindowBytes).toBe(12 * 1024 ** 3)
    expect(GEMMA4_PROFILE.draftModelBase).toBe(0x4_00_00_00_00)
    expect(GEMMA4_PROFILE.draftCacheBase).toBe(0x4_40_00_00_00)
    expect(GEMMA4_PROFILE.moe).toBeNull()

    // Resolution helpers.
    expect(resolveModelFamilyProfile()).toBe(QWEN35_PROFILE)
    expect(resolveModelFamilyProfile(null)).toBe(QWEN35_PROFILE)
    expect(resolveModelFamilyProfile('')).toBe(QWEN35_PROFILE)
    expect(resolveModelFamilyProfile('QWEN35')).toBe(QWEN35_PROFILE)
    expect(resolveModelFamilyProfile('qwen3.5')).toBe(QWEN35_PROFILE)
    expect(resolveModelFamilyProfile('Gemma4')).toBe(GEMMA4_PROFILE)
    expect(() => resolveModelFamilyProfile('unknown-arch')).toThrow(
      /Unsupported metal model family or architecture/,
    )
    expect(tryResolveModelFamilyProfile('unknown-arch')).toBeNull()
    expect(tryResolveModelFamilyProfile('gemma4')).toBe(GEMMA4_PROFILE)
  })

  it('computes cache layouts, RAM slot offsets, and MTP slices per profile (null MTP for Gemma 4)', () => {
    const modelBytes = 3_525_956_768
    expect(profileTotalCacheBytes(4096, QWEN35_PROFILE)).toBe(
      qwenTotalCacheBytes(4096),
    )
    expect(profileRamSlotStorageOffset(4096, 1, QWEN35_PROFILE)).toBe(
      qwenRamSlotStorageOffset(4096, 1),
    )
    expect(profileRamSlotStorageOffset(4096, 8, QWEN35_PROFILE)).toBe(
      qwenRamSlotStorageOffset(4096, 8),
    )

    // Gemma 4 cache bytes and zero RAM slots.
    const expectedGemma4Cache =
      3 * 2 * 4096 * 512 * 2 + 2 * 12 * 512 * 256 * 4 * 2 + 8 * 4096 * 4
    expect(profileTotalCacheBytes(4096, GEMMA4_PROFILE)).toBe(
      expectedGemma4Cache,
    )
    expect(profileRamSlotStorageOffset(4096, 1, GEMMA4_PROFILE)).toBeNull()
    expect(computePrefixCacheEnabled(CONTEXT, modelBytes, QWEN35_PROFILE)).toBe(
      true,
    )
    expect(computePrefixCacheEnabled(CONTEXT, modelBytes, GEMMA4_PROFILE)).toBe(
      true,
    )

    // MTP helpers work for Qwen3.5 and return null cleanly for Gemma 4.
    expect(mtpCacheLayout(4096, QWEN35_PROFILE)).not.toBeNull()
    expect(mtpSlot0Slices(4096, 64, QWEN35_PROFILE)).not.toBeNull()
    expect(mtpRamSlotSlices(4096, 1, 64, QWEN35_PROFILE)).not.toBeNull()
    expect(mtpCacheLayout(4096, GEMMA4_PROFILE)).toBeNull()
    expect(mtpSlot0Slices(4096, 64, GEMMA4_PROFILE)).toBeNull()
    expect(mtpRamSlotSlices(4096, 1, 64, GEMMA4_PROFILE)).toBeNull()

    // PrefixCacheManager computes 6 global KV slices + 1 local checkpoint slice for Gemma 4.
    const dir = makeTempDir('slices')
    const modelPath = join(dir, 'model.gguf')
    writeFileSync(modelPath, Buffer.alloc(4096))
    const highRamPath = join(dir, 'high-ram.bin')
    const highRamFd = openSync(highRamPath, 'w+')
    cleanupFds.push(highRamFd)
    ftruncateSync(highRamFd, CACHE_ALIAS_BYTES)

    const mgr = new PrefixCacheManager({
      context: 4096,
      profile: GEMMA4_PROFILE,
      modelPath,
      highRamFd,
      highRamPath,
      highRamBytes: CACHE_ALIAS_BYTES,
      checkpointMarkerOffset: 0,
      prefixModelIdentity: getModelIdentity(modelPath),
      prefixCacheEnabled: true,
      canUseWarmGuest: () => true,
    })
    const slices = mgr.prefixCacheSlices(64)
    expect(slices).not.toBeNull()
    expect(slices).toHaveLength(GEMMA4_PROFILE.cache.headSliceCount + 1)
    for (let i = 0; i < 6; i++) {
      expect(slices![i]!.size).toBe(64 * 1024)
    }
    expect(slices![6]!.size).toBe(GEMMA4_PROFILE.cache.localCheckpointBytes)
    expect(mgr.ramSlotCacheSlices(1, 64)).toBeNull()
    expect(
      mgr.chooseRamSaveSlot(
        Array.from({ length: 128 }, (_, i) => i),
        64,
        0,
      ),
    ).toBe(0)
  })

  it('preserves exact sed ABI extraction on constants.mts and zero third-party imports in serve/*.mts', () => {
    const constantsPath = join(
      REPO_ROOT,
      'scripts/boot/metal/serve/constants.mts',
    )
    const extracted = execFileSync(
      'sed',
      [
        '-nE',
        's/^(export[[:space:]]+const[[:space:]]+)?PREFIX_CACHE_ABI[[:space:]]*=[[:space:]]*[\'"]([^\'"]+)[\'"].*/\\2/p',
        constantsPath,
      ],
      { encoding: 'utf8' },
    )
      .split('\n')[0]!
      .trim()
    expect(extracted).toBe('qwen35-4b-q6_k-prefix-v5')
    expect(extracted).toBe(PREFIX_CACHE_ABI)
    expect(extracted).toBe(QWEN35_PROFILE.prefixCacheAbi)

    // Verify every serve file uses only node:* built-ins or relative imports.
    const serveDir = join(REPO_ROOT, 'scripts/boot/metal/serve')
    const serveFiles = [
      join(REPO_ROOT, 'scripts/boot/metal/serve.mts'),
      ...readdirSync(serveDir)
        .filter(name => name.endsWith('.mts'))
        .map(name => join(serveDir, name)),
    ]
    const importRe =
      /^\s*(?:import|export)\s+(?:type\s+)?[\s\S]*?\s+from\s+['"]([^'"]+)['"]/gm
    for (const filePath of serveFiles) {
      const src = readFileSync(filePath, 'utf8')
      for (const match of src.matchAll(importRe)) {
        const spec = match[1]!
        expect(
          spec.startsWith('node:') ||
            spec.startsWith('./') ||
            spec.startsWith('../'),
          `Disallowed third-party import "${spec}" in ${filePath}`,
        ).toBe(true)
      }
    }
  })

  it('parses legacy and enriched TokenizerProcess ready responses with zero extra startup RPCs', async () => {
    // 1. Legacy ready response: {"ready": true}
    const legacyOps: string[] = []
    const legacyChild = new FakeTokenizerChild((line, child) => {
      const req = JSON.parse(line) as Record<string, unknown>
      legacyOps.push(String(req['op']))
      if (req['op'] === 'ready') {
        child.pushStdout('{"ready":true}\n')
      }
    })
    const legacyTok = await TokenizerProcess.spawn('/bin/tok', '/model.gguf', {
      spawnImpl: () => legacyChild,
    })
    try {
      expect(legacyOps).toEqual(['ready'])
      expect(legacyTok.modelInfo).toBeNull()
    } finally {
      await legacyTok.close()
    }

    // 2. Enriched Gemma 4 ready response: single RPC, full metadata parsed.
    const enrichedOps: string[] = []
    const enrichedChild = new FakeTokenizerChild((line, child) => {
      const req = JSON.parse(line) as Record<string, unknown>
      enrichedOps.push(String(req['op']))
      if (req['op'] === 'ready') {
        child.pushStdout(
          `${JSON.stringify({
            ready: true,
            vocab_size: 262_144,
            eog_ids: [1, 50, 106],
            eos_id: 1,
            eot_id: 106,
            endoftext_id: 1,
            endoftext_text: '<eos>',
            think_start_id: null,
            end_think_id: null,
            architecture: 'gemma4',
          })}\n`,
        )
      } else if (req['op'] === 'model-info') {
        child.pushStdout(
          `${JSON.stringify({
            vocab_size: 262_144,
            eog_ids: [1, 50, 106],
            endoftext_id: 1,
            endoftext_text: '<eos>',
            think_start_id: null,
            end_think_id: null,
            architecture: 'gemma4',
          })}\n`,
        )
      }
    })
    const enrichedTok = await TokenizerProcess.spawn(
      '/bin/tok',
      '/gemma4.gguf',
      { spawnImpl: () => enrichedChild },
    )
    try {
      expect(enrichedOps).toEqual(['ready'])
      expect(enrichedTok.modelInfo).not.toBeNull()
      expect(enrichedTok.modelInfo?.vocabSize).toBe(262_144)
      expect([...(enrichedTok.modelInfo?.eogIds ?? [])]).toEqual([1, 50, 106])
      expect(enrichedTok.modelInfo?.eosId).toBe(1)
      expect(enrichedTok.modelInfo?.eotId).toBe(106)
      expect(enrichedTok.modelInfo?.endoftextId).toBe(1)
      expect(enrichedTok.modelInfo?.endoftextText).toBe('<eos>')
      expect(enrichedTok.modelInfo?.thinkStartId).toBeNull()
      expect(enrichedTok.modelInfo?.endThinkId).toBeNull()
      expect(enrichedTok.modelInfo?.architecture).toBe('gemma4')

      // Optional explicit queryModelInfo RPC.
      const queried = await enrichedTok.queryModelInfo()
      expect(queried?.vocabSize).toBe(262_144)
      expect(enrichedOps).toEqual(['ready', 'model-info'])
    } finally {
      await enrichedTok.close()
    }

    // 3. Rejects non-ready and error payloads.
    const badReadyChild = new FakeTokenizerChild((_line, child) => {
      child.pushStdout('{"ready":false,"vocab_size":262144}\n')
    })
    await expect(
      TokenizerProcess.spawn('/bin/tok', '/model.gguf', {
        spawnImpl: () => badReadyChild,
      }),
    ).rejects.toThrow(/Could not start the pinned model tokenizer/)

    // 4. parseTokenizerModelInfo defensive validation.
    expect(parseTokenizerModelInfo({ ready: true })).toBeNull()
    expect(parseTokenizerModelInfo({ vocab_size: 0 })).toBeNull()
    expect(parseTokenizerModelInfo({ vocab_size: -5 })).toBeNull()
    const filtered = parseTokenizerModelInfo({
      vocab_size: 100,
      eog_ids: [1, -1, 100, 'bad', 50],
      end_think_id: 200,
    })
    expect([...(filtered?.eogIds ?? [])]).toEqual([1, 50])
    expect(filtered?.endThinkId).toBeNull()
  })

  it('validates top_k against custom vocabSize and handles null thinkEndTag in schema helpers', () => {
    // Default vocab (Qwen3.5 = 248,320) rejects 262,144.
    expect(() =>
      validateCompletionBody({
        messages: [{ role: 'user', content: 'hi' }],
        top_k: 262_144,
      }),
    ).toThrow(new RegExp(`1 to ${VOCAB}`))

    // Gemma 4 vocab (262,144) accepts 262,144 and rejects 262,145.
    const validGemma = validateCompletionBody(
      {
        messages: [{ role: 'user', content: 'hi' }],
        top_k: 262_144,
      },
      GEMMA4_PROFILE.vocabSize,
    )
    expect(validGemma.params.top_k).toBe(262_144)

    expect(() =>
      validateCompletionBody(
        {
          messages: [{ role: 'user', content: 'hi' }],
          top_k: 262_145,
        },
        GEMMA4_PROFILE.vocabSize,
      ),
    ).toThrow(/1 to 262144/)

    // stripThinking skips stripping when thinkEndTag is null.
    expect(stripThinking('hello world', true, null)).toEqual([
      'hello world',
      true,
    ])
    expect(stripThinking('thought</think>\nanswer', true, '</think>')).toEqual([
      'answer',
      true,
    ])

    // buildDraftHintFragments skips </think> prefix when thinkEndTag is null.
    const schemaFmt = {
      type: 'json_schema',
      json_schema: {
        schema: {
          type: 'object',
          properties: { status: { type: 'string', enum: ['ok', 'err'] } },
        },
      },
    }
    const qwenHints = buildDraftHintFragments(schemaFmt, null, null, null)
    const gemmaHints = buildDraftHintFragments(
      schemaFmt,
      null,
      null,
      null,
      null,
    )
    expect(qwenHints[0]?.startsWith('</think>\n\n')).toBe(true)
    expect(gemmaHints[0]?.startsWith('</think>')).toBe(false)
    expect(gemmaHints[0]).toBe('{"status":"ok"}')
  })

  it('overlays tokenizer modelInfo in MetalAdapter for Gemma 4 (vocabSize, stopTokenIds, <eos> batch separator, endThinkTokenId=null, and prefix cache sync)', async () => {
    const root = makeTempDir('gemma-adapter')
    const guestDir = join(root, 'guest')
    const cacheDir = join(root, 'cache')
    const modelPath = join(root, 'gemma4.gguf')
    mkdirSync(guestDir, { recursive: true })
    mkdirSync(cacheDir, { recursive: true })
    writeFileSync(join(guestDir, 'aiah-metal.elf'), Buffer.from('\x7fELF'))
    const modelSize = 8 * 1024 * 1024
    writeFileSync(modelPath, '')
    const mfd = openSync(modelPath, 'r+')
    try {
      ftruncateSync(mfd, modelSize)
    } finally {
      closeSync(mfd)
    }

    // Pre-populate a Gemma 4 persistent prefix cache with token IDs > 248,320!
    const gemmaCheckpoint = 16
    const gemmaTokens = Array.from(
      { length: gemmaCheckpoint },
      (_, idx) => 255_000 + idx,
    )
    const expectedBinBytes =
      GEMMA4_PROFILE.cache.headSliceCount *
        gemmaCheckpoint *
        GEMMA4_PROFILE.cache.headRowBytes +
      GEMMA4_PROFILE.cache.localCheckpointBytes
    writeFileSync(
      join(cacheDir, 'prefix-cache.bin'),
      Buffer.alloc(expectedBinBytes),
    )
    writeFileSync(
      join(cacheDir, 'prefix-cache.json'),
      JSON.stringify({
        abi: GEMMA4_PROFILE.prefixCacheAbi,
        context: 4096,
        model_size: modelSize,
        checkpoint: gemmaCheckpoint,
        tokens: gemmaTokens,
      }),
    )

    const tokenizeCalls: string[] = []
    const gemmaInfo: TokenizerModelInfo = {
      vocabSize: 262_144,
      eogIds: new Set([1, 50, 106]),
      eosId: 1,
      eotId: 106,
      endoftextId: 1,
      endoftextText: '<eos>',
      thinkStartId: null,
      endThinkId: null,
      architecture: 'gemma4',
    }
    const fakeGemmaTokenizer: TokenizerClient = {
      modelInfo: gemmaInfo,
      request: async payload => {
        const op = String(payload['op'])
        if (op === 'apply-template') {
          return {
            prompt:
              '<bos><start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n',
          }
        }
        if (op === 'prompt-tokens') {
          return { tokens: [2, 105, 250_000, 106] }
        }
        if (op === 'tokenize') {
          const content = String(payload['content'])
          tokenizeCalls.push(content)
          const parts = content.split('<eos>')
          const out: number[] = []
          parts.forEach((_part, idx) => {
            if (idx > 0) {
              out.push(1)
            }
            out.push(250_100 + idx, 250_200 + idx, 250_300 + idx)
          })
          return { tokens: out }
        }
        if (op === 'detokenize') {
          return { content: '{"status":"ok"}' }
        }
        if (op === 'init-sampler') {
          return { ready: true }
        }
        return { ready: true }
      },
      sampleFast: async () => 260_001,
      sampleSpecFast: async () => [260_001],
      close: async () => {},
    }

    const adapter = await MetalAdapter.create({
      guestDir,
      model: modelPath,
      tokenizerBin: '/bin/tok',
      prefixCacheDir: cacheDir,
      context: 4096,
      startWarmGuest: false,
      tokenizerFactory: async () => fakeGemmaTokenizer,
      stdoutWrite: () => {},
    })
    cleanupAdapters.push(adapter)

    // Profile auto-detected from architecture and overlaid BEFORE loadPersistentPrefixCache().
    expect(adapter.profile).toBe(GEMMA4_PROFILE)
    expect(adapter.vocabSize).toBe(262_144)
    expect([...adapter.stopTokenIds]).toEqual([1, 50, 106])
    expect(adapter.endoftextTokenId).toBe(1)
    expect(adapter.endoftextText).toBe('<eos>')
    expect(adapter.endThinkTokenId).toBeNull()
    expect(adapter.prefixCache.profile).toBe(GEMMA4_PROFILE)
    expect(adapter.prefixCache.vocabSize).toBe(262_144)
    expect(adapter.prefixCache.cache?.abi).toBe(GEMMA4_PROFILE.prefixCacheAbi)
    expect(adapter.prefixCache.cache?.checkpoint).toBe(gemmaCheckpoint)
    expect(adapter.prefixCache.cache?.tokens).toEqual(gemmaTokens)

    // Explicit modelFamily is preserved even if tokenizer reports a different architecture.
    const pinnedAdapter = new MetalAdapter({
      guestDir,
      modelFamily: 'qwen35',
      tokenizer: fakeGemmaTokenizer,
    })
    cleanupAdapters.push(pinnedAdapter)
    expect(pinnedAdapter.profile).toBe(QWEN35_PROFILE)
    expect(pinnedAdapter.vocabSize).toBe(262_144)
    expect(pinnedAdapter.endThinkTokenId).toBeNull()

    // Completion with top_k=262_144, Gemma 4 token IDs (> 248_320), stop token 106, and <eos> batch hint separator.
    vi.spyOn(adapter, 'generate').mockResolvedValue([255_123, 260_456, 106])
    const res = await adapter.completion({
      messages: [{ role: 'user', content: 'return json' }],
      top_k: 262_144,
      response_format: {
        type: 'json_schema',
        json_schema: {
          schema: {
            type: 'object',
            properties: {
              status: { type: 'string', enum: ['ok', 'err'] },
            },
            required: ['status'],
          },
        },
      },
    })
    expect(res.finishReason).toBe('stop')
    expect(res.parsed).toEqual({ status: 'ok' })
    expect(tokenizeCalls.some(c => c.includes('<eos>'))).toBe(true)
    expect(tokenizeCalls.some(c => c.includes('<|endoftext|>'))).toBe(false)

    // Verify PERSISTENT_REQ end_think_token is written as 0 when endThinkTokenId is null.
    const samplerPath = join(root, 'warm-sampler.bin')
    const samplerFd = openSync(samplerPath, 'w+')
    cleanupFds.push(samplerFd)
    ftruncateSync(samplerFd, 64 * 1024 * 1024)
    const anyAdapter = adapter as unknown as {
      _warmSamplerFd: number | null
      _pendingReasoningBudget: number
      _pendingEndThinkToken: number
      _writeWarmSharedRequest: (
        ctx: Record<string, unknown>,
        tokenCsv: Buffer,
        hintTokens: readonly number[],
        hintKey: string | null,
      ) => void
    }
    anyAdapter._warmSamplerFd = samplerFd
    anyAdapter._pendingReasoningBudget = 0
    anyAdapter._pendingEndThinkToken = 0
    anyAdapter._writeWarmSharedRequest(
      {
        count: 8,
        sampler: null,
        reuseCheckpoint: 0,
        guestSaveCheckpoint: 0,
        reuseSlot: 0,
        saveRamSlot: 0,
        saveCheckpoint2: 0,
        saveRamSlot2: 0,
      },
      Buffer.from('2,105\0', 'ascii'),
      [],
      null,
    )
    const reqHeader = preadExactSync(samplerFd, 52, PERSISTENT_REQ_BYTES)
    expect(reqHeader.readUInt32LE(44)).toBe(0)
  })

  it('evaluates RAM-resident MoE and dense budgets against the 12 GiB GPA model window and runner RAM', () => {
    const gib = 1024 ** 3
    const moeConfig: MoeProfileConfig = Object.freeze({
      numExperts: 64,
      activeExperts: 6,
      expertFfnDim: 1024,
      sharedExpertDim: 2048,
      routerGating: 'softmax',
      normTopkProb: true,
      hasRouterBias: false,
      maxModelBytes: 9 * gib,
    })
    const moeProfile: ModelFamilyProfile = Object.freeze({
      ...GEMMA4_PROFILE,
      moe: moeConfig,
    })

    // 9 GiB MoE fits in the 12 GiB GPA window and 14 GiB free runner RAM.
    const fits14g = computeRamResidentMoeBudget(moeProfile, {
      freeRunnerRamBytes: 14 * gib,
    })
    expect(fits14g.modelBytes).toBe(9 * gib)
    expect(fits14g.modelWindowBytes).toBe(12 * gib)
    expect(fits14g.cacheBytes).toBe(
      profileTotalCacheBytes(moeProfile.defaultContext, moeProfile),
    )
    expect(fits14g.draftBytes).toBe(0)
    expect(fits14g.totalBytes).toBe(9 * gib + fits14g.cacheBytes)
    expect(fits14g.fitsModelWindow).toBe(true)
    expect(fits14g.fitsRunnerRam).toBe(true)
    expect(fits14g.fits).toBe(true)
    expect(fits14g.headroomWindowBytes).toBe(3 * gib)
    expect(fits14g.headroomRunnerRamBytes).toBe(14 * gib - fits14g.totalBytes)

    // Without freeRunnerRamBytes, checks the 12 GiB GPA window only.
    const windowOnly = computeRamResidentMoeBudget(moeProfile)
    expect(windowOnly.fitsModelWindow).toBe(true)
    expect(windowOnly.fitsRunnerRam).toBe(true)
    expect(windowOnly.fits).toBe(true)
    expect(windowOnly.headroomRunnerRamBytes).toBeNull()

    // Sigmoid-gated MoE exceeding 12 GiB GPA window fails fitsModelWindow.
    const oversizedProfile: ModelFamilyProfile = Object.freeze({
      ...GEMMA4_PROFILE,
      moe: Object.freeze({
        ...moeConfig,
        routerGating: 'sigmoid',
        hasRouterBias: true,
        maxModelBytes: 13 * gib,
      }),
    })
    const overWindow = computeRamResidentMoeBudget(oversizedProfile, {
      freeRunnerRamBytes: 32 * gib,
    })
    expect(overWindow.fitsModelWindow).toBe(false)
    expect(overWindow.fitsRunnerRam).toBe(true)
    expect(overWindow.fits).toBe(false)
    expect(overWindow.headroomWindowBytes).toBe(-1 * gib)

    // Model fits 12 GiB GPA window, but model + cache + draft exceeds runner RAM.
    const qwenWithDraft = computeRamResidentMoeBudget(QWEN35_PROFILE, {
      modelBytes: 11 * gib,
      freeRunnerRamBytes: 11 * gib + 100 * 1024 ** 2,
    })
    expect(qwenWithDraft.draftBytes).toBe(
      QWEN35_PROFILE.mtp!.expectedBinBytes +
        QWEN35_PROFILE.mtp!.draftCacheBytes,
    )
    expect(qwenWithDraft.fitsModelWindow).toBe(true)
    expect(qwenWithDraft.fitsRunnerRam).toBe(false)
    expect(qwenWithDraft.fits).toBe(false)

    // Excluding draft frees draftBytes from totalBytes.
    const qwenNoDraft = computeRamResidentMoeBudget(QWEN35_PROFILE, {
      modelBytes: 3.5 * gib,
      includeDraft: false,
      freeRunnerRamBytes: 8 * gib,
    })
    expect(qwenNoDraft.draftBytes).toBe(0)
    expect(qwenNoDraft.fits).toBe(true)

    // Invalid context or negative bytes fail cleanly.
    expect(computeRamResidentMoeBudget(moeProfile, { context: 0 }).fits).toBe(
      false,
    )
    expect(
      computeRamResidentMoeBudget(moeProfile, {
        context: moeProfile.context + 1,
      }).fits,
    ).toBe(false)
    expect(
      computeRamResidentMoeBudget(moeProfile, { modelBytes: -1 }).fits,
    ).toBe(false)
    expect(
      computeRamResidentMoeBudget(moeProfile, { freeRunnerRamBytes: -1 }).fits,
    ).toBe(false)
  })

  it('defines and resolves MOE_PROFILE (OLMoE / Qwen3-MoE) and computes its RAM-resident budget', () => {
    const gib = 1024 ** 3
    expect(Object.isFrozen(MOE_PROFILE)).toBe(true)
    expect(Object.isFrozen(MOE_PROFILE.cache)).toBe(true)
    expect(Object.isFrozen(MOE_PROFILE.moe)).toBe(true)
    expect(MODEL_FAMILY_PROFILES.moe).toBe(MOE_PROFILE)
    expect(MOE_PROFILE.id).toBe('moe')
    expect(MOE_PROFILE.kernelFamilyId).toBe(3)
    expect(MOE_PROFILE.displayName).toBe('OLMoE-1B-7B / Qwen3-MoE')
    expect(MOE_PROFILE.context).toBe(4096)
    expect(MOE_PROFILE.defaultContext).toBe(4096)
    expect(MOE_PROFILE.vocabSize).toBe(50_304)
    expect(MOE_PROFILE.prefixCacheAbi).toBe('moe-ram-v1')
    expect(MOE_PROFILE.mtp).toBeNull()
    expect(MOE_PROFILE.cache.fullLayers).toBe(16)
    expect(MOE_PROFILE.cache.localLayers).toBe(0)
    expect(MOE_PROFILE.cache.attnHeads).toBe(16)
    expect(MOE_PROFILE.cache.kvHeads).toBe(16)
    expect(MOE_PROFILE.cache.headDim).toBe(128)
    expect(MOE_PROFILE.cache.kvDim).toBe(2048)
    expect(MOE_PROFILE.cache.headSliceCount).toBe(512)
    expect(MOE_PROFILE.cache.headRowBytes).toBe(256)
    expect(MOE_PROFILE.moe).toEqual({
      numExperts: 64,
      activeExperts: 8,
      expertFfnDim: 1024,
      sharedExpertDim: 0,
      routerGating: 'softmax',
      normTopkProb: false,
      hasRouterBias: false,
      maxModelBytes: 6 * gib,
    })

    // Architecture & family resolution.
    expect(resolveModelFamilyProfile('moe')).toBe(MOE_PROFILE)
    expect(resolveModelFamilyProfile('olmoe')).toBe(MOE_PROFILE)
    expect(resolveModelFamilyProfile('OLMoE')).toBe(MOE_PROFILE)
    expect(resolveModelFamilyProfile('qwen3moe')).toBe(MOE_PROFILE)
    expect(resolveModelFamilyProfile('qwen3_moe')).toBe(MOE_PROFILE)
    expect(resolveModelFamilyProfile('qwen35moe')).toBe(MOE_PROFILE)
    expect(tryResolveModelFamilyProfile('olmoe')).toBe(MOE_PROFILE)
    expect(tryResolveModelFamilyProfile('qwen3moe')).toBe(MOE_PROFILE)
    expect(tryResolveModelFamilyProfile('moe')).toBe(MOE_PROFILE)

    // RAM-resident budget for MOE_PROFILE (6 GiB default model + 512 MiB KV cache).
    const budget = computeRamResidentMoeBudget(MOE_PROFILE, {
      freeRunnerRamBytes: 8 * gib,
    })
    const expectedCache = 16 * 2 * 4096 * 2048 * 2 + 16 * 4096 * 4
    expect(budget.modelBytes).toBe(6 * gib)
    expect(budget.cacheBytes).toBe(expectedCache)
    expect(budget.draftBytes).toBe(0)
    expect(budget.totalBytes).toBe(6 * gib + expectedCache)
    expect(budget.fitsModelWindow).toBe(true)
    expect(budget.fitsRunnerRam).toBe(true)
    expect(budget.fits).toBe(true)
    expect(budget.headroomWindowBytes).toBe(6 * gib)
    expect(budget.headroomRunnerRamBytes).toBe(8 * gib - budget.totalBytes)

    // Runner RAM too tight fails cleanly.
    const tight = computeRamResidentMoeBudget(MOE_PROFILE, {
      freeRunnerRamBytes: 6 * gib,
    })
    expect(tight.fitsModelWindow).toBe(true)
    expect(tight.fitsRunnerRam).toBe(false)
    expect(tight.fits).toBe(false)
  })

  it('supports opt-in Q5_K_M and Q4_K_M Qwen3.5 quant profiles without altering pinned Q6_K defaults', () => {
    expect(DEFAULT_QWEN35_QUANT_ID).toBe('q6_k')
    expect(Object.isFrozen(QWEN35_QUANT_PROFILES)).toBe(true)
    expect(resolveQwen35QuantProfile()).toBe(QWEN35_QUANT_PROFILES.q6_k)
    expect(resolveQwen35QuantProfile('Q6-K')).toBe(QWEN35_QUANT_PROFILES.q6_k)
    expect(resolveQwen35QuantProfile('Q5_K_M')).toBe(
      QWEN35_QUANT_PROFILES.q5_k_m,
    )
    expect(resolveQwen35QuantProfile('q4-k-m')).toBe(
      QWEN35_QUANT_PROFILES.q4_k_m,
    )
    expect(tryResolveQwen35QuantProfile('q3_k_m')).toBeNull()
    expect(() => resolveQwen35QuantProfile('q3_k_m')).toThrow(
      /Unsupported Qwen3\.5 quant profile/,
    )

    // Production Q6_K returns the exact QWEN35_PROFILE reference unchanged.
    expect(applyQwen35QuantProfile(QWEN35_PROFILE, 'q6_k')).toBe(QWEN35_PROFILE)
    expect(applyQwen35QuantProfile(QWEN35_PROFILE, undefined)).toBe(
      QWEN35_PROFILE,
    )

    // Opt-in Q5_K_M and Q4_K_M get isolated prefixCacheAbi and null pinnedModelDigest.
    const q5 = applyQwen35QuantProfile(QWEN35_PROFILE, 'q5_k_m')
    expect(q5.id).toBe('qwen35')
    expect(q5.displayName).toBe('Qwen3.5-4B (Q5_K_M)')
    expect(q5.prefixCacheAbi).toBe('qwen35-4b-q5_k_m-prefix-v5')
    expect(q5.pinnedModelDigest).toBe(
      '8814232b85594dcd46c50e5b8b29324a7efe9e746edbe8a3d1df3d3fce7aad39',
    )
    expect(q5.cache).toBe(QWEN35_PROFILE.cache)
    expect(q5.mtp).toBe(QWEN35_PROFILE.mtp)

    const q4 = applyQwen35QuantProfile(QWEN35_PROFILE, 'q4_k_m')
    expect(q4.displayName).toBe('Qwen3.5-4B (Q4_K_M)')
    expect(q4.prefixCacheAbi).toBe('qwen35-4b-q4_k_m-prefix-v5')
    expect(q4.pinnedModelDigest).toBe(
      '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4',
    )

    // Non-Qwen families ignore Qwen3.5 quant overrides cleanly.
    expect(applyQwen35QuantProfile(GEMMA4_PROFILE, 'q4_k_m')).toBe(
      GEMMA4_PROFILE,
    )
    expect(applyQwen35QuantProfile(MOE_PROFILE, 'q5_k_m')).toBe(MOE_PROFILE)

    // MetalAdapter honors opt-in AIAH_METAL_QUANT_PROFILE.
    const adapterQ5 = new MetalAdapter({
      guestDir: 'unused',
      env: { AIAH_METAL_QUANT_PROFILE: 'q5_k_m' },
    })
    cleanupAdapters.push(adapterQ5)
    expect(adapterQ5.profile.prefixCacheAbi).toBe('qwen35-4b-q5_k_m-prefix-v5')
    expect(adapterQ5.profile.pinnedModelDigest).toBe(
      '8814232b85594dcd46c50e5b8b29324a7efe9e746edbe8a3d1df3d3fce7aad39',
    )
  })

  it('forwards --vocab-cache to TokenizerProcess and falls back cleanly for legacy tokenizer binaries', async () => {
    const seenArgs: Array<readonly string[]> = []
    let attempt = 0
    const tok = await TokenizerProcess.spawn('/bin/tok', '/model.gguf', {
      vocabCachePath: '/tmp/aiah-vocab.cache',
      spawnImpl: (_cmd, args) => {
        seenArgs.push([...args])
        attempt += 1
        if (attempt === 1) {
          // Simulate an older tokenizer binary that rejects --vocab-cache and exits immediately.
          const legacyFail = new FakeTokenizerChild(() => {})
          queueMicrotask(() => {
            legacyFail.exitCode = 2
            legacyFail.stdout.end()
            legacyFail.emit('exit', 2, null)
          })
          return legacyFail
        }
        return new FakeTokenizerChild((line, child) => {
          const req = JSON.parse(line) as Record<string, unknown>
          if (req['op'] === 'ready') {
            child.pushStdout('{"ready":true}\n')
          }
        })
      },
    })
    try {
      expect(seenArgs).toHaveLength(2)
      expect(seenArgs[0]).toEqual([
        '--model',
        '/model.gguf',
        '--vocab-cache',
        '/tmp/aiah-vocab.cache',
      ])
      expect(seenArgs[1]).toEqual(['--model', '/model.gguf'])
    } finally {
      await tok.close()
    }
  })

  it('supports opt-in Q4_K FFN MTP quant profile (q6k_mask=0x1f) while preserving Q6_K default and header validation', async () => {
    expect(DEFAULT_QWEN35_MTP_QUANT_ID).toBe('q6k')
    expect(Object.isFrozen(QWEN35_MTP_QUANT_PROFILES)).toBe(true)
    expect(resolveQwen35MtpQuantProfile()).toBe(QWEN35_MTP_QUANT_PROFILES.q6k)
    expect(resolveQwen35MtpQuantProfile('q6_k')).toBe(
      QWEN35_MTP_QUANT_PROFILES.q6k,
    )
    expect(resolveQwen35MtpQuantProfile('q4k-ffn')).toBe(
      QWEN35_MTP_QUANT_PROFILES.q4k_ffn,
    )
    expect(resolveQwen35MtpQuantProfile('Q4K_FFN')).toBe(
      QWEN35_MTP_QUANT_PROFILES.q4k_ffn,
    )
    expect(resolveQwen35MtpQuantProfile('q4km')).toBe(
      QWEN35_MTP_QUANT_PROFILES.q4km,
    )
    expect(resolveQwen35MtpQuantProfile('q4k')).toBe(
      QWEN35_MTP_QUANT_PROFILES.q4k,
    )
    expect(tryResolveQwen35MtpQuantProfile('q3k')).toBeNull()
    expect(() => resolveQwen35MtpQuantProfile('q3k')).toThrow(
      /Unsupported Qwen3\.5 MTP quant profile/,
    )

    const q4kFfn = QWEN35_MTP_QUANT_PROFILES.q4k_ffn
    expect(q4kFfn.packFlag).toBe('--q4k-ffn')
    expect(q4kFfn.weightType).toBe(12)
    expect(q4kFfn.q6kMask).toBe(0x1f)
    expect(q4kFfn.expectedBinBytes).toBe(80_728_064)
    expect(q4kFfn.isProductionDefault).toBe(false)

    // Default q6k returns QWEN35_PROFILE unchanged; q4k_ffn updates MTP metadata only.
    expect(applyQwen35MtpQuantProfile(QWEN35_PROFILE, 'q6k')).toBe(
      QWEN35_PROFILE,
    )
    const applied = applyQwen35MtpQuantProfile(QWEN35_PROFILE, 'q4k_ffn')
    expect(applied.mtp?.weightType).toBe(12)
    expect(applied.mtp?.q6kMask).toBe(0x1f)
    expect(applied.mtp?.expectedBinBytes).toBe(80_728_064)
    expect(QWEN35_PROFILE.mtp?.expectedBinBytes).toBe(98_975_744)
    expect(applyQwen35MtpQuantProfile(GEMMA4_PROFILE, 'q4k_ffn')).toBe(
      GEMMA4_PROFILE,
    )

    // Verify hasValidMtpBin checks exact magic/version/weightType/q6kMask/totalBytes.
    const dir = makeTempDir('aiah-mtp-hdr-')
    const binPath = join(dir, 'mtp-q4k-ffn.bin')
    const hdr = Buffer.alloc(48)
    hdr.writeUInt32LE(mtpMagic, 0)
    hdr.writeUInt32LE(mtpVersion, 4)
    hdr.writeUInt32LE(q4kFfn.weightType, 32)
    hdr.writeUInt32LE(q4kFfn.q6kMask, 36)
    hdr.writeBigUInt64LE(BigInt(q4kFfn.expectedBinBytes), 40)
    const fd = openSync(binPath, 'w+')
    try {
      ftruncateSync(fd, q4kFfn.expectedBinBytes)
    } finally {
      closeSync(fd)
    }
    writeFileSync(binPath, hdr, { flag: 'r+' })
    expect(await hasValidMtpBin(binPath, q4kFfn)).toBe(true)
    expect(await hasValidMtpBin(binPath, QWEN35_MTP_QUANT_PROFILES.q6k)).toBe(
      false,
    )
    expect(await hasValidMtpBin(binPath, QWEN35_MTP_QUANT_PROFILES.q4km)).toBe(
      false,
    )
  })

  it('resolves and range-downloads opt-in Q5_K_M / Q4_K_M Qwen3.5 GGUFs with revision fallback', async () => {
    const payload = Buffer.from('GGUF-Q5KM-TEST-PAYLOAD-0123456789ABCDEF')
    const q5 = QWEN35_QUANT_PROFILES.q5_k_m
    expect(q5.hfRepo).toBe('unsloth/Qwen3.5-4B-GGUF')
    expect(q5.ggufFilename).toBe('Qwen3.5-4B-Q5_K_M.gguf')
    expect(QWEN35_QUANT_PROFILES.q4_k_m.ggufFilename).toBe(
      'Qwen3.5-4B-Q4_K_M.gguf',
    )

    const seenUrls: string[] = []
    const fakeFetch: typeof fetch = async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      seenUrls.push(`${method} ${url}`)
      if (url.includes(`/tree/${q5.hfRevision}`)) {
        return new Response(null, { status: 404 })
      }
      if (url.includes('/tree/main')) {
        return new Response(
          JSON.stringify([
            {
              type: 'file',
              path: 'Qwen3.5-4B-Q5_K_M.gguf',
              size: payload.byteLength,
            },
          ]),
          { status: 200 },
        )
      }
      if (method === 'HEAD') {
        return new Response(null, { status: 200 })
      }
      const range =
        (init?.headers as Record<string, string> | undefined)?.['Range'] ?? ''
      const m = /^bytes=(\d+)-(\d+)$/.exec(range)
      if (!m) {
        return new Response(null, { status: 400 })
      }
      const start = Number(m[1])
      const end = Number(m[2])
      return new Response(payload.subarray(start, end + 1), {
        status: 206,
        headers: {
          'Content-Range': `bytes ${start}-${end}/${payload.byteLength}`,
        },
      })
    }

    const resolved = await resolveQwen35QuantGguf(q5, fakeFetch)
    expect(resolved.revision).toBe('main')
    expect(resolved.path).toBe('Qwen3.5-4B-Q5_K_M.gguf')
    expect(resolved.size).toBe(payload.byteLength)

    const dir = makeTempDir('aiah-quant-dl-')
    const outPath = join(dir, 'model.gguf')
    const range0Ready = join(dir, 'range0.ready')
    await downloadQwen35QuantGguf(q5, outPath, {
      workers: 2,
      range0ReadyFile: range0Ready,
      fetchImpl: fakeFetch,
    })
    expect(readFileSync(outPath).equals(payload)).toBe(true)
    expect(readFileSync(range0Ready).byteLength).toBe(0)
    expect(seenUrls.some(u => u.includes('/tree/main'))).toBe(true)
  })

  it('preserves Qwen3.5 quantProfile and mtpQuant across tokenizer auto-detection when AIAH_METAL_MODEL_FAMILY is unset', async () => {
    const dir = makeTempDir('aiah-adapter-quant-autodetect-')
    const modelPath = join(dir, 'model.gguf')
    writeFileSync(modelPath, Buffer.alloc(4096))
    const fakeTokenizer = {
      modelInfo: {
        vocabSize: 248_320,
        eogIds: new Set([248_044, 248_046]),
        endoftextId: 248_044,
        endoftextText: '<|endoftext|>',
        endThinkId: 248_069,
        architecture: 'qwen35',
      },
      init: async () => undefined,
      tokenize: async () => [1, 2, 3],
      detokenize: async () => 'ok',
      applyChatTemplate: async () => ({
        prompt: 'p',
        opensThink: false,
      }),
      shortlist: async () => [],
      close: async () => undefined,
    }
    const adapter = new MetalAdapter({
      guestDir: dir,
      model: modelPath,
      env: {
        AIAH_METAL_MODEL_FAMILY: '',
        AIAH_METAL_QUANT_PROFILE: 'q5_k_m',
        AIAH_METAL_MTP_QUANT: 'q4k_ffn',
        AIAH_METAL_WARM_GUEST: '0',
      },
      tokenizer: fakeTokenizer as never,
    })
    try {
      expect(adapter.profile.id).toBe('qwen35')
      expect(adapter.profile.prefixCacheAbi).toBe('qwen35-4b-q5_k_m-prefix-v5')
      expect(adapter.profile.mtp?.weightType).toBe(12)
      expect(adapter.profile.mtp?.q6kMask).toBe(0x1f)
      expect(adapter.profile.mtp?.expectedBinBytes).toBe(80_728_064)

      // Calling init() triggers _applyTokenizerModelInfo() with architecture='qwen35'.
      // It must NOT clobber quantProfile or mtpQuant back to production q6_k/q6k defaults!
      await adapter.init()
      expect(adapter.profile.prefixCacheAbi).toBe('qwen35-4b-q5_k_m-prefix-v5')
      expect(adapter.profile.mtp?.weightType).toBe(12)
      expect(adapter.profile.mtp?.q6kMask).toBe(0x1f)
      expect(adapter.profile.mtp?.expectedBinBytes).toBe(80_728_064)
      expect(adapter.prefixCache.profile.prefixCacheAbi).toBe(
        'qwen35-4b-q5_k_m-prefix-v5',
      )
    } finally {
      await adapter.close()
    }
  })

  it('resolves quant pin paths, validates pin metadata, and prefers verified pin downloads when present', async () => {
    expect(resolveQwen35QuantPinFilename()).toBe('model.pin')
    expect(resolveQwen35QuantPinFilename('q6_k')).toBe('model.pin')
    expect(resolveQwen35QuantPinFilename('Q5_K_M')).toBe('model.q5_k_m.pin')
    expect(resolveQwen35QuantPinFilename('q4-k-m')).toBe('model.q4_k_m.pin')

    // Production Q6_K pin exists on disk; opt-in Q5_K_M / Q4_K_M pins do not exist by default.
    const defaultQ6Pin = resolveQwen35QuantPinPath('q6_k')
    expect(defaultQ6Pin).toMatch(/scripts\/smolmaxxing\/model\.pin$/)
    const defaultQ6Meta = readQuantPinMetadata(defaultQ6Pin!)
    expect(defaultQ6Meta.filename).toBe('Qwen3.5-4B-Q6_K.gguf')
    expect(defaultQ6Meta.rangeCount).toBeGreaterThan(0)
    expect(resolveQwen35QuantPinPath('q5_k_m')).toMatch(
      /scripts\/smolmaxxing\/model\.q5_k_m\.pin$/,
    )
    expect(resolveQwen35QuantPinPath('q4_k_m')).toMatch(
      /scripts\/smolmaxxing\/model\.q4_k_m\.pin$/,
    )

    // When a quant pin exists in smolmaxxingDir, downloadOrFetchQuantGguf uses verified pin download.
    const dir = makeTempDir('aiah-quant-pin-')
    const fakePinPath = join(dir, 'model.q5_k_m.pin')
    const fakeDigest = 'a'.repeat(64)
    const fakeChunkDigest = 'b'.repeat(64)
    writeFileSync(
      fakePinPath,
      `${[
        'unsloth/Qwen3.5-4B-GGUF',
        'e87f176479d0855a907a41277aca2f8ee7a09523',
        'Qwen3.5-4B-Q5_K_M.gguf',
        fakeDigest,
        '64',
        'ranges 64 4',
        fakeChunkDigest,
      ].join('\n')}\n`,
    )
    expect(resolveQwen35QuantPinPath('q5_k_m', dir)).toBe(fakePinPath)
    expect(resolveQwen35QuantPinPath('q4_k_m', dir)).toBeNull()
    const parsedMeta = readQuantPinMetadata(fakePinPath)
    expect(parsedMeta).toEqual({
      repo: 'unsloth/Qwen3.5-4B-GGUF',
      revision: 'e87f176479d0855a907a41277aca2f8ee7a09523',
      filename: 'Qwen3.5-4B-Q5_K_M.gguf',
      digest: fakeDigest,
      size: 64,
      rangeSize: 64,
      workers: 4,
      rangeCount: 1,
    })

    const outPath = join(dir, 'q5.gguf')
    const downloadSpy = vi.fn(async () => {})
    const pinResult = await downloadOrFetchQuantGguf(
      QWEN35_QUANT_PROFILES.q5_k_m,
      outPath,
      {
        smolmaxxingDir: dir,
        workers: 8,
        downloadPinImpl: downloadSpy as never,
      },
    )
    expect(pinResult).toEqual({ source: 'pin', pinPath: fakePinPath })
    expect(downloadSpy).toHaveBeenCalledWith(fakePinPath, outPath, {
      groupRanges: 2,
      workers: 8,
    })

    // Without a Q4_K_M pin file, downloadOrFetchQuantGguf falls back to HF API resolution.
    const payload = Buffer.from('GGUF-Q4KM-FALLBACK')
    const fakeFetch: typeof fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/tree/')) {
        return new Response(
          JSON.stringify([
            {
              type: 'file',
              path: 'Qwen3.5-4B-Q4_K_M.gguf',
              size: payload.byteLength,
            },
          ]),
          { status: 200 },
        )
      }
      if (init?.method === 'HEAD') {
        return new Response(null, { status: 200 })
      }
      return new Response(payload, { status: 206 })
    }
    const q4Out = join(dir, 'q4.gguf')
    const hfResult = await downloadOrFetchQuantGguf(
      QWEN35_QUANT_PROFILES.q4_k_m,
      q4Out,
      {
        smolmaxxingDir: dir,
        workers: 2,
        fetchImpl: fakeFetch,
      },
    )
    expect(hfResult).toEqual({ source: 'hf', pinPath: null })
    expect(readFileSync(q4Out).equals(payload)).toBe(true)

    // Mismatched filename inside a quant pin file is rejected before downloading.
    const badPinPath = join(dir, 'model.q4_k_m.pin')
    writeFileSync(
      badPinPath,
      `${[
        'unsloth/Qwen3.5-4B-GGUF',
        'e87f176479d0855a907a41277aca2f8ee7a09523',
        'Qwen3.5-4B-Q6_K.gguf',
        fakeDigest,
        '64',
        'ranges 64 4',
        fakeChunkDigest,
      ].join('\n')}\n`,
    )
    await expect(
      downloadOrFetchQuantGguf(QWEN35_QUANT_PROFILES.q4_k_m, q4Out, {
        smolmaxxingDir: dir,
        downloadPinImpl: downloadSpy as never,
      }),
    ).rejects.toThrow(/does not match quant profile q4_k_m/)
  })
})
