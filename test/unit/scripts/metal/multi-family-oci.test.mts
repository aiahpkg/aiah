import { createHash } from 'node:crypto'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { gunzipSync } from 'node:zlib'
import { afterEach, describe, expect, it } from 'vitest'

import {
  buildOciImageFromGuestDir,
  defaultOciTagForFamily,
  publishOciImage,
} from '../../../../scripts/boot/metal/publish-oci.mts'
import {
  CliError,
  parseCliArgs,
} from '../../../../scripts/boot/metal/serve.mts'
import { MetalAdapter } from '../../../../scripts/boot/metal/serve/adapter.mts'
import {
  guestPinFileForFamily,
  stageFamilyGuest,
} from '../../../../scripts/boot/metal/stage.mts'

describe('multi-family OCI packaging, staging, and persistent serve wiring (gemma4 & moe)', () => {
  const tempDirs: string[] = []

  afterEach(() => {
    while (tempDirs.length > 0) {
      rmSync(tempDirs.pop()!, { recursive: true, force: true })
    }
  })

  it.each([
    ['gemma4', 'gemma4-metal', 'gemma4-e2b-prefix-v1', 'LICENSE-gemma4'],
    ['moe', 'moe-metal', 'moe-ram-v1', 'LICENSE-olmoe'],
  ] as const)(
    'packages %s as a deterministic 2-layer OCI guest with family annotations and no MTP requirement',
    async (family, expectedTag, expectedPrefixAbi, familyLicense) => {
      const work = mkdtempSync(join(tmpdir(), `aiah-oci-${family}-`))
      tempDirs.push(work)

      const modelSha = 'b'.repeat(64)
      writeFileSync(
        join(work, 'aiah-metal.elf'),
        Buffer.concat([Buffer.from('\x7fELF'), Buffer.alloc(64, 7)]),
      )
      writeFileSync(join(work, 'LICENSE'), 'MIT\n', 'utf8')
      writeFileSync(join(work, familyLicense), `${family} license\n`, 'utf8')
      writeFileSync(join(work, 'model.sha256'), `${modelSha}\n`, 'utf8')
      writeFileSync(
        join(work, 'aiah-metal-tokenizer'),
        Buffer.from('#!/bin/sh\necho tok\n'),
      )

      expect(defaultOciTagForFamily(family)).toBe(expectedTag)
      expect(guestPinFileForFamily(family)).toBe(`guest-${family}.pin`)

      const built = await buildOciImageFromGuestDir(work, {}, { family })
      expect(built.family).toBe(family)
      expect(built.layers).toHaveLength(2)
      expect(built.mtpSha256).toBeUndefined()

      const manifest = JSON.parse(built.manifestBytes.toString('utf8')) as {
        annotations?: Record<string, string>
      }
      expect(manifest.annotations?.['org.aiah.model.family']).toBe(family)
      expect(manifest.annotations?.['org.aiah.prefix.abi']).toBe(
        expectedPrefixAbi,
      )
      expect(manifest.annotations?.['org.aiah.model.sha256']).toBe(modelSha)

      const layer0Tar = gunzipSync(built.layers[0]!.blobBytes).toString('utf8')
      expect(layer0Tar).toContain('model-family.txt')
      expect(layer0Tar).toContain(familyLicense)

      const dry = await publishOciImage({
        guestDir: work,
        repo: 'aiahpkg/aiah-llama',
        family,
        dryRun: true,
      })
      expect(dry.pin.split(' ')).toHaveLength(4)
      expect(dry.digest).toBe(built.manifestDigest)
    },
  )

  it('stages gemma4 and moe local GGUFs with model.sha256 and model-family.json', async () => {
    const work = mkdtempSync(join(tmpdir(), 'aiah-stage-family-'))
    tempDirs.push(work)

    const ggufPath = join(work, 'dummy.gguf')
    const payload = Buffer.from('GGUF\x03\x00\x00\x00dummy-model-weights')
    writeFileSync(ggufPath, payload)
    const expectedSha = createHash('sha256').update(payload).digest('hex')

    const guestDir = join(work, 'guest-moe')
    const staged = await stageFamilyGuest(
      guestDir,
      ggufPath,
      'moe',
      async dir => {
        writeFileSync(join(dir, 'aiah-metal.elf'), Buffer.from('\x7fELF'))
      },
    )

    expect(staged.family).toBe('moe')
    expect(staged.modelSha256).toBe(expectedSha)
    expect(staged.modelBytes).toBe(payload.length)
    expect(readFileSync(join(guestDir, 'model.sha256'), 'utf8').trim()).toBe(
      expectedSha,
    )
    const meta = JSON.parse(
      readFileSync(join(guestDir, 'model-family.json'), 'utf8'),
    ) as { family: string; prefixCacheAbi: string; modelSha256: string }
    expect(meta).toMatchObject({
      family: 'moe',
      prefixCacheAbi: 'moe-ram-v1',
      modelSha256: expectedSha,
    })
  })

  it('parses serve.mts --model-family and --repack-q4-0 flags with per-family context bounds', () => {
    const gemmaArgs = parseCliArgs([
      '--guest-dir',
      '/tmp/guest',
      '--model',
      '/tmp/gemma4.gguf',
      '--tokenizer-bin',
      '/tmp/tok',
      '--model-family',
      'gemma4',
      '--repack-q4-0',
      '--context',
      '8192',
    ])
    expect(gemmaArgs.modelFamily).toBe('gemma4')
    expect(gemmaArgs.repackQ4_0).toBe(true)
    expect(gemmaArgs.context).toBe(8192)

    const moeArgs = parseCliArgs([
      '--guest-dir',
      '/tmp/guest',
      '--model',
      '/tmp/olmoe.gguf',
      '--tokenizer-bin',
      '/tmp/tok',
      '--model-family',
      'moe',
      '--no-repack-q4-0',
    ])
    expect(moeArgs.modelFamily).toBe('moe')
    expect(moeArgs.repackQ4_0).toBe(false)
    expect(moeArgs.context).toBe(4096)

    // MoE context limit is 4096; 8192 must be rejected cleanly.
    expect(() =>
      parseCliArgs([
        '--guest-dir',
        '/tmp/guest',
        '--model',
        '/tmp/olmoe.gguf',
        '--tokenizer-bin',
        '/tmp/tok',
        '--model-family',
        'moe',
        '--context',
        '8192',
      ]),
    ).toThrow(CliError)

    // Environment AIAH_METAL_MODEL_FAMILY=moe also enforces MoE's 4096 context ceiling.
    expect(() =>
      parseCliArgs(
        [
          '--guest-dir',
          '/tmp/guest',
          '--model',
          '/tmp/olmoe.gguf',
          '--tokenizer-bin',
          '/tmp/tok',
          '--context',
          '8192',
        ],
        { AIAH_METAL_MODEL_FAMILY: 'moe' },
      ),
    ).toThrow(CliError)

    // Mutually exclusive repack flags throw CliError.
    expect(() =>
      parseCliArgs([
        '--guest-dir',
        '/tmp/guest',
        '--model',
        '/tmp/olmoe.gguf',
        '--tokenizer-bin',
        '/tmp/tok',
        '--repack-q4-0',
        '--no-repack-q4-0',
      ]),
    ).toThrow(CliError)
  })

  it('configures MetalAdapter modelFamily and automatic --repack-q4-0 gating for gemma4/moe only', () => {
    const baseOpts = {
      guestDir: '/tmp/guest',
      tokenizerBin: '/tmp/tok',
      model: '/tmp/model.gguf',
      startWarmGuest: false,
      env: {},
    }
    const qwen = new MetalAdapter({ ...baseOpts, modelFamily: 'qwen35' })
    const gemma4 = new MetalAdapter({ ...baseOpts, modelFamily: 'gemma4' })
    const moe = new MetalAdapter({ ...baseOpts, modelFamily: 'moe' })
    const moeNoRepack = new MetalAdapter({
      ...baseOpts,
      modelFamily: 'moe',
      repackQ4_0: false,
    })

    expect(qwen.modelFamily).toBe('qwen35')
    expect(gemma4.modelFamily).toBe('gemma4')
    expect(moe.modelFamily).toBe('moe')

    // Access internal kvm feature args to verify exact gating without spawning KVM.
    const argsOf = (a: MetalAdapter) =>
      (a as unknown as { _kvmFeatureArgs: string[] })._kvmFeatureArgs
    expect(argsOf(qwen)).not.toContain('--repack-q4-0')
    expect(argsOf(gemma4)).toContain('--repack-q4-0')
    expect(argsOf(moe)).toContain('--repack-q4-0')
    expect(argsOf(moeNoRepack)).not.toContain('--repack-q4-0')

    // Auto-detected gemma4/moe family via GGUF tokenizer info also enables --repack-q4-0.
    const autoAdapter = new MetalAdapter({
      ...baseOpts,
      tokenizer: {
        modelInfo: {
          architecture: 'olmoe',
          vocabSize: 50_304,
          eogIds: new Set([50_279]),
          endoftextId: 50_279,
          endoftextText: '<|endoftext|>',
          endThinkId: null,
        },
        request: async () => ({}),
        close: async () => undefined,
      } as unknown as ConstructorParameters<
        typeof MetalAdapter
      >[0]['tokenizer'],
    })
    ;(
      autoAdapter as unknown as { _applyTokenizerModelInfo: () => void }
    )._applyTokenizerModelInfo()
    expect(autoAdapter.modelFamily).toBe('moe')
    expect(argsOf(autoAdapter)).toContain('--repack-q4-0')
  })

  it('preserves 2 MiB THP backing in aiah-kvm.c during Q4_0/Q6_K repacking (no MAP_PRIVATE file CoW)', () => {
    const kvmSource = readFileSync(
      fileURLToPath(
        new URL('../../../../scripts/boot/metal/aiah-kvm.c', import.meta.url),
      ),
      'utf8',
    )
    // Must always map model_fd read-only MAP_SHARED (never writable MAP_PRIVATE
    // file CoW, which splits 2 MiB hugepages into 4 KiB PTEs and triggers KVM
    // 4 KiB EPT storms during prefill and cold-expert MoE decode).
    expect(kvmSource).not.toMatch(
      /need_repack\s*\?\s*MAP_PRIVATE\s*:\s*MAP_SHARED/,
    )
    expect(kvmSource).toContain('MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED')
    expect(kvmSource).toContain('MADV_HUGEPAGE')
    expect(kvmSource).toContain('MADV_COLLAPSE')
    expect(kvmSource).toContain('REPACK_HUGE_PAGE_BYTES')
    expect(kvmSource).toContain('--repack-in-place')
    expect(kvmSource).toContain('--repack-cache')
    expect(kvmSource).toContain('try_open_repack_cache_hit')
    expect(kvmSource).toContain('build_repack_cache_atomic')
    expect(kvmSource).toContain('repack_gguf_in_place_shared')

    const repackHeader = readFileSync(
      fileURLToPath(
        new URL(
          '../../../../scripts/boot/metal/kernel/q4_0_repack.h',
          import.meta.url,
        ),
      ),
      'utf8',
    )
    expect(repackHeader).toContain('_mm256_stream_si256')
    expect(repackHeader).toContain('_mm_sfence()')
    expect(repackHeader).toContain('q4_0_repack_matrix_to_4x8_inplace')
  })

  it('uses sparse V2 non-zero bitmaps, 2 MiB anon_thp CoW restore, deferred guest-ready on save, and idle-window EPT prefault in aiah-kvm.c', () => {
    const kvmSource = readFileSync(
      fileURLToPath(
        new URL('../../../../scripts/boot/metal/aiah-kvm.c', import.meta.url),
      ),
      'utf8',
    )
    // Sparse V2 snapshot bitmap & swap-safe pagemap skipping keep warm-ready
    // snapshot writes ~35 MiB instead of 3 GiB of zeros and let --snapshot-cow
    // map low_ram, cache_ptr, and draft_cache_ptr onto 2 MiB anon_thp.
    expect(kvmSource).toContain('SNAPSHOT_V2_FLAG_HAS_NONZERO_BITMAP')
    expect(kvmSource).toContain('SNAPSHOT_V2_BITMAP_OFFSET')
    expect(kvmSource).toContain('write_sparse_snapshot_region')
    expect(kvmSource).toContain('map_cow_snapshot_region_v2')
    expect(kvmSource).toContain('run_snapshot_read_workers')
    expect(kvmSource).toContain('open_cow_snapshot_header_v2')

    // Defer guest-ready until save_ram_snapshot_v2 finishes on outl(0, 0xf5) so
    // serialReq0 never stalls on snapshot writeback and the file exists atomically.
    // On abnormal stop, flush only partial diagnostic output (never a false guest-ready).
    expect(kvmSource).toContain('g_defer_guest_ready')
    expect(kvmSource).toContain('emit_deferred_guest_ready')
    expect(kvmSource).toContain('flush_deferred_stdout_partial')
    expect(kvmSource).toMatch(
      /save_ram_snapshot_v2\([\s\S]*?g_snapshot_saved_at_ready = 1;[\s\S]*?emit_deferred_guest_ready\(\);/,
    )

    // Guard against stale non-zero bytes in non-anonymous buffers, dangling read tasks
    // on partial allocation failure, cumulative preload budget overflow, and unbounded
    // EAGAIN spinning in parallel multi-vCPU KVM_PRE_FAULT_MEMORY.
    expect(kvmSource).toContain('zero_backed_limit')
    expect(kvmSource).toContain('saved_num_tasks')
    expect(kvmSource).toContain('eagain_no_progress')
    expect(kvmSource).toContain(
      'pthread_kill(g_cow_prefault.workers[i].thread, SIGUSR1)',
    )
    expect(kvmSource).toContain('g_vcpus[i].vcpu_fd')
    expect(kvmSource).toContain('cow_prefault_wait_ap_ready')
    expect(kvmSource).toContain('g_idle_parked_mask')
    expect(kvmSource).not.toContain('worker_id == 0 || (err != EBUSY')
    expect(kvmSource).toContain('model_next_off')
    expect(kvmSource).toContain('draft_next_off')
    expect(kvmSource).toContain('cow_prefault_chunk_kvm')
    expect(kvmSource).toContain('cow_prefault_chunk_madv')

    // Idle-window background EPT prefaulting starts ONLY inside
    // persistent_wait_for_go() (after guest-ready) and joins before returning to KVM_RUN.
    expect(kvmSource).toContain('KVM_CAP_PRE_FAULT_MEMORY')
    expect(kvmSource).toContain('KVM_PRE_FAULT_MEMORY')
    expect(kvmSource).toContain('start_cow_prefault_if_needed')
    expect(kvmSource).toContain('stop_cow_prefault')
    expect(kvmSource).toMatch(
      /persistent_wait_for_go[\s\S]*?start_cow_prefault_if_needed\(\);[\s\S]*?stop_cow_prefault\(\);/,
    )
  })

  it('parses and forwards --repack-in-place and --repack-cache CLI/env options', () => {
    const dir = mkdtempSync(join(tmpdir(), 'aiah-repack-cli-'))
    tempDirs.push(dir)
    const model = join(dir, 'model.gguf')
    writeFileSync(model, 'GGUF')
    const cacheFile = join(dir, 'model.4x8.cache.gguf')

    const baseArgs = [
      '--guest-dir',
      dir,
      '--model',
      model,
      '--tokenizer-bin',
      join(dir, 'aiah-metal-tokenizer'),
    ]

    const parsedInPlace = parseCliArgs([
      ...baseArgs,
      '--model-family',
      'gemma4',
      '--repack-in-place',
    ])
    expect(parsedInPlace.repackInPlace).toBe(true)
    expect(parsedInPlace.repackCache).toBeNull()

    const parsedCache = parseCliArgs([
      ...baseArgs,
      '--model-family',
      'moe',
      '--repack-cache',
      cacheFile,
    ])
    expect(parsedCache.repackInPlace).toBeUndefined()
    expect(parsedCache.repackCache).toBe(cacheFile)

    expect(() =>
      parseCliArgs([
        ...baseArgs,
        '--repack-in-place',
        '--repack-cache',
        cacheFile,
      ]),
    ).toThrow(CliError)

    expect(() => parseCliArgs([...baseArgs, '--repack-cache', ''])).toThrow(
      CliError,
    )

    const argsOf = (adapter: MetalAdapter) =>
      (adapter as unknown as { _kvmFeatureArgs: string[] })._kvmFeatureArgs

    const inPlaceAdapter = new MetalAdapter({
      guestDir: dir,
      tokenizerBin: join(dir, 'aiah-metal-tokenizer'),
      model,
      modelFamily: 'gemma4',
      repackInPlace: true,
      startWarmGuest: false,
      env: {},
    })
    expect(argsOf(inPlaceAdapter)).toContain('--repack-q4-0')
    expect(argsOf(inPlaceAdapter)).toContain('--repack-in-place')
    expect(argsOf(inPlaceAdapter)).not.toContain('--repack-cache')

    const cacheAdapter = new MetalAdapter({
      guestDir: dir,
      tokenizerBin: join(dir, 'aiah-metal-tokenizer'),
      model,
      modelFamily: 'moe',
      repackCachePath: cacheFile,
      startWarmGuest: false,
      env: {},
    })
    const cacheArgs = argsOf(cacheAdapter)
    expect(cacheArgs).toContain('--repack-q4-0')
    expect(cacheArgs).toContain('--repack-cache')
    expect(cacheArgs[cacheArgs.indexOf('--repack-cache') + 1]).toBe(cacheFile)
    expect(cacheArgs).not.toContain('--repack-in-place')

    const envInPlaceAdapter = new MetalAdapter({
      guestDir: dir,
      tokenizerBin: join(dir, 'aiah-metal-tokenizer'),
      model,
      modelFamily: 'gemma4',
      startWarmGuest: false,
      env: { AIAH_METAL_REPACK_IN_PLACE: '1' },
    })
    expect(argsOf(envInPlaceAdapter)).toContain('--repack-in-place')

    const envCacheAdapter = new MetalAdapter({
      guestDir: dir,
      tokenizerBin: join(dir, 'aiah-metal-tokenizer'),
      model,
      modelFamily: 'moe',
      startWarmGuest: false,
      env: { AIAH_METAL_REPACK_CACHE: cacheFile },
    })
    expect(argsOf(envCacheAdapter)).toContain('--repack-cache')
  })

  it('extends single-request grammar-forced lm_skip_mask and single-slot/full-skip fast paths across qwen35, gemma4, moe, and main.c', () => {
    const readKernel = (name: string) =>
      readFileSync(
        fileURLToPath(
          new URL(
            `../../../../scripts/boot/metal/kernel/${name}`,
            import.meta.url,
          ),
        ),
        'utf8',
      )
    const qwenSource = readKernel('qwen35.c')
    const gemmaSource = readKernel('gemma4.c')
    const moeSource = readKernel('moe_model.c')
    const mainSource = readKernel('main.c')

    // Qwen3.5 generalizes single-unforced-slot fast path + skips prepare_q8 on forced slots.
    expect(qwenSource).toContain('mfb_single_lm_slot')
    expect(qwenSource).toContain(
      '(unforced_mask & (unforced_mask - 1ull)) == 0ull',
    )
    expect(qwenSource).toContain(
      'uint64_t forced_skip = mv_lm_forced_skip_mask;',
    )

    // Gemma 4 and MoE single-request model_forward_batch_spec honor mv_lm_forced_skip_mask
    // with full LM-head skip (mode = 0), single-unforced-slot (mode = 1), and partial slot_prune.
    for (const src of [gemmaSource, moeSource]) {
      expect(src).toContain(
        'uint64_t lm_skip = mv_lm_forced_skip_mask & batch_mask;',
      )
      expect(src).toContain('single_lm_slot')
      expect(src).toContain('(unforced_mask & (unforced_mask - 1ull)) == 0ull')
      expect(src).toContain('& ~lm_skip')
    }

    // main.c wires grammar_forced_mask, truncated grammar_bonus_tok, and EOG bonus-slot skip
    // across both Qwen3.5 and Gemma4/MoE single-request spec_verify loops.
    expect(
      mainSource.match(/grammar_bonus_tok/g)?.length ?? 0,
    ).toBeGreaterThanOrEqual(4)
    expect(
      mainSource.match(/applied_grammar_bonus/g)?.length ?? 0,
    ).toBeGreaterThanOrEqual(6)
    expect(
      mainSource.match(/!applied_grammar_bonus && !ignore_eos/g)?.length ?? 0,
    ).toBe(2)
    expect(
      mainSource.match(
        /from_grammar_draft && k == 1u && accepted\[0\] != draft\[0\]/g,
      )?.length ?? 0,
    ).toBe(2)
    expect(
      mainSource.match(/mv_lm_forced_skip_mask = forced_mask;/g)?.length ?? 0,
    ).toBe(2)
  })
})
