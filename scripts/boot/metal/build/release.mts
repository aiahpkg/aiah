// Publisher entry point. Normal launches always consume the GHCR pin.
// Builds the bare-metal guest kernel for the configured model family
// (AIAH_MODEL_FAMILY=qwen35 by default; gemma4 and moe optional) with section GC
// so unused model families and quantizations emit zero bytes into the ELF.
import { execFile } from 'node:child_process'
import { accessSync, constants } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { delimiter, join, resolve } from 'node:path'
import { promisify } from 'node:util'
import { fileURLToPath } from 'node:url'
import {
  handleDryRunFlag,
  isMainModule,
  runMain,
} from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Cross-compile and stage the freestanding bare-metal guest kernel ELF for qwen35, gemma4, or moe.',
  help: 'Usage: node scripts/boot/metal/build/release.mts <dir> [--family qwen35|gemma4|moe] [--model GGUF] [--elf-only] [--dry-run] [--json]',
  category: 'metal',
  tags: [
    'metal',
    'build',
    'release',
    'elf',
    'kernel',
    'qwen35',
    'gemma4',
    'moe',
  ],
  json: 'native',
  mutates: true,
}
import { resolveModelFamilyProfile } from '../serve/model-profile.mts'
import type { ModelFamilyId } from '../serve/model-profile.mts'
import {
  stageFamilyGuest,
  stageGuest,
  cacheMapBytes,
  modelBase,
  modelBytes,
  ramSize,
  samplerLogitsBase,
  samplerSyncBase,
  tokenBase,
} from '../stage.mts'
const execute = promisify(execFile)
const source = fileURLToPath(new URL('..', import.meta.url))

function findTool(candidates: readonly string[]): string {
  const pathDirs = (process.env.PATH ?? '').split(delimiter).filter(Boolean)
  for (const name of candidates) {
    for (const dir of pathDirs) {
      try {
        accessSync(join(dir, name), constants.X_OK)
        return name
      } catch {
        // continue searching PATH
      }
    }
  }
  return candidates[candidates.length - 1]!
}

export type MetalModelFamily = ModelFamilyId

export async function buildGuest(
  dir: string,
  family: MetalModelFamily = (process.env.AIAH_METAL_MODEL_FAMILY as
    | MetalModelFamily
    | undefined) ?? 'qwen35',
) {
  const profile = resolveModelFamilyProfile(family)
  const compile = [
    '--target=x86_64-none-elf',
    '-O3',
    '-mtune=icelake-server',
    '-falign-loops=32',
    '-falign-functions=64',
    '-fno-math-errno',
    '-fno-trapping-math',
    '-ffp-contract=off',
    '-mssse3',
    '-mfpmath=sse',
    '-ffreestanding',
    '-ffunction-sections',
    '-fdata-sections',
    '-DAIAH_MODEL_FAMILY=' + profile.kernelFamilyId,
    '-DMODEL_BASE=' + modelBase + 'ull',
    '-DMODEL_BYTES=' + modelBytes + 'ull',
    '-DMODEL_CONTEXT=' + profile.context,
    '-DRAM_BYTES=' + ramSize + 'ull',
    '-DCACHE_MAP_BYTES=' + cacheMapBytes + 'ull',
    '-DTOKEN_BASE=' + tokenBase + 'u',
    '-DSAMPLER_LOGITS_BASE=' + samplerLogitsBase + 'u',
    '-DSAMPLER_SYNC_BASE=' + samplerSyncBase + 'u',
    '-DMODEL_VOCAB=' + profile.vocabSize,
    '-fno-pic',
    '-fno-stack-protector',
  ]
  const objects: ReadonlyArray<readonly [string, string, readonly string[]]> =
    profile.id === 'qwen35'
      ? [
          ['entry.S', 'entry.S.o', []],
          [
            'kernel/quant_avx512.c',
            'quant_avx512.c.o',
            ['-DAIAH_MULTI_TU=1', '-DAIAH_TU_QUANT_AVX512=1'],
          ],
          [
            'kernel/quant_amx.c',
            'quant_amx.c.o',
            [
              '-DAIAH_MULTI_TU=1',
              '-DAIAH_TU_QUANT_AMX=1',
              '-mtune=sapphirerapids',
            ],
          ],
          [
            'kernel/quant_avx2.c',
            'quant_avx2.c.o',
            ['-DAIAH_MULTI_TU=1', '-DAIAH_TU_QUANT_AVX2=1', '-mtune=znver3'],
          ],
          [
            'kernel/qwen35_tu.c',
            'qwen35_tu.c.o',
            ['-DAIAH_MULTI_TU=1', '-DAIAH_TU_QWEN35=1'],
          ],
          [
            'kernel/main.c',
            'main.c.o',
            ['-DAIAH_MULTI_TU=1', '-DAIAH_TU_MAIN=1'],
          ],
        ]
      : [
          ['entry.S', 'entry.S.o', []],
          ['kernel/main.c', 'main.c.o', []],
        ]
  await Promise.all(
    objects.map(([srcFile, objFile, extraFlags]) =>
      execute(
        'clang',
        [
          ...compile,
          ...extraFlags,
          '-c',
          join(source, srcFile),
          '-o',
          join(dir, objFile),
        ],
        {},
      ),
    ),
  )
  const linker = findTool(['ld.lld', 'ld'])
  const objcopy = findTool(['llvm-objcopy', 'objcopy'])
  await execute(
    linker,
    [
      '-m',
      'elf_x86_64',
      '-e',
      '_start',
      '--gc-sections',
      ...(linker === 'ld'
        ? ['-z', 'max-page-size=0x1000', '--build-id=none']
        : []),
      '--defsym=model_base=' + modelBase,
      '--defsym=token_base=' + tokenBase,
      '--defsym=sampler_logits=' + samplerLogitsBase,
      '--defsym=sampler_sync=' + samplerSyncBase,
      '-T',
      join(source, 'guest.ld'),
      '-o',
      'aiah64.elf',
      ...objects.map(([, objFile]) => objFile),
    ],
    { cwd: dir },
  )
  await execute(objcopy, ['-O', 'elf32-i386', 'aiah64.elf', 'aiah-metal.elf'], {
    cwd: dir,
  })
}
export async function buildFamilyGuestDir(
  dir: string,
  family: MetalModelFamily,
  options?: { readonly modelPath?: string | undefined } | undefined,
): Promise<void> {
  const profile = resolveModelFamilyProfile(family)
  const resolvedDir = resolve(dir)
  if (options?.modelPath) {
    await stageFamilyGuest(
      resolvedDir,
      options.modelPath,
      profile.id,
      buildGuest,
    )
    return
  }
  await mkdir(resolvedDir, { recursive: true })
  await buildGuest(resolvedDir, profile.id)
  await writeFile(
    join(resolvedDir, 'model-family.txt'),
    `${profile.id}\n`,
    'utf8',
  )
}

function parseReleaseCliArgs(args: readonly string[]): {
  dir: string
  family: MetalModelFamily
  modelPath: string | undefined
  elfOnly: boolean
} {
  let dir: string | undefined
  let family: MetalModelFamily =
    (process.env.AIAH_METAL_MODEL_FAMILY as MetalModelFamily | undefined) ??
    'qwen35'
  let modelPath: string | undefined
  let elfOnly = false
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!
    if (arg === '--family') {
      family = resolveModelFamilyProfile(args[++i] ?? '').id
    } else if (arg === '--model') {
      modelPath = args[++i] ?? ''
    } else if (arg === '--elf-only') {
      elfOnly = true
    } else if (!arg.startsWith('-') && !dir) {
      dir = arg
    } else {
      throw new Error(
        'Usage: release.mts NEW_DIRECTORY [--family qwen35|gemma4|moe] [--model GGUF] [--elf-only]',
      )
    }
  }
  if (!dir) {
    throw new Error(
      'Usage: release.mts NEW_DIRECTORY [--family qwen35|gemma4|moe] [--model GGUF] [--elf-only]',
    )
  }
  return { dir, family, modelPath, elfOnly }
}

if (isMainModule(import.meta.url)) {
  await runMain(async () => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return
    }
    const { dir, family, modelPath, elfOnly } = parseReleaseCliArgs(
      process.argv.slice(2),
    )
    if (elfOnly || modelPath || family !== 'qwen35') {
      await buildFamilyGuestDir(
        resolve(dir),
        family,
        modelPath ? { modelPath } : {},
      )
    } else {
      await stageGuest(resolve(dir), undefined, targetDir =>
        buildGuest(targetDir, family),
      )
    }
  }, SCRIPT_META)
}
