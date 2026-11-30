// Publisher entry point. Normal launches always consume the GHCR pin.
import { execFile } from 'node:child_process'
import { join, resolve } from 'node:path'
import { promisify } from 'node:util'
import { fileURLToPath } from 'node:url'
import { isMainModule } from '../../../../src/is-main-module.mts'
import {
  stageGuest,
  cacheMapBytes,
  maxContext,
  modelBase,
  modelBytes,
  ramSize,
  samplerLogitsBase,
  samplerSyncBase,
  tokenBase,
  vocab,
} from '../stage.mts'
const execute = promisify(execFile)
const source = fileURLToPath(new URL('..', import.meta.url))
export async function buildGuest(dir: string) {
  const compile = [
    '--target=x86_64-none-elf',
    '-O3',
    '-ffast-math',
    '-ffp-contract=off',
    '-mssse3',
    '-mfpmath=sse',
    '-ffreestanding',
    '-DMODEL_BASE=' + modelBase + 'u',
    '-DMODEL_BYTES=' + modelBytes + 'u',
    '-DMODEL_CONTEXT=' + maxContext,
    '-DRAM_BYTES=' + ramSize + 'ull',
    '-DCACHE_MAP_BYTES=' + cacheMapBytes,
    '-DCACHE_LOW_START=' +
      Math.ceil((modelBase + modelBytes) / (2 * 1024 ** 2)) * (2 * 1024 ** 2),
    '-DTOKEN_BASE=' + tokenBase + 'u',
    '-DSAMPLER_LOGITS_BASE=' + samplerLogitsBase + 'u',
    '-DSAMPLER_SYNC_BASE=' + samplerSyncBase + 'u',
    '-DMODEL_VOCAB=' + vocab,
    '-fno-pic',
    '-fno-stack-protector',
  ]
  for (const file of ['entry.S', 'gemma.c']) {
    await execute(
      'clang',
      [...compile, '-c', join(source, file), '-o', join(dir, file + '.o')],
      {},
    )
  }
  await execute(
    'ld.lld',
    [
      '-m',
      'elf_x86_64',
      '-e',
      '_start',
      '--defsym=model_base=' + modelBase,
      '--defsym=token_base=' + tokenBase,
      '--defsym=sampler_logits=' + samplerLogitsBase,
      '--defsym=sampler_sync=' + samplerSyncBase,
      '-T',
      join(source, 'guest.ld'),
      '-o',
      'gemma64.elf',
      'entry.S.o',
      'gemma.c.o',
    ],
    { cwd: dir },
  )
  await execute(
    'llvm-objcopy',
    ['-O', 'elf32-i386', 'gemma64.elf', 'gemma.elf'],
    { cwd: dir },
  )
}
if (isMainModule(import.meta.url)) {
  const [dir] = process.argv.slice(2)
  if (!dir || process.argv.length !== 3) {
    throw new Error('build-release.mts NEW_DIRECTORY')
  }
  await stageGuest(resolve(dir), undefined, buildGuest)
}
