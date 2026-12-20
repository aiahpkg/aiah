// Build the host codec daemon (tokenization, chat templates, GBNF grammar, and sampling).
import { execFileSync } from 'node:child_process'
import { availableParallelism } from 'node:os'
import { copyFile, mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Build the native host codec daemon (tokenization, chat templates, grammar, sampling) for the bare-metal guest.',
  help: 'Usage: node scripts/boot/metal/build/codec.mts <patched-llama-source> <output-binary>',
  category: 'metal',
  tags: ['metal', 'build', 'codec', 'tokenizer', 'cmake'],
  mutates: false,
}

export async function buildCodec(tree: string, output: string) {
  const build = await mkdtemp(join(tmpdir(), 'aiah-codec-build-'))
  try {
    execFileSync(
      'cmake',
      [
        '-S',
        fileURLToPath(new URL('../codec/', import.meta.url)),
        '-B',
        build,
        '-G',
        'Ninja',
        '-DCMAKE_BUILD_TYPE=Release',
        '-DLLAMA_CPP_SOURCE=' + resolve(tree),
        '-DGGML_METAL=OFF',
        '-DGGML_NATIVE=OFF',
        '-DBUILD_SHARED_LIBS=OFF',
        ...(process.platform === 'linux'
          ? ['-DCMAKE_EXE_LINKER_FLAGS=-static']
          : []),
        '-DGGML_BLAS=OFF',
        '-DGGML_OPENMP=OFF',
        '-DLLAMA_OPENSSL=OFF',
      ],
      { stdio: 'inherit' },
    )
    execFileSync(
      'cmake',
      [
        '--build',
        build,
        '--target',
        'aiah-metal-codec',
        '--parallel',
        process.env.CMAKE_BUILD_PARALLEL_LEVEL ||
          String(availableParallelism()),
      ],
      { stdio: 'inherit' },
    )
    await mkdir(dirname(output), { recursive: true })
    await copyFile(join(build, 'bin', 'aiah-metal-codec'), output)
  } finally {
    await rm(build, { recursive: true, force: true })
  }
}
if (isMainModule(import.meta.url)) {
  await runMain(async () => {
    const [tree, output] = process.argv.slice(2)
    if (!tree || !output || process.argv.length !== 4) {
      throw new Error('build/codec.mts PATCHED_LLAMA_SOURCE OUTPUT_BINARY')
    }
    await buildCodec(tree, output)
  }, SCRIPT_META)
}
