// Build the host executable that renders chats and handles vocabulary tokens.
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
    'Build the native host tokenizer executable for the bare-metal guest.',
  help: 'Usage: node scripts/boot/metal/build/tokenizer.mts <patched-llama-source> <output-binary>',
  category: 'metal',
  tags: ['metal', 'build', 'tokenizer', 'cmake'],
  mutates: false,
}

export async function buildTokenizer(tree: string, output: string) {
  const build = await mkdtemp(join(tmpdir(), 'aiah-tokenizer-build-'))
  try {
    execFileSync(
      'cmake',
      [
        '-S',
        fileURLToPath(new URL('../tokenizer/', import.meta.url)),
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
        'aiah-metal-tokenizer',
        '--parallel',
        process.env.CMAKE_BUILD_PARALLEL_LEVEL ||
          String(availableParallelism()),
      ],
      { stdio: 'inherit' },
    )
    await mkdir(dirname(output), { recursive: true })
    await copyFile(join(build, 'bin', 'aiah-metal-tokenizer'), output)
  } finally {
    await rm(build, { recursive: true, force: true })
  }
}
if (isMainModule(import.meta.url)) {
  await runMain(async () => {
    const [tree, output] = process.argv.slice(2)
    if (!tree || !output || process.argv.length !== 4) {
      throw new Error('build-tokenizer.mts PATCHED_LLAMA_SOURCE OUTPUT_BINARY')
    }
    await buildTokenizer(tree, output)
  }, SCRIPT_META)
}
