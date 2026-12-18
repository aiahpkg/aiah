/**
 * @file Lay out the pinned upstream implementation as build-time includes.
 */

import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, extname, join } from 'node:path'
import process from 'node:process'

import { handleDryRunFlag, isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Extract upstream smolmaxxing source files into build-time include fragments.',
  help: 'Usage: node scripts/smolmaxxing/extract-includes.mts <treeDir> <includesDir> [--dry-run] [--json]',
  category: 'build',
  tags: ['smolmaxxing', 'includes', 'extract', 'build'],
  json: 'native',
  mutates: true,
}

const CPU_REL_DIR = join('ggml', 'src', 'ggml-cpu')

export function writeInclude(
  includesDir: string,
  relPath: string,
  contents: Uint8Array,
): void {
  const output = join(includesDir, relPath)
  mkdirSync(dirname(output), { recursive: true })
  writeFileSync(output, contents)
}

function countOccurrences(haystack: Buffer, needle: Buffer): number {
  let count = 0
  let offset = 0
  while (offset <= haystack.length) {
    const idx = haystack.indexOf(needle, offset)
    if (idx === -1) {
      break
    }
    count++
    offset = idx + needle.length
  }
  return count
}

export function extractBlock(
  treeDir: string,
  includesDir: string,
  source: string,
  filename: string,
  startMarker: string,
  lastLine: string,
): void {
  const relSource = join(CPU_REL_DIR, source)
  const sourcePath = join(treeDir, relSource)
  const text = readFileSync(sourcePath)
  const first = Buffer.from(startMarker, 'utf8')
  const last = Buffer.from(`${lastLine}\n#endif\n`, 'utf8')

  if (
    countOccurrences(text, first) !== 1 ||
    countOccurrences(text, last) !== 1
  ) {
    throw new Error(`Review upstream boundaries for ${filename}`)
  }

  const begin = text.indexOf(first)
  const endIdx = text.indexOf(last, begin)
  if (endIdx === -1) {
    throw new Error(`Review upstream boundaries for ${filename}`)
  }
  const end = endIdx + last.length

  writeInclude(
    includesDir,
    join(CPU_REL_DIR, filename),
    text.subarray(begin, end),
  )
  const replacement = Buffer.concat([
    text.subarray(0, begin),
    Buffer.from(`#include "${filename}"\n`, 'utf8'),
    text.subarray(end),
  ])
  writeFileSync(sourcePath, replacement)
  execFileSync('git', ['add', relSource], { cwd: treeDir })
}

export function extractIncludes(treeDir: string, includesDir: string): void {
  // Upstream already references its new implementation files with quoted includes.
  const added = execFileSync(
    'git',
    ['diff', '--cached', '--name-only', '--diff-filter=A', '-z'],
    { cwd: treeDir },
  )
  for (const name of added.toString('utf8').split('\0')) {
    if (!name) {
      continue
    }
    if (extname(name) !== '.inc') {
      throw new Error(`Review new upstream file before offloading it: ${name}`)
    }
    writeInclude(includesDir, name, readFileSync(join(treeDir, name)))
  }

  extractBlock(
    treeDir,
    includesDir,
    'ops.cpp',
    'flash-attn-q8-tv.inc',
    '// tvbox: flash attention over',
    'static bool ggml_flash_attn_q8_tv(const ggml_compute_params *, ggml_tensor *) { return false; }',
  )
  extractBlock(
    treeDir,
    includesDir,
    'repack.cpp',
    'repack-cache-tv.inc',
    '// tvbox: file-backed repack cache.',
    'static ggml_backend_buffer_t repack_cache_alloc(size_t) { return nullptr; }',
  )
}

export function main(argv: readonly string[] = process.argv.slice(2)): void {
  const [treeDir, includesDir] = argv
  if (!treeDir || !includesDir || argv.length !== 2) {
    throw new Error('Usage: extract-includes.mts <treeDir> <includesDir>')
  }
  extractIncludes(treeDir, includesDir)
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return 0
    }
    return main()
  }, SCRIPT_META)
}
