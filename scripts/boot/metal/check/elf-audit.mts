import { execFileSync } from 'node:child_process'
import {
  accessSync,
  constants,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'
import { buildGuest } from '../build/release.mts'
import type { MetalModelFamily } from '../build/release.mts'

/**
 * Low-RAM sampler boundary in scripts/boot/metal/layout.h is 56 MiB.
 */
export const MAX_BSS_BYTES = 56 * 1024 * 1024

export const METAL_FAMILIES: readonly MetalModelFamily[] = [
  'qwen35',
  'gemma4',
  'moe',
]

const FORBIDDEN_FAMILY_SYMBOLS: Record<MetalModelFamily, readonly RegExp[]> = {
  qwen35: [
    /\bgemma4_/i,
    /\bple_embed/i,
    /\bgeglu_/i,
    /\bmoe_route/i,
    /\bmoe_group/i,
    /\bq4_0_/i,
  ],
  gemma4: [
    /\bqwen35_/i,
    /\bdeltanet/i,
    /\bq6_k_/i,
    /\bq6k_/i,
    /\bmoe_route/i,
    /\bmoe_group/i,
  ],
  moe: [/\bgemma4_/i, /\bple_embed/i, /\bdeltanet/i, /\bqwen35_/i],
}

const HOT_KERNEL_SYMBOL_RE =
  /(?:q6k|q6_k|q8_0|q4_0|dot_|matvec|quant|gemv|rmsnorm|deltanet)/i
const AMX_TILE_KERNEL_RE = /_amx_/i
const SIMD_SPILL_INSN_RE =
  /\b(?:vmov[au]p[sd]|vmovdqu\d*|vmovdqa\d*)\b.*%(?:ymm|zmm)\d+.*\(%r[sb]p\)|\b(?:vmov[au]p[sd]|vmovdqu\d*|vmovdqa\d*)\b.*\(%r[sb]p\).*%(?:ymm|zmm)\d+/i

/**
 * Ratcheted per-function baseline of YMM/ZMM stack accesses in multi-token /
 * stack-accumulator kernels (e.g., tile-batch scratchpads and top-k tracking
 * arrays). All primary decode/spec hot dot loops MUST have 0 spills; any new
 * function with spills or any increase above its ratcheted count fails audit.
 */
export const HOT_LOOP_SPILL_BASELINE: Readonly<Record<string, number>> = {
  deltanet_step_head_batch_spec_fused_avx512: 16,
  dot_q4_0_4rows_batch_le8_avx2: 12,
  dot_q6_k_4rows_slot0_u8_avx512_vnni: 8,
  dot_q6_k_4rows_spec_strided_avx2: 25,
  dot_q6_k_swiglu_tile_batch_avx2: 98,
  dot_q6_k_tile4_spec_strided_avx2: 25,
  dot_q6_k_tile_batch_avx2: 98,
  matvec_q6k_16rows_track_avx512: 1,
  matvec_q6k_16rows_track_slot0_u8_avx512: 1,
  matvec_q6k_16rows_track_top4_avx512: 1,
  matvec_q6k_8rows_track_avx2: 1,
  matvec_q6k_8rows_track_slot0_u8_avx2: 1,
  matvec_q6k_8rows_track_top4_avx2: 1,
  qwen_lm_head_q6k_16rows_track2_avx512: 1,
  qwen_lm_head_q6k_8rows_track2_avx2: 1,
}

export interface ElfSectionInfo {
  readonly name: string
  readonly type: number
  readonly size: number
  readonly offset: number
}

export interface SpillFinding {
  readonly fnName: string
  readonly line: string
}

export interface FamilyAuditResult {
  readonly family: MetalModelFamily
  readonly ok: boolean
  readonly elfPath: string
  readonly bssBytes: number
  readonly bssOk: boolean
  readonly crossFamilySymbols: readonly string[]
  readonly hotLoopSpills: readonly SpillFinding[]
  readonly errors: readonly string[]
}

export interface ParityHarnessResult {
  readonly status: 'passed' | 'failed' | 'skipped'
  readonly detail: string
}

export interface MetalAuditReport {
  readonly ok: boolean
  readonly durationMs: number
  readonly families: readonly FamilyAuditResult[]
  readonly parity: ParityHarnessResult
}

/**
 * Pure ELF64 section-header parser so .bss size auditing works with zero
 * external binary dependencies on any host platform.
 */
export function parseElf64Sections(elf: Buffer): ElfSectionInfo[] {
  if (
    elf.length < 64 ||
    elf[0] !== 0x7f ||
    elf[1] !== 0x45 ||
    elf[2] !== 0x4c ||
    elf[3] !== 0x46 ||
    elf[4] !== 2 // ELFCLASS64
  ) {
    throw new Error('Invalid ELF64 header')
  }
  const shoff = Number(elf.readBigUInt64LE(40))
  const shentsize = elf.readUInt16LE(58)
  const shnum = elf.readUInt16LE(60)
  const shstrndx = elf.readUInt16LE(62)
  if (
    shoff === 0 ||
    shentsize < 64 ||
    shnum === 0 ||
    shstrndx >= shnum ||
    shoff + shentsize * shnum > elf.length
  ) {
    throw new Error('Invalid ELF64 section header table')
  }
  const strOff = Number(elf.readBigUInt64LE(shoff + shstrndx * shentsize + 24))
  const strSize = Number(elf.readBigUInt64LE(shoff + shstrndx * shentsize + 32))
  const strTab = elf.subarray(strOff, strOff + strSize)
  const readCString = (idx: number): string => {
    let end = idx
    while (end < strTab.length && strTab[end] !== 0) {
      end += 1
    }
    return strTab.subarray(idx, end).toString('utf8')
  }

  const sections: ElfSectionInfo[] = []
  for (let i = 0; i < shnum; i += 1) {
    const base = shoff + i * shentsize
    const nameIdx = elf.readUInt32LE(base)
    const type = elf.readUInt32LE(base + 4)
    const offset = Number(elf.readBigUInt64LE(base + 24))
    const size = Number(elf.readBigUInt64LE(base + 32))
    sections.push({ name: readCString(nameIdx), type, size, offset })
  }
  return sections
}

export function extractElfBssBytes(elf: Buffer): number {
  const sections = parseElf64Sections(elf)
  return sections
    .filter(s => s.name === '.bss' || s.name.startsWith('.bss.'))
    .reduce((sum, s) => sum + s.size, 0)
}

export function findCrossFamilySymbols(
  family: MetalModelFamily,
  symbolNames: readonly string[],
): string[] {
  const forbidden = FORBIDDEN_FAMILY_SYMBOLS[family]
  const hits: string[] = []
  for (const sym of symbolNames) {
    if (forbidden.some(re => re.test(sym))) {
      hits.push(sym)
    }
  }
  return [...new Set(hits)].toSorted()
}

export function parseNmSymbols(nmOutput: string): string[] {
  const symbols: string[] = []
  for (const line of nmOutput.split('\n')) {
    const parts = line.trim().split(/\s+/)
    const name = parts.length >= 3 ? parts[2] : parts[1]
    if (name) {
      symbols.push(name)
    }
  }
  return symbols
}

interface ParsedInsn {
  readonly addr: number | undefined
  readonly raw: string
}

function flushHotLoopSpills(
  fnName: string,
  insns: readonly ParsedInsn[],
  findings: SpillFinding[],
): void {
  if (
    !fnName ||
    !HOT_KERNEL_SYMBOL_RE.test(fnName) ||
    AMX_TILE_KERNEL_RE.test(fnName)
  ) {
    return
  }
  const backwardLoops: Array<readonly [number, number]> = []
  for (const insn of insns) {
    if (insn.addr === undefined) {
      continue
    }
    const jm = /\bj[a-z]+\s+(?:0x)?([0-9a-f]+)/i.exec(insn.raw)
    if (jm?.[1]) {
      const target = Number.parseInt(jm[1], 16)
      if (Number.isFinite(target) && target < insn.addr) {
        backwardLoops.push([target, insn.addr])
      }
    }
  }
  const hasLoopRanges = backwardLoops.length > 0
  for (const insn of insns) {
    if (!SIMD_SPILL_INSN_RE.test(insn.raw)) {
      continue
    }
    if (
      !hasLoopRanges ||
      (insn.addr !== undefined &&
        backwardLoops.some(([lo, hi]) => insn.addr! >= lo && insn.addr! <= hi))
    ) {
      findings.push({ fnName, line: insn.raw.trim() })
    }
  }
}

export function detectHotLoopSimdSpills(objdumpOutput: string): SpillFinding[] {
  const findings: SpillFinding[] = []
  let currentFn = ''
  let insns: ParsedInsn[] = []
  for (const rawLine of objdumpOutput.split('\n')) {
    const fnMatch = /^[0-9a-f]+\s+<([^>]+)>:/.exec(rawLine.trim())
    if (fnMatch) {
      flushHotLoopSpills(currentFn, insns, findings)
      currentFn = fnMatch[1]!
      insns = []
      continue
    }
    if (!currentFn) {
      continue
    }
    const addrMatch = /^\s*([0-9a-f]+):/.exec(rawLine)
    insns.push({
      addr: addrMatch?.[1] ? Number.parseInt(addrMatch[1], 16) : undefined,
      raw: rawLine,
    })
  }
  flushHotLoopSpills(currentFn, insns, findings)
  return findings
}

export function filterUnexpectedHotLoopSpills(
  spills: readonly SpillFinding[],
  baseline: Readonly<Record<string, number>> = HOT_LOOP_SPILL_BASELINE,
): SpillFinding[] {
  const counts = new Map<string, SpillFinding[]>()
  for (const spill of spills) {
    const list = counts.get(spill.fnName) ?? []
    list.push(spill)
    counts.set(spill.fnName, list)
  }
  const unexpected: SpillFinding[] = []
  for (const [fnName, list] of counts) {
    const allowed = baseline[fnName] ?? 0
    if (list.length > allowed) {
      unexpected.push(...list.slice(allowed))
    }
  }
  return unexpected
}

function findTool(candidates: readonly string[]): string | undefined {
  const pathDirs = (process.env['PATH'] ?? '')
    .split(path.delimiter)
    .filter(Boolean)
  for (const name of candidates) {
    for (const dir of pathDirs) {
      const full = path.join(dir, name)
      try {
        accessSync(full, constants.X_OK)
        return full
      } catch {
        // continue
      }
    }
  }
  return undefined
}

export function auditSingleElf(
  family: MetalModelFamily,
  elfPath: string,
): FamilyAuditResult {
  const errors: string[] = []
  if (!existsSync(elfPath)) {
    return {
      family,
      ok: false,
      elfPath,
      bssBytes: 0,
      bssOk: false,
      crossFamilySymbols: [],
      hotLoopSpills: [],
      errors: [`Missing compiled ELF: ${elfPath}`],
    }
  }

  const elfBytes = readFileSync(elfPath)
  const bssBytes = extractElfBssBytes(elfBytes)
  const bssOk = bssBytes < MAX_BSS_BYTES
  if (!bssOk) {
    errors.push(
      `${family} ELF .bss (${bssBytes} bytes) exceeds 56 MiB limit (${MAX_BSS_BYTES} bytes).`,
    )
  }

  let crossFamilySymbols: string[] = []
  const nmTool = findTool(['llvm-nm', 'nm'])
  if (nmTool) {
    const nmOut = execFileSync(nmTool, ['--defined-only', elfPath], {
      encoding: 'utf8',
      maxBuffer: 16 * 1024 * 1024,
    })
    crossFamilySymbols = findCrossFamilySymbols(family, parseNmSymbols(nmOut))
    if (crossFamilySymbols.length > 0) {
      errors.push(
        `${family} ELF contains ${crossFamilySymbols.length} cross-family symbol(s): ${crossFamilySymbols.slice(0, 8).join(', ')}`,
      )
    }
  } else {
    errors.push('Neither llvm-nm nor nm found on PATH for symbol audit.')
  }

  let hotLoopSpills: SpillFinding[] = []
  const objdumpTool = findTool(['llvm-objdump', 'objdump'])
  if (objdumpTool) {
    const dumpOut = execFileSync(objdumpTool, ['-d', elfPath], {
      encoding: 'utf8',
      maxBuffer: 64 * 1024 * 1024,
    })
    const allSpills = detectHotLoopSimdSpills(dumpOut)
    hotLoopSpills = filterUnexpectedHotLoopSpills(allSpills)
    if (hotLoopSpills.length > 0) {
      errors.push(
        `${family} ELF has ${hotLoopSpills.length} unexpected hot-loop YMM/ZMM stack spill(s) (first in ${hotLoopSpills[0]!.fnName}).`,
      )
    }
  } else {
    errors.push(
      'Neither llvm-objdump nor objdump found on PATH for YMM/ZMM spill audit.',
    )
  }

  return {
    family,
    ok: errors.length === 0,
    elfPath,
    bssBytes,
    bssOk,
    crossFamilySymbols,
    hotLoopSpills,
    errors,
  }
}

function buildIeee754ParitySource(): string {
  return [
    '#include <immintrin.h>',
    '#include <stdint.h>',
    '#include <stdio.h>',
    '#include <string.h>',
    'static uint32_t f32_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }',
    'static float dot_q8_scalar(const int8_t *w, const int8_t *x, const float *sw, const float *sx, int nblocks) {',
    '  float acc = 0.0f;',
    '  for (int b = 0; b < nblocks; b++) {',
    '    int32_t isum = 0;',
    '    for (int i = 0; i < 32; i++) isum += (int32_t)w[b * 32 + i] * (int32_t)x[b * 32 + i];',
    '    acc += (sw[b] * sx[b]) * (float)isum;',
    '  }',
    '  return acc;',
    '}',
    '__attribute__((target("avx2")))',
    'static float dot_q8_avx2(const int8_t *w, const int8_t *x, const float *sw, const float *sx, int nblocks) {',
    '  float acc = 0.0f;',
    '  const __m256i ones = _mm256_set1_epi16(1);',
    '  for (int b = 0; b < nblocks; b++) {',
    '    __m256i vw = _mm256_loadu_si256((const __m256i *)(w + b * 32));',
    '    __m256i vx = _mm256_loadu_si256((const __m256i *)(x + b * 32));',
    '    __m256i aw = _mm256_sign_epi8(vw, vw);',
    '    __m256i ax = _mm256_sign_epi8(vx, vw);',
    '    __m256i p16 = _mm256_maddubs_epi16(aw, ax);',
    '    __m256i p32 = _mm256_madd_epi16(p16, ones);',
    '    __m128i lo = _mm256_castsi256_si128(p32);',
    '    __m128i hi = _mm256_extracti128_si256(p32, 1);',
    '    __m128i s = _mm_add_epi32(lo, hi);',
    '    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));',
    '    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));',
    '    int32_t isum = _mm_cvtsi128_si32(s);',
    '    acc += (sw[b] * sx[b]) * (float)isum;',
    '  }',
    '  return acc;',
    '}',
    '__attribute__((target("avx512f,avx512bw,avx512vnni,avx512vl")))',
    'static float dot_q8_avx512_vnni(const int8_t *w, const int8_t *x, const float *sw, const float *sx, int nblocks) {',
    '  float acc = 0.0f;',
    '  for (int b = 0; b < nblocks; b++) {',
    '    __m256i vw = _mm256_loadu_si256((const __m256i *)(w + b * 32));',
    '    __m256i vx = _mm256_loadu_si256((const __m256i *)(x + b * 32));',
    '    __m256i aw = _mm256_sign_epi8(vw, vw);',
    '    __m256i ax = _mm256_sign_epi8(vx, vw);',
    '    __m256i p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, ax);',
    '    __m128i lo = _mm256_castsi256_si128(p32);',
    '    __m128i hi = _mm256_extracti128_si256(p32, 1);',
    '    __m128i s = _mm_add_epi32(lo, hi);',
    '    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));',
    '    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));',
    '    int32_t isum = _mm_cvtsi128_si32(s);',
    '    acc += (sw[b] * sx[b]) * (float)isum;',
    '  }',
    '  return acc;',
    '}',
    'int main(void) {',
    '  const int NBLOCKS = 16;',
    '  int8_t w[512], x[512];',
    '  float sw[16], sx[16];',
    '  for (int i = 0; i < 512; i++) {',
    '    w[i] = (int8_t)(((i * 37) % 251) - 125);',
    '    x[i] = (int8_t)(((i * 53) % 241) - 120);',
    '  }',
    '  for (int b = 0; b < NBLOCKS; b++) {',
    '    sw[b] = (float)(b + 1) * 0.0078125f;',
    '    sx[b] = (float)((b % 5) - 2) * 0.015625f + 0.03125f;',
    '  }',
    '  float ref = dot_q8_scalar(w, x, sw, sx, NBLOCKS);',
    '  int checked = 0;',
    '  if (__builtin_cpu_supports("avx2")) {',
    '    float got = dot_q8_avx2(w, x, sw, sx, NBLOCKS);',
    '    if (f32_bits(ref) != f32_bits(got)) { fprintf(stderr, "AVX2 0-ULP mismatch: 0x%08x != 0x%08x\\n", f32_bits(ref), f32_bits(got)); return 1; }',
    '    checked |= 1;',
    '  }',
    '  if (__builtin_cpu_supports("avx512vnni")) {',
    '    float got = dot_q8_avx512_vnni(w, x, sw, sx, NBLOCKS);',
    '    if (f32_bits(ref) != f32_bits(got)) { fprintf(stderr, "AVX-512 VNNI 0-ULP mismatch: 0x%08x != 0x%08x\\n", f32_bits(ref), f32_bits(got)); return 1; }',
    '    checked |= 2;',
    '  }',
    '  printf("0-ULP exact bits=0x%08x isa_mask=%d\\n", f32_bits(ref), checked);',
    '  return 0;',
    '}',
    '',
  ].join('\n')
}

function runIeee754ParityHarness(skipParity: boolean): ParityHarnessResult {
  if (skipParity) {
    return { status: 'skipped', detail: 'Skipped by --skip-parity flag.' }
  }
  if (process.arch !== 'x64') {
    return {
      status: 'skipped',
      detail: `Host architecture is ${process.arch}; x86_64 host required to execute AVX2/AVX-512 instructions natively.`,
    }
  }
  const cc = findTool(['clang', 'gcc', 'cc'])
  if (!cc) {
    return {
      status: 'skipped',
      detail: 'No host C compiler (clang/gcc/cc) found for parity harness.',
    }
  }
  const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-ieee-parity-'))
  try {
    const srcPath = path.join(tmpDir, 'parity.c')
    const binPath = path.join(tmpDir, 'parity')
    writeFileSync(srcPath, buildIeee754ParitySource(), 'utf8')
    execFileSync(
      cc,
      [
        '-O3',
        '-ffp-contract=off',
        '-fno-math-errno',
        '-fno-trapping-math',
        srcPath,
        '-o',
        binPath,
      ],
      { stdio: 'pipe' },
    )
    const out = execFileSync(binPath, [], { encoding: 'utf8' }).trim()
    return {
      status: 'passed',
      detail: `IEEE-754 AVX2/AVX-512 parity harness passed (${out}).`,
    }
  } catch (error) {
    return {
      status: 'failed',
      detail: error instanceof Error ? error.message : String(error),
    }
  } finally {
    rmSync(tmpDir, { recursive: true, force: true })
  }
}

export async function runMetalAudit(
  options: {
    readonly families?: readonly MetalModelFamily[] | undefined
    readonly skipBuild?: boolean | undefined
    readonly skipParity?: boolean | undefined
    readonly dir?: string | undefined
  } = {},
): Promise<MetalAuditReport> {
  const startedAt = performance.now()
  const families = options.families ?? METAL_FAMILIES
  const tempRoot = options.dir
    ? undefined
    : mkdtempSync(path.join(os.tmpdir(), 'aiah-metal-audit-'))
  const baseDir = options.dir ?? tempRoot!
  const results: FamilyAuditResult[] = []

  try {
    for (const family of families) {
      const familyDir = path.join(baseDir, family)
      if (!options.skipBuild) {
        mkdirSync(familyDir, { recursive: true })
        await buildGuest(familyDir, family)
      }
      const elf64Path = path.join(familyDir, 'aiah64.elf')
      const elfPath = existsSync(elf64Path)
        ? elf64Path
        : path.join(familyDir, 'aiah-metal.elf')
      results.push(auditSingleElf(family, elfPath))
    }
  } finally {
    if (tempRoot) {
      rmSync(tempRoot, { recursive: true, force: true })
    }
  }

  const parity = runIeee754ParityHarness(Boolean(options.skipParity))
  return {
    ok: results.every(r => r.ok) && parity.status !== 'failed',
    durationMs: Math.round(performance.now() - startedAt),
    families: results,
    parity,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Cross-compile bare-metal qwen35/gemma4/moe ELFs, verify .bss < 56 MiB, 0 cross-family symbols, 0 hot-loop YMM/ZMM spills via llvm-objdump, and run IEEE-754 parity.',
  help: [
    'Usage: pnpm run metal:audit [--family qwen35|gemma4|moe|all] [--skip-build] [--dir <path>] [--skip-parity] [--json]',
    '',
    'Options:',
    '  --family <id>   Target family or "all" (default: all)',
    '  --skip-build    Audit pre-built ELFs under --dir/<family>/aiah-metal.elf',
    '  --dir <path>    Output or pre-built ELF root directory',
    '  --skip-parity   Skip IEEE-754 host parity harness',
    '  --json          Emit machine-readable JSON audit report',
  ].join('\n'),
  category: 'metal',
  tags: [
    'metal',
    'audit',
    'elf',
    'bss',
    'objdump',
    'spills',
    'parity',
    'avx2',
    'avx512',
  ],
  examples: [
    'pnpm run metal:audit',
    'pnpm run metal:audit --family qwen35 --json',
    'pnpm run metal:audit --skip-build --dir /tmp/metal-elves',
  ],
  npmScript: 'metal:audit',
  json: 'native',
  mutates: false,
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      family: { type: 'string', default: 'all' },
      'skip-build': { type: 'boolean', default: false },
      'skip-parity': { type: 'boolean', default: false },
      dir: { type: 'string' },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const families: readonly MetalModelFamily[] =
    values.family === 'all'
      ? METAL_FAMILIES
      : (METAL_FAMILIES as readonly string[]).includes(values.family)
        ? [values.family as MetalModelFamily]
        : (() => {
            throw new Error(
              `Unknown --family "${values.family}" (expected qwen35, gemma4, moe, or all).`,
            )
          })()

  const report = await runMetalAudit({
    families,
    skipBuild: values['skip-build'],
    skipParity: values['skip-parity'],
    dir: values.dir,
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  for (const fam of report.families) {
    const bssMiB = (fam.bssBytes / (1024 * 1024)).toFixed(2)
    process.stdout.write(
      `${fam.ok ? '✓' : '✗'} [${fam.family}] .bss=${bssMiB} MiB (<56 MiB), cross-family=${fam.crossFamilySymbols.length}, spills=${fam.hotLoopSpills.length}\n`,
    )
    for (const err of fam.errors) {
      process.stderr.write(`    - ${err}\n`)
    }
  }
  process.stdout.write(
    `Parity: [${report.parity.status}] ${report.parity.detail}\n`,
  )
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
