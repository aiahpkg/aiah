import { execFile, spawn } from 'node:child_process'
import type { ChildProcess } from 'node:child_process'
import { accessSync, constants, readFileSync, statSync } from 'node:fs'
import { chmod, mkdtemp, open, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { delimiter, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

import { describe, expect, it } from 'vitest'

const execFileAsync = promisify(execFile)

function which(command: string): string | undefined {
  const pathEnv = process.env['PATH'] ?? ''
  for (const dir of pathEnv.split(delimiter)) {
    if (!dir) {
      continue
    }
    const candidate = join(dir, command)
    try {
      accessSync(candidate, constants.X_OK)
      if (statSync(candidate).isFile()) {
        return candidate
      }
    } catch {
      // Continue searching PATH.
    }
  }
  return undefined
}

const ROOT = fileURLToPath(new URL('../../../..', import.meta.url))
const CLANG = which('clang')
const LD_LLD = which('ld.lld')
const QEMU = which('qemu-system-x86_64')
const OBJCOPY = which('llvm-objcopy') ?? which('objcopy')

const LOW_RAM_BYTES = 64 * 1024 * 1024
const LOW_RAM_BELOW_4G = 2048 * 1024 * 1024
const CACHE_MAP_BYTES = LOW_RAM_BELOW_4G - LOW_RAM_BYTES
const MODEL_BASE = 4 * 1024 * 1024 * 1024
const TOKEN_BASE = 62 * 1024 * 1024
const SAMPLER_LOGITS = 56 * 1024 * 1024
const SAMPLER_SYNC = 57 * 1024 * 1024
const MODEL_BYTES = Number(
  readFileSync(join(ROOT, 'scripts/smolmaxxing/model.pin'), 'utf8').split(
    '\n',
  )[4],
)
const MAX_CONTEXT = 32_768
const VOCAB = 248_320

const GUEST_C = `
#include <stdint.h>
#include "layout.h"

static void put(char c) {
  unsigned char ready;
  do { __asm__ volatile("inb %w1,%0" : "=a"(ready) : "d"(0x3fd)); }
  while (!(ready & 32));
  __asm__ volatile("outb %0,%w1" :: "a"(c), "d"(0x3f8));
}

static void print(const char *s) { while (*s) put(*s++); }
static void number(unsigned n) {
  if (n >= 10) number(n / 10);
  put('0' + n % 10);
}
static void stop(unsigned status) {
  __asm__ volatile("outl %0,%w1" :: "a"(status), "d"(0xf4));
  for (;;) __asm__ volatile("hlt");
}

static uint64_t walk_va_to_pa(uint64_t pml4_pa, uint64_t va, unsigned *is_1g_out) {
  const uint64_t *pml4 = (const uint64_t *)(uintptr_t)pml4_pa;
  uint64_t pml4e = pml4[(va >> 39) & 0x1ffu];
  if ((pml4e & 3ull) != 3ull) return ~0ull;
  const uint64_t *pdpt = (const uint64_t *)(uintptr_t)(pml4e & ~0xfffull);
  uint64_t pdpte = pdpt[(va >> 30) & 0x1ffu];
  if ((pdpte & 3ull) != 3ull) return ~0ull;
  if (pdpte & 0x80ull) {
    if ((pdpte & 0x3fffe000ull) != 0ull) return ~0ull;
    *is_1g_out = 1u;
    return (pdpte & 0x000fffffc0000000ull) | (va & 0x3fffffffull);
  }
  const uint64_t *pd = (const uint64_t *)(uintptr_t)(pdpte & ~0xfffull);
  uint64_t pde = pd[(va >> 21) & 0x1ffu];
  if ((pde & 0x83ull) != 0x83ull) return ~0ull;
  if ((pde & 0x001fe000ull) != 0ull) return ~0ull;
  *is_1g_out = 0u;
  return (pde & 0x000fffffffe00000ull) | (va & 0x1fffffull);
}

static int verify_page_tables(unsigned *used_1g_out) {
  uint64_t cr3 = 0;
  __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
  uint64_t pml4_pa = cr3 & ~0xfffull;
  const uint64_t *pml4 = (const uint64_t *)(uintptr_t)pml4_pa;
  if ((pml4[0] & 3ull) != 3ull) return 0;
  const uint64_t *pdpt = (const uint64_t *)(uintptr_t)(pml4[0] & ~0xfffull);
  if (pdpt[2] != 0ull || pdpt[18] != 0ull) return 0;

  if (MODEL_BASE != 0x100000000ull ||
      MODEL_MAX_BYTES != (12ull * 1024ull * 1024ull * 1024ull) ||
      DRAFT_MODEL_BASE != 0x400000000ull ||
      DRAFT_CACHE_BASE != 0x440000000ull)
    return 0;

  static const uint64_t identity_addrs[] = {
      0x000000000ull,
      0x040000000ull,
      0x100000000ull,
      0x1ffe00000ull,
      0x200000000ull,
      0x2ffe00000ull,
      0x300000000ull,
      0x3ffe00000ull,
      0x400000000ull,
      0x43fe00000ull,
      0x440000000ull,
      0x47fe00000ull,
  };
  unsigned mode_1g = 0u;
  for (unsigned i = 0; i < sizeof(identity_addrs) / sizeof(identity_addrs[0]); i++) {
    unsigned is_1g = 0u;
    uint64_t pa = walk_va_to_pa(pml4_pa, identity_addrs[i], &is_1g);
    if (pa != identity_addrs[i]) return 0;
    if (i == 0) {
      mode_1g = is_1g;
    } else if (is_1g != mode_1g) {
      return 0;
    }
  }
  unsigned lapic_1g = 1u;
  if (walk_va_to_pa(pml4_pa, 0xffe00000ull, &lapic_1g) != 0xfee00000ull || lapic_1g != 0u)
    return 0;

  *used_1g_out = mode_1g;
  return 1;
}

void aiah_main(uint32_t magic, const uint32_t *info) {
  unsigned used_1g = 0u;
  if (!verify_page_tables(&used_1g)) stop(2);
  print(used_1g ? "paging 1g\\n" : "paging 2m\\n");

  volatile uint32_t *marker = CACHE_MARKER;
  volatile uint32_t *cache_start = (volatile uint32_t *)(uintptr_t)CACHE_STORAGE_BASE;
  volatile uint32_t *cache_end = (volatile uint32_t *)(uintptr_t)
      (CACHE_STORAGE_BASE + CACHE_GLOBAL_BYTES(MODEL_CONTEXT) - 4);
  volatile uint32_t *cache_limit = (volatile uint32_t *)(uintptr_t)(CACHE_ALIAS_END - 4);
  volatile uint32_t *high_model_start = (volatile uint32_t *)(uintptr_t)MODEL_BASE;
  *marker = 0x60708090u;
  *cache_start = 0x10203040u;
  *cache_end = 0x20304050u;
  *cache_limit = 0x30405060u;
  *high_model_start = 0x40506070u;
  if (magic != 0x2badb002u || !info || *marker != 0x60708090u ||
      *cache_start != 0x10203040u || *cache_end != 0x20304050u ||
      *cache_limit != 0x30405060u || *high_model_start != 0x40506070u)
    stop(1);

  volatile float *logits = (volatile float *)(uintptr_t)SAMPLER_LOGITS;
  for (unsigned i = 0; i < MODEL_VOCAB; i++) logits[i] = (float)i * 0.25f;
  volatile uint32_t *sync = (volatile uint32_t *)(uintptr_t)SAMPLER_SYNC;
  *sync = 0xffffffffu;
  __asm__ volatile("mfence" ::: "memory");
  print("sample\\n");
  unsigned token;
  do {
    token = *sync;
    __asm__ volatile("pause" ::: "memory");
  } while (token == 0xffffffffu);
  if (token >= MODEL_VOCAB || logits[10] != 2.5f) stop(1);
  print("token ");
  number(token);
  put('\\n');
  stop(16);
}
`

interface OutputTracker {
  readUntil: (marker: string, timeoutMs: number) => Promise<void>
  waitForExit: (timeoutMs: number) => Promise<number | null>
}

function trackGuestProcess(child: ChildProcess): OutputTracker {
  let output = ''
  let closed = false
  let exitCode: number | null = null
  const waiters = new Set<() => void>()

  const notify = () => {
    for (const wake of waiters) {
      wake()
    }
  }

  const onData = (chunk: Buffer) => {
    output += chunk.toString('latin1')
    notify()
  }
  child.stdout?.on('data', onData)
  child.stderr?.on('data', onData)
  child.once('close', code => {
    closed = true
    exitCode = code
    notify()
  })

  return {
    readUntil(marker: string, timeoutMs: number): Promise<void> {
      return new Promise((resolve, reject) => {
        if (output.includes(marker)) {
          resolve()
          return
        }
        if (closed) {
          reject(
            new Error(
              `guest exited before emitting ${JSON.stringify(marker)} (output: ${JSON.stringify(output)})`,
            ),
          )
          return
        }
        const timer = setTimeout(() => {
          waiters.delete(check)
          reject(
            new Error(
              `guest did not emit ${JSON.stringify(marker)} within ${timeoutMs}ms (output: ${JSON.stringify(output)})`,
            ),
          )
        }, timeoutMs)
        const check = () => {
          if (output.includes(marker)) {
            clearTimeout(timer)
            waiters.delete(check)
            resolve()
          } else if (closed) {
            clearTimeout(timer)
            waiters.delete(check)
            reject(
              new Error(
                `guest exited before completing the sampler handoff (output: ${JSON.stringify(output)})`,
              ),
            )
          }
        }
        waiters.add(check)
      })
    },

    waitForExit(timeoutMs: number): Promise<number | null> {
      return new Promise((resolve, reject) => {
        if (closed) {
          resolve(exitCode)
          return
        }
        const timer = setTimeout(() => {
          waiters.delete(check)
          reject(new Error(`guest did not exit within ${timeoutMs}ms`))
        }, timeoutMs)
        const check = () => {
          if (closed) {
            clearTimeout(timer)
            waiters.delete(check)
            resolve(exitCode)
          }
        }
        waiters.add(check)
      })
    },
  }
}

async function buildProbeElf(directory: string): Promise<string> {
  const source = join(directory, 'probe.c')
  const obj = join(directory, 'probe.o')
  const asmObj = join(directory, 'entry.o')
  const guest64 = join(directory, 'probe64.elf')
  const guest = join(directory, 'probe.elf')

  await writeFile(source, GUEST_C, 'utf8')

  const common = [
    '--target=x86_64-none-elf',
    `-DCACHE_MAP_BYTES=${CACHE_MAP_BYTES}ull`,
    `-DMODEL_BASE=${MODEL_BASE}ull`,
    '-ffreestanding',
    '-fno-pic',
    '-fno-stack-protector',
  ]
  const guestDefines = [
    '-DAIAH_MODEL_FAMILY=1',
    `-DMODEL_BYTES=${MODEL_BYTES}ull`,
    `-DMODEL_CONTEXT=${MAX_CONTEXT}u`,
    `-DMODEL_VOCAB=${VOCAB}u`,
    `-DSAMPLER_LOGITS=${SAMPLER_LOGITS}u`,
    `-DSAMPLER_SYNC=${SAMPLER_SYNC}u`,
  ]

  await execFileAsync(CLANG!, [
    ...common,
    '-c',
    join(ROOT, 'scripts/boot/metal/entry.S'),
    '-o',
    asmObj,
  ])
  await execFileAsync(CLANG!, [
    ...common,
    ...guestDefines,
    '-I',
    join(ROOT, 'scripts/boot/metal'),
    '-c',
    source,
    '-o',
    obj,
  ])
  await execFileAsync(LD_LLD!, [
    '-m',
    'elf_x86_64',
    '-e',
    '_start',
    `--defsym=model_base=${MODEL_BASE}`,
    `--defsym=token_base=${TOKEN_BASE}`,
    `--defsym=sampler_logits=${SAMPLER_LOGITS}`,
    `--defsym=sampler_sync=${SAMPLER_SYNC}`,
    '-T',
    join(ROOT, 'scripts/boot/metal/guest.ld'),
    '-o',
    guest64,
    asmObj,
    obj,
  ])
  await execFileAsync(OBJCOPY!, ['-O', 'elf32-i386', guest64, guest])
  return guest
}

async function runQemuProbe(
  cpuModel: string,
  expectedPagingBanner: string,
): Promise<void> {
  const directory = await mkdtemp(join(tmpdir(), 'aiah-metal-guest-'))
  try {
    const shared = join(directory, 'shared.bin')
    const initFh = await open(shared, 'w')
    try {
      await initFh.truncate(LOW_RAM_BYTES)
    } finally {
      await initFh.close()
    }
    await chmod(shared, 0o600)

    const guest = await buildProbeElf(directory)

    const highModelProbe = 64 * 1024 * 1024
    const ramSize = LOW_RAM_BELOW_4G + highModelProbe
    const qemuArgs = [
      '-nodefaults',
      '-machine',
      'pc,max-ram-below-4g=2G,accel=tcg',
      '-cpu',
      cpuModel,
      '-m',
      `${Math.floor(ramSize / (1024 * 1024))}M`,
      '-object',
      `memory-backend-file,id=low,size=${LOW_RAM_BYTES},mem-path=${shared},share=on`,
      '-object',
      `memory-backend-ram,id=cache,size=${CACHE_MAP_BYTES}`,
      '-object',
      `memory-backend-ram,id=weights,size=${highModelProbe}`,
      '-numa',
      'node,nodeid=0,memdev=low,cpus=0',
      '-numa',
      'node,nodeid=1,memdev=cache',
      '-numa',
      'node,nodeid=2,memdev=weights',
      '-kernel',
      guest,
      '-display',
      'none',
      '-serial',
      'stdio',
      '-monitor',
      'none',
      '-nic',
      'none',
      '-no-reboot',
      '-device',
      'isa-debug-exit,iobase=0xf4,iosize=4',
    ]

    const child = spawn(QEMU!, qemuArgs, {
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    const tracker = trackGuestProcess(child)
    const fh = await open(shared, 'r+')
    try {
      await tracker.readUntil(expectedPagingBanner, 30_000)
      await tracker.readUntil('sample\n', 30_000)

      const syncBuf = Buffer.allocUnsafe(4)
      await fh.read(syncBuf, 0, 4, SAMPLER_SYNC)
      expect(syncBuf.readUInt32LE(0)).toBe(0xff_ff_ff_ff)

      const logitBuf = Buffer.allocUnsafe(4)
      await fh.read(logitBuf, 0, 4, SAMPLER_LOGITS + 40)
      expect(logitBuf.readFloatLE(0)).toBe(2.5)

      const tokenBuf = Buffer.allocUnsafe(4)
      tokenBuf.writeUInt32LE(1234, 0)
      await fh.write(tokenBuf, 0, 4, SAMPLER_SYNC)

      await tracker.readUntil('token 1234\n', 30_000)
      expect(await tracker.waitForExit(5000)).toBe(33)
    } finally {
      if (child.exitCode === null && child.signalCode === null) {
        child.kill('SIGKILL')
      }
      await fh.close()
    }
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
}

describe.skipIf(!CLANG || !LD_LLD || !QEMU || !OBJCOPY)(
  'metal guest memory layout and QEMU sampler handoff',
  () => {
    it('verifies 1 GiB huge page tables (4..18 GiB), cache boundaries, and sampler handoff', async () => {
      await runQemuProbe('max', 'paging 1g\n')
    }, 60_000)

    it('verifies 2 MiB fallback page tables (4..18 GiB), carry boundaries, and sampler handoff', async () => {
      await runQemuProbe('max,-pdpe1gb', 'paging 2m\n')
    }, 60_000)
  },
)
