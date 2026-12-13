import mmap
import os
import pathlib
import selectors
import shutil
import struct
import subprocess
import tempfile
import time
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
CLANG = shutil.which("clang")
LD_LLD = shutil.which("ld.lld")
QEMU = shutil.which("qemu-system-x86_64")
LOW_RAM_BYTES = 64 * 1024 * 1024
LOW_RAM_BELOW_4G = 2048 * 1024 * 1024
CACHE_MAP_BYTES = LOW_RAM_BELOW_4G - LOW_RAM_BYTES
MODEL_BASE = 0x100000000
TOKEN_BASE = 62 * 1024 * 1024
SAMPLER_LOGITS = 56 * 1024 * 1024
SAMPLER_SYNC = 57 * 1024 * 1024
MODEL_BYTES = int(
    (ROOT / "scripts/smolmaxxing/model.pin").read_text().splitlines()[4]
)
MAX_CONTEXT = 32_768
VOCAB = 248_320


GUEST_C = r"""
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

void aiah_main(uint32_t magic, const uint32_t *info) {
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
  print("sample\n");
  unsigned token;
  do {
    token = *sync;
    __asm__ volatile("pause" ::: "memory");
  } while (token == 0xffffffffu);
  if (token >= MODEL_VOCAB || logits[10] != 2.5f) stop(1);
  print("token ");
  number(token);
  put('\n');
  stop(16);
}
"""


@unittest.skipUnless(CLANG and LD_LLD and QEMU, "clang, ld.lld, and QEMU are required")
class MetalGuestMemoryTests(unittest.TestCase):
    def read_until(self, process, output, marker, timeout):
        deadline = time.monotonic() + timeout
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        try:
            while marker not in output:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    self.fail(f"guest did not emit {marker!r} within {timeout}s")
                chunk = os.read(process.stdout.fileno(), 4096)
                if not chunk:
                    self.fail("guest exited before completing the sampler handoff")
                output.extend(chunk)
        finally:
            selector.close()

    def test_64bit_high_model_cache_boundaries_and_sampler_handoff(self):
        with tempfile.TemporaryDirectory(prefix="aiah-metal-guest-") as temp:
            directory = pathlib.Path(temp)
            source = directory / "probe.c"
            obj = directory / "probe.o"
            asm_obj = directory / "entry.o"
            guest = directory / "probe.elf"
            shared = directory / "shared.bin"
            source.write_text(GUEST_C)
            with shared.open("wb") as stream:
                stream.truncate(LOW_RAM_BYTES)
            os.chmod(shared, 0o600)

            common = [
                "--target=x86_64-none-elf",
                f"-DCACHE_MAP_BYTES={CACHE_MAP_BYTES}ull",
                f"-DMODEL_BASE={MODEL_BASE}ull",
                "-ffreestanding",
                "-fno-pic",
                "-fno-stack-protector",
            ]
            guest_defines = [
                "-DAIAH_MODEL_FAMILY=1",
                f"-DMODEL_BYTES={MODEL_BYTES}ull",
                f"-DMODEL_CONTEXT={MAX_CONTEXT}u",
                f"-DMODEL_VOCAB={VOCAB}u",
                f"-DSAMPLER_LOGITS={SAMPLER_LOGITS}u",
                f"-DSAMPLER_SYNC={SAMPLER_SYNC}u",
            ]
            subprocess.run(
                [CLANG, *common, "-c", str(ROOT / "scripts/boot/metal/entry.S"), "-o", str(asm_obj)],
                check=True,
            )
            subprocess.run(
                [
                    CLANG,
                    *common,
                    *guest_defines,
                    "-I",
                    str(ROOT / "scripts/boot/metal"),
                    "-c",
                    str(source),
                    "-o",
                    str(obj),
                ],
                check=True,
            )
            guest64 = directory / "probe64.elf"
            subprocess.run(
                [
                    LD_LLD,
                    "-m",
                    "elf_x86_64",
                    "-e",
                    "_start",
                    f"--defsym=model_base={MODEL_BASE}",
                    f"--defsym=token_base={TOKEN_BASE}",
                    f"--defsym=sampler_logits={SAMPLER_LOGITS}",
                    f"--defsym=sampler_sync={SAMPLER_SYNC}",
                    "-T",
                    str(ROOT / "scripts/boot/metal/guest.ld"),
                    "-o",
                    str(guest64),
                    str(asm_obj),
                    str(obj),
                ],
                check=True,
            )
            objcopy = shutil.which("llvm-objcopy") or shutil.which("objcopy")
            subprocess.run(
                [objcopy, "-O", "elf32-i386", str(guest64), str(guest)],
                check=True,
            )

            high_model_probe = 64 * 1024 * 1024
            ram_size = LOW_RAM_BELOW_4G + high_model_probe
            command = [
                QEMU,
                "-nodefaults",
                "-machine",
                "pc,max-ram-below-4g=2G,accel=tcg",
                "-cpu",
                "max",
                "-m",
                f"{ram_size // (1024 * 1024)}M",
                "-object",
                f"memory-backend-file,id=low,size={LOW_RAM_BYTES},mem-path={shared},share=on",
                "-object",
                f"memory-backend-ram,id=cache,size={CACHE_MAP_BYTES}",
                "-object",
                f"memory-backend-ram,id=weights,size={high_model_probe}",
                "-numa",
                "node,nodeid=0,memdev=low,cpus=0",
                "-numa",
                "node,nodeid=1,memdev=cache",
                "-numa",
                "node,nodeid=2,memdev=weights",
                "-kernel",
                str(guest),
                "-display",
                "none",
                "-serial",
                "stdio",
                "-monitor",
                "none",
                "-nic",
                "none",
                "-no-reboot",
                "-device",
                "isa-debug-exit,iobase=0xf4,iosize=4",
            ]
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0
            )
            fd = os.open(shared, os.O_RDWR)
            mapped = mmap.mmap(fd, LOW_RAM_BYTES, access=mmap.ACCESS_READ)
            output = bytearray()
            try:
                self.read_until(process, output, b"sample\n", timeout=30)
                self.assertEqual(struct.unpack_from("<I", mapped, 57 * 1024 * 1024)[0], 0xFFFFFFFF)
                self.assertEqual(struct.unpack_from("<f", mapped, 56 * 1024 * 1024 + 40)[0], 2.5)
                os.pwrite(fd, struct.pack("<I", 1234), 57 * 1024 * 1024)
                self.read_until(process, output, b"token 1234\n", timeout=30)
                self.assertEqual(process.wait(timeout=5), 33)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                mapped.close()
                os.close(fd)
                process.stdout.close()


if __name__ == "__main__":
    unittest.main()
