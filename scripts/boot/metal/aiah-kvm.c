#define _GNU_SOURCE
#if (!defined(__linux__) && !defined(AIAH_KVM_SYNTAX_CHECK)) || !defined(__x86_64__)
#error "aiah-kvm.c only supports Linux x86_64"
#endif

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <inttypes.h>
#include <linux/kvm.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "elf32-loader.h"
#include "kernel/q4_0_repack.h"
#include "kernel/q6k_tile4.h"

#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

#ifndef SOCK_CLOEXEC
#define SOCK_CLOEXEC 0
#endif

#define DEFAULT_TOKEN_BASE (62ULL * 1024ULL * 1024ULL)
#define SAMPLER_SYNC_BASE (57ULL * 1024ULL * 1024ULL)
#define SAMPLER_DIRECT_IPC_OFF 24ULL
#define SAMPLER_BYPASS_SAMPLE_EVENTS_OFF 36ULL
#define SAMPLER_BYPASS_SPEC_EVENTS_OFF 40ULL
#define SAMPLER_BYPASS_SPEC_ACCEPTED_OFF 44ULL
#define LOW_RAM_BYTES (64ULL * 1024ULL * 1024ULL)
#define LOW_ANON_BYTES (56ULL * 1024ULL * 1024ULL)
#define LOW_MEM_LIMIT (2ULL << 30)
#define HIGH_MEM_BASE 0x100000000ULL
#define DEFAULT_MODEL_BASE HIGH_MEM_BASE
#define DEFAULT_MODEL_MAX_BYTES (12ULL * 1024ULL * 1024ULL * 1024ULL)
#define DEFAULT_DRAFT_BASE 0x400000000ULL
#define DEFAULT_DRAFT_CACHE_BASE 0x440000000ULL
#define DEFAULT_DRAFT_CACHE_BYTES 0x40000000ULL
#define MAX_DRAFT_MODEL_BYTES 0x40000000ULL
#define TAIL_SLOT_BYTES (8ULL * 1024ULL * 1024ULL)
#define DEFAULT_RAM_SIZE (5416ULL * 1024ULL * 1024ULL)
#define MULTIBOOT_INFO_ADDR 0x9000ULL
#define MULTIBOOT_CMDLINE_ADDR 0x9100ULL
#define MULTIBOOT_CMDLINE_MAX 1024U
#define MULTIBOOT_BOOTLOADER_MAGIC 0x2badb002ULL
#define MULTIBOOT_INFO_CMDLINE 4U
#define TSS_ADDR 0xfffbd000UL
#define IDENTITY_MAP_ADDR 0xfffbc000ULL
#define MAX_VCPUS 4
#define MAX_HOST_CPUS 16
#define STDOUT_BUF_CAP 256U
#define SHUFFLE_BLOCK_BYTES 65536ULL
#define SHUFFLE_IO_BYTES (1024ULL * 1024ULL)
#define SYNC_FILE_SPLIT_THRESHOLD (2ULL * 1024ULL * 1024ULL)
#define SYNC_FILE_THREADS 4

typedef struct {
  int id;
  int vcpu_fd;
  struct kvm_run *run;
  pthread_t thread;
} VcpuCtx;

static VcpuCtx g_vcpus[MAX_VCPUS];
static int g_num_vcpus = 1;
#ifdef __linux__
static int g_cpu_ids[MAX_HOST_CPUS];
static size_t g_avail_cpus = 0;
#endif
static atomic_int g_stop_flag = 0;
static atomic_int g_exit_code = 1;

static pthread_mutex_t g_stdout_lock = PTHREAD_MUTEX_INITIALIZER;
static char g_stdout_buf[STDOUT_BUF_CAP];
static size_t g_stdout_len = 0;
static const char MTP_READY_BANNER_LINE[] = "Draft model ready (Qwen3.5-4B-MTP)";
static const char GUEST_READY_BANNER_LINE[] = "guest-ready";
static char g_stdout_line_buf[64];
static size_t g_stdout_line_len = 0;
static int g_stdout_line_overflow = 0;
static char g_defer_line_buf[64];
static size_t g_defer_line_len = 0;
static int g_defer_line_flushed = 0;
static int g_defer_guest_ready = 0;
static int g_guest_ready_deferred = 0;
static atomic_int g_guest_mtp_ready = 0;

static void sigusr1_handler(int sig) {
  (void)sig;
}

static int write_all(int fd, const char *buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = write(fd, buf + off, len - off);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return -1;
    }
    off += (size_t)n;
  }
  return 0;
}

static void flush_stdout_locked(void) {
  if (g_stdout_len > 0) {
    (void)write_all(STDOUT_FILENO, g_stdout_buf, g_stdout_len);
    g_stdout_len = 0;
  }
}

static void emit_stdout_raw_locked(const char *data, size_t len) {
  for (size_t i = 0; i < len; i++) {
    g_stdout_buf[g_stdout_len++] = data[i];
    if (g_stdout_len == STDOUT_BUF_CAP) {
      flush_stdout_locked();
    }
  }
}

static void flush_deferred_stdout_partial(void) {
  pthread_mutex_lock(&g_stdout_lock);
  g_defer_guest_ready = 0;
  g_guest_ready_deferred = 0;
  if (g_defer_line_len > 0) {
    emit_stdout_raw_locked(g_defer_line_buf, g_defer_line_len);
    g_defer_line_len = 0;
  }
  g_defer_line_flushed = 0;
  flush_stdout_locked();
  pthread_mutex_unlock(&g_stdout_lock);
}

static void emit_deferred_guest_ready(void) {
  pthread_mutex_lock(&g_stdout_lock);
  g_defer_guest_ready = 0;
  if (g_defer_line_len > 0) {
    emit_stdout_raw_locked(g_defer_line_buf, g_defer_line_len);
    g_defer_line_len = 0;
  }
  g_defer_line_flushed = 0;
  if (g_guest_ready_deferred) {
    g_guest_ready_deferred = 0;
    static const char ready_line[] = "guest-ready\n";
    emit_stdout_raw_locked(ready_line, sizeof(ready_line) - 1U);
  }
  flush_stdout_locked();
  pthread_mutex_unlock(&g_stdout_lock);
}

static void flush_stdout(void) {
  pthread_mutex_lock(&g_stdout_lock);
  flush_stdout_locked();
  pthread_mutex_unlock(&g_stdout_lock);
}

static void append_stdout_bytes(const uint8_t *data, size_t count) {
  pthread_mutex_lock(&g_stdout_lock);
  for (size_t i = 0; i < count; i++) {
    char c = (char)data[i];
    if (c == '\n') {
      if (!g_stdout_line_overflow &&
          g_stdout_line_len == sizeof(MTP_READY_BANNER_LINE) - 1U &&
          memcmp(g_stdout_line_buf, MTP_READY_BANNER_LINE,
                 sizeof(MTP_READY_BANNER_LINE) - 1U) == 0) {
        atomic_store_explicit(&g_guest_mtp_ready, 1, memory_order_release);
      }
      int is_guest_ready =
          (g_defer_guest_ready && !g_defer_line_flushed &&
           !g_stdout_line_overflow &&
           g_stdout_line_len == sizeof(GUEST_READY_BANNER_LINE) - 1U &&
           memcmp(g_stdout_line_buf, GUEST_READY_BANNER_LINE,
                  sizeof(GUEST_READY_BANNER_LINE) - 1U) == 0);
      g_stdout_line_len = 0;
      g_stdout_line_overflow = 0;
      if (is_guest_ready) {
        g_guest_ready_deferred = 1;
        g_defer_guest_ready = 0;
        g_defer_line_len = 0;
        g_defer_line_flushed = 0;
        continue;
      }
      if (g_defer_guest_ready) {
        if (!g_defer_line_flushed && g_defer_line_len > 0) {
          emit_stdout_raw_locked(g_defer_line_buf, g_defer_line_len);
        }
        g_defer_line_len = 0;
        g_defer_line_flushed = 0;
        emit_stdout_raw_locked(&c, 1U);
        flush_stdout_locked();
        continue;
      }
    } else {
      if (c != '\r') {
        if (g_stdout_line_len < sizeof(g_stdout_line_buf)) {
          g_stdout_line_buf[g_stdout_line_len++] = c;
        } else {
          g_stdout_line_overflow = 1;
        }
      }
      if (g_defer_guest_ready) {
        if (!g_defer_line_flushed) {
          if (g_defer_line_len < sizeof(g_defer_line_buf)) {
            g_defer_line_buf[g_defer_line_len++] = c;
            continue;
          }
          emit_stdout_raw_locked(g_defer_line_buf, g_defer_line_len);
          g_defer_line_len = 0;
          g_defer_line_flushed = 1;
        }
      }
    }
    g_stdout_buf[g_stdout_len++] = c;
    if (c == '\n' || g_stdout_len == STDOUT_BUF_CAP) {
      flush_stdout_locked();
    }
  }
  pthread_mutex_unlock(&g_stdout_lock);
}

static pthread_mutex_t g_idle_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_idle_cond = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_idle_parked_cond = PTHREAD_COND_INITIALIZER;
static int g_idle_active = 0;
static int g_idle_parked = 0;
static uint64_t g_idle_parked_mask = 0ULL;
static int g_persistent = 0;
static int g_high_ram_fd = -1;
static uint8_t *g_low_ram = NULL;
static uint64_t g_low_ram_anon_limit = 0;
static uint8_t *g_cache_ptr = NULL;
static uint64_t g_cache_ram_bytes = 0;
static int g_cache_is_anon = 0;
static uint8_t *g_draft_cache_ptr = NULL;
static uint64_t g_draft_cache_bytes = 0;
static int g_draft_cache_is_anon = 0;
static const char *g_snapshot_save_path = NULL;
static uint64_t g_snapshot_entry_rip = 0;
static uint64_t g_snapshot_model_bytes = 0;
static uint32_t g_snapshot_repack_flags = 0U;
static int g_snapshot_saved_at_ready = 0;

#ifdef __linux__
#ifndef KVM_CAP_PRE_FAULT_MEMORY
#define KVM_CAP_PRE_FAULT_MEMORY 236
#endif
#ifndef KVM_PRE_FAULT_MEMORY
struct kvm_pre_fault_memory {
  __u64 gpa;
  __u64 size;
  __u64 flags;
  __u64 padding[5];
};
#define KVM_PRE_FAULT_MEMORY _IOWR(KVMIO, 0xd5, struct kvm_pre_fault_memory)
#endif
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#endif

#define COW_PREFAULT_CHUNK_BYTES (4ULL * 1024ULL * 1024ULL)

typedef struct {
  int worker_id;
  int vcpu_fd;
  int started;
  pthread_t thread;
} CowPrefaultWorker;

typedef struct {
  int enabled;
  atomic_int use_kvm_prefault;
  int num_workers;
  int started_workers;
  uint64_t model_gpa;
  uint8_t *model_hva;
  uint64_t model_bytes;
  uint64_t draft_gpa;
  uint8_t *draft_hva;
  uint64_t draft_bytes;
  int started;
  atomic_int stop;
  atomic_uint_fast64_t model_next_off;
  atomic_uint_fast64_t draft_next_off;
  CowPrefaultWorker workers[MAX_VCPUS];
} CowPrefaultState;

static CowPrefaultState g_cow_prefault;

static const char *g_sampler_ipc_sock = NULL;
static int g_sampler_ipc_fd = -1;
static uint64_t g_req_start_ns = 0;
static uint64_t g_sample_total_ns = 0;
static int64_t g_first_sample_ns = -1;
static uint32_t g_sample_events = 0;
static uint32_t g_spec_events = 0;
static uint32_t g_spec_accepted = 0;

static uint64_t monotonic_ns(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
    return 0;
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void reset_sampler_stats(uint64_t now_ns) {
  g_req_start_ns = now_ns;
  g_sample_total_ns = 0;
  g_first_sample_ns = -1;
  g_sample_events = 0;
  g_spec_events = 0;
  g_spec_accepted = 0;
  if (g_low_ram != NULL) {
    __atomic_store_n(
        (uint32_t *)(void *)(g_low_ram + SAMPLER_SYNC_BASE +
                             SAMPLER_BYPASS_SAMPLE_EVENTS_OFF),
        0u, __ATOMIC_RELAXED);
    __atomic_store_n(
        (uint32_t *)(void *)(g_low_ram + SAMPLER_SYNC_BASE +
                             SAMPLER_BYPASS_SPEC_EVENTS_OFF),
        0u, __ATOMIC_RELAXED);
    __atomic_store_n(
        (uint32_t *)(void *)(g_low_ram + SAMPLER_SYNC_BASE +
                             SAMPLER_BYPASS_SPEC_ACCEPTED_OFF),
        0u, __ATOMIC_RELAXED);
  }
}

static int connect_sampler_ipc(const char *path, int max_attempts,
                               int warn_on_fail) {
  struct sockaddr_un addr;
  size_t path_len = strlen(path);
  if (path_len == 0 || path_len >= sizeof(addr.sun_path)) {
    fprintf(stderr, "aiah-kvm: invalid --sampler-ipc-sock path: %s\n", path);
    return -1;
  }
  memset(&addr, 0, sizeof(addr));
  addr.sun_family = AF_UNIX;
  memcpy(addr.sun_path, path, path_len + 1);

  int last_err = 0;
  for (int attempt = 0; attempt < max_attempts; attempt++) {
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
      perror("socket --sampler-ipc-sock");
      return -1;
    }
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
      return fd;
    }
    last_err = errno;
    close(fd);
    if (last_err != ENOENT && last_err != ECONNREFUSED && last_err != EAGAIN) {
      break;
    }
    if (attempt + 1 < max_attempts) {
      struct timespec ts = {.tv_sec = 0, .tv_nsec = 2000000L};
      (void)nanosleep(&ts, NULL);
    }
  }
  if (warn_on_fail) {
    fprintf(stderr,
            "aiah-kvm: warning: cannot connect --sampler-ipc-sock %s (%s), "
            "falling back to stdio sampler IPC\n",
            path, strerror(last_err));
  }
  return -1;
}

static int sampler_ipc_roundtrip(char cmd) {
  if (g_sampler_ipc_fd < 0)
    return -1;
  if (write_all(g_sampler_ipc_fd, &cmd, 1) < 0)
    return -1;
  char reply = 0;
  for (;;) {
    ssize_t n = read(g_sampler_ipc_fd, &reply, 1);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return -1;
    }
    if (n == 0)
      return -1;
    break;
  }
  return reply == 'K' ? 0 : -1;
}

static int pread_exact(int fd, void *buf, size_t len, off_t offset) {
  uint8_t *dst = (uint8_t *)buf;
  size_t off = 0;
  while (off < len) {
    ssize_t n = pread(fd, dst + off, len - off, offset + (off_t)off);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return -1;
    }
    if (n == 0) {
      errno = EIO;
      return -1;
    }
    off += (size_t)n;
  }
  return 0;
}

static int pwrite_exact(int fd, const void *buf, size_t len, off_t offset) {
  const uint8_t *src = (const uint8_t *)buf;
  size_t off = 0;
  while (off < len) {
    ssize_t n = pwrite(fd, src + off, len - off, offset + (off_t)off);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return -1;
    }
    if (n == 0) {
      errno = EIO;
      return -1;
    }
    off += (size_t)n;
  }
  return 0;
}

#define SNAPSHOT_MAGIC_LEN 16U
#define SNAPSHOT_VERSION 1U

#define SNAPSHOT_V2_MAGIC_LEN 8U
#define SNAPSHOT_V2_VERSION 2U
#define SNAPSHOT_V2_HEADER_BYTES 8192U
#define SNAPSHOT_V2_BLOCK_BYTES (2ULL * 1024ULL * 1024ULL)
#define SNAPSHOT_V2_BITMAP_MAX_BLOCKS 2048U /* up to 4 GiB at 2 MiB granularity */
#define SNAPSHOT_V2_BITMAP_BYTES (SNAPSHOT_V2_BITMAP_MAX_BLOCKS / 8U)
#define SNAPSHOT_V2_BITMAP_OFFSET                                              \
  (SNAPSHOT_V2_HEADER_BYTES - SNAPSHOT_V2_BITMAP_BYTES)
#define SNAPSHOT_COW_PRELOAD_MAX_BYTES (512ULL * 1024ULL * 1024ULL)
#define SNAPSHOT_READ_THREADS 4

#define SNAPSHOT_V2_FLAG_HAS_VCPU (1U << 0)
#define SNAPSHOT_V2_FLAG_HAS_XCRS (1U << 1)
#define SNAPSHOT_V2_FLAG_HAS_LOW_RAM (1U << 2)
#define SNAPSHOT_V2_FLAG_HAS_CACHE (1U << 3)
#define SNAPSHOT_V2_FLAG_HAS_DRAFT_CACHE (1U << 4)
#define SNAPSHOT_V2_FLAG_WARM_READY (1U << 5)
#define SNAPSHOT_V2_FLAG_REPACK_TILE4 (1U << 6)
#define SNAPSHOT_V2_FLAG_REPACK_Q4_0 (1U << 7)
#define SNAPSHOT_V2_FLAG_MTP_READY (1U << 8)
#define SNAPSHOT_V2_FLAG_MTP_KNOWN (1U << 9)
#define SNAPSHOT_V2_FLAG_HAS_NONZERO_BITMAP (1U << 10)
#define SNAPSHOT_V2_REPACK_MASK                                                \
  (SNAPSHOT_V2_FLAG_REPACK_TILE4 | SNAPSHOT_V2_FLAG_REPACK_Q4_0)
#define AIAH_MTP_MAGIC 0x3150544DU /* "MTP1" */

static void *mmap_aligned_2m(size_t size, int prot, int flags, int fd,
                             off_t offset);

static const uint8_t SNAPSHOT_MAGIC[SNAPSHOT_MAGIC_LEN] = {
    'A', 'I', 'A', 'H', '_', 'S', 'N', 'A',
    'P', '_', 'V', '1', 0,   0,   0,   0,
};

static const uint8_t SNAPSHOT_V2_MAGIC[SNAPSHOT_V2_MAGIC_LEN] = {
    'A', 'I', 'A', 'H', 'S', 'N', 'P', '2',
};

typedef struct {
  uint8_t magic[SNAPSHOT_MAGIC_LEN];
  uint32_t version;
  uint32_t flags;
  uint64_t model_bytes;
  uint64_t cache_bytes;
  uint64_t draft_cache_bytes;
  uint64_t reserved[2];
} SnapshotHeader;

_Static_assert(sizeof(SnapshotHeader) == 64,
               "SnapshotHeader must be exactly 64 bytes");

#ifdef __linux__
typedef struct {
  struct kvm_regs regs;
  struct kvm_sregs sregs;
  struct kvm_fpu fpu;
  struct kvm_xcrs xcrs;
} SnapshotVcpuState;
#endif

typedef struct {
  uint8_t magic[SNAPSHOT_V2_MAGIC_LEN];
  uint32_t version;
  uint32_t flags;
  uint32_t header_bytes;
  uint32_t vcpu_count;
  uint64_t ram_bytes;
  uint64_t entry_rip;
  uint64_t model_bytes;
  uint64_t cache_bytes;
  uint64_t draft_cache_bytes;
  uint64_t header_checksum;
  uint64_t reserved[2];
#ifdef __linux__
  SnapshotVcpuState vcpus[MAX_VCPUS];
#endif
} SnapshotHeaderV2Fields;

typedef union {
  SnapshotHeaderV2Fields f;
  uint8_t raw[SNAPSHOT_V2_HEADER_BYTES];
} SnapshotHeaderV2;

_Static_assert((SNAPSHOT_V2_HEADER_BYTES & 4095U) == 0U,
               "SNAPSHOT_V2_HEADER_BYTES must be 4 KiB page-aligned");
_Static_assert(sizeof(SnapshotHeaderV2Fields) <= SNAPSHOT_V2_BITMAP_OFFSET,
               "SnapshotHeaderV2Fields must not overlap non-zero block bitmap");
_Static_assert(sizeof(SnapshotHeaderV2) == SNAPSHOT_V2_HEADER_BYTES,
               "SnapshotHeaderV2 must be exactly SNAPSHOT_V2_HEADER_BYTES");

static uint64_t snapshot_v2_region_blocks(uint64_t bytes) {
  if (bytes == 0ULL)
    return 0ULL;
  if (bytes > UINT64_MAX - (SNAPSHOT_V2_BLOCK_BYTES - 1ULL))
    return UINT64_MAX;
  return (bytes + SNAPSHOT_V2_BLOCK_BYTES - 1ULL) / SNAPSHOT_V2_BLOCK_BYTES;
}

static int snapshot_v2_bitmap_fits(uint64_t ram_bytes, uint64_t cache_bytes,
                                   uint64_t draft_cache_bytes) {
  uint64_t b0 = snapshot_v2_region_blocks(ram_bytes);
  uint64_t b1 = snapshot_v2_region_blocks(cache_bytes);
  uint64_t b2 = snapshot_v2_region_blocks(draft_cache_bytes);
  return (b0 <= (uint64_t)SNAPSHOT_V2_BITMAP_MAX_BLOCKS &&
          b1 <= (uint64_t)SNAPSHOT_V2_BITMAP_MAX_BLOCKS - b0 &&
          b2 <= (uint64_t)SNAPSHOT_V2_BITMAP_MAX_BLOCKS - b0 - b1);
}

static inline void snapshot_v2_bitmap_set(SnapshotHeaderV2 *hdr,
                                          uint64_t block_idx) {
  hdr->raw[SNAPSHOT_V2_BITMAP_OFFSET + (block_idx >> 3)] |=
      (uint8_t)(1U << (block_idx & 7U));
}

static inline int snapshot_v2_bitmap_get(const SnapshotHeaderV2 *hdr,
                                         uint64_t block_idx) {
  return (hdr->raw[SNAPSHOT_V2_BITMAP_OFFSET + (block_idx >> 3)] &
          (uint8_t)(1U << (block_idx & 7U))) != 0U;
}

#ifdef __linux__
static const char *detect_cpuid_isa_name(const struct kvm_cpuid2 *cpuid) {
  uint32_t leaf1_c = 0u;
  uint32_t leaf7_b = 0u;
  uint32_t leaf7_c = 0u;
  int has_leaf1 = 0;
  int has_leaf7 = 0;
  if (cpuid != NULL) {
    for (uint32_t j = 0; j < cpuid->nent; j++) {
      const struct kvm_cpuid_entry2 *e = &cpuid->entries[j];
      if (e->function == 0x1U && !has_leaf1) {
        leaf1_c = e->ecx;
        has_leaf1 = 1;
      } else if (e->function == 0x7U && e->index == 0U && !has_leaf7) {
        leaf7_b = e->ebx;
        leaf7_c = e->ecx;
        has_leaf7 = 1;
      }
    }
  }
  int has_avx_xsave = has_leaf1 && ((leaf1_c & ((1u << 26) | (1u << 28))) ==
                                    ((1u << 26) | (1u << 28)));
  int has_avx2 = has_avx_xsave && has_leaf7 && ((leaf7_b & (1u << 5)) != 0u);
  if (!has_avx2) {
    return "ssse3";
  }
  int f16c = (leaf1_c & (1u << 29)) != 0u;
  int fma = (leaf1_c & (1u << 12)) != 0u;
  int avx512f = (leaf7_b & (1u << 16)) != 0u;
  int avx512bw = (leaf7_b & (1u << 30)) != 0u;
  int avx512vl = (leaf7_b & (1u << 31)) != 0u;
  int avx512_vnni = (leaf7_c & (1u << 11)) != 0u;
  if (avx512f && avx512bw && avx512vl && avx512_vnni && f16c && fma) {
    return "avx512-vnni";
  }
  if (f16c) {
    return "avx2-f16c";
  }
  return "avx2";
}
#endif

static uint64_t snapshot_fnv1a_64(const uint8_t *data, size_t len) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < len; i++) {
    h ^= (uint64_t)data[i];
    h *= 0x100000001b3ULL;
  }
  return h;
}

static uint64_t snapshot_v2_compute_checksum(const SnapshotHeaderV2 *hdr) {
  SnapshotHeaderV2 tmp;
  memcpy(&tmp, hdr, sizeof(tmp));
  tmp.f.header_checksum = 0ULL;
  return snapshot_fnv1a_64(tmp.raw, sizeof(tmp.raw));
}

static int snapshot_v2_validate_header(const SnapshotHeaderV2 *hdr,
                                       uint64_t file_size,
                                       uint64_t low_ram_size,
                                       uint64_t model_bytes,
                                       int require_exact_ram,
                                       const char *mode,
                                       const char *path) {
  if (memcmp(hdr->f.magic, SNAPSHOT_V2_MAGIC, SNAPSHOT_V2_MAGIC_LEN) != 0 ||
      hdr->f.version != SNAPSHOT_V2_VERSION ||
      hdr->f.header_bytes != SNAPSHOT_V2_HEADER_BYTES) {
    fprintf(stderr, "aiah-kvm: %s '%s': invalid V2 header magic/version/size\n",
            mode, path);
    return -1;
  }
  uint64_t expected_cksum = snapshot_v2_compute_checksum(hdr);
  if (hdr->f.header_checksum != expected_cksum) {
    fprintf(stderr,
            "aiah-kvm: %s '%s': V2 header checksum mismatch (got=0x%" PRIx64
            ", expected=0x%" PRIx64 ")\n",
            mode, path, hdr->f.header_checksum, expected_cksum);
    return -1;
  }
  if (hdr->f.vcpu_count > (uint32_t)MAX_VCPUS) {
    fprintf(stderr, "aiah-kvm: %s '%s': invalid vcpu_count %u\n",
            mode, path, hdr->f.vcpu_count);
    return -1;
  }
  if (hdr->f.model_bytes != 0ULL && model_bytes != 0ULL &&
      hdr->f.model_bytes != model_bytes) {
    fprintf(stderr,
            "aiah-kvm: %s '%s': model size mismatch (snap=%" PRIu64
            ", runtime=%" PRIu64 ")\n",
            mode, path, hdr->f.model_bytes, model_bytes);
    return -1;
  }
  if (require_exact_ram) {
    if (hdr->f.ram_bytes != low_ram_size) {
      fprintf(stderr,
              "aiah-kvm: %s '%s': ram_bytes mismatch (snap=%" PRIu64
              ", low_ram=%" PRIu64 ")\n",
              mode, path, hdr->f.ram_bytes, low_ram_size);
      return -1;
    }
  } else if (hdr->f.ram_bytes > low_ram_size) {
    fprintf(stderr,
            "aiah-kvm: %s '%s': ram_bytes exceeds low_ram (snap=%" PRIu64
            ", low_ram=%" PRIu64 ")\n",
            mode, path, hdr->f.ram_bytes, low_ram_size);
    return -1;
  }
  if (hdr->f.ram_bytes > (uint64_t)INT64_MAX - SNAPSHOT_V2_HEADER_BYTES) {
    fprintf(stderr, "aiah-kvm: %s '%s': snapshot ram size overflow\n",
            mode, path);
    return -1;
  }
  uint64_t min_size = SNAPSHOT_V2_HEADER_BYTES + hdr->f.ram_bytes;
  if (hdr->f.cache_bytes > (uint64_t)INT64_MAX - min_size) {
    fprintf(stderr, "aiah-kvm: %s '%s': snapshot cache size overflow\n",
            mode, path);
    return -1;
  }
  min_size += hdr->f.cache_bytes;
  if (hdr->f.draft_cache_bytes > (uint64_t)INT64_MAX - min_size) {
    fprintf(stderr, "aiah-kvm: %s '%s': snapshot draft cache size overflow\n",
            mode, path);
    return -1;
  }
  min_size += hdr->f.draft_cache_bytes;
  if (file_size < min_size) {
    fprintf(stderr,
            "aiah-kvm: %s '%s': snapshot file truncated (file=%" PRIu64
            ", need>=%" PRIu64 ")\n",
            mode, path, file_size, min_size);
    return -1;
  }
  if ((hdr->f.flags & SNAPSHOT_V2_FLAG_HAS_NONZERO_BITMAP) != 0U &&
      !snapshot_v2_bitmap_fits(hdr->f.ram_bytes, hdr->f.cache_bytes,
                               hdr->f.draft_cache_bytes)) {
    fprintf(stderr,
            "aiah-kvm: %s '%s': non-zero block bitmap exceeds header capacity\n",
            mode, path);
    return -1;
  }
  return 0;
}

static int snapshot_v2_should_emit_mtp_ready(const SnapshotHeaderV2 *hdr,
                                             int use_draft,
                                             const void *draft_ptr,
                                             uint64_t draft_bytes,
                                             uint64_t draft_cache_bytes) {
  if (hdr == NULL || !use_draft || draft_ptr == NULL || draft_bytes < 4ULL ||
      (hdr->f.flags & SNAPSHOT_V2_FLAG_HAS_DRAFT_CACHE) == 0U ||
      hdr->f.draft_cache_bytes == 0ULL ||
      hdr->f.draft_cache_bytes > draft_cache_bytes) {
    return 0;
  }
  uint32_t dmagic = 0U;
  memcpy(&dmagic, draft_ptr, sizeof(dmagic));
  if (dmagic != AIAH_MTP_MAGIC) {
    return 0;
  }
  if ((hdr->f.flags & SNAPSHOT_V2_FLAG_MTP_KNOWN) != 0U) {
    return (hdr->f.flags & SNAPSHOT_V2_FLAG_MTP_READY) != 0U ? 1 : 0;
  }
  // Backwards compatibility for V2 snapshots saved before
  // SNAPSHOT_V2_FLAG_MTP_KNOWN: active draft cache + MTP1 magic implies MTP.
  return 1;
}

typedef struct {
  uint8_t *dst;
  uint64_t file_off;
  size_t len;
} SnapshotReadTask;

typedef struct {
  int fd;
  const SnapshotReadTask *tasks;
  size_t num_tasks;
  atomic_size_t next_idx;
  atomic_int error;
} SnapshotReadCtx;

static int push_snapshot_read_task(SnapshotReadTask **tasks, size_t *count,
                                   size_t *cap, uint8_t *dst, uint64_t file_off,
                                   size_t len) {
  if (*count == *cap) {
    size_t next_cap = (*cap == 0u) ? 32u : (*cap * 2u);
    if (next_cap < *cap || next_cap > SIZE_MAX / sizeof(SnapshotReadTask))
      return -1;
    SnapshotReadTask *grown = (SnapshotReadTask *)realloc(
        *tasks, next_cap * sizeof(SnapshotReadTask));
    if (grown == NULL)
      return -1;
    *tasks = grown;
    *cap = next_cap;
  }
  (*tasks)[*count] = (SnapshotReadTask){
      .dst = dst,
      .file_off = file_off,
      .len = len,
  };
  (*count)++;
  return 0;
}

static void *snapshot_read_worker(void *arg) {
  SnapshotReadCtx *ctx = (SnapshotReadCtx *)arg;
  for (;;) {
    if (atomic_load_explicit(&ctx->error, memory_order_relaxed) != 0)
      break;
    size_t idx =
        atomic_fetch_add_explicit(&ctx->next_idx, 1u, memory_order_relaxed);
    if (idx >= ctx->num_tasks)
      break;
    const SnapshotReadTask *t = &ctx->tasks[idx];
    if (pread_exact(ctx->fd, t->dst, t->len, (off_t)t->file_off) < 0) {
      int err = (errno != 0) ? errno : EIO;
      int expected = 0;
      (void)atomic_compare_exchange_strong_explicit(
          &ctx->error, &expected, err, memory_order_acq_rel,
          memory_order_relaxed);
      break;
    }
  }
  return NULL;
}

static int run_snapshot_read_workers(int fd, const SnapshotReadTask *tasks,
                                     size_t num_tasks) {
  if (num_tasks == 0u)
    return 0;
  if (num_tasks == 1u) {
    return pread_exact(fd, tasks[0].dst, tasks[0].len,
                       (off_t)tasks[0].file_off);
  }
  SnapshotReadCtx ctx;
  ctx.fd = fd;
  ctx.tasks = tasks;
  ctx.num_tasks = num_tasks;
  atomic_init(&ctx.next_idx, 0u);
  atomic_init(&ctx.error, 0);

  int n_threads = num_tasks < (size_t)SNAPSHOT_READ_THREADS
                      ? (int)num_tasks
                      : SNAPSHOT_READ_THREADS;
  pthread_t workers[SNAPSHOT_READ_THREADS];
  int spawned = 0;
  for (int t = 1; t < n_threads; t++) {
    pthread_attr_t attr;
    int attr_ready = (pthread_attr_init(&attr) == 0);
#ifdef __linux__
    if (attr_ready && g_avail_cpus > 0u) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(g_cpu_ids[(size_t)t % g_avail_cpus], &cpuset);
      (void)pthread_attr_setaffinity_np(&attr, sizeof(cpuset), &cpuset);
    }
#endif
    int rc = pthread_create(&workers[spawned], attr_ready ? &attr : NULL,
                            snapshot_read_worker, &ctx);
    if (attr_ready) {
      (void)pthread_attr_destroy(&attr);
    }
    if (rc == 0) {
      spawned++;
    }
  }
  (void)snapshot_read_worker(&ctx);
  for (int t = 0; t < spawned; t++) {
    pthread_join(workers[t], NULL);
  }
  int err = atomic_load_explicit(&ctx.error, memory_order_acquire);
  if (err != 0) {
    errno = err;
    return -1;
  }
  return 0;
}

static int open_cow_snapshot_header_v2(const char *path, uint64_t low_ram_size,
                                       uint64_t model_bytes,
                                       SnapshotHeaderV2 *hdr_out, int *fd_out) {
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    fprintf(stderr, "aiah-kvm: --snapshot-cow '%s': %s\n", path,
            strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) < 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
      (uint64_t)st.st_size < SNAPSHOT_V2_HEADER_BYTES) {
    fprintf(stderr, "aiah-kvm: --snapshot-cow '%s': invalid snapshot file\n",
            path);
    close(fd);
    return -1;
  }
  SnapshotHeaderV2 hdr;
  if (pread_exact(fd, &hdr, sizeof(hdr), 0) < 0) {
    fprintf(stderr, "aiah-kvm: --snapshot-cow '%s': failed reading header: %s\n",
            path, strerror(errno));
    close(fd);
    return -1;
  }
  if (snapshot_v2_validate_header(&hdr, (uint64_t)st.st_size, low_ram_size,
                                  model_bytes, 1, "--snapshot-cow", path) < 0) {
    close(fd);
    return -1;
  }
  *hdr_out = hdr;
  *fd_out = fd;
  return 0;
}

// Map a CoW snapshot region preserving 2 MiB anonymous THP backing whenever the
// V2 non-zero block bitmap is present:
// - Zero 2 MiB blocks stay zero-demand MAP_PRIVATE | MAP_ANONYMOUS + MADV_HUGEPAGE
//   (eliminating 4 KiB CoW EPT storms on cold cache writes).
// - Non-zero 2 MiB blocks up to SNAPSHOT_COW_PRELOAD_MAX_BYTES are queued for
//   parallel pread into the 2 MiB-aligned anonymous THP region.
// - If a post-request snapshot exceeds SNAPSHOT_COW_PRELOAD_MAX_BYTES of live
//   data, only the non-zero 2 MiB runs are overmapped MAP_PRIVATE | MAP_FIXED
//   from snap_fd while all zero 2 MiB blocks remain 2 MiB anon_thp.
static uint8_t *map_cow_snapshot_region_v2(
    int snap_fd, const SnapshotHeaderV2 *hdr, uint64_t region_bytes,
    uint64_t restore_limit, uint64_t file_off, uint64_t block_base_idx,
    SnapshotReadTask **read_tasks, size_t *num_tasks, size_t *cap_tasks,
    uint64_t *queued_bytes_out, int *is_anon_out) {
  if (is_anon_out != NULL)
    *is_anon_out = 0;
  int has_bitmap = ((hdr->f.flags & SNAPSHOT_V2_FLAG_HAS_NONZERO_BITMAP) != 0U);
  if (!has_bitmap) {
    void *mapped = mmap(NULL, (size_t)region_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_NORESERVE, snap_fd, (off_t)file_off);
    return (mapped == MAP_FAILED) ? NULL : (uint8_t *)mapped;
  }

  uint8_t *base = (uint8_t *)mmap_aligned_2m(
      (size_t)region_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
      -1, 0);
  if (base == MAP_FAILED)
    return NULL;
#ifdef MADV_HUGEPAGE
  (void)madvise(base, (size_t)region_bytes, MADV_HUGEPAGE);
#endif

  uint64_t limit = restore_limit < region_bytes ? restore_limit : region_bytes;
  uint64_t n_blocks = snapshot_v2_region_blocks(limit);
  uint64_t nz_bytes = 0ULL;
  for (uint64_t b = 0ULL; b < n_blocks; b++) {
    if (snapshot_v2_bitmap_get(hdr, block_base_idx + b)) {
      uint64_t off = b * SNAPSHOT_V2_BLOCK_BYTES;
      uint64_t rem = limit - off;
      nz_bytes += rem > SNAPSHOT_V2_BLOCK_BYTES ? SNAPSHOT_V2_BLOCK_BYTES : rem;
    }
  }

  if (nz_bytes == 0ULL) {
    if (is_anon_out != NULL)
      *is_anon_out = 1;
    return base;
  }

  uint64_t already_queued =
      (queued_bytes_out != NULL) ? *queued_bytes_out : 0ULL;
  if (nz_bytes <= SNAPSHOT_COW_PRELOAD_MAX_BYTES &&
      already_queued <= SNAPSHOT_COW_PRELOAD_MAX_BYTES - nz_bytes) {
    size_t saved_num_tasks = *num_tasks;
    for (uint64_t b = 0ULL; b < n_blocks; b++) {
      if (!snapshot_v2_bitmap_get(hdr, block_base_idx + b))
        continue;
      uint64_t off = b * SNAPSHOT_V2_BLOCK_BYTES;
      uint64_t rem = limit - off;
      size_t len = (size_t)(rem > SNAPSHOT_V2_BLOCK_BYTES
                                ? SNAPSHOT_V2_BLOCK_BYTES
                                : rem);
      if (push_snapshot_read_task(read_tasks, num_tasks, cap_tasks, base + off,
                                  file_off + off, len) < 0) {
        *num_tasks = saved_num_tasks;
        (void)munmap(base, (size_t)region_bytes);
        return NULL;
      }
    }
    if (queued_bytes_out != NULL)
      *queued_bytes_out += nz_bytes;
    if (is_anon_out != NULL)
      *is_anon_out = 1;
    return base;
  }

  // Large live-cache snapshot (> 512 MiB non-zero): keep zero blocks as 2 MiB
  // anon_thp and lazily MAP_PRIVATE-overmap only contiguous non-zero 2 MiB runs.
  uint64_t b = 0ULL;
  while (b < n_blocks) {
    if (!snapshot_v2_bitmap_get(hdr, block_base_idx + b)) {
      b++;
      continue;
    }
    uint64_t run_start = b * SNAPSHOT_V2_BLOCK_BYTES;
    while (b < n_blocks && snapshot_v2_bitmap_get(hdr, block_base_idx + b)) {
      b++;
    }
    uint64_t run_end = b * SNAPSHOT_V2_BLOCK_BYTES;
    if (run_end > limit)
      run_end = limit;
    size_t run_len = (size_t)(run_end - run_start);
    void *ov = mmap(base + run_start, run_len, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE, snap_fd,
                    (off_t)(file_off + run_start));
    if (ov == MAP_FAILED) {
      (void)munmap(base, (size_t)region_bytes);
      return NULL;
    }
  }
  return base;
}

static int queue_snapshot_v2_region_reads(const SnapshotHeaderV2 *hdr,
                                          uint8_t *dst, uint64_t region_bytes,
                                          uint64_t zero_backed_limit,
                                          uint64_t file_off,
                                          uint64_t block_base_idx,
                                          SnapshotReadTask **tasks,
                                          size_t *num_tasks, size_t *cap_tasks,
                                          uint64_t *queued_bytes_out) {
  if (dst == NULL || region_bytes == 0ULL)
    return 0;
  size_t saved_num_tasks = *num_tasks;
  uint64_t queued_bytes = 0ULL;
  int has_bitmap = ((hdr->f.flags & SNAPSHOT_V2_FLAG_HAS_NONZERO_BITMAP) != 0U);
  if (!has_bitmap) {
    uint64_t off = 0ULL;
    while (off < region_bytes) {
      uint64_t rem = region_bytes - off;
      size_t take = (size_t)(rem > SNAPSHOT_V2_BLOCK_BYTES
                                 ? SNAPSHOT_V2_BLOCK_BYTES
                                 : rem);
      if (push_snapshot_read_task(tasks, num_tasks, cap_tasks, dst + off,
                                  file_off + off, take) < 0) {
        *num_tasks = saved_num_tasks;
        return -1;
      }
      queued_bytes += (uint64_t)take;
      off += (uint64_t)take;
    }
    if (queued_bytes_out != NULL)
      *queued_bytes_out += queued_bytes;
    return 0;
  }
  uint64_t n_blocks = snapshot_v2_region_blocks(region_bytes);
  for (uint64_t b = 0ULL; b < n_blocks; b++) {
    uint64_t off = b * SNAPSHOT_V2_BLOCK_BYTES;
    uint64_t rem = region_bytes - off;
    size_t take = (size_t)(rem > SNAPSHOT_V2_BLOCK_BYTES
                               ? SNAPSHOT_V2_BLOCK_BYTES
                               : rem);
    if (!snapshot_v2_bitmap_get(hdr, block_base_idx + b)) {
      if (off + (uint64_t)take > zero_backed_limit) {
        uint64_t z_start = off < zero_backed_limit ? zero_backed_limit : off;
        memset(dst + z_start, 0, (size_t)(off + (uint64_t)take - z_start));
      }
      continue;
    }
    if (push_snapshot_read_task(tasks, num_tasks, cap_tasks, dst + off,
                                file_off + off, take) < 0) {
      *num_tasks = saved_num_tasks;
      return -1;
    }
    queued_bytes += (uint64_t)take;
  }
  if (queued_bytes_out != NULL)
    *queued_bytes_out += queued_bytes;
  return 0;
}

static int load_ram_snapshot(const char *path, uint64_t model_bytes,
                             uint8_t *low_ram, uint64_t low_ram_bytes,
                             uint64_t low_ram_zero_limit, uint8_t *cache_ptr,
                             uint64_t cache_ram_bytes, int cache_is_zero,
                             uint8_t *draft_cache_ptr,
                             uint64_t draft_cache_bytes_mapped,
                             int draft_cache_is_zero,
                             SnapshotHeaderV2 *v2_hdr_out, int *is_v2_out) {
  if (is_v2_out != NULL) {
    *is_v2_out = 0;
  }
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    fprintf(stderr, "aiah-kvm: --snapshot-load '%s': %s (continuing cold)\n",
            path, strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) < 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
      (uint64_t)st.st_size < sizeof(SnapshotHeader)) {
    fprintf(stderr,
            "aiah-kvm: --snapshot-load '%s': invalid snapshot file (continuing cold)\n",
            path);
    close(fd);
    return -1;
  }
  uint8_t magic_peek[SNAPSHOT_MAGIC_LEN];
  if (pread_exact(fd, magic_peek, sizeof(magic_peek), 0) < 0) {
    fprintf(stderr,
            "aiah-kvm: --snapshot-load '%s': failed reading magic: %s (continuing cold)\n",
            path, strerror(errno));
    close(fd);
    return -1;
  }

  /* V2 page-aligned snapshot format ("AIAHSNP2"). */
  if (memcmp(magic_peek, SNAPSHOT_V2_MAGIC, SNAPSHOT_V2_MAGIC_LEN) == 0) {
    if ((uint64_t)st.st_size < SNAPSHOT_V2_HEADER_BYTES) {
      fprintf(stderr,
              "aiah-kvm: --snapshot-load '%s': truncated V2 header (continuing cold)\n",
              path);
      close(fd);
      return -1;
    }
    SnapshotHeaderV2 hdr2;
    if (pread_exact(fd, &hdr2, sizeof(hdr2), 0) < 0) {
      fprintf(stderr,
              "aiah-kvm: --snapshot-load '%s': failed reading V2 header: %s (continuing cold)\n",
              path, strerror(errno));
      close(fd);
      return -1;
    }
    if (snapshot_v2_validate_header(&hdr2, (uint64_t)st.st_size, low_ram_bytes,
                                    model_bytes, 0, "--snapshot-load",
                                    path) < 0) {
      close(fd);
      return -1;
    }
    if (hdr2.f.cache_bytes > cache_ram_bytes ||
        hdr2.f.draft_cache_bytes > draft_cache_bytes_mapped ||
        (hdr2.f.draft_cache_bytes > 0ULL && draft_cache_ptr == NULL)) {
      fprintf(stderr,
              "aiah-kvm: --snapshot-load '%s': V2 cache layout mismatch (continuing cold)\n",
              path);
      close(fd);
      return -1;
    }
    uint64_t off = SNAPSHOT_V2_HEADER_BYTES;
    uint64_t low_block_base = 0ULL;
    uint64_t cache_block_base = snapshot_v2_region_blocks(hdr2.f.ram_bytes);
    uint64_t draft_block_base =
        cache_block_base + snapshot_v2_region_blocks(hdr2.f.cache_bytes);
    SnapshotReadTask *read_tasks = NULL;
    size_t num_read_tasks = 0u;
    size_t cap_read_tasks = 0u;
    int queue_ok =
        (queue_snapshot_v2_region_reads(&hdr2, low_ram, hdr2.f.ram_bytes,
                                        low_ram_zero_limit, off, low_block_base,
                                        &read_tasks, &num_read_tasks,
                                        &cap_read_tasks, NULL) == 0);
    off += hdr2.f.ram_bytes;
    if (queue_ok) {
      queue_ok = (queue_snapshot_v2_region_reads(
                      &hdr2, cache_ptr, hdr2.f.cache_bytes,
                      cache_is_zero ? hdr2.f.cache_bytes : 0ULL, off,
                      cache_block_base, &read_tasks, &num_read_tasks,
                      &cap_read_tasks, NULL) == 0);
    }
    off += hdr2.f.cache_bytes;
    if (queue_ok) {
      queue_ok = (queue_snapshot_v2_region_reads(
                      &hdr2, draft_cache_ptr, hdr2.f.draft_cache_bytes,
                      draft_cache_is_zero ? hdr2.f.draft_cache_bytes : 0ULL,
                      off, draft_block_base, &read_tasks, &num_read_tasks,
                      &cap_read_tasks, NULL) == 0);
    }
    int read_ok =
        queue_ok &&
        (run_snapshot_read_workers(fd, read_tasks, num_read_tasks) == 0);
    free(read_tasks);
    if (!read_ok) {
      fprintf(stderr,
              "aiah-kvm: --snapshot-load '%s': failed reading V2 payload: %s (continuing cold)\n",
              path, strerror(errno));
      if (hdr2.f.ram_bytes > 0ULL && low_ram != NULL)
        memset(low_ram, 0, (size_t)hdr2.f.ram_bytes);
      if (hdr2.f.cache_bytes > 0ULL && cache_ptr != NULL)
        memset(cache_ptr, 0, (size_t)hdr2.f.cache_bytes);
      if (hdr2.f.draft_cache_bytes > 0ULL && draft_cache_ptr != NULL)
        memset(draft_cache_ptr, 0, (size_t)hdr2.f.draft_cache_bytes);
      close(fd);
      return -1;
    }
    close(fd);
    if (v2_hdr_out != NULL) {
      *v2_hdr_out = hdr2;
    }
    if (is_v2_out != NULL) {
      *is_v2_out = 1;
    }
    return 0;
  }

  /* Backward-compatible V1 snapshot format ("AIAH_SNAP_V1"). */
  SnapshotHeader hdr;
  if (pread_exact(fd, &hdr, sizeof(hdr), 0) < 0) {
    fprintf(stderr,
            "aiah-kvm: --snapshot-load '%s': failed reading header: %s (continuing cold)\n",
            path, strerror(errno));
    close(fd);
    return -1;
  }
  if (memcmp(hdr.magic, SNAPSHOT_MAGIC, SNAPSHOT_MAGIC_LEN) != 0 ||
      hdr.version != SNAPSHOT_VERSION || hdr.flags != 0U ||
      hdr.reserved[0] != 0ULL || hdr.reserved[1] != 0ULL) {
    fprintf(stderr,
            "aiah-kvm: --snapshot-load '%s': invalid header magic/version (continuing cold)\n",
            path);
    close(fd);
    return -1;
  }
  if (hdr.model_bytes != model_bytes || hdr.cache_bytes > cache_ram_bytes ||
      hdr.draft_cache_bytes > draft_cache_bytes_mapped ||
      (hdr.draft_cache_bytes > 0ULL && draft_cache_ptr == NULL)) {
    fprintf(stderr,
            "aiah-kvm: --snapshot-load '%s': layout mismatch (model=%" PRIu64
            "/%" PRIu64 ", cache=%" PRIu64 "/%" PRIu64 ", draft=%" PRIu64
            "/%" PRIu64 ") (continuing cold)\n",
            path, hdr.model_bytes, model_bytes, hdr.cache_bytes,
            cache_ram_bytes, hdr.draft_cache_bytes, draft_cache_bytes_mapped);
    close(fd);
    return -1;
  }
  if (hdr.cache_bytes > (uint64_t)INT64_MAX - sizeof(SnapshotHeader) ||
      hdr.draft_cache_bytes >
          (uint64_t)INT64_MAX - sizeof(SnapshotHeader) - hdr.cache_bytes) {
    fprintf(stderr,
            "aiah-kvm: --snapshot-load '%s': snapshot size overflow (continuing cold)\n",
            path);
    close(fd);
    return -1;
  }
  uint64_t expected_size =
      sizeof(SnapshotHeader) + hdr.cache_bytes + hdr.draft_cache_bytes;
  if ((uint64_t)st.st_size != expected_size) {
    fprintf(stderr,
            "aiah-kvm: --snapshot-load '%s': size mismatch (file=%" PRIu64
            ", expected=%" PRIu64 ") (continuing cold)\n",
            path, (uint64_t)st.st_size, expected_size);
    close(fd);
    return -1;
  }
  if (hdr.cache_bytes > 0ULL &&
      pread_exact(fd, cache_ptr, (size_t)hdr.cache_bytes,
                  (off_t)sizeof(SnapshotHeader)) < 0) {
    fprintf(stderr,
            "aiah-kvm: --snapshot-load '%s': failed reading cache payload: %s (continuing cold)\n",
            path, strerror(errno));
    memset(cache_ptr, 0, (size_t)hdr.cache_bytes);
    close(fd);
    return -1;
  }
  if (hdr.draft_cache_bytes > 0ULL &&
      pread_exact(fd, draft_cache_ptr, (size_t)hdr.draft_cache_bytes,
                  (off_t)(sizeof(SnapshotHeader) + hdr.cache_bytes)) < 0) {
    fprintf(stderr,
            "aiah-kvm: --snapshot-load '%s': failed reading draft cache payload: %s (continuing cold)\n",
            path, strerror(errno));
    if (hdr.cache_bytes > 0ULL) {
      memset(cache_ptr, 0, (size_t)hdr.cache_bytes);
    }
    memset(draft_cache_ptr, 0, (size_t)hdr.draft_cache_bytes);
    close(fd);
    return -1;
  }
  close(fd);
  return 0;
}

static int mem_is_zero_fast(const uint8_t *buf, size_t len) {
  size_t i = 0u;
  while (i + 32u <= len) {
    uint64_t a, b, c, d;
    memcpy(&a, buf + i + 0u, sizeof(a));
    memcpy(&b, buf + i + 8u, sizeof(b));
    memcpy(&c, buf + i + 16u, sizeof(c));
    memcpy(&d, buf + i + 24u, sizeof(d));
    if ((a | b | c | d) != 0ULL)
      return 0;
    i += 32u;
  }
  while (i + 8u <= len) {
    uint64_t v;
    memcpy(&v, buf + i, sizeof(v));
    if (v != 0ULL)
      return 0;
    i += 8u;
  }
  for (; i < len; i++) {
    if (buf[i] != 0u)
      return 0;
  }
  return 1;
}

static int write_sparse_snapshot_region(int fd, int pagemap_fd,
                                        const uint8_t *buf, uint64_t region_len,
                                        uint64_t anon_pagemap_limit,
                                        uint64_t file_off,
                                        uint64_t block_base_idx,
                                        SnapshotHeaderV2 *hdr,
                                        int record_bitmap,
                                        uint64_t *bytes_written_out) {
  if (buf == NULL || region_len == 0ULL)
    return 0;
  const uint64_t page_bytes = 4096ULL;
  const uint64_t pm_backed_mask = (1ULL << 63) | (1ULL << 62);
  uint64_t pme[SNAPSHOT_V2_BLOCK_BYTES / 4096ULL];
  uint64_t n_blocks = snapshot_v2_region_blocks(region_len);

  for (uint64_t b = 0ULL; b < n_blocks; b++) {
    uint64_t block_off = b * SNAPSHOT_V2_BLOCK_BYTES;
    uint64_t block_rem = region_len - block_off;
    uint64_t block_len =
        block_rem > SNAPSHOT_V2_BLOCK_BYTES ? SNAPSHOT_V2_BLOCK_BYTES : block_rem;
    const uint8_t *blk_ptr = buf + block_off;

    int use_pm = 0;
#ifdef __linux__
    if (pagemap_fd >= 0 && block_off + block_len <= anon_pagemap_limit &&
        (((uintptr_t)blk_ptr) & 4095U) == 0U && (block_len & 4095ULL) == 0ULL) {
      size_t n_pages = (size_t)(block_len >> 12);
      uint64_t vpn = (uint64_t)((uintptr_t)blk_ptr >> 12);
      if (vpn <= (uint64_t)(INT64_MAX / (int64_t)sizeof(uint64_t)) &&
          pread_exact(pagemap_fd, pme, n_pages * sizeof(uint64_t),
                      (off_t)(vpn * sizeof(uint64_t))) == 0) {
        use_pm = 1;
      }
    }
#else
    (void)pagemap_fd;
    (void)anon_pagemap_limit;
    (void)pm_backed_mask;
    (void)pme;
#endif

    if (use_pm) {
      size_t n_pages = (size_t)(block_len >> 12);
      int any_backed = 0;
      for (size_t p = 0u; p < n_pages; p++) {
        if ((pme[p] & pm_backed_mask) != 0ULL) {
          any_backed = 1;
          break;
        }
      }
      if (!any_backed)
        continue;
    }

    int block_nonzero = 0;
    uint64_t run_start = 0ULL;
    uint64_t run_end = 0ULL;
    for (uint64_t p_off = 0ULL; p_off < block_len; p_off += page_bytes) {
      size_t chunk = (size_t)((block_len - p_off > page_bytes)
                                  ? page_bytes
                                  : (block_len - p_off));
      int is_zero = 0;
      if (use_pm && (pme[p_off >> 12] & pm_backed_mask) == 0ULL) {
        is_zero = 1;
      } else {
        is_zero = mem_is_zero_fast(blk_ptr + p_off, chunk);
      }
      if (!is_zero) {
        if (run_end == run_start) {
          run_start = p_off;
        }
        run_end = p_off + (uint64_t)chunk;
      } else if (run_end > run_start) {
        if (pwrite_exact(fd, blk_ptr + run_start, (size_t)(run_end - run_start),
                         (off_t)(file_off + block_off + run_start)) < 0) {
          return -1;
        }
        *bytes_written_out += (run_end - run_start);
        block_nonzero = 1;
        run_start = run_end = 0ULL;
      }
    }
    if (run_end > run_start) {
      if (pwrite_exact(fd, blk_ptr + run_start, (size_t)(run_end - run_start),
                       (off_t)(file_off + block_off + run_start)) < 0) {
        return -1;
      }
      *bytes_written_out += (run_end - run_start);
      block_nonzero = 1;
    }
    if (block_nonzero && record_bitmap) {
      snapshot_v2_bitmap_set(hdr, block_base_idx + b);
    }
  }
  return 0;
}

static int save_ram_snapshot_v2(const char *path, const VcpuCtx *vcpu_ctxs,
                                uint32_t vcpu_count, int save_vcpu,
                                int warm_ready, uint64_t entry_rip,
                                uint64_t model_bytes, const uint8_t *low_ram,
                                uint64_t low_ram_bytes,
                                uint64_t low_ram_anon_limit,
                                const uint8_t *cache_ptr,
                                uint64_t cache_ram_bytes, int cache_is_anon,
                                const uint8_t *draft_cache_ptr,
                                uint64_t draft_cache_bytes_mapped,
                                int draft_cache_is_anon) {
  uint64_t t0 = monotonic_ns();
  uint64_t low_bytes_out = (low_ram != NULL) ? low_ram_bytes : 0ULL;
  uint64_t cache_bytes_out = (cache_ptr != NULL) ? cache_ram_bytes : 0ULL;
  uint64_t draft_bytes_out =
      (draft_cache_ptr != NULL) ? draft_cache_bytes_mapped : 0ULL;
  if (low_bytes_out > (uint64_t)INT64_MAX - SNAPSHOT_V2_HEADER_BYTES ||
      cache_bytes_out >
          (uint64_t)INT64_MAX - SNAPSHOT_V2_HEADER_BYTES - low_bytes_out ||
      draft_bytes_out > (uint64_t)INT64_MAX - SNAPSHOT_V2_HEADER_BYTES -
                            low_bytes_out - cache_bytes_out) {
    fprintf(stderr, "aiah-kvm: --snapshot-save '%s': snapshot size overflow\n",
            path);
    return -1;
  }
  uint64_t total_file_bytes = SNAPSHOT_V2_HEADER_BYTES + low_bytes_out +
                              cache_bytes_out + draft_bytes_out;
  size_t path_len = strlen(path);
  char pid_suffix[32];
  int slen = snprintf(pid_suffix, sizeof(pid_suffix), ".tmp.%ld",
                      (long)getpid());
  if (slen <= 0 || (size_t)slen >= sizeof(pid_suffix) ||
      path_len > SIZE_MAX - (size_t)slen - 1U) {
    fprintf(stderr, "aiah-kvm: --snapshot-save path too long\n");
    return -1;
  }
  char *tmp_path = (char *)malloc(path_len + (size_t)slen + 1U);
  if (tmp_path == NULL) {
    perror("malloc snapshot tmp path");
    return -1;
  }
  memcpy(tmp_path, path, path_len);
  memcpy(tmp_path + path_len, pid_suffix, (size_t)slen + 1U);

  int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0) {
    fprintf(stderr, "aiah-kvm: --snapshot-save open '%s': %s\n", tmp_path,
            strerror(errno));
    free(tmp_path);
    return -1;
  }

  SnapshotHeaderV2 hdr;
  memset(&hdr, 0, sizeof(hdr));
  memcpy(hdr.f.magic, SNAPSHOT_V2_MAGIC, SNAPSHOT_V2_MAGIC_LEN);
  hdr.f.version = SNAPSHOT_V2_VERSION;
  hdr.f.header_bytes = SNAPSHOT_V2_HEADER_BYTES;
  hdr.f.vcpu_count = vcpu_count;
  hdr.f.ram_bytes = low_bytes_out;
  hdr.f.entry_rip = entry_rip;
  hdr.f.model_bytes = model_bytes;
  hdr.f.cache_bytes = cache_bytes_out;
  hdr.f.draft_cache_bytes = draft_bytes_out;
  if (low_bytes_out > 0ULL) {
    hdr.f.flags |= SNAPSHOT_V2_FLAG_HAS_LOW_RAM;
  }
  if (cache_bytes_out > 0ULL) {
    hdr.f.flags |= SNAPSHOT_V2_FLAG_HAS_CACHE;
  }
  if (draft_bytes_out > 0ULL) {
    hdr.f.flags |= SNAPSHOT_V2_FLAG_HAS_DRAFT_CACHE;
  }
  hdr.f.flags |= SNAPSHOT_V2_FLAG_MTP_KNOWN;
  if (draft_bytes_out > 0ULL &&
      atomic_load_explicit(&g_guest_mtp_ready, memory_order_acquire) != 0) {
    hdr.f.flags |= SNAPSHOT_V2_FLAG_MTP_READY;
  }
  hdr.f.flags |= (g_snapshot_repack_flags & SNAPSHOT_V2_REPACK_MASK);
  int record_bitmap =
      snapshot_v2_bitmap_fits(low_bytes_out, cache_bytes_out, draft_bytes_out);
  if (record_bitmap) {
    hdr.f.flags |= SNAPSHOT_V2_FLAG_HAS_NONZERO_BITMAP;
  }
#ifdef __linux__
  if (save_vcpu && vcpu_ctxs != NULL && vcpu_count >= 1U &&
      vcpu_count <= (uint32_t)MAX_VCPUS) {
    int all_ok = 1;
    int all_xcrs = 1;
    for (uint32_t i = 0U; i < vcpu_count; i++) {
      int vfd = vcpu_ctxs[i].vcpu_fd;
      if (vfd < 0 ||
          ioctl(vfd, KVM_GET_REGS, &hdr.f.vcpus[i].regs) != 0 ||
          ioctl(vfd, KVM_GET_SREGS, &hdr.f.vcpus[i].sregs) != 0 ||
          ioctl(vfd, KVM_GET_FPU, &hdr.f.vcpus[i].fpu) != 0) {
        all_ok = 0;
        break;
      }
      if (ioctl(vfd, KVM_GET_XCRS, &hdr.f.vcpus[i].xcrs) != 0) {
        all_xcrs = 0;
      }
    }
    if (all_ok) {
      hdr.f.flags |= SNAPSHOT_V2_FLAG_HAS_VCPU;
      hdr.f.entry_rip = hdr.f.vcpus[0].regs.rip;
      if (all_xcrs) {
        hdr.f.flags |= SNAPSHOT_V2_FLAG_HAS_XCRS;
      }
      if (warm_ready) {
        hdr.f.flags |= SNAPSHOT_V2_FLAG_WARM_READY;
      }
    } else {
      fprintf(stderr,
              "aiah-kvm: --snapshot-save warning: failed capturing vCPU "
              "state (%s); saving RAM-only V2 snapshot\n",
              strerror(errno));
      memset(hdr.f.vcpus, 0, sizeof(hdr.f.vcpus));
    }
  }
#else
  (void)vcpu_ctxs;
  (void)save_vcpu;
  (void)warm_ready;
#endif

  int ok = 1;
  while (ftruncate(fd, (off_t)total_file_bytes) < 0) {
    if (errno == EINTR)
      continue;
    fprintf(stderr, "aiah-kvm: --snapshot-save ftruncate '%s': %s\n", tmp_path,
            strerror(errno));
    ok = 0;
    break;
  }

  int pagemap_fd = -1;
#ifdef __linux__
  if (ok && sysconf(_SC_PAGESIZE) == 4096L) {
    pagemap_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
  }
#endif

  uint64_t bytes_written = 0ULL;
  uint64_t off = SNAPSHOT_V2_HEADER_BYTES;
  uint64_t low_block_base = 0ULL;
  uint64_t cache_block_base = snapshot_v2_region_blocks(low_bytes_out);
  uint64_t draft_block_base =
      cache_block_base + snapshot_v2_region_blocks(cache_bytes_out);

  if (ok && low_bytes_out > 0ULL &&
      write_sparse_snapshot_region(fd, pagemap_fd, low_ram, low_bytes_out,
                                   low_ram_anon_limit, off, low_block_base,
                                   &hdr, record_bitmap, &bytes_written) < 0) {
    fprintf(stderr, "aiah-kvm: --snapshot-save write low RAM '%s': %s\n",
            tmp_path, strerror(errno));
    ok = 0;
  }
  off += low_bytes_out;
  if (ok && cache_bytes_out > 0ULL &&
      write_sparse_snapshot_region(fd, pagemap_fd, cache_ptr, cache_bytes_out,
                                   cache_is_anon ? cache_bytes_out : 0ULL, off,
                                   cache_block_base, &hdr, record_bitmap,
                                   &bytes_written) < 0) {
    fprintf(stderr, "aiah-kvm: --snapshot-save write cache '%s': %s\n",
            tmp_path, strerror(errno));
    ok = 0;
  }
  off += cache_bytes_out;
  if (ok && draft_bytes_out > 0ULL &&
      write_sparse_snapshot_region(
          fd, pagemap_fd, draft_cache_ptr, draft_bytes_out,
          draft_cache_is_anon ? draft_bytes_out : 0ULL, off, draft_block_base,
          &hdr, record_bitmap, &bytes_written) < 0) {
    fprintf(stderr, "aiah-kvm: --snapshot-save write draft cache '%s': %s\n",
            tmp_path, strerror(errno));
    ok = 0;
  }
  if (pagemap_fd >= 0) {
    close(pagemap_fd);
  }

  if (ok) {
    hdr.f.header_checksum = snapshot_v2_compute_checksum(&hdr);
    if (pwrite_exact(fd, &hdr, sizeof(hdr), 0) < 0) {
      fprintf(stderr, "aiah-kvm: --snapshot-save write header '%s': %s\n",
              tmp_path, strerror(errno));
      ok = 0;
    }
  }
  if (close(fd) != 0) {
    if (ok) {
      fprintf(stderr, "aiah-kvm: --snapshot-save close '%s': %s\n", tmp_path,
              strerror(errno));
    }
    ok = 0;
  }
  if (!ok) {
    (void)unlink(tmp_path);
    free(tmp_path);
    return -1;
  }
  if (rename(tmp_path, path) < 0) {
    fprintf(stderr, "aiah-kvm: --snapshot-save rename '%s' -> '%s': %s\n",
            tmp_path, path, strerror(errno));
    (void)unlink(tmp_path);
    free(tmp_path);
    return -1;
  }
  free(tmp_path);
  uint64_t t1 = monotonic_ns();
  double elapsed_ms = (t1 >= t0) ? (double)(t1 - t0) / 1e6 : 0.0;
  fprintf(stderr,
          "aiah-kvm: --snapshot-save '%s': saved V2 snapshot (vcpus=%u, "
          "warm_ready=%u, rip=0x%" PRIx64 ", written=%.1f/%.1f MiB) in %.2f ms\n",
          path, hdr.f.vcpu_count,
          (hdr.f.flags & SNAPSHOT_V2_FLAG_WARM_READY) != 0U ? 1U : 0U,
          hdr.f.entry_rip, (double)bytes_written / (1024.0 * 1024.0),
          (double)total_file_bytes / (1024.0 * 1024.0), elapsed_ms);
  return 0;
}

/* --- Zero-Overhead In-Flight Parallel Q6K_TILE4 GGUF v3 Repacker --- */

#define GGUF_MAGIC_LE 0x46554747U /* "GGUF" */
#define GGUF_VERSION_3 3U
#define GGUF_DEFAULT_ALIGNMENT 32ULL
#define GGML_TYPE_Q4_0 2U
#define GGML_TYPE_Q6_K 14U
#define REPACK_TILE4_MAX_THREADS MAX_HOST_CPUS
#define REPACK_HUGE_PAGE_BYTES (2ULL * 1024ULL * 1024ULL)
#define REPACK_COPY_CHUNK_BYTES (2ULL * 1024ULL * 1024ULL)
#define REPACK_2D_CHUNK_BYTES (4ULL * 1024ULL * 1024ULL)
#define REPACK_SLICE_CHUNK 16U
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

typedef struct {
  uint8_t *base;
  size_t size;
  size_t pos;
} GgufCursor;

static int gguf_read_bytes(GgufCursor *c, void *dst, size_t n) {
  if (n > c->size - c->pos)
    return -1;
  if (n > 0u) {
    memcpy(dst, c->base + c->pos, n);
    c->pos += n;
  }
  return 0;
}

static int gguf_skip_bytes(GgufCursor *c, uint64_t n) {
  if (n > (uint64_t)(c->size - c->pos))
    return -1;
  c->pos += (size_t)n;
  return 0;
}

static int gguf_read_u32(GgufCursor *c, uint32_t *out) {
  return gguf_read_bytes(c, out, sizeof(*out));
}

static int gguf_read_u64(GgufCursor *c, uint64_t *out) {
  return gguf_read_bytes(c, out, sizeof(*out));
}

static int gguf_read_str_view(GgufCursor *c, const char **ptr_out,
                              size_t *len_out) {
  uint64_t len = 0;
  if (gguf_read_u64(c, &len) < 0)
    return -1;
  if (len > (uint64_t)(c->size - c->pos))
    return -1;
  *ptr_out = (const char *)(c->base + c->pos);
  *len_out = (size_t)len;
  c->pos += (size_t)len;
  return 0;
}

static int gguf_name_eq(const char *name, size_t len, const char *lit) {
  size_t lit_len = strlen(lit);
  return len == lit_len && memcmp(name, lit, lit_len) == 0;
}

static int gguf_skip_value(GgufCursor *c, uint32_t vtype, int depth) {
  static const uint8_t scalar_sizes[13] = {
      1u, /* 0: UINT8 */
      1u, /* 1: INT8 */
      2u, /* 2: UINT16 */
      2u, /* 3: INT16 */
      4u, /* 4: UINT32 */
      4u, /* 5: INT32 */
      4u, /* 6: FLOAT32 */
      1u, /* 7: BOOL */
      0u, /* 8: STRING */
      0u, /* 9: ARRAY */
      8u, /* 10: UINT64 */
      8u, /* 11: INT64 */
      8u, /* 12: FLOAT64 */
  };
  if (depth > 8 || vtype >= 13u)
    return -1;
  if (vtype == 8u) {
    uint64_t len = 0;
    if (gguf_read_u64(c, &len) < 0)
      return -1;
    return gguf_skip_bytes(c, len);
  }
  if (vtype == 9u) {
    uint32_t etype = 0;
    uint64_t count = 0;
    if (gguf_read_u32(c, &etype) < 0 || gguf_read_u64(c, &count) < 0)
      return -1;
    if (etype >= 13u)
      return -1;
    uint8_t esz = scalar_sizes[etype];
    if (esz != 0u) {
      size_t rem = c->size - c->pos;
      if (count > (uint64_t)(rem / (size_t)esz))
        return -1;
      c->pos += (size_t)(count * (uint64_t)esz);
      return 0;
    }
    if (count > (uint64_t)((c->size - c->pos) / 8u))
      return -1;
    for (uint64_t i = 0; i < count; i++) {
      if (gguf_skip_value(c, etype, depth + 1) < 0)
        return -1;
    }
    return 0;
  }
  return gguf_skip_bytes(c, scalar_sizes[vtype]);
}

typedef struct {
  size_t type_offset;
  uint64_t data_offset;
  unsigned width;
  unsigned rows;
  unsigned slices;
  size_t row_bytes;
  size_t slice_bytes;
  size_t total_bytes;
  uint32_t target_type;
} RepackTensorTask;

typedef struct {
  size_t start;
  size_t end;
} RepackDirtyInterval;

typedef enum {
  REPACK_WORK_COPY = 0,
  REPACK_WORK_Q4_0_4X8 = 1,
  REPACK_WORK_Q6K_TILE4 = 2,
  REPACK_WORK_Q4_0_4X8_INPLACE = 3,
  REPACK_WORK_Q6K_TILE4_INPLACE = 4,
} RepackWorkKind;

typedef struct {
  RepackWorkKind kind;
  size_t offset;
  size_t len;
  unsigned width;
  unsigned rows;
  unsigned slice_start;
  unsigned slice_end;
  size_t slice_bytes;
} RepackWorkItem;

typedef struct {
  const uint8_t *src_base;
  uint8_t *dst_base;
  const RepackWorkItem *items;
  size_t num_items;
  atomic_size_t next_idx;
  atomic_int error;
} RepackWorkCtx;

typedef struct {
  RepackWorkCtx *ctx;
  uint8_t *tile_scratch;
} RepackWorkerArg;

static int compare_repack_task_offset(const void *a, const void *b) {
  const RepackTensorTask *ta = (const RepackTensorTask *)a;
  const RepackTensorTask *tb = (const RepackTensorTask *)b;
  if (ta->data_offset < tb->data_offset)
    return -1;
  if (ta->data_offset > tb->data_offset)
    return 1;
  return 0;
}

static int append_dirty_interval(RepackDirtyInterval **intervals,
                                 size_t *num_intervals, size_t *cap_intervals,
                                 size_t start, size_t end,
                                 size_t mapped_bytes) {
  if (start >= end || start >= mapped_bytes)
    return 0;
  if (end > mapped_bytes)
    end = mapped_bytes;
  const size_t hp = (size_t)REPACK_HUGE_PAGE_BYTES;
  size_t a = start & ~(hp - 1u);
  size_t b = (end > SIZE_MAX - (hp - 1u))
                 ? mapped_bytes
                 : ((end + hp - 1u) & ~(hp - 1u));
  if (b > mapped_bytes)
    b = mapped_bytes;
  if (*num_intervals > 0u) {
    RepackDirtyInterval *prev = &(*intervals)[*num_intervals - 1u];
    if (a <= prev->end) {
      if (b > prev->end)
        prev->end = b;
      return 0;
    }
  }
  if (*num_intervals == *cap_intervals) {
    size_t next_cap = (*cap_intervals == 0u) ? 32u : (*cap_intervals * 2u);
    if (next_cap < *cap_intervals ||
        next_cap > SIZE_MAX / sizeof(RepackDirtyInterval)) {
      return -1;
    }
    RepackDirtyInterval *grown = (RepackDirtyInterval *)realloc(
        *intervals, next_cap * sizeof(RepackDirtyInterval));
    if (grown == NULL)
      return -1;
    *intervals = grown;
    *cap_intervals = next_cap;
  }
  (*intervals)[(*num_intervals)++] = (RepackDirtyInterval){
      .start = a,
      .end = b,
  };
  return 0;
}

static int append_work_item(RepackWorkItem **items, size_t *num_items,
                            size_t *cap_items, RepackWorkItem item) {
  if (*num_items == *cap_items) {
    size_t next_cap = (*cap_items == 0u) ? 64u : (*cap_items * 2u);
    if (next_cap < *cap_items || next_cap > SIZE_MAX / sizeof(RepackWorkItem)) {
      return -1;
    }
    RepackWorkItem *grown = (RepackWorkItem *)realloc(
        *items, next_cap * sizeof(RepackWorkItem));
    if (grown == NULL)
      return -1;
    *items = grown;
    *cap_items = next_cap;
  }
  (*items)[(*num_items)++] = item;
  return 0;
}

static int append_copy_range(RepackWorkItem **items, size_t *num_items,
                             size_t *cap_items, size_t start, size_t end) {
  while (start < end) {
    size_t chunk = end - start;
    if (chunk > (size_t)REPACK_COPY_CHUNK_BYTES)
      chunk = (size_t)REPACK_COPY_CHUNK_BYTES;
    if (append_work_item(items, num_items, cap_items,
                         (RepackWorkItem){
                             .kind = REPACK_WORK_COPY,
                             .offset = start,
                             .len = chunk,
                         }) < 0) {
      return -1;
    }
    start += chunk;
  }
  return 0;
}

static int q6k_repack_matrix_to_tile4_inplace(uint8_t *mat, unsigned rows,
                                              unsigned width,
                                              uint8_t *tile_scratch) {
  if ((rows & 3u) != 0u || (width & 255u) != 0u || tile_scratch == NULL)
    return -1;
  size_t row_bytes = ((size_t)width / 256u) * (size_t)AIAH_Q6K_BLK_BYTES;
  size_t tile_bytes = row_bytes * 4u;
  for (unsigned r = 0u; r < rows; r += 4u) {
    uint8_t *tile = mat + (size_t)r * row_bytes;
    memcpy(tile_scratch, tile, tile_bytes);
    q6k_repack_4rows_to_tile4(tile_scratch, row_bytes, width, tile);
  }
  return 0;
}

static void *repack_tile4_worker(void *arg) {
  RepackWorkerArg *warg = (RepackWorkerArg *)arg;
  RepackWorkCtx *ctx = warg->ctx;
  uint8_t *tile_scratch = warg->tile_scratch;
#if defined(AIAH_Q4_0_REPACK_USE_NT) && AIAH_Q4_0_REPACK_USE_NT
  int did_nt_q4_0 = 0;
#endif

  for (;;) {
    if (atomic_load_explicit(&ctx->error, memory_order_relaxed) != 0)
      break;
    size_t idx =
        atomic_fetch_add_explicit(&ctx->next_idx, 1u, memory_order_relaxed);
    if (idx >= ctx->num_items)
      break;
    const RepackWorkItem *item = &ctx->items[idx];
    if (item->kind == REPACK_WORK_COPY) {
      if (item->len > 0u) {
        memcpy(ctx->dst_base + item->offset, ctx->src_base + item->offset,
               item->len);
      }
    } else if (item->kind == REPACK_WORK_Q4_0_4X8) {
#if defined(AIAH_Q4_0_REPACK_USE_NT) && AIAH_Q4_0_REPACK_USE_NT
      did_nt_q4_0 = 1;
#endif
      for (unsigned s = item->slice_start; s < item->slice_end; s++) {
        size_t slice_off = item->offset + (size_t)s * item->slice_bytes;
        if (q4_0_repack_matrix_to_4x8_nofence(ctx->src_base + slice_off,
                                              item->rows, item->width,
                                              ctx->dst_base + slice_off) != 0) {
          atomic_store_explicit(&ctx->error, 1, memory_order_relaxed);
          break;
        }
      }
    } else if (item->kind == REPACK_WORK_Q4_0_4X8_INPLACE) {
      for (unsigned s = item->slice_start; s < item->slice_end; s++) {
        size_t slice_off = item->offset + (size_t)s * item->slice_bytes;
        if (q4_0_repack_matrix_to_4x8_inplace(ctx->dst_base + slice_off,
                                              item->rows, item->width,
                                              tile_scratch) != 0) {
          atomic_store_explicit(&ctx->error, 1, memory_order_relaxed);
          break;
        }
      }
    } else if (item->kind == REPACK_WORK_Q6K_TILE4_INPLACE) {
      if (q6k_repack_matrix_to_tile4_inplace(ctx->dst_base + item->offset,
                                             item->rows, item->width,
                                             tile_scratch) != 0) {
        atomic_store_explicit(&ctx->error, 1, memory_order_relaxed);
        break;
      }
    } else {
      if (q6k_repack_matrix_to_tile4(ctx->src_base + item->offset, item->rows,
                                     item->width,
                                     ctx->dst_base + item->offset) != 0) {
        atomic_store_explicit(&ctx->error, 1, memory_order_relaxed);
        break;
      }
    }
  }

#if defined(AIAH_Q4_0_REPACK_USE_NT) && AIAH_Q4_0_REPACK_USE_NT
  if (did_nt_q4_0) {
    q4_0_repack_fence();
  }
#endif
  return NULL;
}

static int run_repack_workers(const uint8_t *src_base, uint8_t *dst_base,
                              const RepackWorkItem *items, size_t num_items,
                              int n_threads) {
  if (num_items == 0u)
    return 1;
  int threads = n_threads;
  if (threads < 1)
    threads = 1;
  if (threads > REPACK_TILE4_MAX_THREADS)
    threads = REPACK_TILE4_MAX_THREADS;
  if ((size_t)threads > num_items)
    threads = (int)num_items;

  // Pre-allocate per-thread 4-row scratch BEFORE mutating any dst_base bytes so
  // in-place MAP_SHARED repacking cannot fail halfway through on OOM.
  size_t max_scratch = 0u;
  for (size_t i = 0u; i < num_items; i++) {
    size_t need = 0u;
    if (items[i].kind == REPACK_WORK_Q4_0_4X8_INPLACE) {
      need = ((size_t)items[i].width / 32u) * (size_t)AIAH_Q4_0_4X8_BLK_BYTES;
    } else if (items[i].kind == REPACK_WORK_Q6K_TILE4_INPLACE) {
      need = ((size_t)items[i].width / 256u) * (size_t)AIAH_Q6K_TILE4_BLK_BYTES;
    }
    if (need > max_scratch)
      max_scratch = need;
  }
  uint8_t *scratch_pool = NULL;
  size_t scratch_stride = (max_scratch + 63u) & ~(size_t)63u;
  if (scratch_stride > 0u) {
    scratch_pool = (uint8_t *)malloc((size_t)threads * scratch_stride);
    if (scratch_pool == NULL)
      return 0;
  }

  RepackWorkCtx wctx;
  wctx.src_base = src_base;
  wctx.dst_base = dst_base;
  wctx.items = items;
  wctx.num_items = num_items;
  atomic_init(&wctx.next_idx, 0u);
  atomic_init(&wctx.error, 0);

  RepackWorkerArg wargs[REPACK_TILE4_MAX_THREADS];
  for (int t = 0; t < threads; t++) {
    wargs[t].ctx = &wctx;
    wargs[t].tile_scratch =
        scratch_pool ? (scratch_pool + (size_t)t * scratch_stride) : NULL;
  }

  pthread_t workers[REPACK_TILE4_MAX_THREADS];
  int spawned = 0;
  for (int t = 1; t < threads; t++) {
    pthread_attr_t attr;
    int attr_ready = (pthread_attr_init(&attr) == 0);
#ifdef __linux__
    if (attr_ready && g_avail_cpus > 0u) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(g_cpu_ids[(size_t)t % g_avail_cpus], &cpuset);
      (void)pthread_attr_setaffinity_np(&attr, sizeof(cpuset), &cpuset);
    }
#endif
    int rc = pthread_create(&workers[spawned], attr_ready ? &attr : NULL,
                            repack_tile4_worker, &wargs[t]);
    if (attr_ready) {
      (void)pthread_attr_destroy(&attr);
    }
    if (rc == 0) {
      spawned++;
    }
  }
  (void)repack_tile4_worker(&wargs[0]);
  for (int t = 0; t < spawned; t++) {
    pthread_join(workers[t], NULL);
  }
  free(scratch_pool);
  return atomic_load_explicit(&wctx.error, memory_order_relaxed) == 0;
}

static int append_task_work_items(RepackWorkItem **items, size_t *num_items,
                                  size_t *cap_items, const RepackTensorTask *t,
                                  size_t t_start, int inplace) {
  if (t->slices > 1u) {
    RepackWorkKind kind = inplace ? REPACK_WORK_Q4_0_4X8_INPLACE
                                  : REPACK_WORK_Q4_0_4X8;
    for (unsigned s = 0u; s < t->slices; s += (unsigned)REPACK_SLICE_CHUNK) {
      unsigned s_end = (t->slices - s < (unsigned)REPACK_SLICE_CHUNK)
                           ? t->slices
                           : (s + (unsigned)REPACK_SLICE_CHUNK);
      if (append_work_item(items, num_items, cap_items,
                           (RepackWorkItem){
                               .kind = kind,
                               .offset = t_start,
                               .len = (size_t)(s_end - s) * t->slice_bytes,
                               .width = t->width,
                               .rows = t->rows,
                               .slice_start = s,
                               .slice_end = s_end,
                               .slice_bytes = t->slice_bytes,
                           }) < 0) {
        return -1;
      }
    }
    return 0;
  }
  RepackWorkKind kind =
      (t->target_type == (uint32_t)AIAH_GGML_TYPE_Q4_0_4X8)
          ? (inplace ? REPACK_WORK_Q4_0_4X8_INPLACE : REPACK_WORK_Q4_0_4X8)
          : (inplace ? REPACK_WORK_Q6K_TILE4_INPLACE : REPACK_WORK_Q6K_TILE4);
  size_t rows_per_chunk =
      ((size_t)REPACK_2D_CHUNK_BYTES / t->row_bytes) & ~(size_t)3u;
  if (rows_per_chunk < 4u)
    rows_per_chunk = 4u;
  if (rows_per_chunk > (size_t)t->rows)
    rows_per_chunk = (size_t)t->rows;
  unsigned chunk_step = (unsigned)rows_per_chunk;
  for (unsigned r = 0u; r < t->rows; r += chunk_step) {
    unsigned r_end = (t->rows - r < chunk_step) ? t->rows : (r + chunk_step);
    unsigned chunk_rows = r_end - r;
    size_t chunk_off = t_start + (size_t)r * t->row_bytes;
    size_t chunk_bytes = (size_t)chunk_rows * t->row_bytes;
    if (append_work_item(items, num_items, cap_items,
                         (RepackWorkItem){
                             .kind = kind,
                             .offset = chunk_off,
                             .len = chunk_bytes,
                             .width = t->width,
                             .rows = chunk_rows,
                             .slice_start = 0u,
                             .slice_end = 1u,
                             .slice_bytes = chunk_bytes,
                         }) < 0) {
      return -1;
    }
  }
  return 0;
}

static int try_open_repack_cache_hit(const char *cache_path,
                                     const uint8_t *src_base,
                                     size_t mapped_bytes, size_t file_bytes,
                                     size_t data_start,
                                     const RepackTensorTask *tasks,
                                     size_t num_tasks, void **out_ptr) {
  if (data_start == 0u || data_start > file_bytes)
    return 0;
  int cfd = open(cache_path, O_RDONLY | O_CLOEXEC);
  if (cfd < 0)
    return 0;
  struct stat cst;
  if (fstat(cfd, &cst) < 0 || cst.st_size < 0 ||
      (size_t)cst.st_size != file_bytes) {
    close(cfd);
    return 0;
  }
  void *cptr = mmap_aligned_2m(mapped_bytes, PROT_READ, MAP_SHARED, cfd, 0);
  close(cfd);
  if (cptr == MAP_FAILED)
    return 0;
#ifdef MADV_HUGEPAGE
  (void)madvise(cptr, mapped_bytes, MADV_HUGEPAGE);
#endif
  // Build the exact expected GGUF header + KV metadata + tensor directory
  // [0..data_start) with ONLY the requested tasks patched to target_type, then
  // verify byte-for-byte equality so mismatched repack flags (e.g. Q6_K_TILE4
  // vs Q6_K) or altered tensor directories can never produce a false cache hit.
  uint8_t *expected_hdr = (uint8_t *)malloc(data_start);
  if (expected_hdr == NULL) {
    (void)munmap(cptr, mapped_bytes);
    return 0;
  }
  memcpy(expected_hdr, src_base, data_start);
  for (size_t i = 0u; i < num_tasks; i++) {
    if (tasks[i].type_offset + sizeof(uint32_t) > data_start) {
      free(expected_hdr);
      (void)munmap(cptr, mapped_bytes);
      return 0;
    }
    uint32_t target = tasks[i].target_type;
    memcpy(expected_hdr + tasks[i].type_offset, &target, sizeof(target));
  }
  int match = (memcmp(cptr, expected_hdr, data_start) == 0);
  free(expected_hdr);
  if (!match) {
    (void)munmap(cptr, mapped_bytes);
    return 0;
  }
  *out_ptr = cptr;
  return 1;
}

static int build_repack_cache_atomic(const char *cache_path,
                                     const uint8_t *src_base,
                                     size_t mapped_bytes, size_t file_bytes,
                                     size_t data_start,
                                     const RepackTensorTask *tasks,
                                     size_t num_tasks, int n_threads,
                                     void **out_ptr) {
  size_t path_len = strlen(cache_path);
  if (path_len == 0u || path_len > 3800u)
    return -1;
  char tmp_path[4096];
  int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", cache_path,
                   (long)getpid());
  if (n <= 0 || (size_t)n >= sizeof(tmp_path))
    return -1;

  (void)unlink(tmp_path);
  int tfd = open(tmp_path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (tfd < 0)
    return -1;
  if (ftruncate(tfd, (off_t)file_bytes) < 0) {
    close(tfd);
    (void)unlink(tmp_path);
    return -1;
  }
  void *tptr =
      mmap(NULL, mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, tfd, 0);
  if (tptr == MAP_FAILED) {
    close(tfd);
    (void)unlink(tmp_path);
    return -1;
  }
#ifdef MADV_HUGEPAGE
  (void)madvise(tptr, mapped_bytes, MADV_HUGEPAGE);
#endif

  RepackWorkItem *items = NULL;
  size_t num_items = 0u;
  size_t cap_items = 0u;
  size_t pos = 0u;
  for (size_t i = 0u; i < num_tasks; i++) {
    size_t t_start = data_start + (size_t)tasks[i].data_offset;
    size_t t_end = t_start + tasks[i].total_bytes;
    if (pos < t_start &&
        append_copy_range(&items, &num_items, &cap_items, pos, t_start) < 0) {
      free(items);
      (void)munmap(tptr, mapped_bytes);
      close(tfd);
      (void)unlink(tmp_path);
      return -1;
    }
    if (append_task_work_items(&items, &num_items, &cap_items, &tasks[i],
                               t_start, 0) < 0) {
      free(items);
      (void)munmap(tptr, mapped_bytes);
      close(tfd);
      (void)unlink(tmp_path);
      return -1;
    }
    pos = t_end;
  }
  if (pos < file_bytes &&
      append_copy_range(&items, &num_items, &cap_items, pos, file_bytes) < 0) {
    free(items);
    (void)munmap(tptr, mapped_bytes);
    close(tfd);
    (void)unlink(tmp_path);
    return -1;
  }

  int ok = run_repack_workers(src_base, (uint8_t *)tptr, items, num_items,
                              n_threads);
  free(items);
  if (ok) {
    for (size_t i = 0u; i < num_tasks; i++) {
      uint32_t new_type = tasks[i].target_type;
      memcpy((uint8_t *)tptr + tasks[i].type_offset, &new_type,
             sizeof(new_type));
    }
  }
  (void)munmap(tptr, mapped_bytes);
  close(tfd);
  if (!ok) {
    (void)unlink(tmp_path);
    return -1;
  }
  if (rename(tmp_path, cache_path) < 0) {
    (void)unlink(tmp_path);
    return -1;
  }

  int cfd = open(cache_path, O_RDONLY | O_CLOEXEC);
  if (cfd < 0)
    return -1;
  void *cptr = mmap_aligned_2m(mapped_bytes, PROT_READ, MAP_SHARED, cfd, 0);
  close(cfd);
  if (cptr == MAP_FAILED)
    return -1;
#ifdef MADV_HUGEPAGE
  (void)madvise(cptr, mapped_bytes, MADV_HUGEPAGE);
#endif
  *out_ptr = cptr;
  return 0;
}

static int repack_gguf_in_place_shared(int model_fd, size_t mapped_bytes,
                                       size_t data_start,
                                       const RepackTensorTask *tasks,
                                       size_t num_tasks, int n_threads) {
  int rw_fd = -1;
  int close_rw_fd = 0;
  int fl = fcntl(model_fd, F_GETFL);
  if (fl >= 0 && (fl & O_ACCMODE) == O_RDWR) {
    rw_fd = model_fd;
  } else {
    char proc_fd[64];
    int n = snprintf(proc_fd, sizeof(proc_fd), "/proc/self/fd/%d", model_fd);
    if (n > 0 && (size_t)n < sizeof(proc_fd)) {
      rw_fd = open(proc_fd, O_RDWR | O_CLOEXEC);
      if (rw_fd >= 0)
        close_rw_fd = 1;
    }
  }
  if (rw_fd < 0)
    return -1;

  void *rw_ptr =
      mmap(NULL, mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, rw_fd, 0);
  if (rw_ptr == MAP_FAILED) {
    if (close_rw_fd)
      close(rw_fd);
    return -1;
  }
#ifdef MADV_HUGEPAGE
  (void)madvise(rw_ptr, mapped_bytes, MADV_HUGEPAGE);
#endif

  RepackWorkItem *items = NULL;
  size_t num_items = 0u;
  size_t cap_items = 0u;
  for (size_t i = 0u; i < num_tasks; i++) {
    size_t t_start = data_start + (size_t)tasks[i].data_offset;
    if (append_task_work_items(&items, &num_items, &cap_items, &tasks[i],
                               t_start, 1) < 0) {
      free(items);
      (void)munmap(rw_ptr, mapped_bytes);
      if (close_rw_fd)
        close(rw_fd);
      return -1;
    }
  }

  int ok = run_repack_workers((const uint8_t *)rw_ptr, (uint8_t *)rw_ptr, items,
                              num_items, n_threads);
  free(items);
  if (ok) {
    for (size_t i = 0u; i < num_tasks; i++) {
      uint32_t new_type = tasks[i].target_type;
      memcpy((uint8_t *)rw_ptr + tasks[i].type_offset, &new_type,
             sizeof(new_type));
    }
  }
  (void)munmap(rw_ptr, mapped_bytes);
  if (close_rw_fd)
    close(rw_fd);
  return ok ? 0 : -1;
}

typedef struct {
  uint8_t *base;
  const RepackDirtyInterval *intervals;
  size_t num_intervals;
  size_t total_chunks;
  _Atomic size_t next_chunk;
} MadvCollapseCtx;

static void *madv_collapse_worker_fn(void *arg) {
  MadvCollapseCtx *ctx = (MadvCollapseCtx *)arg;
  const size_t chunk_bytes = (size_t)REPACK_HUGE_PAGE_BYTES * 8u; // 16 MiB
  for (;;) {
    size_t ci =
        atomic_fetch_add_explicit(&ctx->next_chunk, 1u, memory_order_relaxed);
    if (ci >= ctx->total_chunks)
      break;
    size_t acc = 0u;
    for (size_t k = 0u; k < ctx->num_intervals; k++) {
      size_t iv_start = ctx->intervals[k].start;
      size_t iv_len = ctx->intervals[k].end - iv_start;
      size_t huge_len = iv_len & ~((size_t)REPACK_HUGE_PAGE_BYTES - 1u);
      size_t iv_chunks = (huge_len + chunk_bytes - 1u) / chunk_bytes;
      if (ci < acc + iv_chunks) {
        size_t local = ci - acc;
        size_t off = local * chunk_bytes;
        size_t len = huge_len - off;
        if (len > chunk_bytes)
          len = chunk_bytes;
        if (len > 0u)
          (void)madvise(ctx->base + iv_start + off, len, MADV_COLLAPSE);
        break;
      }
      acc += iv_chunks;
    }
  }
  return NULL;
}

static void run_madv_collapse_workers(uint8_t *base,
                                      const RepackDirtyInterval *intervals,
                                      size_t num_intervals, int n_threads) {
  const size_t chunk_bytes = (size_t)REPACK_HUGE_PAGE_BYTES * 8u;
  size_t total_chunks = 0u;
  for (size_t k = 0u; k < num_intervals; k++) {
    size_t huge_len = (intervals[k].end - intervals[k].start) &
                      ~((size_t)REPACK_HUGE_PAGE_BYTES - 1u);
    total_chunks += (huge_len + chunk_bytes - 1u) / chunk_bytes;
  }
  if (total_chunks == 0u)
    return;
  int threads = n_threads;
  if (threads < 1)
    threads = 1;
  if (threads > REPACK_TILE4_MAX_THREADS)
    threads = REPACK_TILE4_MAX_THREADS;
  if ((size_t)threads > total_chunks)
    threads = (int)total_chunks;

  MadvCollapseCtx ctx = {
      .base = base,
      .intervals = intervals,
      .num_intervals = num_intervals,
      .total_chunks = total_chunks,
      .next_chunk = 0u,
  };
  if (threads == 1) {
    (void)madv_collapse_worker_fn(&ctx);
    return;
  }
  pthread_t tids[REPACK_TILE4_MAX_THREADS];
  int spawned = 0;
  for (int i = 1; i < threads; i++) {
    if (pthread_create(&tids[i], NULL, madv_collapse_worker_fn, &ctx) == 0) {
      spawned++;
    } else {
      break;
    }
  }
  (void)madv_collapse_worker_fn(&ctx);
  for (int i = 1; i <= spawned; i++) {
    (void)pthread_join(tids[i], NULL);
  }
}

// Single-pass 2 MiB THP-preserving parallel GGUF v3 repacker:
// - Untouched 2 MiB regions remain zero-copy MAP_SHARED over model_fd.
// - Only 2 MiB-aligned intervals covering header type patches and repacked
//   tensors are replaced with MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED +
//   MADV_HUGEPAGE and populated in one out-of-place pass from a read-only
//   MAP_SHARED alias of model_fd.
// - Prevents Linux MAP_PRIVATE file CoW from splitting 2 MiB hugepages into
//   hundreds of thousands of 4 KiB PTEs (which caused 4 KiB KVM EPT storms).
static int repack_gguf_weights_parallel(int model_fd, void **model_ptr_inout,
                                        size_t mapped_bytes, size_t file_bytes,
                                        int n_threads, int do_q6k_tile4,
                                        int do_q4_0_4x8, int repack_in_place,
                                        const char *repack_cache_path) {
  if (model_fd < 0 || model_ptr_inout == NULL || *model_ptr_inout == NULL ||
      mapped_bytes == 0u || file_bytes < 24u || file_bytes > mapped_bytes) {
    return -1;
  }
  uint8_t *base = (uint8_t *)(*model_ptr_inout);
  uint64_t t0 = monotonic_ns();

  GgufCursor c = {.base = base, .size = file_bytes, .pos = 0u};
  uint32_t magic = 0;
  uint32_t version = 0;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  if (gguf_read_u32(&c, &magic) < 0 || gguf_read_u32(&c, &version) < 0 ||
      gguf_read_u64(&c, &n_tensors) < 0 || gguf_read_u64(&c, &n_kv) < 0) {
    return -1;
  }
  if (magic != GGUF_MAGIC_LE || version != GGUF_VERSION_3) {
    return -1;
  }
  if (n_kv > (uint64_t)((c.size - c.pos) / 12u)) {
    return -1;
  }

  uint64_t alignment = GGUF_DEFAULT_ALIGNMENT;
  for (uint64_t i = 0; i < n_kv; i++) {
    const char *key = NULL;
    size_t key_len = 0;
    uint32_t vtype = 0;
    if (gguf_read_str_view(&c, &key, &key_len) < 0 ||
        gguf_read_u32(&c, &vtype) < 0) {
      return -1;
    }
    if (gguf_name_eq(key, key_len, "general.alignment")) {
      uint64_t parsed_align = 0;
      int got_align = 0;
      if (vtype == 4u) {
        uint32_t v = 0;
        if (gguf_read_u32(&c, &v) < 0)
          return -1;
        parsed_align = (uint64_t)v;
        got_align = 1;
      } else if (vtype == 5u) {
        int32_t v = 0;
        if (gguf_read_bytes(&c, &v, sizeof(v)) < 0)
          return -1;
        if (v > 0) {
          parsed_align = (uint64_t)v;
          got_align = 1;
        }
      } else if (vtype == 10u) {
        if (gguf_read_u64(&c, &parsed_align) < 0)
          return -1;
        got_align = 1;
      } else if (vtype == 11u) {
        int64_t v = 0;
        if (gguf_read_bytes(&c, &v, sizeof(v)) < 0)
          return -1;
        if (v > 0) {
          parsed_align = (uint64_t)v;
          got_align = 1;
        }
      } else {
        if (gguf_skip_value(&c, vtype, 0) < 0)
          return -1;
      }
      if (got_align) {
        if (parsed_align == 0ULL ||
            (parsed_align & (parsed_align - 1ULL)) != 0ULL ||
            parsed_align > (1ULL << 20)) {
          return -1;
        }
        alignment = parsed_align;
      }
    } else {
      if (gguf_skip_value(&c, vtype, 0) < 0)
        return -1;
    }
  }

  if (n_tensors > (uint64_t)((c.size - c.pos) / 24u)) {
    return -1;
  }

  RepackTensorTask *tasks = NULL;
  size_t num_tasks = 0;
  size_t cap_tasks = 0;
  size_t already_repacked = 0;

  for (uint64_t i = 0; i < n_tensors; i++) {
    const char *name = NULL;
    size_t name_len = 0;
    uint32_t n_dims = 0;
    if (gguf_read_str_view(&c, &name, &name_len) < 0 ||
        gguf_read_u32(&c, &n_dims) < 0) {
      free(tasks);
      return -1;
    }
    if ((uint64_t)n_dims > (uint64_t)((c.size - c.pos) / 8u)) {
      free(tasks);
      return -1;
    }
    uint64_t dims[4] = {0, 0, 0, 0};
    for (uint32_t d = 0; d < n_dims; d++) {
      uint64_t dim_val = 0;
      if (gguf_read_u64(&c, &dim_val) < 0) {
        free(tasks);
        return -1;
      }
      if (d < 4u)
        dims[d] = dim_val;
    }
    if (c.size - c.pos < 12u) {
      free(tasks);
      return -1;
    }
    size_t type_offset = c.pos;
    uint32_t ttype = 0;
    uint64_t data_offset = 0;
    if (gguf_read_u32(&c, &ttype) < 0 ||
        gguf_read_u64(&c, &data_offset) < 0) {
      free(tasks);
      return -1;
    }

    if ((do_q6k_tile4 && ttype == (uint32_t)AIAH_GGML_TYPE_Q6_K_TILE4) ||
        (do_q4_0_4x8 && ttype == (uint32_t)AIAH_GGML_TYPE_Q4_0_4X8)) {
      already_repacked++;
      continue;
    }
    int is_q6k = (do_q6k_tile4 && ttype == GGML_TYPE_Q6_K && n_dims == 2u);
    int is_q4_0 =
        (do_q4_0_4x8 && ttype == GGML_TYPE_Q4_0 && (n_dims == 2u || n_dims == 3u));
    if (!is_q6k && !is_q4_0) {
      continue;
    }
    if ((is_q6k && gguf_name_eq(name, name_len, "token_embd.weight")) ||
        gguf_name_eq(name, name_len, "per_layer_token_embd.weight") ||
        (is_q6k && gguf_name_eq(name, name_len, "output.weight"))) {
      continue;
    }
    uint64_t width = dims[0];
    uint64_t rows = dims[1];
    uint64_t slices = (n_dims == 3u) ? dims[2] : 1ULL;
    uint64_t blk_elems =
        is_q6k ? (uint64_t)AIAH_Q6K_BLK_ELEMS : (uint64_t)AIAH_Q4_0_BLK_ELEMS;
    size_t blk_bytes =
        is_q6k ? (size_t)AIAH_Q6K_BLK_BYTES : (size_t)AIAH_Q4_0_BLK_BYTES;
    size_t tile_rows =
        is_q6k ? (size_t)AIAH_Q6K_TILE4_ROWS : (size_t)AIAH_Q4_0_4X8_ROWS;
    if (width < blk_elems || (width % blk_elems) != 0ULL ||
        rows < (uint64_t)tile_rows || (rows % (uint64_t)tile_rows) != 0ULL ||
        slices == 0ULL || width > (uint64_t)UINT32_MAX ||
        rows > (uint64_t)UINT32_MAX || slices > (uint64_t)UINT32_MAX) {
      continue;
    }
    uint64_t nb = width / blk_elems;
    if (nb > (uint64_t)(SIZE_MAX / blk_bytes)) {
      free(tasks);
      return -1;
    }
    size_t row_bytes = (size_t)nb * blk_bytes;
    if (row_bytes > SIZE_MAX / tile_rows ||
        rows > (uint64_t)(SIZE_MAX / row_bytes)) {
      free(tasks);
      return -1;
    }
    size_t slice_bytes = (size_t)rows * row_bytes;
    if (slices > (uint64_t)(SIZE_MAX / slice_bytes)) {
      free(tasks);
      return -1;
    }
    size_t total_bytes = (size_t)slices * slice_bytes;

    if (num_tasks == cap_tasks) {
      size_t next_cap = cap_tasks == 0u ? 64u : cap_tasks * 2u;
      if (next_cap < cap_tasks ||
          next_cap > SIZE_MAX / sizeof(RepackTensorTask)) {
        free(tasks);
        return -1;
      }
      RepackTensorTask *grown = (RepackTensorTask *)realloc(
          tasks, next_cap * sizeof(RepackTensorTask));
      if (grown == NULL) {
        free(tasks);
        return -1;
      }
      tasks = grown;
      cap_tasks = next_cap;
    }
    tasks[num_tasks++] = (RepackTensorTask){
        .type_offset = type_offset,
        .data_offset = data_offset,
        .width = (unsigned)width,
        .rows = (unsigned)rows,
        .slices = (unsigned)slices,
        .row_bytes = row_bytes,
        .slice_bytes = slice_bytes,
        .total_bytes = total_bytes,
        .target_type = is_q6k ? (uint32_t)AIAH_GGML_TYPE_Q6_K_TILE4
                              : (uint32_t)AIAH_GGML_TYPE_Q4_0_4X8,
    };
  }

  if (alignment - 1ULL > (uint64_t)(SIZE_MAX - c.pos)) {
    free(tasks);
    return -1;
  }
  size_t data_start =
      (c.pos + (size_t)(alignment - 1ULL)) & ~(size_t)(alignment - 1ULL);
  if (data_start > file_bytes) {
    free(tasks);
    return -1;
  }
  size_t data_region = file_bytes - data_start;

  if (num_tasks > 1u) {
    qsort(tasks, num_tasks, sizeof(RepackTensorTask),
          compare_repack_task_offset);
  }

  uint64_t total_repack_bytes = 0;
  size_t min_type_off = SIZE_MAX;
  size_t max_type_end = 0u;
  for (size_t i = 0; i < num_tasks; i++) {
    if (tasks[i].data_offset > (uint64_t)data_region ||
        tasks[i].total_bytes > data_region - (size_t)tasks[i].data_offset) {
      free(tasks);
      return -1;
    }
    if (i > 0u) {
      uint64_t prev_end =
          tasks[i - 1u].data_offset + (uint64_t)tasks[i - 1u].total_bytes;
      if (tasks[i].data_offset < prev_end) {
        free(tasks);
        return -1;
      }
    }
    if (tasks[i].type_offset < min_type_off)
      min_type_off = tasks[i].type_offset;
    if (tasks[i].type_offset + sizeof(uint32_t) > max_type_end)
      max_type_end = tasks[i].type_offset + sizeof(uint32_t);
    total_repack_bytes += (uint64_t)tasks[i].total_bytes;
  }

  if (num_tasks == 0u) {
    free(tasks);
    if (already_repacked > 0u) {
      uint64_t t1 = monotonic_ns();
      double elapsed_ms = (t1 >= t0) ? (double)(t1 - t0) / 1e6 : 0.0;
      fprintf(stderr,
              "aiah-kvm: repack: %u tensors already repacked (%.2f ms, "
              "zero-copy MAP_SHARED)\n",
              (unsigned)already_repacked, elapsed_ms);
    }
    return 0;
  }

  // Fast path 1: --repack-cache PATH (mmap pre-repacked MAP_SHARED hugepages
  // in < 0.1 ms on repeat starts/CoW forks, or build atomically on miss).
  if (repack_cache_path != NULL) {
    void *cached_ptr = NULL;
    if (try_open_repack_cache_hit(repack_cache_path, base, mapped_bytes,
                                  file_bytes, data_start, tasks, num_tasks,
                                  &cached_ptr)) {
      (void)munmap(base, mapped_bytes);
      *model_ptr_inout = cached_ptr;
      free(tasks);
      uint64_t t1 = monotonic_ns();
      double elapsed_ms = (t1 >= t0) ? (double)(t1 - t0) / 1e6 : 0.0;
      fprintf(stderr,
              "aiah-kvm: repack-cache hit '%s' (%u tensors, %.2f ms, "
              "zero-copy MAP_SHARED)\n",
              repack_cache_path, (unsigned)num_tasks, elapsed_ms);
      return 0;
    }
    if (build_repack_cache_atomic(repack_cache_path, base, mapped_bytes,
                                  file_bytes, data_start, tasks, num_tasks,
                                  n_threads, &cached_ptr) == 0) {
      (void)munmap(base, mapped_bytes);
      *model_ptr_inout = cached_ptr;
      free(tasks);
      uint64_t t1 = monotonic_ns();
      double elapsed_ms = (t1 >= t0) ? (double)(t1 - t0) / 1e6 : 0.0;
      fprintf(stderr,
              "aiah-kvm: repack-cache built '%s' (%u tensors, %.1f MiB, "
              "%.1f ms, MAP_SHARED)\n",
              repack_cache_path, (unsigned)num_tasks,
              (double)total_repack_bytes / (1024.0 * 1024.0), elapsed_ms);
      return 0;
    }
    fprintf(stderr,
            "aiah-kvm: warning: --repack-cache '%s' failed; falling back to "
            "anonymous 2 MiB THP repack\n",
            repack_cache_path);
  }

  // Fast path 2: --repack-in-place (MAP_SHARED in-place repack for disposable
  // job-local /dev/shm GGUFs: 0 extra RAM, 0 CoW splits, 0 ms repeat repack).
  if (repack_in_place) {
    if (repack_gguf_in_place_shared(model_fd, mapped_bytes, data_start, tasks,
                                    num_tasks, n_threads) == 0) {
      free(tasks);
      uint64_t t1 = monotonic_ns();
      double elapsed_ms = (t1 >= t0) ? (double)(t1 - t0) / 1e6 : 0.0;
      fprintf(stderr,
              "aiah-kvm: repacked %u tensors in-place (%.1f MiB, "
              "0 extra RAM, MAP_SHARED, q6k=%d q4_0=%d) in %.1f ms\n",
              (unsigned)num_tasks,
              (double)total_repack_bytes / (1024.0 * 1024.0), do_q6k_tile4,
              do_q4_0_4x8, elapsed_ms);
      return 0;
    }
    fprintf(stderr,
            "aiah-kvm: warning: --repack-in-place failed (read-only model fd?); "
            "falling back to anonymous 2 MiB THP repack\n");
  }

  // Merge 2 MiB-aligned dirty intervals covering header type patches and
  // repacked tensors. Untouched 2 MiB regions remain zero-copy MAP_SHARED.
  RepackDirtyInterval *intervals = NULL;
  size_t num_intervals = 0u;
  size_t cap_intervals = 0u;
  if (append_dirty_interval(&intervals, &num_intervals, &cap_intervals,
                            min_type_off, max_type_end, mapped_bytes) < 0) {
    free(intervals);
    free(tasks);
    return -1;
  }
  for (size_t i = 0; i < num_tasks; i++) {
    size_t t_start = data_start + (size_t)tasks[i].data_offset;
    size_t t_end = t_start + tasks[i].total_bytes;
    if (append_dirty_interval(&intervals, &num_intervals, &cap_intervals,
                              t_start, t_end, mapped_bytes) < 0) {
      free(intervals);
      free(tasks);
      return -1;
    }
  }

  // Build flat parallel copy + single-pass repack work items covering 100% of
  // every dirty interval with zero gaps and zero overlaps.
  RepackWorkItem *items = NULL;
  size_t num_items = 0u;
  size_t cap_items = 0u;
  size_t task_idx = 0u;
  uint64_t total_anon_bytes = 0u;
  for (size_t k = 0; k < num_intervals; k++) {
    size_t iv_start = intervals[k].start;
    size_t iv_end = intervals[k].end;
    total_anon_bytes += (uint64_t)(iv_end - iv_start);
    size_t copy_limit = iv_end < file_bytes ? iv_end : file_bytes;
    size_t pos = iv_start;
    while (task_idx < num_tasks) {
      size_t t_start = data_start + (size_t)tasks[task_idx].data_offset;
      size_t t_end = t_start + tasks[task_idx].total_bytes;
      if (t_start >= iv_end)
        break;
      if (pos < t_start) {
        size_t gap_end = t_start < copy_limit ? t_start : copy_limit;
        if (append_copy_range(&items, &num_items, &cap_items, pos, gap_end) <
            0) {
          free(items);
          free(intervals);
          free(tasks);
          return -1;
        }
      }
      const RepackTensorTask *t = &tasks[task_idx];
      if (append_task_work_items(&items, &num_items, &cap_items, t, t_start,
                                 0) < 0) {
        free(items);
        free(intervals);
        free(tasks);
        return -1;
      }
      pos = t_end;
      task_idx++;
    }
    if (pos < copy_limit) {
      if (append_copy_range(&items, &num_items, &cap_items, pos, copy_limit) <
          0) {
        free(items);
        free(intervals);
        free(tasks);
        return -1;
      }
    }
  }

  void *src_ptr = mmap(NULL, mapped_bytes, PROT_READ, MAP_SHARED, model_fd, 0);
  if (src_ptr == MAP_FAILED) {
    free(items);
    free(intervals);
    free(tasks);
    return -1;
  }
#ifdef MADV_SEQUENTIAL
  (void)madvise(src_ptr, mapped_bytes, MADV_SEQUENTIAL);
#endif

  int mapped_ok = 1;
#ifdef MADV_HUGEPAGE
  int all_thp_advised = 1;
#else
  int all_thp_advised = 0;
#endif
  for (size_t k = 0; k < num_intervals; k++) {
    size_t iv_start = intervals[k].start;
    size_t iv_len = intervals[k].end - iv_start;
    void *r = mmap(base + iv_start, iv_len, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (r == MAP_FAILED) {
      mapped_ok = 0;
      break;
    }
#ifdef MADV_HUGEPAGE
    if (madvise(r, iv_len, MADV_HUGEPAGE) != 0) {
      all_thp_advised = 0;
    }
#endif
  }
  if (!mapped_ok) {
    (void)mmap(base, mapped_bytes, PROT_READ, MAP_SHARED | MAP_FIXED, model_fd,
               0);
#ifdef MADV_HUGEPAGE
    (void)madvise(base, mapped_bytes, MADV_HUGEPAGE);
#endif
    (void)munmap(src_ptr, mapped_bytes);
    free(items);
    free(intervals);
    free(tasks);
    return -1;
  }

  int ok = run_repack_workers((const uint8_t *)src_ptr, base, items, num_items,
                              n_threads);

  (void)munmap(src_ptr, mapped_bytes);
  free(items);

  if (!ok) {
    (void)mmap(base, mapped_bytes, PROT_READ, MAP_SHARED | MAP_FIXED, model_fd,
               0);
#ifdef MADV_HUGEPAGE
    (void)madvise(base, mapped_bytes, MADV_HUGEPAGE);
#endif
    free(intervals);
    free(tasks);
    return -1;
  }

  // Patch GGUF tensor type fields in the header after all copy workers join.
  for (size_t i = 0; i < num_tasks; i++) {
    uint32_t new_type = tasks[i].target_type;
    memcpy(base + tasks[i].type_offset, &new_type, sizeof(new_type));
  }

  // Skip redundant synchronous single-threaded MADV_COLLAPSE when
  // MADV_HUGEPAGE already succeeded on every anonymous 2 MiB-aligned interval
  // (Linux faults 2 MiB THPs directly in parallel across the repack workers).
  // If MADV_HUGEPAGE failed or AIAH_KVM_FORCE_MADV_COLLAPSE=1 is set, run
  // MADV_COLLAPSE in parallel across the repack worker threads.
  const char *force_collapse_env = getenv("AIAH_KVM_FORCE_MADV_COLLAPSE");
  int want_collapse =
      !all_thp_advised ||
      (force_collapse_env != NULL && strcmp(force_collapse_env, "1") == 0);
  if (want_collapse) {
    run_madv_collapse_workers(base, intervals, num_intervals, n_threads);
  }
  for (size_t k = 0; k < num_intervals; k++) {
    size_t iv_start = intervals[k].start;
    size_t iv_len = intervals[k].end - iv_start;
    if (mprotect(base + iv_start, iv_len, PROT_READ) < 0) {
      (void)mmap(base, mapped_bytes, PROT_READ, MAP_SHARED | MAP_FIXED,
                 model_fd, 0);
#ifdef MADV_HUGEPAGE
      (void)madvise(base, mapped_bytes, MADV_HUGEPAGE);
#endif
      free(intervals);
      free(tasks);
      return -1;
    }
  }

  free(intervals);
  free(tasks);

  uint64_t t1 = monotonic_ns();
  double elapsed_ms = (t1 >= t0) ? (double)(t1 - t0) / 1e6 : 0.0;
  fprintf(stderr,
          "aiah-kvm: repacked %u tensors (%.1f MiB, anon_thp=%.1f MiB, "
          "q6k=%d q4_0=%d) in %.1f ms\n",
          (unsigned)num_tasks, (double)total_repack_bytes / (1024.0 * 1024.0),
          (double)total_anon_bytes / (1024.0 * 1024.0), do_q6k_tile4,
          do_q4_0_4x8, elapsed_ms);
  return 0;
}

static int host_supports_avx2(void) {
  static int cached = -1;
  if (cached < 0) {
    cached = __builtin_cpu_supports("avx2") ? 1 : 0;
  }
  return cached;
}

static void shuffle4_block_scalar(const uint8_t *src, uint8_t *dst, size_t n) {
  size_t m = n / 4u;
  uint8_t *p0 = dst;
  uint8_t *p1 = dst + m;
  uint8_t *p2 = dst + 2u * m;
  uint8_t *p3 = dst + 3u * m;
  for (size_t i = 0; i < m; i++) {
    p0[i] = src[4u * i + 0u];
    p1[i] = src[4u * i + 1u];
    p2[i] = src[4u * i + 2u];
    p3[i] = src[4u * i + 3u];
  }
}

static void unshuffle4_block_scalar(const uint8_t *src, uint8_t *dst, size_t n) {
  size_t m = n / 4u;
  const uint8_t *p0 = src;
  const uint8_t *p1 = src + m;
  const uint8_t *p2 = src + 2u * m;
  const uint8_t *p3 = src + 3u * m;
  for (size_t i = 0; i < m; i++) {
    dst[4u * i + 0u] = p0[i];
    dst[4u * i + 1u] = p1[i];
    dst[4u * i + 2u] = p2[i];
    dst[4u * i + 3u] = p3[i];
  }
}

static void shuffle2_block_scalar(const uint8_t *src, uint8_t *dst, size_t n) {
  size_t m = n / 2u;
  uint8_t *p0 = dst;
  uint8_t *p1 = dst + m;
  for (size_t i = 0; i < m; i++) {
    p0[i] = src[2u * i + 0u];
    p1[i] = src[2u * i + 1u];
  }
}

static void unshuffle2_block_scalar(const uint8_t *src, uint8_t *dst, size_t n) {
  size_t m = n / 2u;
  const uint8_t *p0 = src;
  const uint8_t *p1 = src + m;
  for (size_t i = 0; i < m; i++) {
    dst[2u * i + 0u] = p0[i];
    dst[2u * i + 1u] = p1[i];
  }
}

__attribute__((target("avx2")))
static void shuffle4_block_avx2(const uint8_t *src, uint8_t *dst, size_t n) {
  size_t m = n / 4u;
  uint8_t *p0 = dst;
  uint8_t *p1 = dst + m;
  uint8_t *p2 = dst + 2u * m;
  uint8_t *p3 = dst + 3u * m;
  const __m256i shuf = _mm256_setr_epi8(
      0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
      0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  size_t i = 0;
  for (; i + 32u <= m; i += 32u) {
    const uint8_t *s = src + 4u * i;
    __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(s + 0u)), shuf);
    __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(s + 32u)), shuf);
    __m256i a2 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(s + 64u)), shuf);
    __m256i a3 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(s + 96u)), shuf);
    __m256i b0 = _mm256_unpacklo_epi32(a0, a1);
    __m256i b1 = _mm256_unpackhi_epi32(a0, a1);
    __m256i b2 = _mm256_unpacklo_epi32(a2, a3);
    __m256i b3 = _mm256_unpackhi_epi32(a2, a3);
    __m256i c0 = _mm256_unpacklo_epi64(b0, b2);
    __m256i c1 = _mm256_unpackhi_epi64(b0, b2);
    __m256i c2 = _mm256_unpacklo_epi64(b1, b3);
    __m256i c3 = _mm256_unpackhi_epi64(b1, b3);
    _mm256_storeu_si256((__m256i *)(void *)(p0 + i), _mm256_permutevar8x32_epi32(c0, perm));
    _mm256_storeu_si256((__m256i *)(void *)(p1 + i), _mm256_permutevar8x32_epi32(c1, perm));
    _mm256_storeu_si256((__m256i *)(void *)(p2 + i), _mm256_permutevar8x32_epi32(c2, perm));
    _mm256_storeu_si256((__m256i *)(void *)(p3 + i), _mm256_permutevar8x32_epi32(c3, perm));
  }
  for (; i < m; i++) {
    p0[i] = src[4u * i + 0u];
    p1[i] = src[4u * i + 1u];
    p2[i] = src[4u * i + 2u];
    p3[i] = src[4u * i + 3u];
  }
}

__attribute__((target("avx2")))
static void unshuffle4_block_avx2(const uint8_t *src, uint8_t *dst, size_t n) {
  size_t m = n / 4u;
  const uint8_t *p0 = src;
  const uint8_t *p1 = src + m;
  const uint8_t *p2 = src + 2u * m;
  const uint8_t *p3 = src + 3u * m;
  size_t i = 0;
  for (; i + 32u <= m; i += 32u) {
    __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(p0 + i));
    __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(p1 + i));
    __m256i v2 = _mm256_loadu_si256((const __m256i *)(const void *)(p2 + i));
    __m256i v3 = _mm256_loadu_si256((const __m256i *)(const void *)(p3 + i));
    __m256i t0 = _mm256_unpacklo_epi8(v0, v1);
    __m256i t1 = _mm256_unpackhi_epi8(v0, v1);
    __m256i t2 = _mm256_unpacklo_epi8(v2, v3);
    __m256i t3 = _mm256_unpackhi_epi8(v2, v3);
    __m256i u0 = _mm256_unpacklo_epi16(t0, t2);
    __m256i u1 = _mm256_unpackhi_epi16(t0, t2);
    __m256i u2 = _mm256_unpacklo_epi16(t1, t3);
    __m256i u3 = _mm256_unpackhi_epi16(t1, t3);
    uint8_t *d = dst + 4u * i;
    _mm256_storeu_si256((__m256i *)(void *)(d + 0u), _mm256_permute2x128_si256(u0, u1, 0x20));
    _mm256_storeu_si256((__m256i *)(void *)(d + 32u), _mm256_permute2x128_si256(u2, u3, 0x20));
    _mm256_storeu_si256((__m256i *)(void *)(d + 64u), _mm256_permute2x128_si256(u0, u1, 0x31));
    _mm256_storeu_si256((__m256i *)(void *)(d + 96u), _mm256_permute2x128_si256(u2, u3, 0x31));
  }
  for (; i < m; i++) {
    dst[4u * i + 0u] = p0[i];
    dst[4u * i + 1u] = p1[i];
    dst[4u * i + 2u] = p2[i];
    dst[4u * i + 3u] = p3[i];
  }
}

__attribute__((target("avx2")))
static void shuffle2_block_avx2(const uint8_t *src, uint8_t *dst, size_t n) {
  size_t m = n / 2u;
  uint8_t *p0 = dst;
  uint8_t *p1 = dst + m;
  const __m256i shuf = _mm256_setr_epi8(
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  size_t i = 0;
  for (; i + 32u <= m; i += 32u) {
    const uint8_t *s = src + 2u * i;
    __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(s + 0u)), shuf);
    __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(s + 32u)), shuf);
    __m256i b0 = _mm256_unpacklo_epi64(a0, a1);
    __m256i b1 = _mm256_unpackhi_epi64(a0, a1);
    _mm256_storeu_si256((__m256i *)(void *)(p0 + i), _mm256_permute4x64_epi64(b0, 0xD8));
    _mm256_storeu_si256((__m256i *)(void *)(p1 + i), _mm256_permute4x64_epi64(b1, 0xD8));
  }
  for (; i < m; i++) {
    p0[i] = src[2u * i + 0u];
    p1[i] = src[2u * i + 1u];
  }
}

__attribute__((target("avx2")))
static void unshuffle2_block_avx2(const uint8_t *src, uint8_t *dst, size_t n) {
  size_t m = n / 2u;
  const uint8_t *p0 = src;
  const uint8_t *p1 = src + m;
  size_t i = 0;
  for (; i + 32u <= m; i += 32u) {
    __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(p0 + i));
    __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(p1 + i));
    __m256i t0 = _mm256_unpacklo_epi8(v0, v1);
    __m256i t1 = _mm256_unpackhi_epi8(v0, v1);
    uint8_t *d = dst + 2u * i;
    _mm256_storeu_si256((__m256i *)(void *)(d + 0u), _mm256_permute2x128_si256(t0, t1, 0x20));
    _mm256_storeu_si256((__m256i *)(void *)(d + 32u), _mm256_permute2x128_si256(t0, t1, 0x31));
  }
  for (; i < m; i++) {
    dst[2u * i + 0u] = p0[i];
    dst[2u * i + 1u] = p1[i];
  }
}

static void shuffle_block(const uint8_t *src, uint8_t *dst, size_t n,
                          unsigned shuffle, int use_avx2) {
  if (shuffle == 4u) {
    if (use_avx2)
      shuffle4_block_avx2(src, dst, n);
    else
      shuffle4_block_scalar(src, dst, n);
  } else if (shuffle == 2u) {
    if (use_avx2)
      shuffle2_block_avx2(src, dst, n);
    else
      shuffle2_block_scalar(src, dst, n);
  }
}

static void unshuffle_block(const uint8_t *src, uint8_t *dst, size_t n,
                            unsigned shuffle, int use_avx2) {
  if (shuffle == 4u) {
    if (use_avx2)
      unshuffle4_block_avx2(src, dst, n);
    else
      unshuffle4_block_scalar(src, dst, n);
  } else if (shuffle == 2u) {
    if (use_avx2)
      unshuffle2_block_avx2(src, dst, n);
    else
      unshuffle2_block_scalar(src, dst, n);
  }
}

static int sync_high_ram_range(int is_out, uint64_t offset, uint64_t len) {
  if (g_high_ram_fd < 0 || g_cache_ptr == NULL ||
      offset > g_cache_ram_bytes || len > g_cache_ram_bytes - offset) {
    return -1;
  }
  uint8_t *buf = g_cache_ptr + offset;
  uint64_t done = 0;
  while (done < len) {
    ssize_t n = is_out
        ? pwrite(g_high_ram_fd, buf + done, (size_t)(len - done), (off_t)(offset + done))
        : pread(g_high_ram_fd, buf + done, (size_t)(len - done), (off_t)(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) break;
    done += (uint64_t)n;
  }
  return done == len ? 0 : -1;
}

static int sync_buf_stream_range(int fd, int is_out, uint8_t *base,
                                 uint64_t cap, uint64_t offset, uint64_t len) {
  if (fd < 0 || base == NULL || offset > cap || len > cap - offset) {
    return -1;
  }
  uint8_t *buf = base + offset;
  uint64_t done = 0;
  while (done < len) {
    ssize_t n = is_out
        ? write(fd, buf + done, (size_t)(len - done))
        : read(fd, buf + done, (size_t)(len - done));
    if (n < 0) {
      if (errno == EINTR || errno == EAGAIN) continue;
      return -1;
    }
    if (n == 0) break;
    done += (uint64_t)n;
  }
  return done == len ? 0 : -1;
}

static int is_batch_end(const char *s) {
  return strcmp(s, "end\n") == 0 || strcmp(s, "end\r\n") == 0 || strcmp(s, "end") == 0;
}

static int handle_sync_batch(int is_out) {
  char item[128];
  while (fgets(item, sizeof(item), stdin) != NULL) {
    if (is_batch_end(item)) {
      return 0;
    }
    uint64_t off = 0, len = 0;
    if (sscanf(item, "%" SCNu64 " %" SCNu64, &off, &len) != 2) {
      return -1;
    }
    if (sync_high_ram_range(is_out, off, len) < 0) {
      return -1;
    }
  }
  return -1;
}

typedef struct {
  uint64_t ram_off;
  uint64_t file_off;
  uint64_t len;
  unsigned shuffle;
} SyncFileTask;

typedef struct {
  int fd;
  int is_out;
  int use_avx2;
  const SyncFileTask *tasks;
  size_t num_tasks;
  atomic_size_t next_idx;
  atomic_int error;
} SyncFileWorkCtx;

static int push_sync_task(SyncFileTask **tasks, size_t *count, size_t *cap,
                          uint64_t ram_off, uint64_t file_off, uint64_t len,
                          unsigned shuffle) {
  if (*count == *cap) {
    size_t next_cap = *cap == 0 ? 64u : (*cap * 2u);
    if (next_cap < *cap || next_cap > SIZE_MAX / sizeof(SyncFileTask))
      return -1;
    SyncFileTask *grown =
        (SyncFileTask *)realloc(*tasks, next_cap * sizeof(SyncFileTask));
    if (grown == NULL)
      return -1;
    *tasks = grown;
    *cap = next_cap;
  }
  (*tasks)[*count] = (SyncFileTask){
      .ram_off = ram_off,
      .file_off = file_off,
      .len = len,
      .shuffle = shuffle,
  };
  (*count)++;
  return 0;
}

static int compare_sync_task_desc(const void *a, const void *b) {
  const SyncFileTask *ta = (const SyncFileTask *)a;
  const SyncFileTask *tb = (const SyncFileTask *)b;
  if (ta->len < tb->len)
    return 1;
  if (ta->len > tb->len)
    return -1;
  if (ta->file_off < tb->file_off)
    return -1;
  if (ta->file_off > tb->file_off)
    return 1;
  return 0;
}

static void *sync_file_worker(void *arg) {
  SyncFileWorkCtx *ctx = (SyncFileWorkCtx *)arg;
  uint8_t *scratch = NULL;
  for (;;) {
    if (atomic_load_explicit(&ctx->error, memory_order_relaxed) != 0)
      break;
    size_t idx = atomic_fetch_add_explicit(&ctx->next_idx, 1u, memory_order_relaxed);
    if (idx >= ctx->num_tasks)
      break;
    const SyncFileTask *t = &ctx->tasks[idx];
    if (t->shuffle == 0u) {
      int rc = ctx->is_out
          ? pwrite_exact(ctx->fd, g_cache_ptr + t->ram_off, (size_t)t->len,
                         (off_t)t->file_off)
          : pread_exact(ctx->fd, g_cache_ptr + t->ram_off, (size_t)t->len,
                        (off_t)t->file_off);
      if (rc < 0) {
        atomic_store_explicit(&ctx->error, 1, memory_order_relaxed);
        break;
      }
    } else {
      if (scratch == NULL) {
        scratch = (uint8_t *)malloc((size_t)SHUFFLE_IO_BYTES);
        if (scratch == NULL) {
          atomic_store_explicit(&ctx->error, 1, memory_order_relaxed);
          break;
        }
      }
      uint64_t pos = 0;
      while (pos < t->len) {
        uint64_t rem = t->len - pos;
        size_t io_len = rem > SHUFFLE_IO_BYTES ? (size_t)SHUFFLE_IO_BYTES
                                               : (size_t)rem;
        if (ctx->is_out) {
          size_t off = 0;
          while (off < io_len) {
            size_t blk = (io_len - off) > SHUFFLE_BLOCK_BYTES
                             ? (size_t)SHUFFLE_BLOCK_BYTES
                             : (io_len - off);
            shuffle_block(g_cache_ptr + t->ram_off + pos + off, scratch + off,
                          blk, t->shuffle, ctx->use_avx2);
            off += blk;
          }
          if (pwrite_exact(ctx->fd, scratch, io_len, (off_t)(t->file_off + pos)) < 0) {
            atomic_store_explicit(&ctx->error, 1, memory_order_relaxed);
            break;
          }
        } else {
          if (pread_exact(ctx->fd, scratch, io_len, (off_t)(t->file_off + pos)) < 0) {
            atomic_store_explicit(&ctx->error, 1, memory_order_relaxed);
            break;
          }
          size_t off = 0;
          while (off < io_len) {
            size_t blk = (io_len - off) > SHUFFLE_BLOCK_BYTES
                             ? (size_t)SHUFFLE_BLOCK_BYTES
                             : (io_len - off);
            unshuffle_block(scratch + off, g_cache_ptr + t->ram_off + pos + off,
                            blk, t->shuffle, ctx->use_avx2);
            off += blk;
          }
        }
        pos += (uint64_t)io_len;
      }
    }
  }
  free(scratch);
  return NULL;
}

static int handle_sync_file(int is_out, char *args) {
  if (args == NULL || g_cache_ptr == NULL) return -1;
  size_t alen = strlen(args);
  while (alen > 0 && (args[alen - 1] == '\n' || args[alen - 1] == '\r')) {
    args[--alen] = '\0';
  }
  uint64_t checkpoint = 0;
  const char *path = args;
  if (!is_out) {
    errno = 0;
    char *end = NULL;
    unsigned long long cp = strtoull(args, &end, 10);
    if (errno != 0 || end == args || *end != ' ') {
      return -1;
    }
    checkpoint = (uint64_t)cp;
    path = end + 1;
  }
  if (*path == '\0') return -1;

  SyncFileTask *tasks = NULL;
  size_t num_tasks = 0;
  size_t cap_tasks = 0;
  uint64_t total_bytes = 0;
  int parse_ok = 0;
  char item[128];
  while (fgets(item, sizeof(item), stdin) != NULL) {
    if (is_batch_end(item)) {
      parse_ok = 1;
      break;
    }
    uint64_t off = 0, len = 0;
    unsigned shuffle = 0;
    int matched = sscanf(item, "%" SCNu64 " %" SCNu64 " %u", &off, &len, &shuffle);
    if (matched < 2 || matched > 3) {
      break;
    }
    if (matched == 2) {
      shuffle = 0u;
    }
    if (shuffle != 0u && shuffle != 2u && shuffle != 4u) {
      break;
    }
    if (shuffle != 0u && (len % (uint64_t)shuffle) != 0u) {
      break;
    }
    if (off > g_cache_ram_bytes || len > g_cache_ram_bytes - off ||
        len > UINT64_MAX - total_bytes) {
      break;
    }
    uint64_t slice_file_off = total_bytes;
    total_bytes += len;
    if (len == 0u) {
      continue;
    }
    if (len > SYNC_FILE_SPLIT_THRESHOLD) {
      const uint64_t chunk = SYNC_FILE_SPLIT_THRESHOLD;
      int push_ok = 1;
      for (uint64_t pos = 0; pos < len; pos += chunk) {
        uint64_t take = (len - pos) > chunk ? chunk : (len - pos);
        if (push_sync_task(&tasks, &num_tasks, &cap_tasks, off + pos,
                           slice_file_off + pos, take, shuffle) < 0) {
          push_ok = 0;
          break;
        }
      }
      if (!push_ok) {
        break;
      }
    } else {
      if (push_sync_task(&tasks, &num_tasks, &cap_tasks, off, slice_file_off,
                         len, shuffle) < 0) {
        break;
      }
    }
  }
  if (!parse_ok || total_bytes > (uint64_t)INT64_MAX) {
    free(tasks);
    return -1;
  }

  int fd = is_out
      ? open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600)
      : open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    free(tasks);
    return -1;
  }

  int ok = 1;
  if (is_out) {
    while (ftruncate(fd, (off_t)total_bytes) < 0) {
      if (errno == EINTR) continue;
      ok = 0;
      break;
    }
  }

  if (ok && num_tasks > 0u) {
    if (num_tasks > 1u) {
      qsort(tasks, num_tasks, sizeof(SyncFileTask), compare_sync_task_desc);
    }
    SyncFileWorkCtx wctx;
    wctx.fd = fd;
    wctx.is_out = is_out;
    wctx.use_avx2 = host_supports_avx2();
    wctx.tasks = tasks;
    wctx.num_tasks = num_tasks;
    atomic_init(&wctx.next_idx, 0u);
    atomic_init(&wctx.error, 0);

    int n_threads = num_tasks < (size_t)SYNC_FILE_THREADS
        ? (int)num_tasks
        : SYNC_FILE_THREADS;
    pthread_t workers[SYNC_FILE_THREADS];
    int spawned = 0;
    for (int t = 1; t < n_threads; t++) {
      pthread_attr_t attr;
      int attr_ready = (pthread_attr_init(&attr) == 0);
#ifdef __linux__
      if (attr_ready && g_avail_cpus > 0u) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(g_cpu_ids[(size_t)t % g_avail_cpus], &cpuset);
        (void)pthread_attr_setaffinity_np(&attr, sizeof(cpuset), &cpuset);
      }
#endif
      int rc = pthread_create(&workers[spawned], attr_ready ? &attr : NULL,
                              sync_file_worker, &wctx);
      if (attr_ready) {
        (void)pthread_attr_destroy(&attr);
      }
      if (rc == 0) {
        spawned++;
      }
    }
    (void)sync_file_worker(&wctx);
    for (int t = 0; t < spawned; t++) {
      pthread_join(workers[t], NULL);
    }
    if (atomic_load_explicit(&wctx.error, memory_order_relaxed) != 0) {
      ok = 0;
    }
  }

  free(tasks);
  if (close(fd) != 0) {
    ok = 0;
  }
  if (!ok) return -1;
  if (!is_out && checkpoint > 0) {
    if (checkpoint > UINT32_MAX || g_cache_ram_bytes < sizeof(uint32_t)) {
      return -1;
    }
    uint32_t marker = (uint32_t)checkpoint;
    memcpy(g_cache_ptr, &marker, sizeof(marker));
  }
  return 0;
}

enum { MAX_DRAFT_SYNC_SLICES = 64 };

static int parse_u64_token(const char *start, const char *end, uint64_t *out) {
  if (start >= end) return -1;
  uint64_t val = 0;
  for (const char *p = start; p < end; p++) {
    if (*p < '0' || *p > '9') return -1;
    uint64_t d = (uint64_t)(*p - '0');
    if (val > (UINT64_MAX - d) / 10ULL) return -1;
    val = val * 10ULL + d;
  }
  *out = val;
  return 0;
}

// Handles: sync-draft-{in,out}-slices <path> <count> <off0> <len0> ...
// Scans trailing unsigned integers from the right so paths containing spaces
// still parse unambiguously, validates all slices against g_draft_cache_bytes
// before touching the filesystem, and streams all slices in one round-trip.
static int handle_sync_draft_slices(int is_out, char *args) {
  if (args == NULL || g_draft_cache_ptr == NULL || g_draft_cache_bytes == 0) {
    return -1;
  }
  while (*args == ' ' || *args == '\t') {
    args++;
  }
  size_t alen = strlen(args);
  while (alen > 0 && (args[alen - 1] == '\n' || args[alen - 1] == '\r' ||
                      args[alen - 1] == ' ' || args[alen - 1] == '\t')) {
    args[--alen] = '\0';
  }
  if (alen == 0) return -1;

  uint64_t rvals[1 + 2 * MAX_DRAFT_SYNC_SLICES];
  const char *rtok_start[1 + 2 * MAX_DRAFT_SYNC_SLICES];
  int n_rvals = 0;
  const char *cur = args + alen;
  while (cur > args && n_rvals < (int)(1 + 2 * MAX_DRAFT_SYNC_SLICES)) {
    const char *tok_end = cur;
    while (tok_end > args && (tok_end[-1] == ' ' || tok_end[-1] == '\t')) {
      tok_end--;
    }
    const char *tok_start = tok_end;
    while (tok_start > args && tok_start[-1] != ' ' && tok_start[-1] != '\t') {
      tok_start--;
    }
    uint64_t val = 0;
    if (parse_u64_token(tok_start, tok_end, &val) < 0) {
      break;
    }
    rvals[n_rvals] = val;
    rtok_start[n_rvals] = tok_start;
    n_rvals++;
    cur = tok_start;
  }

  // rvals[0] is the last token (len_{count-1}); rvals[2*count] is count.
  int matched_count = 0;
  int max_c = (n_rvals - 1) / 2;
  if (max_c > MAX_DRAFT_SYNC_SLICES) max_c = MAX_DRAFT_SYNC_SLICES;
  for (int c = max_c; c >= 1; c--) {
    if (rvals[2 * c] == (uint64_t)c) {
      matched_count = c;
      break;
    }
  }
  if (matched_count < 1) return -1;

  const char *count_pos = rtok_start[2 * matched_count];
  if (count_pos <= args) return -1;
  size_t path_len = (size_t)(count_pos - args);
  while (path_len > 0 && (args[path_len - 1] == ' ' || args[path_len - 1] == '\t')) {
    path_len--;
  }
  if (path_len == 0) return -1;
  args[path_len] = '\0';
  const char *path = args;

  uint64_t offs[MAX_DRAFT_SYNC_SLICES];
  uint64_t lens[MAX_DRAFT_SYNC_SLICES];
  for (int i = 0; i < matched_count; i++) {
    int base_idx = 2 * (matched_count - 1 - i);
    offs[i] = rvals[base_idx + 1];
    lens[i] = rvals[base_idx];
    if (offs[i] > g_draft_cache_bytes ||
        lens[i] > g_draft_cache_bytes - offs[i]) {
      return -1;
    }
  }

  int fd = is_out
      ? open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600)
      : open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -1;

  int ok = 1;
  for (int i = 0; i < matched_count; i++) {
    if (sync_buf_stream_range(fd, is_out, g_draft_cache_ptr,
                              g_draft_cache_bytes, offs[i], lens[i]) < 0) {
      ok = 0;
      break;
    }
  }
  if (close(fd) != 0) {
    ok = 0;
  }
  return ok ? 0 : -1;
}

static void request_stop(const VcpuCtx *self, int code) {
  int expected = 0;
  if (atomic_compare_exchange_strong_explicit(
          &g_stop_flag, &expected, 1, memory_order_acq_rel, memory_order_acquire)) {
    atomic_store_explicit(&g_exit_code, code, memory_order_release);
  }
  pthread_mutex_lock(&g_idle_lock);
  g_idle_active = 0;
  pthread_cond_broadcast(&g_idle_cond);
  pthread_cond_broadcast(&g_idle_parked_cond);
  pthread_mutex_unlock(&g_idle_lock);
  flush_deferred_stdout_partial();
  flush_stdout();
  for (int i = 0; i < g_num_vcpus; i++) {
    if (i == self->id)
      continue;
    if (g_vcpus[i].run != NULL) {
      __atomic_store_n(&g_vcpus[i].run->immediate_exit, 1, __ATOMIC_RELEASE);
    }
    pthread_kill(g_vcpus[i].thread, SIGUSR1);
  }
}

static int parse_u64(const char *s, uint64_t *out) {
  if (s == NULL || *s == '\0' || *s == '-')
    return -1;
  errno = 0;
  char *end = NULL;
  unsigned long long v = strtoull(s, &end, 0);
  if (errno != 0 || end == s || *end != '\0')
    return -1;
  *out = (uint64_t)v;
  return 0;
}

static int parse_int(const char *s, int *out) {
  if (s == NULL || *s == '\0')
    return -1;
  errno = 0;
  char *end = NULL;
  long v = strtol(s, &end, 0);
  if (errno != 0 || end == s || *end != '\0' || v < INT32_MIN || v > INT32_MAX)
    return -1;
  *out = (int)v;
  return 0;
}

// Reserve a 2 MiB-aligned host virtual address so KVM EPT can back guest
// memory regions with 2 MiB superpages instead of falling back to 4 KiB EPTs.
static void *mmap_aligned_2m(size_t size, int prot, int flags, int fd, off_t off) {
  const size_t align = 2ULL * 1024ULL * 1024ULL;
  void *res = mmap(NULL, size + align, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (res != MAP_FAILED) {
    uintptr_t raw = (uintptr_t)res;
    uintptr_t aligned = (raw + align - 1u) & ~(align - 1u);
    void *mapped = mmap((void *)aligned, size, prot, flags | MAP_FIXED, fd, off);
    if (mapped != MAP_FAILED) {
      if (aligned > raw)
        (void)munmap((void *)raw, aligned - raw);
      uintptr_t tail = aligned + size;
      uintptr_t raw_end = raw + size + align;
      if (raw_end > tail)
        (void)munmap((void *)tail, raw_end - tail);
      return mapped;
    }
    (void)munmap(res, size + align);
  }
  return mmap(NULL, size, prot, flags, fd, off);
}

static int set_memory_region(int vm_fd, uint32_t slot, uint64_t gpa, uint64_t size,
                             void *hva, uint32_t flags) {
  struct kvm_userspace_memory_region region = {
      .slot = slot,
      .flags = flags,
      .guest_phys_addr = gpa,
      .memory_size = size,
      .userspace_addr = (uint64_t)(uintptr_t)hva,
  };
  if (ioctl(vm_fd, KVM_SET_USER_MEMORY_REGION, &region) < 0) {
    perror("KVM_SET_USER_MEMORY_REGION");
    return -1;
  }
  return 0;
}

static int load_elf32(const char *path, uint8_t *low_ram, uint64_t model_base,
                      uint64_t *entry_out) {
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    perror("open kernel");
    return -1;
  }

  struct stat st;
  if (fstat(fd, &st) < 0) {
    perror("fstat kernel");
    close(fd);
    return -1;
  }
  if (st.st_size <= 0 || (uint64_t)st.st_size > model_base ||
      (uint64_t)st.st_size > (uint64_t)SIZE_MAX) {
    fprintf(stderr, "aiah-kvm: kernel %s size %" PRId64 " out of bounds (max %" PRIu64 ")\n",
            path, (int64_t)st.st_size, model_base);
    close(fd);
    return -1;
  }

  size_t elf_size = (size_t)st.st_size;
  uint8_t *elf_buf = (uint8_t *)malloc(elf_size);
  if (elf_buf == NULL) {
    perror("malloc kernel");
    close(fd);
    return -1;
  }
  if (pread_exact(fd, elf_buf, elf_size, 0) < 0) {
    perror("read kernel");
    free(elf_buf);
    close(fd);
    return -1;
  }
  close(fd);

  int rc = aiah_load_elf32_buffer(elf_buf, elf_size, low_ram, model_base, entry_out);
  free(elf_buf);
  if (rc < 0) {
    fprintf(stderr, "aiah-kvm: invalid ELF32 i386 kernel: %s\n", path);
    return -1;
  }
  return 0;
}

static int load_blob(const char *path, uint8_t *dst, uint64_t max_bytes,
                     int require_non_empty) {
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    perror("open blob");
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) < 0) {
    perror("fstat blob");
    close(fd);
    return -1;
  }
  if (st.st_size < 0 || (require_non_empty && st.st_size == 0) ||
      (uint64_t)st.st_size > max_bytes) {
    fprintf(stderr, "aiah-kvm: file %s size %" PRId64 " out of bounds (max %" PRIu64 ")\n",
            path, (int64_t)st.st_size, max_bytes);
    close(fd);
    return -1;
  }
  if (st.st_size > 0 && pread_exact(fd, dst, (size_t)st.st_size, 0) < 0) {
    perror("read blob");
    close(fd);
    return -1;
  }
  close(fd);
  return 0;
}

static struct kvm_cpuid2 *get_supported_cpuid(int kvm_fd, size_t *alloc_size_out) {
  uint32_t cap = 256;
  for (;;) {
    size_t sz = sizeof(struct kvm_cpuid2) + (size_t)cap * sizeof(struct kvm_cpuid_entry2);
    struct kvm_cpuid2 *cpuid = (struct kvm_cpuid2 *)calloc(1, sz);
    if (cpuid == NULL) {
      perror("calloc cpuid");
      return NULL;
    }
    cpuid->nent = cap;
    if (ioctl(kvm_fd, KVM_GET_SUPPORTED_CPUID, cpuid) == 0) {
      *alloc_size_out = sz;
      return cpuid;
    }
    int err = errno;
    free(cpuid);
    if (err == E2BIG && cap < 4096) {
      cap *= 2;
      continue;
    }
    errno = err;
    perror("KVM_GET_SUPPORTED_CPUID");
    return NULL;
  }
}

static int wait_aps_parked_for_snapshot(void) {
  int expected_aps = g_num_vcpus - 1;
  if (expected_aps <= 0)
    return 1;
  struct timespec deadline;
  if (clock_gettime(CLOCK_REALTIME, &deadline) != 0)
    return 0;
  deadline.tv_sec += 2;
  pthread_mutex_lock(&g_idle_lock);
  while (g_idle_active && g_idle_parked < expected_aps &&
         !atomic_load_explicit(&g_stop_flag, memory_order_acquire)) {
    int rc = pthread_cond_timedwait(&g_idle_parked_cond, &g_idle_lock, &deadline);
    if (rc == ETIMEDOUT)
      break;
  }
  int all_parked =
      (g_idle_parked >= expected_aps &&
       !atomic_load_explicit(&g_stop_flag, memory_order_acquire));
  pthread_mutex_unlock(&g_idle_lock);
  return all_parked;
}

#ifdef __linux__
static int cow_prefault_chunk_kvm(int vcpu_fd, uint64_t gpa, uint64_t len,
                                  atomic_int *stop) {
  if (vcpu_fd < 0 || len == 0ULL)
    return 0;
  struct kvm_pre_fault_memory pf;
  memset(&pf, 0, sizeof(pf));
  pf.gpa = gpa;
  pf.size = len;
  int eagain_no_progress = 0;
  while (pf.size > 0ULL &&
         atomic_load_explicit(stop, memory_order_acquire) == 0) {
    uint64_t before = pf.size;
    int rc = ioctl(vcpu_fd, KVM_PRE_FAULT_MEMORY, &pf);
    if (rc < 0) {
      if (errno == EINTR)
        continue;
      if (errno == EAGAIN) {
        if (pf.size < before) {
          eagain_no_progress = 0;
        } else if (++eagain_no_progress > 16) {
          return -1;
        }
        continue;
      }
      return -1;
    }
    eagain_no_progress = 0;
    if (pf.size >= before)
      break;
  }
  return 0;
}

static int cow_prefault_chunk_madv(uint8_t *hva, uint64_t len,
                                   atomic_int *stop) {
  if (hva == NULL || len == 0ULL)
    return 0;
  while (atomic_load_explicit(stop, memory_order_acquire) == 0) {
    if (madvise(hva, (size_t)len, MADV_POPULATE_READ) == 0)
      return 0;
    if (errno == EINTR)
      continue;
    return -1;
  }
  return 0;
}

static int cow_prefault_wait_ap_ready(int worker_id, atomic_int *stop) {
  if (worker_id <= 0)
    return 1;
  if (worker_id >= 64)
    return 0;
  uint64_t bit = 1ULL << (unsigned)worker_id;
  struct timespec deadline;
  if (clock_gettime(CLOCK_REALTIME, &deadline) != 0)
    return 0;
  deadline.tv_nsec += 20000000L;
  if (deadline.tv_nsec >= 1000000000L) {
    deadline.tv_sec += 1;
    deadline.tv_nsec -= 1000000000L;
  }
  pthread_mutex_lock(&g_idle_lock);
  while (g_idle_active && (g_idle_parked_mask & bit) == 0ULL &&
         atomic_load_explicit(stop, memory_order_acquire) == 0 &&
         !atomic_load_explicit(&g_stop_flag, memory_order_acquire)) {
    int rc = pthread_cond_timedwait(&g_idle_parked_cond, &g_idle_lock,
                                    &deadline);
    if (rc == ETIMEDOUT)
      break;
  }
  int ready =
      (g_idle_active && (g_idle_parked_mask & bit) != 0ULL &&
       atomic_load_explicit(stop, memory_order_acquire) == 0 &&
       !atomic_load_explicit(&g_stop_flag, memory_order_acquire));
  pthread_mutex_unlock(&g_idle_lock);
  return ready;
}

static void cow_prefault_region_worker(CowPrefaultState *st, int vcpu_fd,
                                       int *allow_kvm_io, uint64_t gpa,
                                       uint8_t *hva, uint64_t total_bytes,
                                       atomic_uint_fast64_t *next_off) {
  if (total_bytes == 0ULL)
    return;
  while (atomic_load_explicit(&st->stop, memory_order_acquire) == 0) {
    uint64_t off = atomic_fetch_add_explicit(
        next_off, COW_PREFAULT_CHUNK_BYTES, memory_order_relaxed);
    if (off >= total_bytes)
      break;
    uint64_t rem = total_bytes - off;
    uint64_t chunk =
        rem > COW_PREFAULT_CHUNK_BYTES ? COW_PREFAULT_CHUNK_BYTES : rem;
    int use_kvm =
        (*allow_kvm_io != 0) &&
        (atomic_load_explicit(&st->use_kvm_prefault, memory_order_relaxed) !=
         0);
    if (use_kvm) {
      if (cow_prefault_chunk_kvm(vcpu_fd, gpa + off, chunk, &st->stop) < 0) {
        int err = errno;
        if (err != EBUSY && err != EAGAIN) {
          atomic_store_explicit(&st->use_kvm_prefault, 0, memory_order_relaxed);
        }
        *allow_kvm_io = 0;
        if (hva != NULL) {
          (void)cow_prefault_chunk_madv(hva + off, chunk, &st->stop);
        }
      }
    } else if (hva != NULL) {
      (void)cow_prefault_chunk_madv(hva + off, chunk, &st->stop);
    }
  }
}

static void *cow_prefault_worker(void *arg) {
  CowPrefaultWorker *w = (CowPrefaultWorker *)arg;
  CowPrefaultState *st = &g_cow_prefault;
  sigset_t usr1_set;
  sigemptyset(&usr1_set);
  sigaddset(&usr1_set, SIGUSR1);
  (void)pthread_sigmask(SIG_UNBLOCK, &usr1_set, NULL);
  if (g_avail_cpus > 0u) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(g_cpu_ids[(size_t)w->worker_id % g_avail_cpus], &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  }
  int allow_kvm =
      (atomic_load_explicit(&st->use_kvm_prefault, memory_order_relaxed) != 0 &&
       w->vcpu_fd >= 0);
  if (allow_kvm && w->worker_id > 0) {
    if (!cow_prefault_wait_ap_ready(w->worker_id, &st->stop))
      allow_kvm = 0;
  }
  if (atomic_load_explicit(&st->stop, memory_order_acquire) != 0)
    return NULL;
  cow_prefault_region_worker(st, w->vcpu_fd, &allow_kvm, st->model_gpa,
                             st->model_hva, st->model_bytes,
                             &st->model_next_off);
  if (atomic_load_explicit(&st->stop, memory_order_acquire) == 0) {
    cow_prefault_region_worker(st, w->vcpu_fd, &allow_kvm, st->draft_gpa,
                               st->draft_hva, st->draft_bytes,
                               &st->draft_next_off);
  }
  return NULL;
}

static void start_cow_prefault_if_needed(void) {
  if (!g_cow_prefault.enabled || g_cow_prefault.started)
    return;
  int n = g_cow_prefault.num_workers;
  if (n < 1)
    n = 1;
  if (n > MAX_VCPUS)
    n = MAX_VCPUS;
  atomic_store_explicit(&g_cow_prefault.stop, 0, memory_order_release);
  atomic_store_explicit(&g_cow_prefault.model_next_off, 0ULL,
                        memory_order_release);
  atomic_store_explicit(&g_cow_prefault.draft_next_off, 0ULL,
                        memory_order_release);
  g_cow_prefault.started_workers = 0;
  for (int i = 0; i < n; i++) {
    g_cow_prefault.workers[i].started = 0;
    if (pthread_create(&g_cow_prefault.workers[i].thread, NULL,
                       cow_prefault_worker, &g_cow_prefault.workers[i]) == 0) {
      g_cow_prefault.workers[i].started = 1;
      g_cow_prefault.started_workers++;
    }
  }
  if (g_cow_prefault.started_workers > 0) {
    g_cow_prefault.started = 1;
  } else {
    g_cow_prefault.enabled = 0;
  }
}

static void stop_cow_prefault(void) {
  if (!g_cow_prefault.started)
    return;
  atomic_store_explicit(&g_cow_prefault.stop, 1, memory_order_release);
  pthread_mutex_lock(&g_idle_lock);
  pthread_cond_broadcast(&g_idle_parked_cond);
  pthread_mutex_unlock(&g_idle_lock);
  int n = g_cow_prefault.num_workers;
  if (n > MAX_VCPUS)
    n = MAX_VCPUS;
  for (int i = 0; i < n; i++) {
    if (g_cow_prefault.workers[i].started) {
      (void)pthread_kill(g_cow_prefault.workers[i].thread, SIGUSR1);
    }
  }
  for (int i = 0; i < n; i++) {
    if (g_cow_prefault.workers[i].started) {
      (void)pthread_join(g_cow_prefault.workers[i].thread, NULL);
      g_cow_prefault.workers[i].started = 0;
    }
  }
  g_cow_prefault.started_workers = 0;
  g_cow_prefault.started = 0;
  g_cow_prefault.enabled = 0;
}
#else
static void start_cow_prefault_if_needed(void) {}
static void stop_cow_prefault(void) {}
#endif

static int persistent_wait_for_go(const VcpuCtx *ctx) {
  char line[4096];
  int cont = 0;
  start_cow_prefault_if_needed();
  while (g_persistent && fgets(line, sizeof(line), stdin) != NULL) {
    if (strncmp(line, "go", 2) == 0) {
      stop_cow_prefault();
      if (g_sampler_ipc_fd < 0 && g_sampler_ipc_sock != NULL) {
        g_sampler_ipc_fd = connect_sampler_ipc(g_sampler_ipc_sock, 250, 1);
        if (g_sampler_ipc_fd >= 0 && g_low_ram != NULL) {
          __atomic_store_n(
              (uint32_t *)(void *)(g_low_ram + SAMPLER_SYNC_BASE +
                                   SAMPLER_DIRECT_IPC_OFF),
              1u, __ATOMIC_RELEASE);
        } else if (g_sampler_ipc_fd < 0) {
          // Already waited 500 ms and logged fallback to stdio sampler IPC;
          // avoid repeating the 500 ms connect timeout on every subsequent go.
          g_sampler_ipc_sock = NULL;
        }
      }
      reset_sampler_stats(monotonic_ns());
      cont = 1;
      break;
    }
    if (strncmp(line, "sync-in-batch", 13) == 0) {
      if (handle_sync_batch(0) < 0) break;
      printf("synced\n");
      fflush(stdout);
      continue;
    }
    if (strncmp(line, "sync-out-batch", 14) == 0) {
      if (handle_sync_batch(1) < 0) break;
      printf("synced\n");
      fflush(stdout);
      continue;
    }
    if (strncmp(line, "sync-file-in ", 13) == 0) {
      if (handle_sync_file(0, line + 13) < 0) break;
      printf("synced\n");
      fflush(stdout);
      continue;
    }
    if (strncmp(line, "sync-file-out ", 14) == 0) {
      if (handle_sync_file(1, line + 14) < 0) break;
      printf("synced\n");
      fflush(stdout);
      continue;
    }
    if (strncmp(line, "sync-draft-in-slices ", 21) == 0) {
      if (handle_sync_draft_slices(0, line + 21) < 0) {
        printf("sync-error\n");
      } else {
        printf("synced\n");
      }
      fflush(stdout);
      continue;
    }
    if (strncmp(line, "sync-draft-out-slices ", 22) == 0) {
      if (handle_sync_draft_slices(1, line + 22) < 0) {
        printf("sync-error\n");
      } else {
        printf("synced\n");
      }
      fflush(stdout);
      continue;
    }
    uint64_t off = 0, len = 0;
    if (sscanf(line, "sync-in %" SCNu64 " %" SCNu64, &off, &len) == 2) {
      if (sync_high_ram_range(0, off, len) < 0) break;
      printf("synced\n");
      fflush(stdout);
      continue;
    }
    if (sscanf(line, "sync-out %" SCNu64 " %" SCNu64, &off, &len) == 2) {
      if (sync_high_ram_range(1, off, len) < 0) break;
      printf("synced\n");
      fflush(stdout);
      continue;
    }
    break;
  }
  stop_cow_prefault();
  pthread_mutex_lock(&g_idle_lock);
  g_idle_active = 0;
  pthread_cond_broadcast(&g_idle_cond);
  pthread_cond_broadcast(&g_idle_parked_cond);
  pthread_mutex_unlock(&g_idle_lock);
  if (!cont) {
    request_stop(ctx, 33);
    return 0;
  }
  return 1;
}

static void *vcpu_loop(void *arg) {
  VcpuCtx *ctx = (VcpuCtx *)arg;
  struct kvm_run *run = ctx->run;

  while (!atomic_load_explicit(&g_stop_flag, memory_order_acquire)) {
    int rc = ioctl(ctx->vcpu_fd, KVM_RUN, 0);
    if (rc < 0) {
      if (errno == EINTR || errno == EAGAIN)
        continue;
      if (!atomic_load_explicit(&g_stop_flag, memory_order_acquire)) {
        perror("KVM_RUN");
        request_stop(ctx, 1);
      }
      break;
    }
    if (atomic_load_explicit(&g_stop_flag, memory_order_acquire))
      break;

    switch (run->exit_reason) {
    case KVM_EXIT_INTR:
      continue;

    case KVM_EXIT_IO: {
      uint8_t *io_data = (uint8_t *)run + run->io.data_offset;
      size_t io_bytes = (size_t)run->io.size * (size_t)run->io.count;
      if (run->io.port == 0x3fd && run->io.direction == KVM_EXIT_IO_IN) {
        if (io_bytes > 0) {
          memset(io_data, 0, io_bytes);
          io_data[0] = 0x60;
        }
      } else if (run->io.port == 0x3f8 && run->io.direction == KVM_EXIT_IO_OUT) {
        if (io_bytes > 0) {
          append_stdout_bytes(io_data, io_bytes);
        }
      } else if (run->io.port == 0xf4 && run->io.direction == KVM_EXIT_IO_OUT) {
        uint32_t status = 0;
        size_t copy_bytes = run->io.size < sizeof(status) ? run->io.size : sizeof(status);
        if (copy_bytes > 0) {
          memcpy(&status, io_data, copy_bytes);
        }
        int code = (int)(((status & 0x7fu) << 1) | 1u);
        request_stop(ctx, code);
        return NULL;
      } else if (run->io.port == 0xf6 && run->io.direction == KVM_EXIT_IO_OUT) {
        usleep(500);
      } else if (run->io.port == 0xf5 && run->io.direction == KVM_EXIT_IO_OUT) {
        uint32_t op = 0;
        size_t copy_bytes = run->io.size < sizeof(op) ? run->io.size : sizeof(op);
        if (copy_bytes > 0) {
          memcpy(&op, io_data, copy_bytes);
        }
        if (op == 2u) {
          pthread_mutex_lock(&g_idle_lock);
          g_idle_active = 1;
          pthread_mutex_unlock(&g_idle_lock);
        } else if (op == 1u) {
          pthread_mutex_lock(&g_idle_lock);
          g_idle_parked++;
          if (ctx->id >= 0 && ctx->id < 64) {
            g_idle_parked_mask |= (1ULL << (unsigned)ctx->id);
          }
          pthread_cond_broadcast(&g_idle_parked_cond);
          while (g_idle_active && !atomic_load_explicit(&g_stop_flag, memory_order_acquire)) {
            pthread_cond_wait(&g_idle_cond, &g_idle_lock);
          }
          if (ctx->id >= 0 && ctx->id < 64) {
            g_idle_parked_mask &= ~(1ULL << (unsigned)ctx->id);
          }
          g_idle_parked--;
          pthread_mutex_unlock(&g_idle_lock);
        } else if (op == 3u) {
          sched_yield();
        } else if (op == 4u) {
          uint64_t t0 = monotonic_ns();
          if (sampler_ipc_roundtrip('S') < 0) {
            fprintf(stderr,
                    "aiah-kvm: direct sampler IPC failed on sample (op=4)\n");
            request_stop(ctx, 1);
            return NULL;
          }
          uint64_t t1 = monotonic_ns();
          if (g_first_sample_ns < 0) {
            g_first_sample_ns =
                (int64_t)(t1 >= g_req_start_ns ? t1 - g_req_start_ns : 0ULL);
          }
          if (t1 >= t0) {
            g_sample_total_ns += t1 - t0;
          }
          g_sample_events += 1u;
        } else if (op == 5u) {
          uint64_t t0 = monotonic_ns();
          if (sampler_ipc_roundtrip('P') < 0) {
            fprintf(stderr,
                    "aiah-kvm: direct sampler IPC failed on sample-spec (op=5)\n");
            request_stop(ctx, 1);
            return NULL;
          }
          uint64_t t1 = monotonic_ns();
          uint32_t accepted_n = 0u;
          if (g_low_ram != NULL) {
            accepted_n = __atomic_load_n(
                (uint32_t *)(void *)(g_low_ram + SAMPLER_SYNC_BASE),
                __ATOMIC_ACQUIRE);
          }
          if (g_first_sample_ns < 0) {
            g_first_sample_ns =
                (int64_t)(t1 >= g_req_start_ns ? t1 - g_req_start_ns : 0ULL);
          }
          if (t1 >= t0) {
            g_sample_total_ns += t1 - t0;
          }
          g_sample_events += accepted_n;
          g_spec_events += 1u;
          g_spec_accepted += (accepted_n > 0u ? accepted_n - 1u : 0u);
        } else if (op == 6u) {
          if (g_low_ram != NULL) {
            g_sample_events += __atomic_exchange_n(
                (uint32_t *)(void *)(g_low_ram + SAMPLER_SYNC_BASE +
                                     SAMPLER_BYPASS_SAMPLE_EVENTS_OFF),
                0u, __ATOMIC_ACQ_REL);
            g_spec_events += __atomic_exchange_n(
                (uint32_t *)(void *)(g_low_ram + SAMPLER_SYNC_BASE +
                                     SAMPLER_BYPASS_SPEC_EVENTS_OFF),
                0u, __ATOMIC_ACQ_REL);
            g_spec_accepted += __atomic_exchange_n(
                (uint32_t *)(void *)(g_low_ram + SAMPLER_SYNC_BASE +
                                     SAMPLER_BYPASS_SPEC_ACCEPTED_OFF),
                0u, __ATOMIC_ACQ_REL);
          }
          uint64_t sample_us = g_sample_total_ns / 1000ULL;
          int64_t first_sample_us =
              g_first_sample_ns >= 0 ? g_first_sample_ns / 1000LL : -1LL;
          char stats_line[160];
          int stats_len = snprintf(
              stats_line, sizeof(stats_line),
              "sampler-stats %u %u %u %" PRIu64 " %" PRId64 "\n",
              g_sample_events, g_spec_events, g_spec_accepted,
              sample_us, first_sample_us);
          pthread_mutex_lock(&g_stdout_lock);
          flush_stdout_locked();
          if (stats_len > 0) {
            (void)write_all(STDOUT_FILENO, stats_line, (size_t)stats_len);
          }
          pthread_mutex_unlock(&g_stdout_lock);
          reset_sampler_stats(monotonic_ns());
        } else {
          if (g_persistent && g_snapshot_save_path != NULL &&
              !g_snapshot_saved_at_ready) {
            int idle_active = 0;
            pthread_mutex_lock(&g_idle_lock);
            idle_active = g_idle_active;
            pthread_mutex_unlock(&g_idle_lock);
            uint32_t capture_vcpus = 1U;
            int can_capture = 1;
            if (idle_active && g_num_vcpus > 1) {
              if (wait_aps_parked_for_snapshot()) {
                capture_vcpus = (uint32_t)g_num_vcpus;
              } else {
                fprintf(stderr,
                        "aiah-kvm: --snapshot-save warning: timed out waiting "
                        "for APs to park; saving RAM-only V2 snapshot\n");
                can_capture = 0;
              }
            }
            (void)save_ram_snapshot_v2(
                g_snapshot_save_path, g_vcpus, capture_vcpus, can_capture,
                can_capture, g_snapshot_entry_rip, g_snapshot_model_bytes,
                g_low_ram, LOW_RAM_BYTES, g_low_ram_anon_limit, g_cache_ptr,
                g_cache_ram_bytes, g_cache_is_anon, g_draft_cache_ptr,
                g_draft_cache_bytes, g_draft_cache_is_anon);
            g_snapshot_saved_at_ready = 1;
          }
          emit_deferred_guest_ready();
          flush_stdout();
          if (!persistent_wait_for_go(ctx)) {
            return NULL;
          }
        }
      } else if (run->io.direction == KVM_EXIT_IO_IN && io_bytes > 0) {
        memset(io_data, 0, io_bytes);
      }
      break;
    }

    case KVM_EXIT_HLT:
    case KVM_EXIT_SHUTDOWN:
      if (!atomic_load_explicit(&g_stop_flag, memory_order_acquire)) {
        fprintf(stderr, "aiah-kvm: unexpected vcpu %d exit (%s)\n", ctx->id,
                run->exit_reason == KVM_EXIT_HLT ? "HLT" : "SHUTDOWN");
        request_stop(ctx, 1);
      }
      return NULL;

    default:
      if (!atomic_load_explicit(&g_stop_flag, memory_order_acquire)) {
        fprintf(stderr, "aiah-kvm: unexpected vcpu %d exit reason %u\n", ctx->id,
                run->exit_reason);
        request_stop(ctx, 1);
      }
      return NULL;
    }
  }
  return NULL;
}

typedef struct {
  uint32_t magic;
  uint32_t state;
  uint64_t verified_end;
  uint64_t total_bytes;
  uint64_t wait_cycles;
} StreamProgressHeader;

typedef struct {
  const volatile StreamProgressHeader *src;
  volatile StreamProgressHeader *dst;
  volatile int *stop_flag;
} StreamProgressWatcherCtx;

static void *stream_progress_watcher_thread(void *arg) {
  StreamProgressWatcherCtx *w = (StreamProgressWatcherCtx *)arg;
  struct timespec ts = {0, 1000000L}; // 1 ms
  while (!__atomic_load_n(w->stop_flag, __ATOMIC_ACQUIRE)) {
    uint32_t magic = __atomic_load_n(&w->src->magic, __ATOMIC_ACQUIRE);
    if (magic == 0x5354524dU) {
      uint32_t state = __atomic_load_n(&w->src->state, __ATOMIC_ACQUIRE);
      uint64_t vend = __atomic_load_n(&w->src->verified_end, __ATOMIC_ACQUIRE);
      uint64_t tbytes = __atomic_load_n(&w->src->total_bytes, __ATOMIC_ACQUIRE);
      __atomic_store_n(&w->dst->verified_end, vend, __ATOMIC_RELEASE);
      __atomic_store_n(&w->dst->total_bytes, tbytes, __ATOMIC_RELEASE);
      __atomic_store_n(&w->dst->state, state, __ATOMIC_RELEASE);
      __atomic_store_n(&w->dst->magic, magic, __ATOMIC_RELEASE);
      if (state >= 2U) {
        break;
      }
    }
    nanosleep(&ts, NULL);
  }
  return NULL;
}

int main(int argc, char **argv) {
  const char *kernel_path = NULL;
  const char *tokens_path = NULL;
  const char *tail_path = NULL;
  const char *sampler_file = NULL;
  const char *sampler_ipc_sock = NULL;
  const char *high_ram_file = NULL;
  const char *stream_progress_file = NULL;
  const char *snapshot_load_path = NULL;
  const char *snapshot_save_path = NULL;
  const char *snapshot_cow_path = NULL;
  const char *cmdline = "";
  uint64_t token_base = DEFAULT_TOKEN_BASE;
  uint64_t model_base = DEFAULT_MODEL_BASE;
  uint64_t mapped_bytes = 0;
  uint64_t ram_size = DEFAULT_RAM_SIZE;
  uint64_t draft_base = DEFAULT_DRAFT_BASE;
  uint64_t draft_bytes = 0;
  uint64_t draft_cache_base = DEFAULT_DRAFT_CACHE_BASE;
  uint64_t draft_cache_bytes = DEFAULT_DRAFT_CACHE_BYTES;
  int model_fd = -1;
  int draft_fd = -1;
  int vcpus = 1;
  int vcpus_explicit = 0;
  int repack_tile4 = -1;
  int repack_q4_0 = -1;
  int repack_in_place = -1;
  const char *repack_cache_path = NULL;

  for (int i = 1; i < argc; i++) {
    const char *arg = argv[i];
    if (strcmp(arg, "--persistent") == 0) {
      g_persistent = 1;
      continue;
    }
    if (strcmp(arg, "--repack-tile4") == 0) {
      repack_tile4 = 1;
      continue;
    }
    if (strcmp(arg, "--no-repack-tile4") == 0) {
      repack_tile4 = 0;
      continue;
    }
    if (strcmp(arg, "--repack-q4-0") == 0) {
      repack_q4_0 = 1;
      continue;
    }
    if (strcmp(arg, "--no-repack-q4-0") == 0) {
      repack_q4_0 = 0;
      continue;
    }
    if (strcmp(arg, "--repack-in-place") == 0) {
      repack_in_place = 1;
      continue;
    }
    if (i + 1 >= argc) {
      fprintf(stderr, "aiah-kvm: missing value for %s\n", arg);
      return 1;
    }
    const char *val = argv[++i];
    if (strcmp(arg, "--kernel") == 0) {
      kernel_path = val;
    } else if (strcmp(arg, "--tokens") == 0) {
      tokens_path = val;
    } else if (strcmp(arg, "--token-base") == 0) {
      if (parse_u64(val, &token_base) < 0) {
        fprintf(stderr, "aiah-kvm: invalid --token-base: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--model-fd") == 0) {
      if (parse_int(val, &model_fd) < 0 || model_fd < 0) {
        fprintf(stderr, "aiah-kvm: invalid --model-fd: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--model-base") == 0) {
      if (parse_u64(val, &model_base) < 0) {
        fprintf(stderr, "aiah-kvm: invalid --model-base: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--mapped-bytes") == 0) {
      if (parse_u64(val, &mapped_bytes) < 0) {
        fprintf(stderr, "aiah-kvm: invalid --mapped-bytes: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--draft-fd") == 0) {
      if (parse_int(val, &draft_fd) < 0 || draft_fd < 0) {
        fprintf(stderr, "aiah-kvm: invalid --draft-fd: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--draft-bytes") == 0) {
      if (parse_u64(val, &draft_bytes) < 0) {
        fprintf(stderr, "aiah-kvm: invalid --draft-bytes: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--draft-base") == 0) {
      if (parse_u64(val, &draft_base) < 0) {
        fprintf(stderr, "aiah-kvm: invalid --draft-base: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--draft-cache-base") == 0) {
      if (parse_u64(val, &draft_cache_base) < 0) {
        fprintf(stderr, "aiah-kvm: invalid --draft-cache-base: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--draft-cache-bytes") == 0) {
      if (parse_u64(val, &draft_cache_bytes) < 0) {
        fprintf(stderr, "aiah-kvm: invalid --draft-cache-bytes: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--tail") == 0) {
      tail_path = val;
    } else if (strcmp(arg, "--ram-size") == 0) {
      if (parse_u64(val, &ram_size) < 0) {
        fprintf(stderr, "aiah-kvm: invalid --ram-size: %s\n", val);
        return 1;
      }
    } else if (strcmp(arg, "--sampler-file") == 0) {
      sampler_file = val;
    } else if (strcmp(arg, "--sampler-ipc-sock") == 0) {
      sampler_ipc_sock = val;
    } else if (strcmp(arg, "--high-ram-file") == 0) {
      high_ram_file = val;
    } else if (strcmp(arg, "--stream-progress-file") == 0) {
      stream_progress_file = val;
    } else if (strcmp(arg, "--snapshot-load") == 0) {
      if (val[0] == '\0') {
        fprintf(stderr, "aiah-kvm: --snapshot-load requires a non-empty path\n");
        return 1;
      }
      snapshot_load_path = val;
    } else if (strcmp(arg, "--snapshot-cow") == 0) {
      if (val[0] == '\0') {
        fprintf(stderr, "aiah-kvm: --snapshot-cow requires a non-empty path\n");
        return 1;
      }
      snapshot_cow_path = val;
    } else if (strcmp(arg, "--snapshot-save") == 0) {
      if (val[0] == '\0') {
        fprintf(stderr, "aiah-kvm: --snapshot-save requires a non-empty path\n");
        return 1;
      }
      snapshot_save_path = val;
    } else if (strcmp(arg, "--repack-cache") == 0) {
      if (val[0] == '\0') {
        fprintf(stderr, "aiah-kvm: --repack-cache requires a non-empty path\n");
        return 1;
      }
      repack_cache_path = val;
    } else if (strcmp(arg, "--vcpus") == 0) {
      if (parse_int(val, &vcpus) < 0 || vcpus < 1 || vcpus > MAX_VCPUS) {
        fprintf(stderr, "aiah-kvm: --vcpus must be 1..%d\n", MAX_VCPUS);
        return 1;
      }
      vcpus_explicit = 1;
    } else if (strcmp(arg, "--cmdline") == 0) {
      cmdline = val;
    } else {
      fprintf(stderr, "aiah-kvm: unknown option %s\n", arg);
      return 1;
    }
  }

  if (repack_tile4 < 0) {
    const char *env_repack = getenv("AIAH_METAL_REPACK_TILE4");
    repack_tile4 = (env_repack != NULL && strcmp(env_repack, "1") == 0) ? 1 : 0;
  }
  if (repack_q4_0 < 0) {
    const char *env_repack_q4 = getenv("AIAH_METAL_REPACK_Q4_0");
    repack_q4_0 =
        (env_repack_q4 != NULL && strcmp(env_repack_q4, "1") == 0) ? 1 : 0;
  }
  int cli_repack_in_place = (repack_in_place > 0);
  int cli_repack_cache = (repack_cache_path != NULL);
  if (cli_repack_in_place && cli_repack_cache) {
    fprintf(stderr,
            "aiah-kvm: --repack-in-place and --repack-cache are mutually "
            "exclusive\n");
    return 1;
  }
  if (repack_cache_path == NULL && !cli_repack_in_place) {
    const char *env_repack_cache = getenv("AIAH_METAL_REPACK_CACHE");
    if (env_repack_cache != NULL && env_repack_cache[0] != '\0') {
      repack_cache_path = env_repack_cache;
    }
  }
  if (repack_in_place < 0) {
    if (repack_cache_path != NULL) {
      repack_in_place = 0;
    } else {
      const char *env_repack_ip = getenv("AIAH_METAL_REPACK_IN_PLACE");
      repack_in_place =
          (env_repack_ip != NULL && strcmp(env_repack_ip, "1") == 0) ? 1 : 0;
    }
  }

  if (snapshot_cow_path != NULL && snapshot_load_path != NULL) {
    fprintf(stderr, "aiah-kvm: --snapshot-cow and --snapshot-load are mutually exclusive\n");
    return 1;
  }

  if ((kernel_path == NULL && snapshot_cow_path == NULL) ||
      (!g_persistent && tokens_path == NULL && snapshot_cow_path == NULL) ||
      model_fd < 0 || mapped_bytes == 0) {
    fprintf(stderr, "aiah-kvm: --kernel (unless --snapshot-cow), --tokens (unless --persistent or --snapshot-cow), --model-fd, and --mapped-bytes are required\n");
    return 1;
  }
  if (model_base < HIGH_MEM_BASE || (model_base & 0xfffULL) != 0 ||
      (mapped_bytes & 0xfffULL) != 0 || token_base >= LOW_RAM_BYTES ||
      mapped_bytes > UINT64_MAX - LOW_MEM_LIMIT ||
      ram_size < LOW_MEM_LIMIT + mapped_bytes) {
    fprintf(stderr, "aiah-kvm: invalid memory layout parameters\n");
    return 1;
  }

  uint64_t cache_ram_bytes = LOW_MEM_LIMIT - LOW_RAM_BYTES;
  uint64_t tail_ram_bytes = ram_size - LOW_MEM_LIMIT - mapped_bytes;
  if ((cache_ram_bytes & 0xfffULL) != 0 || (tail_ram_bytes & 0xfffULL) != 0) {
    fprintf(stderr, "aiah-kvm: RAM regions must be page-aligned\n");
    return 1;
  }

  uint64_t model_window_limit =
      (draft_base > model_base &&
       draft_base - model_base <= DEFAULT_MODEL_MAX_BYTES)
          ? (draft_base - model_base)
          : DEFAULT_MODEL_MAX_BYTES;
  if (model_base > UINT64_MAX - model_window_limit ||
      mapped_bytes > model_window_limit ||
      tail_ram_bytes > model_window_limit - mapped_bytes) {
    fprintf(stderr,
            "aiah-kvm: model mapping exceeds %" PRIu64 "-byte guest model window\n",
            model_window_limit);
    return 1;
  }

  uint64_t draft_map_bytes = 0;
  int use_draft = (draft_fd >= 0 && draft_bytes > 0);
  if (use_draft) {
    if (draft_bytes > MAX_DRAFT_MODEL_BYTES) {
      fprintf(stderr, "aiah-kvm: --draft-bytes exceeds 1 GiB limit\n");
      return 1;
    }
    draft_map_bytes = (draft_bytes + 4095ULL) & ~4095ULL;
    uint64_t high_end = model_base + mapped_bytes + tail_ram_bytes;
    if (draft_map_bytes == 0 || draft_map_bytes > MAX_DRAFT_MODEL_BYTES ||
        (draft_base & 0xfffULL) != 0 || (draft_cache_base & 0xfffULL) != 0 ||
        draft_cache_bytes == 0 || (draft_cache_bytes & 0xfffULL) != 0 ||
        draft_base < high_end || draft_cache_base < high_end ||
        draft_base > UINT64_MAX - draft_map_bytes ||
        draft_cache_base > UINT64_MAX - draft_cache_bytes ||
        !(draft_base + draft_map_bytes <= draft_cache_base ||
          draft_cache_base + draft_cache_bytes <= draft_base)) {
      fprintf(stderr, "aiah-kvm: invalid draft memory layout parameters\n");
      return 1;
    }
  }

  size_t cmdline_len = strlen(cmdline) + 1;
  if (cmdline_len > MULTIBOOT_CMDLINE_MAX ||
      MULTIBOOT_CMDLINE_ADDR + cmdline_len > LOW_RAM_BYTES) {
    fprintf(stderr, "aiah-kvm: cmdline too long\n");
    return 1;
  }

  int kvm_fd = open("/dev/kvm", O_RDWR | O_CLOEXEC);
  if (kvm_fd < 0) {
    perror("open /dev/kvm");
    return 1;
  }
  int api_version = ioctl(kvm_fd, KVM_GET_API_VERSION, 0);
  if (api_version != KVM_API_VERSION) {
    fprintf(stderr, "aiah-kvm: unsupported KVM API version %d\n", api_version);
    return 1;
  }
  int vcpu_mmap_size = ioctl(kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0);
  if (vcpu_mmap_size < (int)sizeof(struct kvm_run)) {
    perror("KVM_GET_VCPU_MMAP_SIZE");
    return 1;
  }

#ifdef __linux__
  g_avail_cpus = 0;
  {
    cpu_set_t base_set;
    CPU_ZERO(&base_set);
    if (sched_getaffinity(0, sizeof(base_set), &base_set) == 0) {
      for (int c = 0; c < CPU_SETSIZE && g_avail_cpus < (size_t)MAX_HOST_CPUS;
           c++) {
        if (CPU_ISSET(c, &base_set)) {
          g_cpu_ids[g_avail_cpus++] = c;
        }
      }
    }
  }
#endif

  int vm_fd = ioctl(kvm_fd, KVM_CREATE_VM, 0UL);
  if (vm_fd < 0) {
    perror("KVM_CREATE_VM");
    return 1;
  }

  if (ioctl(vm_fd, KVM_SET_TSS_ADDR, TSS_ADDR) < 0) {
    perror("KVM_SET_TSS_ADDR");
    return 1;
  }
  uint64_t id_addr = IDENTITY_MAP_ADDR;
  if (ioctl(vm_fd, KVM_SET_IDENTITY_MAP_ADDR, &id_addr) < 0) {
    perror("KVM_SET_IDENTITY_MAP_ADDR");
    return 1;
  }
  if (ioctl(vm_fd, KVM_CREATE_IRQCHIP, 0) < 0) {
    perror("KVM_CREATE_IRQCHIP");
    return 1;
  }

  SnapshotHeaderV2 snap_v2_hdr;
  memset(&snap_v2_hdr, 0, sizeof(snap_v2_hdr));
  int snap_v2_loaded = 0;
  int snap_v2_has_vcpu = 0;
  int snap_cow_fd = -1;
  uint64_t snap_cow_t0 = 0ULL;
  SnapshotReadTask *cow_read_tasks = NULL;
  size_t num_cow_read_tasks = 0u;
  size_t cap_cow_read_tasks = 0u;
  uint64_t cow_preloaded_bytes = 0ULL;

  uint64_t shared_base = LOW_ANON_BYTES;
  if (token_base < shared_base) {
    shared_base = token_base & ~((2ULL << 20) - 1ULL);
  }
  uint64_t low_restore_limit =
      (sampler_file != NULL) ? shared_base : LOW_RAM_BYTES;

  // Back guest low RAM [0..shared_base) with 2 MiB-aligned anonymous THP
  // (hydrating only non-zero 2 MiB blocks on --snapshot-cow when the V2
  // non-zero block bitmap is present so cold CoW restores never suffer 4 KiB
  // file-backed CoW EPT storms); only overmap [shared_base..64 MiB) from
  // --sampler-file for host/guest rendezvous.
  uint8_t *low_ram = NULL;
  int low_ram_is_anon = 0;
  if (snapshot_cow_path != NULL) {
    snap_cow_t0 = monotonic_ns();
    if (open_cow_snapshot_header_v2(snapshot_cow_path, LOW_RAM_BYTES,
                                    mapped_bytes, &snap_v2_hdr,
                                    &snap_cow_fd) < 0) {
      return 1;
    }
    low_ram = map_cow_snapshot_region_v2(
        snap_cow_fd, &snap_v2_hdr, LOW_RAM_BYTES, low_restore_limit,
        SNAPSHOT_V2_HEADER_BYTES, 0ULL, &cow_read_tasks, &num_cow_read_tasks,
        &cap_cow_read_tasks, &cow_preloaded_bytes, &low_ram_is_anon);
    if (low_ram == NULL) {
      fprintf(stderr, "aiah-kvm: --snapshot-cow '%s': mmap low RAM failed: %s\n",
              snapshot_cow_path, strerror(errno));
      free(cow_read_tasks);
      close(snap_cow_fd);
      return 1;
    }
    snap_v2_loaded = 1;
    snap_v2_has_vcpu =
        (snap_v2_hdr.f.vcpu_count >= 1U &&
         (snap_v2_hdr.f.flags & SNAPSHOT_V2_FLAG_HAS_VCPU) != 0U);
  } else {
    low_ram = mmap_aligned_2m((size_t)LOW_RAM_BYTES, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (low_ram == MAP_FAILED) {
      perror("mmap low_ram");
      return 1;
    }
    low_ram_is_anon = 1;
#ifdef MADV_HUGEPAGE
    (void)madvise(low_ram, (size_t)LOW_RAM_BYTES, MADV_HUGEPAGE);
#endif
  }
  if (sampler_file != NULL) {
    int sfd = open(sampler_file, O_RDWR | O_CLOEXEC);
    if (sfd < 0) {
      perror("open --sampler-file");
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }
    struct stat st;
    if (fstat(sfd, &st) < 0 || st.st_size < 0 || (uint64_t)st.st_size < LOW_RAM_BYTES) {
      fprintf(stderr, "aiah-kvm: --sampler-file smaller than LOW_RAM_BYTES\n");
      close(sfd);
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }
    size_t shared_len = (size_t)(LOW_RAM_BYTES - shared_base);
    void *shared = mmap(low_ram + shared_base, shared_len, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED, sfd, (off_t)shared_base);
    close(sfd);
    if (shared == MAP_FAILED) {
      perror("mmap --sampler-file");
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(shared, shared_len, MADV_HUGEPAGE);
#endif
  }
  if (set_memory_region(vm_fd, 0, 0, LOW_RAM_BYTES, low_ram, 0) < 0) {
    free(cow_read_tasks);
    if (snap_cow_fd >= 0) close(snap_cow_fd);
    return 1;
  }
  g_low_ram = low_ram;
  g_low_ram_anon_limit =
      low_ram_is_anon ? ((sampler_file != NULL) ? shared_base : LOW_RAM_BYTES)
                      : 0ULL;

  uint8_t *cache_ptr = NULL;
  int cache_cow_mapped = 0;
  int cache_is_anon = 0;
  uint64_t snap_cache_block_base =
      snap_cow_fd >= 0 ? snapshot_v2_region_blocks(snap_v2_hdr.f.ram_bytes)
                       : 0ULL;
  uint64_t snap_draft_block_base =
      snap_cow_fd >= 0
          ? (snap_cache_block_base +
             snapshot_v2_region_blocks(snap_v2_hdr.f.cache_bytes))
          : 0ULL;
  if (snap_cow_fd >= 0 && high_ram_file == NULL &&
      snap_v2_hdr.f.cache_bytes == cache_ram_bytes && cache_ram_bytes > 0ULL) {
    cache_ptr = map_cow_snapshot_region_v2(
        snap_cow_fd, &snap_v2_hdr, cache_ram_bytes, cache_ram_bytes,
        SNAPSHOT_V2_HEADER_BYTES + snap_v2_hdr.f.ram_bytes,
        snap_cache_block_base, &cow_read_tasks, &num_cow_read_tasks,
        &cap_cow_read_tasks, &cow_preloaded_bytes, &cache_is_anon);
    if (cache_ptr != NULL) {
      cache_cow_mapped = 1;
    }
  }
  if (!cache_cow_mapped) {
    if (high_ram_file != NULL) {
      int hfd = open(high_ram_file, O_RDWR | O_CLOEXEC);
      if (hfd < 0) {
        perror("open --high-ram-file");
        free(cow_read_tasks);
        if (snap_cow_fd >= 0) close(snap_cow_fd);
        return 1;
      }
      struct stat st;
      if (fstat(hfd, &st) < 0 || st.st_size < 0 ||
          (uint64_t)st.st_size < cache_ram_bytes) {
        fprintf(stderr, "aiah-kvm: --high-ram-file smaller than cache RAM\n");
        close(hfd);
        free(cow_read_tasks);
        if (snap_cow_fd >= 0) close(snap_cow_fd);
        return 1;
      }
      if (g_persistent) {
        g_high_ram_fd = hfd;
        cache_ptr = mmap_aligned_2m((size_t)cache_ram_bytes, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        cache_is_anon = 1;
      } else {
        cache_ptr = mmap_aligned_2m((size_t)cache_ram_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, hfd, 0);
        close(hfd);
      }
    } else {
      cache_ptr = mmap_aligned_2m((size_t)cache_ram_bytes, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      cache_is_anon = 1;
    }
  }
  if (cache_ptr == MAP_FAILED) {
    perror("mmap cache RAM");
    free(cow_read_tasks);
    if (snap_cow_fd >= 0) close(snap_cow_fd);
    return 1;
  }
  if (!cache_cow_mapped && snap_cow_fd >= 0 && snap_v2_hdr.f.cache_bytes > 0ULL &&
      snap_v2_hdr.f.cache_bytes <= cache_ram_bytes) {
    if (queue_snapshot_v2_region_reads(
            &snap_v2_hdr, cache_ptr, snap_v2_hdr.f.cache_bytes,
            cache_is_anon ? snap_v2_hdr.f.cache_bytes : 0ULL,
            SNAPSHOT_V2_HEADER_BYTES + snap_v2_hdr.f.ram_bytes,
            snap_cache_block_base, &cow_read_tasks, &num_cow_read_tasks,
            &cap_cow_read_tasks, &cow_preloaded_bytes) < 0) {
      perror("queue snapshot cache");
      free(cow_read_tasks);
      close(snap_cow_fd);
      return 1;
    }
  }
#ifdef MADV_HUGEPAGE
  (void)madvise(cache_ptr, (size_t)cache_ram_bytes, MADV_HUGEPAGE);
#endif
  g_cache_ptr = cache_ptr;
  g_cache_ram_bytes = cache_ram_bytes;
  g_cache_is_anon = cache_is_anon;
  if (set_memory_region(vm_fd, 1, LOW_RAM_BYTES, cache_ram_bytes, cache_ptr, 0) < 0) {
    free(cow_read_tasks);
    if (snap_cow_fd >= 0) close(snap_cow_fd);
    return 1;
  }

  struct stat model_st;
  if (fstat(model_fd, &model_st) < 0 || model_st.st_size <= 0 ||
      (uint64_t)model_st.st_size > UINT64_MAX - 4095ULL) {
    fprintf(stderr, "aiah-kvm: invalid model fd\n");
    free(cow_read_tasks);
    if (snap_cow_fd >= 0) close(snap_cow_fd);
    return 1;
  }
  uint64_t model_aligned_bytes =
      ((uint64_t)model_st.st_size + 4095ULL) & ~4095ULL;
  if (model_aligned_bytes < mapped_bytes) {
    fprintf(stderr, "aiah-kvm: model fd smaller than --mapped-bytes\n");
    free(cow_read_tasks);
    if (snap_cow_fd >= 0) close(snap_cow_fd);
    return 1;
  }
  int need_repack = repack_tile4 || repack_q4_0;
  if (stream_progress_file != NULL && need_repack) {
    fprintf(stderr,
            "aiah-kvm: --stream-progress-file active; disabling in-RAM weight "
            "repacking\n");
    repack_tile4 = 0;
    repack_q4_0 = 0;
    need_repack = 0;
  }
  g_snapshot_repack_flags =
      (repack_tile4 ? SNAPSHOT_V2_FLAG_REPACK_TILE4 : 0U) |
      (repack_q4_0 ? SNAPSHOT_V2_FLAG_REPACK_Q4_0 : 0U);
  void *model_ptr = mmap_aligned_2m((size_t)mapped_bytes, PROT_READ, MAP_SHARED,
                                    model_fd, 0);
  if (model_ptr == MAP_FAILED) {
    perror("mmap model");
    free(cow_read_tasks);
    if (snap_cow_fd >= 0) close(snap_cow_fd);
    return 1;
  }
#ifdef MADV_HUGEPAGE
  (void)madvise(model_ptr, (size_t)mapped_bytes, MADV_HUGEPAGE);
#endif
  if (need_repack) {
    size_t repack_bytes = (uint64_t)model_st.st_size < mapped_bytes
                              ? (size_t)model_st.st_size
                              : (size_t)mapped_bytes;
    long online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    int repack_threads =
        (online_cpus > 0)
            ? (int)(online_cpus > REPACK_TILE4_MAX_THREADS
                        ? REPACK_TILE4_MAX_THREADS
                        : online_cpus)
            : 4;
#ifdef __linux__
    if (g_avail_cpus > 0u && (int)g_avail_cpus < repack_threads) {
      repack_threads = (int)g_avail_cpus;
    }
#endif
    if (repack_gguf_weights_parallel(model_fd, &model_ptr,
                                     (size_t)mapped_bytes, repack_bytes,
                                     repack_threads, repack_tile4, repack_q4_0,
                                     repack_in_place, repack_cache_path) < 0) {
      g_snapshot_repack_flags = 0U;
      fprintf(stderr,
              "aiah-kvm: warning: in-RAM weight repack skipped (invalid or "
              "non-v3 GGUF)\n");
    }
  }
  if (set_memory_region(vm_fd, 2, model_base, mapped_bytes, model_ptr, KVM_MEM_READONLY) < 0) {
    free(cow_read_tasks);
    if (snap_cow_fd >= 0) close(snap_cow_fd);
    return 1;
  }

  int stream_prog_fd = -1;
  void *stream_prog_map = NULL;
  volatile int stream_prog_stop = 0;
  pthread_t stream_prog_thread;
  int stream_prog_started = 0;
  StreamProgressWatcherCtx stream_prog_ctx;
  if (stream_progress_file != NULL) {
    stream_prog_fd = open(stream_progress_file, O_RDONLY);
    if (stream_prog_fd < 0) {
      perror("open --stream-progress-file");
      return 1;
    }
    stream_prog_map = mmap(NULL, 4096, PROT_READ, MAP_SHARED, stream_prog_fd, 0);
    if (stream_prog_map == MAP_FAILED) {
      perror("mmap --stream-progress-file");
      close(stream_prog_fd);
      return 1;
    }
    stream_prog_ctx.src = (const volatile StreamProgressHeader *)stream_prog_map;
    stream_prog_ctx.dst =
        (volatile StreamProgressHeader *)(low_ram + (57ULL * 1024ULL * 1024ULL) + 192ULL);
    stream_prog_ctx.stop_flag = &stream_prog_stop;
    uint32_t init_magic =
        __atomic_load_n(&stream_prog_ctx.src->magic, __ATOMIC_ACQUIRE);
    if (init_magic == 0x5354524dU) {
      uint32_t init_state =
          __atomic_load_n(&stream_prog_ctx.src->state, __ATOMIC_ACQUIRE);
      uint64_t init_vend =
          __atomic_load_n(&stream_prog_ctx.src->verified_end, __ATOMIC_ACQUIRE);
      uint64_t init_tbytes =
          __atomic_load_n(&stream_prog_ctx.src->total_bytes, __ATOMIC_ACQUIRE);
      __atomic_store_n(&stream_prog_ctx.dst->verified_end, init_vend,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&stream_prog_ctx.dst->total_bytes, init_tbytes,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&stream_prog_ctx.dst->state, init_state,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&stream_prog_ctx.dst->magic, init_magic,
                       __ATOMIC_RELEASE);
    }
    if (pthread_create(&stream_prog_thread, NULL, stream_progress_watcher_thread,
                       &stream_prog_ctx) == 0) {
      stream_prog_started = 1;
    }
  }

  uint8_t *tail_ptr = NULL;
  if (tail_ram_bytes > 0) {
    tail_ptr = mmap_aligned_2m((size_t)tail_ram_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (tail_ptr == MAP_FAILED) {
      perror("mmap tail RAM");
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(tail_ptr, (size_t)tail_ram_bytes, MADV_HUGEPAGE);
#endif
    if (set_memory_region(vm_fd, 3, model_base + mapped_bytes, tail_ram_bytes, tail_ptr, 0) < 0) {
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }
  }

  void *draft_ptr = NULL;
  void *draft_cache_ptr = NULL;
  int draft_cache_is_anon = 0;
  if (use_draft) {
    struct stat draft_st;
    if (fstat(draft_fd, &draft_st) < 0 || draft_st.st_size < 0 ||
        (uint64_t)draft_st.st_size < draft_bytes) {
      fprintf(stderr, "aiah-kvm: draft fd smaller than --draft-bytes\n");
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }
    draft_ptr = mmap_aligned_2m((size_t)draft_map_bytes, PROT_READ, MAP_SHARED, draft_fd, 0);
    if (draft_ptr == MAP_FAILED) {
      perror("mmap draft model");
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(draft_ptr, (size_t)draft_map_bytes, MADV_HUGEPAGE);
#endif
    if (set_memory_region(vm_fd, 4, draft_base, draft_map_bytes, draft_ptr, KVM_MEM_READONLY) < 0) {
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }

    int draft_cow_mapped = 0;
    if (snap_cow_fd >= 0 && snap_v2_hdr.f.draft_cache_bytes == draft_cache_bytes &&
        draft_cache_bytes > 0ULL) {
      draft_cache_ptr = map_cow_snapshot_region_v2(
          snap_cow_fd, &snap_v2_hdr, draft_cache_bytes, draft_cache_bytes,
          SNAPSHOT_V2_HEADER_BYTES + snap_v2_hdr.f.ram_bytes +
              snap_v2_hdr.f.cache_bytes,
          snap_draft_block_base, &cow_read_tasks, &num_cow_read_tasks,
          &cap_cow_read_tasks, &cow_preloaded_bytes, &draft_cache_is_anon);
      if (draft_cache_ptr != NULL) {
        draft_cow_mapped = 1;
      }
    }
    if (!draft_cow_mapped) {
      draft_cache_ptr = mmap_aligned_2m((size_t)draft_cache_bytes, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      draft_cache_is_anon = 1;
    }
    if (draft_cache_ptr == MAP_FAILED) {
      perror("mmap draft cache RAM");
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }
    if (!draft_cow_mapped && snap_cow_fd >= 0 &&
        snap_v2_hdr.f.draft_cache_bytes > 0ULL &&
        snap_v2_hdr.f.draft_cache_bytes <= draft_cache_bytes) {
      if (queue_snapshot_v2_region_reads(
              &snap_v2_hdr, (uint8_t *)draft_cache_ptr,
              snap_v2_hdr.f.draft_cache_bytes,
              draft_cache_is_anon ? snap_v2_hdr.f.draft_cache_bytes : 0ULL,
              SNAPSHOT_V2_HEADER_BYTES + snap_v2_hdr.f.ram_bytes +
                  snap_v2_hdr.f.cache_bytes,
              snap_draft_block_base, &cow_read_tasks, &num_cow_read_tasks,
              &cap_cow_read_tasks, &cow_preloaded_bytes) < 0) {
        perror("queue snapshot draft cache");
        free(cow_read_tasks);
        close(snap_cow_fd);
        return 1;
      }
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(draft_cache_ptr, (size_t)draft_cache_bytes, MADV_HUGEPAGE);
#endif
    if (set_memory_region(vm_fd, 5, draft_cache_base, draft_cache_bytes, draft_cache_ptr, 0) < 0) {
      free(cow_read_tasks);
      if (snap_cow_fd >= 0) close(snap_cow_fd);
      return 1;
    }
    g_draft_cache_ptr = (uint8_t *)draft_cache_ptr;
    g_draft_cache_bytes = draft_cache_bytes;
    g_draft_cache_is_anon = draft_cache_is_anon;
  }

  if (snap_cow_fd >= 0) {
    if (num_cow_read_tasks > 0u &&
        run_snapshot_read_workers(snap_cow_fd, cow_read_tasks,
                                  num_cow_read_tasks) < 0) {
      fprintf(stderr, "aiah-kvm: --snapshot-cow '%s': failed hydrating sparse "
                      "2 MiB anon_thp blocks: %s\n",
              snapshot_cow_path, strerror(errno));
      free(cow_read_tasks);
      close(snap_cow_fd);
      return 1;
    }
    free(cow_read_tasks);
    cow_read_tasks = NULL;
    close(snap_cow_fd);
    snap_cow_fd = -1;
    uint64_t snap_cow_t1 = monotonic_ns();
    double elapsed_ms =
        (snap_cow_t1 >= snap_cow_t0) ? (double)(snap_cow_t1 - snap_cow_t0) / 1e6
                                     : 0.0;
    int has_bm =
        ((snap_v2_hdr.f.flags & SNAPSHOT_V2_FLAG_HAS_NONZERO_BITMAP) != 0U);
    fprintf(stderr,
            "aiah-kvm: --snapshot-cow '%s': restored %.1f MiB (%s, vcpus=%u, "
            "rip=0x%" PRIx64 ") in %.2f ms\n",
            snapshot_cow_path,
            has_bm ? ((double)cow_preloaded_bytes / (1024.0 * 1024.0))
                   : ((double)snap_v2_hdr.f.ram_bytes / (1024.0 * 1024.0)),
            has_bm ? "2 MiB anon_thp" : "legacy CoW", snap_v2_hdr.f.vcpu_count,
            snap_v2_hdr.f.entry_rip, elapsed_ms);
  }
  free(cow_read_tasks);

  if (snapshot_load_path != NULL) {
    int loaded_v2 = 0;
    if (load_ram_snapshot(snapshot_load_path, mapped_bytes, low_ram,
                          LOW_RAM_BYTES, g_low_ram_anon_limit, cache_ptr,
                          cache_ram_bytes, g_cache_is_anon,
                          (uint8_t *)draft_cache_ptr, g_draft_cache_bytes,
                          g_draft_cache_is_anon, &snap_v2_hdr,
                          &loaded_v2) == 0 &&
        loaded_v2) {
      snap_v2_loaded = 1;
      snap_v2_has_vcpu =
          (snap_v2_hdr.f.vcpu_count >= 1U &&
           (snap_v2_hdr.f.flags & SNAPSHOT_V2_FLAG_HAS_VCPU) != 0U);
    }
  }

  if (snap_v2_loaded) {
    uint32_t snap_repack = snap_v2_hdr.f.flags & SNAPSHOT_V2_REPACK_MASK;
    uint32_t expected_repack = g_snapshot_repack_flags & SNAPSHOT_V2_REPACK_MASK;
    if (snap_repack != expected_repack) {
      fprintf(stderr,
              "aiah-kvm: snapshot weight-repack mismatch (snapshot=0x%x, "
              "runtime=0x%x)\n",
              snap_repack, expected_repack);
      return 1;
    }
  }
  int snap_v2_warm_ready =
      (snap_v2_has_vcpu &&
       (snap_v2_hdr.f.flags & SNAPSHOT_V2_FLAG_WARM_READY) != 0U);
  if (snap_v2_warm_ready && !g_persistent) {
    fprintf(stderr,
            "aiah-kvm: warm-ready V2 snapshot requires --persistent\n");
    return 1;
  }
  if (snap_v2_has_vcpu) {
    if (!vcpus_explicit) {
      vcpus = (int)snap_v2_hdr.f.vcpu_count;
    } else if ((uint32_t)vcpus != snap_v2_hdr.f.vcpu_count) {
      fprintf(stderr,
              "aiah-kvm: vCPU count mismatch (snapshot=%u, --vcpus=%d)\n",
              snap_v2_hdr.f.vcpu_count, vcpus);
      return 1;
    }
  }

  uint64_t entry = 0;
  if (snap_v2_has_vcpu) {
    entry = snap_v2_hdr.f.entry_rip;
  } else {
    if (kernel_path != NULL) {
      if (load_elf32(kernel_path, low_ram, LOW_RAM_BYTES, &entry) < 0)
        return 1;
    } else if (snap_v2_loaded && snap_v2_hdr.f.entry_rip < LOW_RAM_BYTES) {
      entry = snap_v2_hdr.f.entry_rip;
    } else {
      fprintf(stderr, "aiah-kvm: --kernel is required when snapshot has no vCPU state\n");
      return 1;
    }
  }
  g_snapshot_save_path = snapshot_save_path;
  g_snapshot_entry_rip = entry;
  g_snapshot_model_bytes = mapped_bytes;
  g_snapshot_saved_at_ready = 0;
  if (tokens_path != NULL &&
      load_blob(tokens_path, low_ram + token_base, LOW_RAM_BYTES - token_base, 1) < 0)
    return 1;
  if (tail_path != NULL && (tail_ptr == NULL || load_blob(tail_path, tail_ptr, tail_ram_bytes, 0) < 0))
    return 1;

  if (!snap_v2_has_vcpu) {
    memset(low_ram + MULTIBOOT_INFO_ADDR, 0, 128);
    memcpy(low_ram + MULTIBOOT_CMDLINE_ADDR, cmdline, cmdline_len);
    uint32_t *mb = (uint32_t *)(void *)(low_ram + MULTIBOOT_INFO_ADDR);
    mb[0] = MULTIBOOT_INFO_CMDLINE;
    mb[4] = (uint32_t)MULTIBOOT_CMDLINE_ADDR;
  }

#ifdef __linux__
  // Request host kernel permission for guest AMX-TILE / AMX-INT8 XSTATE
  // (XCR0[17:18]) before creating vCPUs (Linux >= 5.17). Non-fatal on older
  // kernels or CPUs without AMX.
  (void)syscall(SYS_arch_prctl, 0x1025 /* ARCH_REQ_XCOMP_GUEST_PERM */, 18);
#endif

#if defined(__linux__) && defined(KVM_CAP_X86_DISABLE_EXITS) && defined(KVM_X86_DISABLE_EXITS_PAUSE)
  if (vcpus > 1 && g_avail_cpus >= (size_t)vcpus) {
    int exits_cap = ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_X86_DISABLE_EXITS);
    if (exits_cap > 0 && (exits_cap & KVM_X86_DISABLE_EXITS_PAUSE) != 0) {
      struct kvm_enable_cap cap;
      memset(&cap, 0, sizeof(cap));
      cap.cap = KVM_CAP_X86_DISABLE_EXITS;
      cap.args[0] = KVM_X86_DISABLE_EXITS_PAUSE;
      (void)ioctl(vm_fd, KVM_ENABLE_CAP, &cap);
    }
  }
#endif

  size_t cpuid_alloc_size = 0;
  struct kvm_cpuid2 *supported_cpuid = get_supported_cpuid(kvm_fd, &cpuid_alloc_size);
  if (supported_cpuid == NULL)
    return 1;
  struct kvm_cpuid2 *vcpu_cpuid = (struct kvm_cpuid2 *)malloc(cpuid_alloc_size);
  if (vcpu_cpuid == NULL) {
    perror("malloc vcpu_cpuid");
    free(supported_cpuid);
    return 1;
  }

  uint8_t sigmask_buf[sizeof(struct kvm_signal_mask) + sizeof(uint64_t)];
  memset(sigmask_buf, 0, sizeof(sigmask_buf));
  struct kvm_signal_mask *sigmask = (struct kvm_signal_mask *)sigmask_buf;
  sigmask->len = sizeof(uint64_t);

  g_num_vcpus = vcpus;
  for (int i = 0; i < vcpus; i++) {
    int vcpu_fd = ioctl(vm_fd, KVM_CREATE_VCPU, (unsigned long)i);
    if (vcpu_fd < 0) {
      perror("KVM_CREATE_VCPU");
      return 1;
    }
    struct kvm_run *run = mmap(NULL, (size_t)vcpu_mmap_size, PROT_READ | PROT_WRITE,
                               MAP_SHARED, vcpu_fd, 0);
    if (run == MAP_FAILED) {
      perror("mmap kvm_run");
      return 1;
    }
    g_vcpus[i].id = i;
    g_vcpus[i].vcpu_fd = vcpu_fd;
    g_vcpus[i].run = run;

    memcpy(vcpu_cpuid, supported_cpuid, cpuid_alloc_size);
    for (uint32_t j = 0; j < vcpu_cpuid->nent; j++) {
      struct kvm_cpuid_entry2 *e = &vcpu_cpuid->entries[j];
      if (e->function == 0x1U) {
        e->ebx = (e->ebx & 0x0000ffffU) | ((uint32_t)i << 24) | ((uint32_t)vcpus << 16);
      } else if (e->function == 0xbU || e->function == 0x1fU) {
        e->edx = (uint32_t)i;
      }
    }
    if (ioctl(vcpu_fd, KVM_SET_CPUID2, vcpu_cpuid) < 0) {
      perror("KVM_SET_CPUID2");
      return 1;
    }
    if (ioctl(vcpu_fd, KVM_SET_SIGNAL_MASK, sigmask) < 0) {
      perror("KVM_SET_SIGNAL_MASK");
      return 1;
    }

    if (snap_v2_has_vcpu) {
#ifdef __linux__
      if (ioctl(vcpu_fd, KVM_SET_SREGS, &snap_v2_hdr.f.vcpus[i].sregs) < 0) {
        perror("KVM_SET_SREGS (snapshot)");
        return 1;
      }
      if (ioctl(vcpu_fd, KVM_SET_REGS, &snap_v2_hdr.f.vcpus[i].regs) < 0) {
        perror("KVM_SET_REGS (snapshot)");
        return 1;
      }
      if (ioctl(vcpu_fd, KVM_SET_FPU, &snap_v2_hdr.f.vcpus[i].fpu) < 0) {
        perror("KVM_SET_FPU (snapshot)");
        return 1;
      }
      if ((snap_v2_hdr.f.flags & SNAPSHOT_V2_FLAG_HAS_XCRS) != 0U) {
        if (ioctl(vcpu_fd, KVM_SET_XCRS, &snap_v2_hdr.f.vcpus[i].xcrs) < 0) {
          fprintf(stderr,
                  "aiah-kvm: warning: KVM_SET_XCRS (snapshot vcpu %d) failed: "
                  "%s (continuing)\n",
                  i, strerror(errno));
        }
      }
      struct kvm_mp_state mp_run = {
          .mp_state = KVM_MP_STATE_RUNNABLE,
      };
      if (ioctl(vcpu_fd, KVM_SET_MP_STATE, &mp_run) < 0) {
        perror("KVM_SET_MP_STATE (snapshot)");
        return 1;
      }
#endif
    } else if (i == 0) {
      struct kvm_sregs sregs;
      if (ioctl(vcpu_fd, KVM_GET_SREGS, &sregs) < 0) {
        perror("KVM_GET_SREGS");
        return 1;
      }
      sregs.cr0 = 0x31ULL;
      sregs.tr = (struct kvm_segment){
          .base = 0,
          .limit = 0xffffU,
          .selector = 0x18,
          .type = 0xb,
          .present = 1,
          .dpl = 0,
          .db = 0,
          .s = 0,
          .l = 0,
          .g = 0,
          .avl = 0,
          .unusable = 0,
      };
      sregs.ldt = (struct kvm_segment){
          .base = 0,
          .limit = 0,
          .selector = 0,
          .type = 0x2,
          .present = 0,
          .unusable = 1,
      };
      sregs.cs = (struct kvm_segment){
          .base = 0,
          .limit = 0xffffffffU,
          .selector = 0x08,
          .type = 0xb,
          .present = 1,
          .dpl = 0,
          .db = 1,
          .s = 1,
          .l = 0,
          .g = 1,
          .avl = 0,
          .unusable = 0,
      };
      struct kvm_segment data_seg = {
          .base = 0,
          .limit = 0xffffffffU,
          .selector = 0x10,
          .type = 0x3,
          .present = 1,
          .dpl = 0,
          .db = 1,
          .s = 1,
          .l = 0,
          .g = 1,
          .avl = 0,
          .unusable = 0,
      };
      sregs.ds = data_seg;
      sregs.es = data_seg;
      sregs.fs = data_seg;
      sregs.gs = data_seg;
      sregs.ss = data_seg;
      if (ioctl(vcpu_fd, KVM_SET_SREGS, &sregs) < 0) {
        perror("KVM_SET_SREGS");
        return 1;
      }

      struct kvm_regs regs;
      if (ioctl(vcpu_fd, KVM_GET_REGS, &regs) < 0) {
        perror("KVM_GET_REGS");
        return 1;
      }
      memset(&regs, 0, sizeof(regs));
      regs.rip = entry;
      regs.rax = MULTIBOOT_BOOTLOADER_MAGIC;
      regs.rbx = MULTIBOOT_INFO_ADDR;
      regs.rflags = 0x2ULL;
      if (ioctl(vcpu_fd, KVM_SET_REGS, &regs) < 0) {
        perror("KVM_SET_REGS");
        return 1;
      }
    } else {
      struct kvm_mp_state mp = {
          .mp_state = KVM_MP_STATE_UNINITIALIZED,
      };
      if (ioctl(vcpu_fd, KVM_SET_MP_STATE, &mp) < 0) {
        perror("KVM_SET_MP_STATE");
        return 1;
      }
    }
  }

  const char *detected_isa = "unknown";
#ifdef __linux__
  detected_isa = detect_cpuid_isa_name(supported_cpuid);
#endif
  free(vcpu_cpuid);
  free(supported_cpuid);

  signal(SIGPIPE, SIG_IGN);
  g_sampler_ipc_sock = sampler_ipc_sock;
  if (g_sampler_ipc_sock != NULL) {
    g_sampler_ipc_fd =
        connect_sampler_ipc(g_sampler_ipc_sock, 5, !g_persistent);
  }
  __atomic_store_n(
      (uint32_t *)(void *)(low_ram + SAMPLER_SYNC_BASE + SAMPLER_DIRECT_IPC_OFF),
      g_sampler_ipc_fd >= 0 ? 1u : 0u, __ATOMIC_RELEASE);
  reset_sampler_stats(monotonic_ns());

  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = sigusr1_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  if (sigaction(SIGUSR1, &sa, NULL) < 0) {
    perror("sigaction");
    return 1;
  }

  sigset_t usr1_set;
  sigemptyset(&usr1_set);
  sigaddset(&usr1_set, SIGUSR1);
  if (pthread_sigmask(SIG_BLOCK, &usr1_set, NULL) != 0) {
    perror("pthread_sigmask");
    return 1;
  }

  g_vcpus[0].thread = pthread_self();
#ifdef __linux__
  if (g_avail_cpus >= (size_t)vcpus) {
    cpu_set_t set0;
    CPU_ZERO(&set0);
    CPU_SET(g_cpu_ids[0], &set0);
    (void)pthread_setaffinity_np(g_vcpus[0].thread, sizeof(set0), &set0);
  }
#endif
  if (snap_v2_warm_ready && vcpus > 1) {
    g_idle_active = 1;
  }
  int started_aps = 0;
  for (int i = 1; i < vcpus; i++) {
    pthread_attr_t attr;
    int attr_ready = (pthread_attr_init(&attr) == 0);
#ifdef __linux__
    if (attr_ready && g_avail_cpus >= (size_t)vcpus) {
      cpu_set_t seti;
      CPU_ZERO(&seti);
      CPU_SET(g_cpu_ids[i], &seti);
      (void)pthread_attr_setaffinity_np(&attr, sizeof(seti), &seti);
    }
#endif
    int rc = pthread_create(&g_vcpus[i].thread, attr_ready ? &attr : NULL,
                            vcpu_loop, &g_vcpus[i]);
    if (attr_ready) {
      (void)pthread_attr_destroy(&attr);
    }
    if (rc != 0) {
      errno = rc;
      perror("pthread_create");
      atomic_store_explicit(&g_stop_flag, 1, memory_order_release);
      pthread_mutex_lock(&g_idle_lock);
      g_idle_active = 0;
      pthread_cond_broadcast(&g_idle_cond);
      pthread_cond_broadcast(&g_idle_parked_cond);
      pthread_mutex_unlock(&g_idle_lock);
      for (int j = 1; j <= started_aps; j++) {
        __atomic_store_n(&g_vcpus[j].run->immediate_exit, 1, __ATOMIC_RELEASE);
        pthread_kill(g_vcpus[j].thread, SIGUSR1);
      }
      for (int j = 1; j <= started_aps; j++) {
        pthread_join(g_vcpus[j].thread, NULL);
      }
      return 1;
    }
#ifdef __linux__
    if (!attr_ready && g_avail_cpus >= (size_t)vcpus) {
      cpu_set_t seti;
      CPU_ZERO(&seti);
      CPU_SET(g_cpu_ids[i], &seti);
      (void)pthread_setaffinity_np(g_vcpus[i].thread, sizeof(seti), &seti);
    }
#endif
    started_aps++;
  }

  if (g_persistent && snapshot_save_path != NULL) {
    // Hold "guest-ready\n" until save_ram_snapshot_v2 completes on outl(0, 0xf5)
    // so the snapshot file is atomically on disk when the host sees guest-ready
    // and the first request never stalls waiting for snapshot writeback.
    pthread_mutex_lock(&g_stdout_lock);
    g_defer_guest_ready = 1;
    g_guest_ready_deferred = 0;
    pthread_mutex_unlock(&g_stdout_lock);
  }

  memset(&g_cow_prefault, 0, sizeof(g_cow_prefault));
  if (g_persistent && snap_v2_warm_ready) {
#ifdef __linux__
    const char *disable_pf = getenv("AIAH_KVM_DISABLE_COW_PREFAULT");
    if (disable_pf == NULL || strcmp(disable_pf, "1") != 0) {
      g_cow_prefault.enabled = 1;
      int has_kvm_pf =
          (ioctl(vm_fd, KVM_CHECK_EXTENSION, KVM_CAP_PRE_FAULT_MEMORY) > 0) ? 1
                                                                            : 0;
      atomic_init(&g_cow_prefault.use_kvm_prefault, has_kvm_pf);
      int pf_workers = vcpus;
      if (pf_workers < 1)
        pf_workers = 1;
      if (pf_workers > MAX_VCPUS)
        pf_workers = MAX_VCPUS;
      if (g_avail_cpus > 0u && (size_t)pf_workers > g_avail_cpus)
        pf_workers = (int)g_avail_cpus;
      g_cow_prefault.num_workers = pf_workers;
      for (int i = 0; i < pf_workers; i++) {
        g_cow_prefault.workers[i].worker_id = i;
        g_cow_prefault.workers[i].vcpu_fd = g_vcpus[i].vcpu_fd;
        g_cow_prefault.workers[i].started = 0;
      }
      g_cow_prefault.model_gpa = model_base;
      g_cow_prefault.model_hva = (uint8_t *)model_ptr;
      g_cow_prefault.model_bytes = mapped_bytes;
      if (use_draft) {
        g_cow_prefault.draft_gpa = draft_base;
        g_cow_prefault.draft_hva = (uint8_t *)draft_ptr;
        g_cow_prefault.draft_bytes = draft_map_bytes;
      }
      atomic_init(&g_cow_prefault.stop, 0);
      atomic_init(&g_cow_prefault.model_next_off, 0ULL);
      atomic_init(&g_cow_prefault.draft_next_off, 0ULL);
    }
#endif
    // Saved BSP RIP points at outl(0u, 0xf5) (Linux KVM advances RIP in
    // complete_fast_pio_out on the next KVM_RUN), so vcpu_loop will immediately
    // re-execute outl(0u, 0xf5), flush this banner, and block once in
    // persistent_wait_for_go(). Emit SMP/ISA lines (and the MTP draft ready
    // line when the snapshot includes an active MTP draft cache) before
    // "guest-ready\n" so persistent hosts resuming via --snapshot-cow observe
    // the exact same ISA (for X-Aiah-Proof and /metrics/roofline), vCPU count,
    // and MTP capability (for batched OP_DRAFT_MTP_BATCH) as cold boots.
    int snap_mtp_ready = snapshot_v2_should_emit_mtp_ready(
        &snap_v2_hdr, use_draft, draft_ptr, draft_bytes, draft_cache_bytes);
    const char *draft_line =
        snap_mtp_ready ? "Draft model ready (Qwen3.5-4B-MTP)\n" : "";
    char ready_banner[256];
    int banner_len =
        vcpus > 1
            ? snprintf(ready_banner, sizeof(ready_banner),
                       "SMP workers ready: %d\nISA: %s\n%sguest-ready\n",
                       vcpus, detected_isa, draft_line)
            : snprintf(ready_banner, sizeof(ready_banner),
                       "SMP unavailable; using one CPU\nISA: %s\n%sguest-ready\n",
                       detected_isa, draft_line);
    if (banner_len > 0 && (size_t)banner_len < sizeof(ready_banner)) {
      append_stdout_bytes((const uint8_t *)ready_banner, (size_t)banner_len);
    } else {
      static const uint8_t ready_msg[] = "guest-ready\n";
      append_stdout_bytes(ready_msg, sizeof(ready_msg) - 1U);
    }
  }
  (void)vcpu_loop(&g_vcpus[0]);
  stop_cow_prefault();

  for (int i = 1; i < vcpus; i++) {
    pthread_join(g_vcpus[i].thread, NULL);
  }
  __atomic_store_n(&stream_prog_stop, 1, __ATOMIC_RELEASE);
  if (stream_prog_started) {
    pthread_join(stream_prog_thread, NULL);
  }
  if (stream_prog_map != NULL && stream_prog_map != MAP_FAILED) {
    (void)munmap(stream_prog_map, 4096);
  }
  if (stream_prog_fd >= 0) {
    (void)close(stream_prog_fd);
  }
  flush_deferred_stdout_partial();
  flush_stdout();
  int status = atomic_load_explicit(&g_exit_code, memory_order_acquire);
  if (snapshot_save_path != NULL && !g_snapshot_saved_at_ready &&
      (status == 0 || status == 33)) {
    (void)save_ram_snapshot_v2(snapshot_save_path, g_vcpus, (uint32_t)vcpus, 0,
                               0, entry, mapped_bytes, low_ram, LOW_RAM_BYTES,
                               g_low_ram_anon_limit, cache_ptr, cache_ram_bytes,
                               g_cache_is_anon,
                               (const uint8_t *)draft_cache_ptr,
                               g_draft_cache_bytes, g_draft_cache_is_anon);
  }
  if (draft_cache_ptr != NULL) {
    g_draft_cache_ptr = NULL;
    g_draft_cache_bytes = 0;
    (void)munmap(draft_cache_ptr, (size_t)draft_cache_bytes);
  }
  if (draft_ptr != NULL) {
    (void)munmap(draft_ptr, (size_t)draft_map_bytes);
  }
  if (draft_fd >= 0) {
    (void)close(draft_fd);
  }
  if (g_sampler_ipc_fd >= 0) {
    (void)close(g_sampler_ipc_fd);
    g_sampler_ipc_fd = -1;
  }
  return status;
}
