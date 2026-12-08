#define _GNU_SOURCE
#if !defined(__linux__) || !defined(__x86_64__)
#error "aiah-kvm.c only supports Linux x86_64"
#endif

#include <errno.h>
#include <fcntl.h>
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
#include <sys/stat.h>
#include <unistd.h>

#include "elf32-loader.h"

#define DEFAULT_TOKEN_BASE (62ULL * 1024ULL * 1024ULL)
#define LOW_RAM_BYTES (64ULL * 1024ULL * 1024ULL)
#define LOW_ANON_BYTES (56ULL * 1024ULL * 1024ULL)
#define LOW_MEM_LIMIT (2ULL << 30)
#define HIGH_MEM_BASE 0x100000000ULL
#define DEFAULT_MODEL_BASE HIGH_MEM_BASE
#define DEFAULT_DRAFT_BASE 0x200000000ULL
#define DEFAULT_DRAFT_CACHE_BASE 0x240000000ULL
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
#define STDOUT_BUF_CAP 256U

typedef struct {
  int id;
  int vcpu_fd;
  struct kvm_run *run;
  pthread_t thread;
} VcpuCtx;

static VcpuCtx g_vcpus[MAX_VCPUS];
static int g_num_vcpus = 1;
static atomic_int g_stop_flag = 0;
static atomic_int g_exit_code = 1;

static pthread_mutex_t g_stdout_lock = PTHREAD_MUTEX_INITIALIZER;
static char g_stdout_buf[STDOUT_BUF_CAP];
static size_t g_stdout_len = 0;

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

static void flush_stdout(void) {
  pthread_mutex_lock(&g_stdout_lock);
  flush_stdout_locked();
  pthread_mutex_unlock(&g_stdout_lock);
}

static void append_stdout_bytes(const uint8_t *data, size_t count) {
  pthread_mutex_lock(&g_stdout_lock);
  for (size_t i = 0; i < count; i++) {
    char c = (char)data[i];
    g_stdout_buf[g_stdout_len++] = c;
    if (c == '\n' || g_stdout_len == STDOUT_BUF_CAP) {
      flush_stdout_locked();
    }
  }
  pthread_mutex_unlock(&g_stdout_lock);
}

static pthread_mutex_t g_idle_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_idle_cond = PTHREAD_COND_INITIALIZER;
static int g_idle_active = 0;
static int g_persistent = 0;
static int g_high_ram_fd = -1;
static uint8_t *g_cache_ptr = NULL;
static uint64_t g_cache_ram_bytes = 0;
static uint8_t *g_draft_cache_ptr = NULL;
static uint64_t g_draft_cache_bytes = 0;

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

static int sync_stream_range(int fd, int is_out, uint64_t offset, uint64_t len) {
  return sync_buf_stream_range(fd, is_out, g_cache_ptr, g_cache_ram_bytes,
                               offset, len);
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

static int handle_sync_file(int is_out, char *args) {
  if (args == NULL) return -1;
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
  int fd = is_out
      ? open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600)
      : open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -1;
  int ok = 0;
  char item[128];
  while (fgets(item, sizeof(item), stdin) != NULL) {
    if (is_batch_end(item)) {
      ok = 1;
      break;
    }
    uint64_t off = 0, len = 0;
    if (sscanf(item, "%" SCNu64 " %" SCNu64, &off, &len) != 2) {
      break;
    }
    if (sync_stream_range(fd, is_out, off, len) < 0) {
      break;
    }
  }
  if (close(fd) != 0) {
    ok = 0;
  }
  if (!ok) return -1;
  if (!is_out && checkpoint > 0) {
    if (checkpoint > UINT32_MAX || g_cache_ptr == NULL || g_cache_ram_bytes < sizeof(uint32_t)) {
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
  pthread_mutex_unlock(&g_idle_lock);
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
          while (g_idle_active && !atomic_load_explicit(&g_stop_flag, memory_order_acquire)) {
            pthread_cond_wait(&g_idle_cond, &g_idle_lock);
          }
          pthread_mutex_unlock(&g_idle_lock);
        } else if (op == 3u) {
          sched_yield();
        } else {
          flush_stdout();
          char line[4096];
          int cont = 0;
          while (g_persistent && fgets(line, sizeof(line), stdin) != NULL) {
            if (strncmp(line, "go", 2) == 0) {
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
          pthread_mutex_lock(&g_idle_lock);
          g_idle_active = 0;
          pthread_cond_broadcast(&g_idle_cond);
          pthread_mutex_unlock(&g_idle_lock);
          if (!cont) {
            request_stop(ctx, 33);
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

int main(int argc, char **argv) {
  const char *kernel_path = NULL;
  const char *tokens_path = NULL;
  const char *tail_path = NULL;
  const char *sampler_file = NULL;
  const char *high_ram_file = NULL;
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

  for (int i = 1; i < argc; i++) {
    const char *arg = argv[i];
    if (strcmp(arg, "--persistent") == 0) {
      g_persistent = 1;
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
    } else if (strcmp(arg, "--high-ram-file") == 0) {
      high_ram_file = val;
    } else if (strcmp(arg, "--vcpus") == 0) {
      if (parse_int(val, &vcpus) < 0 || vcpus < 1 || vcpus > MAX_VCPUS) {
        fprintf(stderr, "aiah-kvm: --vcpus must be 1..%d\n", MAX_VCPUS);
        return 1;
      }
    } else if (strcmp(arg, "--cmdline") == 0) {
      cmdline = val;
    } else {
      fprintf(stderr, "aiah-kvm: unknown option %s\n", arg);
      return 1;
    }
  }

  if (kernel_path == NULL || (!g_persistent && tokens_path == NULL) ||
      model_fd < 0 || mapped_bytes == 0) {
    fprintf(stderr, "aiah-kvm: --kernel, --tokens (unless --persistent), --model-fd, and --mapped-bytes are required\n");
    return 1;
  }
  if (model_base < HIGH_MEM_BASE || (model_base & 0xfffULL) != 0 ||
      (mapped_bytes & 0xfffULL) != 0 || token_base >= LOW_RAM_BYTES ||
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

  int cpu_ids[MAX_VCPUS];
  int avail_cpus = 0;
  {
    cpu_set_t base_set;
    CPU_ZERO(&base_set);
    if (sched_getaffinity(0, sizeof(base_set), &base_set) == 0) {
      for (int c = 0; c < CPU_SETSIZE && avail_cpus < MAX_VCPUS; c++) {
        if (CPU_ISSET(c, &base_set)) {
          cpu_ids[avail_cpus++] = c;
        }
      }
    }
  }

  int vm_fd = ioctl(kvm_fd, KVM_CREATE_VM, 0UL);
  if (vm_fd < 0) {
    perror("KVM_CREATE_VM");
    return 1;
  }

#if defined(KVM_CAP_X86_DISABLE_EXITS) && defined(KVM_X86_DISABLE_EXITS_PAUSE)
  if (vcpus > 1 && avail_cpus >= vcpus) {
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

  // Always back guest low RAM [0..shared_base) with anonymous 2 MiB THP so the
  // kernel ELF, 25 MiB BSS scratch, and stacks never suffer 4 KiB ext4 EPT
  // walks or dirty page writeback; only overmap [shared_base..64 MiB) from
  // --sampler-file for host/guest logits, sync, and token-CSV rendezvous.
  uint8_t *low_ram = mmap_aligned_2m((size_t)LOW_RAM_BYTES, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (low_ram == MAP_FAILED) {
    perror("mmap low_ram");
    return 1;
  }
#ifdef MADV_HUGEPAGE
  (void)madvise(low_ram, (size_t)LOW_RAM_BYTES, MADV_HUGEPAGE);
#endif
  if (sampler_file != NULL) {
    int sfd = open(sampler_file, O_RDWR | O_CLOEXEC);
    if (sfd < 0) {
      perror("open --sampler-file");
      return 1;
    }
    struct stat st;
    if (fstat(sfd, &st) < 0 || st.st_size < 0 || (uint64_t)st.st_size < LOW_RAM_BYTES) {
      fprintf(stderr, "aiah-kvm: --sampler-file smaller than LOW_RAM_BYTES\n");
      close(sfd);
      return 1;
    }
    uint64_t shared_base = LOW_ANON_BYTES;
    if (token_base < shared_base) {
      shared_base = token_base & ~((2ULL << 20) - 1ULL);
    }
    size_t shared_len = (size_t)(LOW_RAM_BYTES - shared_base);
    void *shared = mmap(low_ram + shared_base, shared_len, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED, sfd, (off_t)shared_base);
    close(sfd);
    if (shared == MAP_FAILED) {
      perror("mmap --sampler-file");
      return 1;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(shared, shared_len, MADV_HUGEPAGE);
#endif
  }
  if (set_memory_region(vm_fd, 0, 0, LOW_RAM_BYTES, low_ram, 0) < 0)
    return 1;

  uint8_t *cache_ptr = NULL;
  if (high_ram_file != NULL) {
    int hfd = open(high_ram_file, O_RDWR | O_CLOEXEC);
    if (hfd < 0) {
      perror("open --high-ram-file");
      return 1;
    }
    struct stat st;
    if (fstat(hfd, &st) < 0 || st.st_size < 0 ||
        (uint64_t)st.st_size < cache_ram_bytes) {
      fprintf(stderr, "aiah-kvm: --high-ram-file smaller than cache RAM\n");
      close(hfd);
      return 1;
    }
    if (g_persistent) {
      g_high_ram_fd = hfd;
      cache_ptr = mmap_aligned_2m((size_t)cache_ram_bytes, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    } else {
      cache_ptr = mmap_aligned_2m((size_t)cache_ram_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, hfd, 0);
      close(hfd);
    }
  } else {
    cache_ptr = mmap_aligned_2m((size_t)cache_ram_bytes, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  }
  if (cache_ptr == MAP_FAILED) {
    perror("mmap cache RAM");
    return 1;
  }
#ifdef MADV_HUGEPAGE
  (void)madvise(cache_ptr, (size_t)cache_ram_bytes, MADV_HUGEPAGE);
#endif
  g_cache_ptr = cache_ptr;
  g_cache_ram_bytes = cache_ram_bytes;
  if (set_memory_region(vm_fd, 1, LOW_RAM_BYTES, cache_ram_bytes, cache_ptr, 0) < 0)
    return 1;

  struct stat model_st;
  if (fstat(model_fd, &model_st) < 0 || model_st.st_size < 0 ||
      (uint64_t)model_st.st_size < mapped_bytes) {
    fprintf(stderr, "aiah-kvm: model fd smaller than --mapped-bytes\n");
    return 1;
  }
  void *model_ptr = mmap_aligned_2m((size_t)mapped_bytes, PROT_READ, MAP_SHARED, model_fd, 0);
  if (model_ptr == MAP_FAILED) {
    perror("mmap model");
    return 1;
  }
#ifdef MADV_HUGEPAGE
  (void)madvise(model_ptr, (size_t)mapped_bytes, MADV_HUGEPAGE);
#endif
#ifdef MADV_POPULATE_READ
  (void)madvise(model_ptr, (size_t)mapped_bytes, MADV_POPULATE_READ);
#endif
  if (set_memory_region(vm_fd, 2, model_base, mapped_bytes, model_ptr, KVM_MEM_READONLY) < 0)
    return 1;

  uint8_t *tail_ptr = NULL;
  if (tail_ram_bytes > 0) {
    tail_ptr = mmap_aligned_2m((size_t)tail_ram_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (tail_ptr == MAP_FAILED) {
      perror("mmap tail RAM");
      return 1;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(tail_ptr, (size_t)tail_ram_bytes, MADV_HUGEPAGE);
#endif
    if (set_memory_region(vm_fd, 3, model_base + mapped_bytes, tail_ram_bytes, tail_ptr, 0) < 0)
      return 1;
  }

  void *draft_ptr = NULL;
  void *draft_cache_ptr = NULL;
  if (use_draft) {
    struct stat draft_st;
    if (fstat(draft_fd, &draft_st) < 0 || draft_st.st_size < 0 ||
        (uint64_t)draft_st.st_size < draft_bytes) {
      fprintf(stderr, "aiah-kvm: draft fd smaller than --draft-bytes\n");
      return 1;
    }
    draft_ptr = mmap_aligned_2m((size_t)draft_map_bytes, PROT_READ, MAP_SHARED, draft_fd, 0);
    if (draft_ptr == MAP_FAILED) {
      perror("mmap draft model");
      return 1;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(draft_ptr, (size_t)draft_map_bytes, MADV_HUGEPAGE);
#endif
    if (set_memory_region(vm_fd, 4, draft_base, draft_map_bytes, draft_ptr, KVM_MEM_READONLY) < 0)
      return 1;

    draft_cache_ptr = mmap_aligned_2m((size_t)draft_cache_bytes, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (draft_cache_ptr == MAP_FAILED) {
      perror("mmap draft cache RAM");
      return 1;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(draft_cache_ptr, (size_t)draft_cache_bytes, MADV_HUGEPAGE);
#endif
    if (set_memory_region(vm_fd, 5, draft_cache_base, draft_cache_bytes, draft_cache_ptr, 0) < 0)
      return 1;
    g_draft_cache_ptr = (uint8_t *)draft_cache_ptr;
    g_draft_cache_bytes = draft_cache_bytes;
  }

  uint64_t entry = 0;
  if (load_elf32(kernel_path, low_ram, LOW_RAM_BYTES, &entry) < 0)
    return 1;
  if (tokens_path != NULL &&
      load_blob(tokens_path, low_ram + token_base, LOW_RAM_BYTES - token_base, 1) < 0)
    return 1;
  if (tail_path != NULL && (tail_ptr == NULL || load_blob(tail_path, tail_ptr, tail_ram_bytes, 0) < 0))
    return 1;

  memset(low_ram + MULTIBOOT_INFO_ADDR, 0, 128);
  memcpy(low_ram + MULTIBOOT_CMDLINE_ADDR, cmdline, cmdline_len);
  uint32_t *mb = (uint32_t *)(void *)(low_ram + MULTIBOOT_INFO_ADDR);
  mb[0] = MULTIBOOT_INFO_CMDLINE;
  mb[4] = (uint32_t)MULTIBOOT_CMDLINE_ADDR;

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

    if (i == 0) {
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

  free(vcpu_cpuid);
  free(supported_cpuid);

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
  if (avail_cpus >= vcpus) {
    cpu_set_t set0;
    CPU_ZERO(&set0);
    CPU_SET(cpu_ids[0], &set0);
    (void)pthread_setaffinity_np(g_vcpus[0].thread, sizeof(set0), &set0);
  }
  int started_aps = 0;
  for (int i = 1; i < vcpus; i++) {
    int rc = pthread_create(&g_vcpus[i].thread, NULL, vcpu_loop, &g_vcpus[i]);
    if (rc != 0) {
      errno = rc;
      perror("pthread_create");
      atomic_store_explicit(&g_stop_flag, 1, memory_order_release);
      for (int j = 1; j <= started_aps; j++) {
        __atomic_store_n(&g_vcpus[j].run->immediate_exit, 1, __ATOMIC_RELEASE);
        pthread_kill(g_vcpus[j].thread, SIGUSR1);
      }
      for (int j = 1; j <= started_aps; j++) {
        pthread_join(g_vcpus[j].thread, NULL);
      }
      return 1;
    }
    if (avail_cpus >= vcpus) {
      cpu_set_t seti;
      CPU_ZERO(&seti);
      CPU_SET(cpu_ids[i], &seti);
      (void)pthread_setaffinity_np(g_vcpus[i].thread, sizeof(seti), &seti);
    }
    started_aps++;
  }

  (void)vcpu_loop(&g_vcpus[0]);

  for (int i = 1; i < vcpus; i++) {
    pthread_join(g_vcpus[i].thread, NULL);
  }
  flush_stdout();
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
  return atomic_load_explicit(&g_exit_code, memory_order_acquire);
}
