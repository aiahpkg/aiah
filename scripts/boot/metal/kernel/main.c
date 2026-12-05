// Shared bare-metal guest runtime for Aiah.
// Selects exactly one model family at compile time (AIAH_MODEL_FAMILY) so the
// compiled ELF contains zero dead code from unused architectures or quants.
#include "config.h"
#include "core.h"
#include "quant.h"

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
#include "qwen35.c"
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4
#include "gemma4.c"
#else
#error "Unsupported AIAH_MODEL_FAMILY"
#endif

#define SAMPLER_LOGITS ((float *)(uintptr_t)SAMPLER_LOGITS_BASE)
#define SAMPLER_SYNC ((volatile uint32_t *)(uintptr_t)SAMPLER_SYNC_BASE)
#define SAMPLER_ARGMAX_ID ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 4u))
#define SAMPLER_ARGMAX_MAGIC ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 8u))
#define SAMPLER_ARGMAX_SENTINEL 0x4152474du
#define PERSISTENT_REQ ((volatile PersistentRequest *)(uintptr_t)(SAMPLER_SYNC_BASE + 64u))

typedef struct {
  uint32_t count;
  uint32_t ignore_eos;
  uint32_t sampler_enabled;
  uint32_t reuse_checkpoint;
  uint32_t save_checkpoint;
  uint32_t stop_early;
} PersistentRequest;

static unsigned active_context;
static unsigned sampler_enabled;
static unsigned reuse_checkpoint, save_checkpoint;
static unsigned persistent_mode;

static unsigned select_token(unsigned ignore_eos, unsigned use_sampler) {
  unsigned n_vocab = model_vocab_size();
  unsigned best = 0;
  int has_nan = 0;
  if (model_argmax_valid) {
    // LM head wrote logits directly into SAMPLER_LOGITS (when use_sampler)
    // and computed argmax + NaN detection in parallel across all vCPUs.
    best = model_argmax_id;
    has_nan = model_argmax_has_nan;
  } else {
    float best_v = -1e30f;
    for (unsigned i = 0; i < n_vocab; i++) {
      float v = vocab_logits[i];
      if (use_sampler)
        SAMPLER_LOGITS[i] = v;
      if (v != v) {
        has_nan = 1;
        continue;
      }
      if (ignore_eos && model_end_of_generation(i))
        continue;
      if (v > best_v) {
        best_v = v;
        best = i;
      }
    }
  }
  if (!use_sampler)
    return best;
  *SAMPLER_ARGMAX_ID = best;
  *SAMPLER_ARGMAX_MAGIC =
      (!has_nan && !ignore_eos) ? SAMPLER_ARGMAX_SENTINEL : 0u;
  *SAMPLER_SYNC = 0xffffffffu;
  __asm__ volatile("mfence" ::: "memory");
  print("sample\n");
  unsigned id;
  do {
    id = *SAMPLER_SYNC;
    __asm__ volatile("pause" ::: "memory");
  } while (id == 0xffffffffu);
  if (id >= n_vocab || (ignore_eos && model_end_of_generation(id))) {
    print(id >= n_vocab ? "guest invalid sampler token id\n"
                        : "guest sampler returned forbidden end token\n");
    fail();
  }
  return id;
}

static unsigned decimal(const char **str) {
  const char *s = *str;
  unsigned n = 0;
  unsigned limit = model_vocab_size();
  if (*s < '0' || *s > '9')
    fail();
  while (*s >= '0' && *s <= '9') {
    if (n > limit)
      fail();
    n = n * 10u + (unsigned)(*s++ - '0');
  }
  *str = s;
  return n;
}

typedef enum {
  GUEST_PHASE_BOOT = 0,
  GUEST_PHASE_PARSE_CMDLINE,
  GUEST_PHASE_INIT_CACHE_AND_SMP,
  GUEST_PHASE_WAIT_REQUEST,
  GUEST_PHASE_PREPARE_REQUEST,
  GUEST_PHASE_RESTORE_CHECKPOINT,
  GUEST_PHASE_PREFILL_PREFIX,
  GUEST_PHASE_DECODE,
  GUEST_PHASE_DONE,
} GuestPhase;

void aiah_main(unsigned magic, const unsigned *info) {
  GuestPhase phase = GUEST_PHASE_BOOT;
  const char *s = 0;
  unsigned count = 0;
  unsigned ignore_eos = 0;
  unsigned requested_vcpus = 0;
  unsigned prompt_count = 0;
  int checkpoint_saved = 0;
  unsigned pos = 0;
  const unsigned checkpoint_stride = 1024;
  unsigned next_checkpoint = 0;
  unsigned n_vocab = model_vocab_size();

  while (phase != GUEST_PHASE_DONE) {
    switch (phase) {
    case GUEST_PHASE_BOOT: {
      if (magic != 0x2badb002u || !(info[0] & 4u))
        fail();
      unsigned leaf = 1, features;
      __asm__("cpuid" : "+a"(leaf), "=c"(features) : : "ebx", "edx");
      if (!(features & (1u << 9))) {
        print("Aiah metal kernel needs SSSE3\n");
        stop(1);
      }
      s = (const char *)(uintptr_t)info[4];
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      model_index();
      use_avx2 = enable_simd();
      init_half();
      print("Aiah weights ready (" AIAH_MODEL_NAME ")\n");
      phase = GUEST_PHASE_PARSE_CMDLINE;
      break;
    }
    case GUEST_PHASE_PARSE_CMDLINE: {
      if (!s || *s++ != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      count = decimal(&s);
      if (*s++ != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      ignore_eos = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      active_context = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      sampler_enabled = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      requested_vcpus = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      reuse_checkpoint = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      save_checkpoint = decimal(&s);
      persistent_mode = 0;
      if (*s == ' ') {
        s++;
        while (*s && *s != '=')
          s++;
        if (*s++ != '=')
          fail();
        persistent_mode = decimal(&s);
      }
      if (*s || sampler_enabled > 1u || ignore_eos > 1u ||
          persistent_mode > 1u || !active_context ||
          active_context > MODEL_CONTEXT ||
          (!persistent_mode && (!count || count > MODEL_CONTEXT)))
        fail();
      phase = GUEST_PHASE_INIT_CACHE_AND_SMP;
      break;
    }
    case GUEST_PHASE_INIT_CACHE_AND_SMP: {
      size_t cap = (size_t)(CACHE_ALIAS_END - CACHE_STORAGE_BASE);
      model_init_cache((uintptr_t)CACHE_STORAGE_BASE, cap, active_context);
      start_aps(requested_vcpus);
      model_fault_weights();
      if (persistent_mode) {
        print("guest-ready\n");
        phase = GUEST_PHASE_WAIT_REQUEST;
      } else {
        phase = GUEST_PHASE_PREPARE_REQUEST;
      }
      break;
    }
    case GUEST_PHASE_WAIT_REQUEST: {
#ifndef AIAH_HOST_TEST
      if (ap_workers) {
        __asm__ volatile("outl %0,%w1" ::"a"(2u), "d"(0xf5) : "memory");
        __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_IDLE, __ATOMIC_RELEASE);
      }
      __asm__ volatile("outl %0,%w1" ::"a"(0u), "d"(0xf5) : "memory");
      if (ap_workers)
        __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_RUNNING, __ATOMIC_RELEASE);
#endif
      count = __atomic_load_n(&PERSISTENT_REQ->count, __ATOMIC_ACQUIRE);
      ignore_eos = __atomic_load_n(&PERSISTENT_REQ->ignore_eos, __ATOMIC_ACQUIRE);
      sampler_enabled =
          __atomic_load_n(&PERSISTENT_REQ->sampler_enabled, __ATOMIC_ACQUIRE);
      reuse_checkpoint =
          __atomic_load_n(&PERSISTENT_REQ->reuse_checkpoint, __ATOMIC_ACQUIRE);
      save_checkpoint =
          __atomic_load_n(&PERSISTENT_REQ->save_checkpoint, __ATOMIC_ACQUIRE);
      if (sampler_enabled > 1u || ignore_eos > 1u || !count ||
          count > active_context)
        fail();
      if (reuse_checkpoint == 0) {
        size_t cap = (size_t)(CACHE_ALIAS_END - CACHE_STORAGE_BASE);
        model_init_cache((uintptr_t)CACHE_STORAGE_BASE, cap, active_context);
      }
      phase = GUEST_PHASE_PREPARE_REQUEST;
      break;
    }
    case GUEST_PHASE_PREPARE_REQUEST: {
      s = (const char *)(uintptr_t)TOKEN_BASE;
      prompt_count = 0;
      const char *scan = s;
      for (;;) {
        unsigned token = decimal(&scan);
        if (token >= n_vocab)
          fail();
        prompt_count++;
        if (*scan != ',')
          break;
        scan++;
      }
      if (*scan || prompt_count > active_context ||
          count > active_context - prompt_count + 1u)
        fail();
      if ((reuse_checkpoint % 64u) || (save_checkpoint % 64u) ||
          reuse_checkpoint > prompt_count - 1u ||
          save_checkpoint > prompt_count - 1u ||
          reuse_checkpoint > save_checkpoint)
        fail();
      checkpoint_saved =
          reuse_checkpoint && reuse_checkpoint == save_checkpoint;
      pos = 0;
      next_checkpoint = reuse_checkpoint + checkpoint_stride;
      if (next_checkpoint > save_checkpoint)
        next_checkpoint = save_checkpoint;
      if (reuse_checkpoint > 0) {
        phase = GUEST_PHASE_RESTORE_CHECKPOINT;
      } else {
        __atomic_store_n(CACHE_MARKER, 0u, __ATOMIC_RELEASE);
        phase = GUEST_PHASE_PREFILL_PREFIX;
      }
      break;
    }
    case GUEST_PHASE_RESTORE_CHECKPOINT: {
      if (!reuse_checkpoint || reuse_checkpoint >= prompt_count ||
          (reuse_checkpoint % 64u) || !s)
        fail();
      if (__atomic_load_n(CACHE_MARKER, __ATOMIC_ACQUIRE) != reuse_checkpoint)
        fail();
      model_checkpoint(1);
      print("cache restored: ");
      number(reuse_checkpoint);
      put('\n');
      if (reuse_checkpoint == save_checkpoint) {
        print("cache saved: ");
        number(save_checkpoint);
        put('\n');
      }
      while (pos < reuse_checkpoint) {
        (void)decimal(&s);
        if (*s != ',')
          fail();
        s++;
        pos++;
      }
      phase = GUEST_PHASE_PREFILL_PREFIX;
      break;
    }
    case GUEST_PHASE_PREFILL_PREFIX: {
      while (pos + 1u < prompt_count) {
#if AIAH_ENABLE_BATCH_PREFILL
        unsigned remain = (prompt_count - 1u) - pos;
        if (!checkpoint_saved && next_checkpoint > pos) {
          unsigned to_cp = next_checkpoint - pos;
          if (to_cp < remain)
            remain = to_cp;
        }
        if (remain > AIAH_PREFILL_BATCH)
          remain = AIAH_PREFILL_BATCH;
        unsigned batch_tokens[AIAH_PREFILL_BATCH];
        for (unsigned bi = 0; bi < remain; bi++) {
          unsigned tok = decimal(&s);
          if (tok >= n_vocab || *s != ',')
            fail();
          s++;
          batch_tokens[bi] = tok;
        }
        if (remain == 1u) {
          model_forward(batch_tokens[0], pos++, 0);
        } else {
          model_forward_batch(batch_tokens, remain, pos);
          pos += remain;
        }
#else
        unsigned tok = decimal(&s);
        if (tok >= n_vocab || *s != ',')
          fail();
        s++;
        model_forward(tok, pos++, 0);
#endif
        if (pos == next_checkpoint && !checkpoint_saved) {
          __atomic_store_n(CACHE_MARKER, 0u, __ATOMIC_SEQ_CST);
          model_checkpoint(0);
          __atomic_store_n(CACHE_MARKER, pos, __ATOMIC_RELEASE);
          checkpoint_saved = pos == save_checkpoint;
          next_checkpoint = save_checkpoint - pos > checkpoint_stride
                                ? pos + checkpoint_stride
                                : save_checkpoint;
          print("cache saved: ");
          number(pos);
          put('\n');
        }
      }
      if (pos != prompt_count - 1u)
        fail();
      phase = GUEST_PHASE_DECODE;
      break;
    }
    case GUEST_PHASE_DECODE: {
      if (!s || pos != prompt_count - 1u || pos >= MODEL_CONTEXT)
        fail();
      if (save_checkpoint && !checkpoint_saved)
        fail();
      unsigned final_token = decimal(&s);
      if (final_token >= n_vocab || *s)
        fail();
      model_logits_dst = sampler_enabled ? SAMPLER_LOGITS : vocab_logits;
      model_argmax_ignore_eos = (int)ignore_eos;
      model_argmax_valid = 0;
      model_forward(final_token, pos++, 1);
      if (count > MODEL_CONTEXT - pos + 1u)
        fail();
      for (unsigned i = 0; i < count; i++) {
        unsigned id = select_token(ignore_eos, sampler_enabled);
        print("token ");
        number(id);
        put('\n');
        if (model_end_of_generation(id))
          break;
        if (persistent_mode &&
            __atomic_load_n(&PERSISTENT_REQ->stop_early, __ATOMIC_ACQUIRE))
          break;
        if (i + 1u < count) {
          model_argmax_valid = 0;
          model_forward(id, pos++, 1);
        }
      }
      if (persistent_mode) {
        print("request-done\n");
        phase = GUEST_PHASE_WAIT_REQUEST;
      } else {
        phase = GUEST_PHASE_DONE;
      }
      break;
    }
    case GUEST_PHASE_DONE:
    default:
      fail();
    }
  }
  stop_aps();
  // QEMU / aiah-kvm returns (value << 1) | 1. Reserve 33 for completed run.
  stop(16);
}
