# Aiah Bare-Metal Kernel Foundation

> See the full 164-step SOP, 0-ULP rules, debug guides, and dead-ends list in [`docs/metal-kernel-playbook.md`](../../../../docs/metal-kernel-playbook.md).

This folder holds Aiah's 64-bit x86-64 KVM unikernel (`aiah-metal.elf`). It splits **shared kernel code** from **model-family graphs** so we can add new models fast while keeping every built ELF tiny with **zero dead code**.

## Architecture Layout

| File                   | Role                                                                                                                                                                                                 | Compiled into ELF                                  |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| [`config.h`](config.h) | Build-time `AIAH_MODEL_FAMILY` picker and feature flags (`AIAH_ENABLE_*`).                                                                                                                           | Always                                             |
| [`core.h`](core.h)     | Serial I/O, CPUID + AVX2/FMA/F16C/AVX-512 VNNI setup, fp16 table, math (`exp`, `log`, `sigmoid`, `silu`, `softplus`, `sincos`, `pow`), RMS/L2 norm, GGUF v3 parser, `Tensor`/`Tensor3D`, 4-vCPU SMP. | Shared helpers only (`--gc-sections` drops unused) |
| [`quant.h`](quant.h)   | Feature-gated quantized dots and SMP matvecs (`Q6_K` scalar/AVX2/AVX-512 VNNI `vpdpbusd`, `Q8_0`, `Q4_0`).                                                                                           | Enabled quant types only                           |
| [`moe.h`](moe.h)       | Feature-gated 0-ULP MoE routing (`softmax` / `sigmoid + router_bias`), L1d-friendly CSR token grouping, and rank-ordered reduction.                                                                  | Only when `AIAH_ENABLE_MOE=1`                      |
| [`main.c`](main.c)     | Multiboot entry (`aiah_main`), cmdline parser, SMP boot, prefix checkpoint loop, decode loop, and host sampler IPC.                                                                                  | Always                                             |
| [`qwen35.c`](qwen35.c) | **Default** (`AIAH_MODEL_FAMILY=1`): Qwen3.5-4B `Q6_K` (24 Gated DeltaNet + 8 Gated GQA, partial NeoX RoPE, SwiGLU, tied `Q6_K` LM head).                                                            | Only when `AIAH_MODEL_FAMILY=1`                    |
| [`gemma4.c`](gemma4.c) | **Optional** (`AIAH_MODEL_FAMILY=2`): Gemma 4 E2B `Q4_0` (32 sliding-window + 3 global GQA layers, GeGLU, PLE table, soft-cap).                                                                      | Only when `AIAH_MODEL_FAMILY=2`                    |

## Zero-Dead-Code Build Matrix

Pick a model family at build time with `AIAH_METAL_MODEL_FAMILY`:

```sh
# Default: Qwen3.5-4B Q6_K (~76 KiB ELF, 0 Gemma4/Q4_0/GeGLU/PLE symbols)
node scripts/boot/metal/build/release.mts /tmp/aiah-metal

# Optional: Gemma 4 E2B Q4_0 (~56 KiB ELF, 0 Qwen3.5/Q6_K/DeltaNet symbols)
AIAH_METAL_MODEL_FAMILY=gemma4 node scripts/boot/metal/build/release.mts /tmp/aiah-metal
```

`build/release.mts` builds with `-ffunction-sections -fdata-sections` and links with `-Wl,--gc-sections`. With `#if AIAH_ENABLE_*` gates in `config.h` and `quant.h`, unused models and quantizers add **0 bytes** to the ELF.

## Qwen3.5 vs. Gemma 4 Fundamentals

| Dimension                  | Qwen3.5-4B (`qwen35.c`)                                                              | Gemma 4 E2B (`gemma4.c`)                                       |
| -------------------------- | ------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| `AIAH_MODEL_FAMILY`        | `1` (`AIAH_MODEL_QWEN35`, default)                                                   | `2` (`AIAH_MODEL_GEMMA4`, optional)                            |
| Weight formats (`quant.h`) | `Q6_K`, `Q8_0`, `F32`                                                                | `Q4_0`, `Q8_0`, `BF16`, `F32`                                  |
| Layer mix                  | 32 layers: 24 Gated DeltaNet + 8 Gated GQA (`(l + 1) % 4 == 0`)                      | 35 layers: 32 sliding-window + 3 global GQA                    |
| Position encoding          | Partial NeoX RoPE (`64 / 256` dims, `theta = 10,000,000`)                            | Full RoPE (local `theta = 10,000`, global `theta = 1,000,000`) |
| Attention gating / norm    | Interleaved `[Q, gate]` projection, RMSNorm with `+1` baked in                       | Per-head Q/K RMSNorm, KV-shared layers, logit soft-cap         |
| FFN activation             | SwiGLU (`silu(gate) * up`)                                                           | GeGLU (`gelu(gate) * up`)                                      |
| Embeddings / LM head       | Tied `token_embd.weight` (`Q6_K`, `248,320` vocab)                                   | Tied `token_embd.weight` + Per-Layer Embeddings (`PLE`)        |
| State & KV checkpoint      | Fixed `50.25 MiB` DeltaNet state + 8-layer fp16 GQA KV cache                         | 3-layer global + sliding-window fp16 KV cache                  |
| Stop tokens                | `<\|endoftext\|>=248044`, `<\|im_end\|>=248046`                                      | `<eos>=1`, `<turn\|>=106`                                      |
| Thinking / Reasoning       | Optional bounded thinking (`<= 256` tokens, forced `</think>\n\n` in host tokenizer) | Direct output (`--reasoning off` by default)                   |

## 64-Bit Guest Memory Map (`layout.h`)

All model families share this 64-bit identity-mapped layout (`scripts/boot/metal/layout.h`):

- `0x00000000 .. 0x04000000` (`0 .. 64 MiB`): Low RAM — kernel `.text`/`.rodata`/`.bss`, sampler logits (`56..57 MiB`), sampler sync (`57 MiB`), and prompt tokens (`62..64 MiB`).
- `0x04000000 .. 0x80000000` (`64 MiB .. 2 GiB`): Writable cache RAM (`1,984 MiB`), with `CACHE_MARKER` at `CACHE_BASE` and `CACHE_STORAGE_BASE` for live state and checkpoints.
- `0xffe00000` -> `0xfee00000`: xAPIC MMIO window for 1–4 vCPU SMP boot.
- `0x100000000 .. 0x400000000` (`4 .. 16 GiB`): Read-only `MODEL_BASE` (`12 GiB` window) mapping dense or MoE GGUF weights above the PCI hole with no wraparound.
- `0x400000000 .. 0x440000000` (`16 .. 17 GiB`): Read-only `DRAFT_MODEL_BASE` (`1 GiB`) for optional draft weights.
- `0x440000000 .. 0x480000000` (`17 .. 18 GiB`): Writable `DRAFT_CACHE_BASE` (`1 GiB`) for draft KV cache, state, and verify slots.

## RAM-Resident MoE Foundation (`Tensor3D`, `AIAH_ENABLE_MOE`, `moe.h`)

RAM-resident MoE models use three zero-bloat building blocks:

- **Feature gate (`config.h`):** `AIAH_ENABLE_MOE` defaults to `0` on dense models (`qwen35`, `gemma4`), so `moe.h` adds **0 bytes** to dense ELFs.
- **Stacked 3D expert tensors (`core.h`):** `Tensor3D`, `tensor_row_bytes_for_type`, `tensor3d_from_gguf`, and `tensor3d_slice` map GGUF v3 `[in_dim, expert_ffn_dim, n_experts]` tensors (`blk.%u.ffn_{gate,up,down}_exps.weight`) across `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K` into regular 2D `Tensor` slices for `quant.h`.
- **0-ULP routing, CSR grouping, and reduction (`moe.h`):**
  - `moe_route_token` / `moe_route_batch`: Zero-alloc routing for `MOE_GATE_SOFTMAX` and `MOE_GATE_SIGMOID` (with optional `router_bias`, lowest-ID tie-breaking, `norm_topk_prob`, and `routed_scaling_factor`), matching `llama.cpp`.
  - `moe_group_tokens`: L1d-friendly `O(batch_n * top_k + n_experts)` CSR table (`MoeExpertGroup`) so each active expert's weights stream from DRAM once across all tokens in ascending order.
  - `moe_weighted_reduce`: Sums expert outputs in strict rank order `r = 0..top_k-1` for 0-ULP determinism across 4 vCPUs.

## Model-Family Contract (`main.c`)

Every model file included by `main.c` only needs to define these nine symbols:

```c
#define MODEL_CONTEXT 32768u           // Maximum sequence length for this model
static float vocab_logits[VOCAB_SIZE]; // Populated when compute_logits != 0

static unsigned model_vocab_size(void);
static int model_end_of_generation(unsigned token);
static void model_index(void);
static void model_init_cache(uintptr_t storage_base, size_t capacity, unsigned max_context);
static void model_fault_weights(void);
static void model_checkpoint(int restore);
static void model_forward(unsigned token, unsigned pos, int compute_logits);
```

`main.c` handles the rest: Multiboot checks, CPU setup, cmdline parsing, AP boot (`start_aps` / `stop_aps`), checkpoints every 1,024 tokens, greedy argmax or host sampling (`SAMPLER_LOGITS` + `SAMPLER_SYNC`), and serial I/O.

## Spawning a New Model Family

Follow these steps to add a new model (like `gemma5` or `qwen4`):

1. **Register it in [`config.h`](config.h):** Add `#define AIAH_MODEL_<NAME> 3` and turn on only the `AIAH_ENABLE_*` flags its GGUF uses.
2. **Add missing quant kernels in [`quant.h`](quant.h):** Wrap them in `#if AIAH_ENABLE_<QUANT>` so other builds stay untouched.
3. **Write `<family>.c`:** Start from `qwen35.c` (hybrid SSM + GQA) or `gemma4.c` (sliding-window + global GQA) and implement the 9 symbols above.
4. **Wire the build:** Include `<family>.c` in [`main.c`](main.c) and add the family key to [`scripts/boot/metal/build/release.mts`](../build/release.mts).
5. **Verify parity and binary size:**
   - Build `<family>.c` on the host and verify greedy tokens match `llama-server` 1-for-1 on direct and thinking prompts.
   - Check `aiah-metal.elf` with `llvm-nm` to confirm zero symbols from other families.
   - Run `pnpm exec vitest run test/unit/scripts/metal`.
6. **Mirror in Browser WebGPU (`src/browser/`):** Add any new WGSL shader in [`src/browser/webgpu/shaders.mts`](../../../../src/browser/webgpu/shaders.mts), defaults in [`src/browser/gguf.mts`](../../../../src/browser/gguf.mts), and dispatch in [`src/browser/webgpu/backend.mts`](../../../../src/browser/webgpu/backend.mts).

## Optimization Roadmap (Qwen3.5-4B `Q6_K`)

With bounded thinking (`<= 256` tokens) and exact token parity proven, future speedups live inside `qwen35.c` and `quant.h` without touching `main.c`:

- **Batched prefill (`prefill_batch = 32..64`):** Reuse `Q6_K`/`Q8_0` weight tiles across prompt tokens during `GUEST_PHASE_PREFILL_PREFIX` (chunked DeltaNet + batched GEMM).
- **Fused QKV + gate and SIMD DeltaNet:** Vectorize the `128x128` rank-1 state update with AVX2/AVX-512 FMA to speed up linear-attention decode.
- **Adaptive thinking budgets:** Keep `reasoning_budget <= 256` for hard code/reasoning tasks and use `reasoning_budget = 0` fast paths for simple labels or extraction.
