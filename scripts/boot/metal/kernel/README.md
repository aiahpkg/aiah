# Aiah Bare-Metal Kernel Foundation

> See the end-to-end 162-step SOP, 0-ULP laws, triage runbooks, and dead-ends graveyard in [`docs/metal-kernel-playbook.md`](../../../../docs/metal-kernel-playbook.md).

This directory implements Aiah's modular 64-bit x86-64 KVM unikernel (`aiah-metal.elf`).
It separates **shared kernel fundamentals** from **model-family execution graphs** so new
architectures (Qwen, Gemma, or future families) can be added quickly while keeping every
built ELF minimal with **zero dead code**.

## Architecture Layout

| File                   | Role                                                                                                                                                                                                                                                                                                                  | Compiled into ELF                                              |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| [`config.h`](config.h) | Compile-time `AIAH_MODEL_FAMILY` selection and feature gates (`AIAH_ENABLE_*`)                                                                                                                                                                                                                                        | Always                                                         |
| [`core.h`](core.h)     | Freestanding UART/exit, CPUID + AVX2/FMA/F16C/AVX-512 VNNI enable, fp16 LUT, transcendental math (`exp`, `log`, `sigmoid`, `silu`, `softplus`, `sincos`, `pow`), RMS/L2 norm, 64-bit GGUF v3 parser, `Tensor` & stacked-expert `Tensor3D` descriptors, 4-vCPU SMP AP bootstrap & `run_parallel`, SIMD checkpoint copy | Shared primitives only (`--gc-sections` strips unused helpers) |
| [`quant.h`](quant.h)   | Feature-gated quantized dot products & SMP matvecs (`Q6_K` scalar/AVX2/AVX-512 VNNI `vpdpbusd`, `Q8_0`, `Q4_0`)                                                                                                                                                                                                       | Only enabled quantizations                                     |
| [`moe.h`](moe.h)       | Feature-gated 0-ULP RAM-resident MoE routing (`softmax` / `sigmoid + router_bias`), L1d-friendly CSR token grouping, and deterministic rank-ordered weighted reduction                                                                                                                                                | Only when `AIAH_ENABLE_MOE=1`                                  |
| [`main.c`](main.c)     | Shared Multiboot entry (`aiah_main`), cmdline parser, SMP launch, prefix checkpoint restore/save loop, decode loop, and host sampler handoff                                                                                                                                                                          | Always                                                         |
| [`qwen35.c`](qwen35.c) | **Default** (`AIAH_MODEL_FAMILY=1`): Qwen3.5-4B `Q6_K` (24 Gated DeltaNet + 8 Gated GQA, partial NeoX RoPE, SwiGLU, tied `Q6_K` LM head)                                                                                                                                                                              | Only when `AIAH_MODEL_FAMILY=1`                                |
| [`gemma4.c`](gemma4.c) | **Optional** (`AIAH_MODEL_FAMILY=2`): Gemma 4 E2B `Q4_0` (32 sliding-window + 3 global GQA layers, GeGLU, PLE table, soft-capping)                                                                                                                                                                                    | Only when `AIAH_MODEL_FAMILY=2`                                |

## Zero-Dead-Code Build Matrix

Select a model family at build time via `AIAH_METAL_MODEL_FAMILY`:

```sh
# Default: Qwen3.5-4B Q6_K (~76 KiB ELF, 0 Gemma4/Q4_0/GeGLU/PLE symbols)
node scripts/boot/metal/build/release.mts /tmp/aiah-metal

# Optional: Gemma 4 E2B Q4_0 (~56 KiB ELF, 0 Qwen3.5/Q6_K/DeltaNet symbols)
AIAH_METAL_MODEL_FAMILY=gemma4 node scripts/boot/metal/build/release.mts /tmp/aiah-metal
```

`build/release.mts` compiles with `-ffunction-sections -fdata-sections` and links with
`-Wl,--gc-sections`. Paired with the `#if AIAH_ENABLE_*` gates in `config.h` and `quant.h`,
unused model graphs, quantizers, and activation helpers emit **0 bytes** into the ELF.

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

Both families share the same 64-bit identity-mapped address space (`scripts/boot/metal/layout.h`):

- `0x00000000 .. 0x04000000` (`0 .. 64 MiB`): Low RAM — kernel `.text`/`.rodata`/`.bss`,
  sampler logits (`56..57 MiB`), sampler sync (`57 MiB`), and prompt token buffer (`62..64 MiB`).
- `0x04000000 .. 0x80000000` (`64 MiB .. 2 GiB`): Writable cache RAM (`1,984 MiB`), with
  `CACHE_MARKER` at `CACHE_BASE` and `CACHE_STORAGE_BASE` holding live state + checkpoint mirror.
- `0xffe00000` -> `0xfee00000`: xAPIC MMIO window for 1–4 vCPU SMP startup.
- `0x100000000 .. 0x400000000` (`4 .. 16 GiB`): Read-only `MODEL_BASE` (`12 GiB` RAM-resident
  model window) mapping dense or MoE GGUF weights directly above the PCI hole with zero
  wraparound aliasing.
- `0x400000000 .. 0x440000000` (`16 .. 17 GiB`): Read-only `DRAFT_MODEL_BASE` (`1 GiB`) for
  optional companion draft model weights.
- `0x440000000 .. 0x480000000` (`17 .. 18 GiB`): Writable `DRAFT_CACHE_BASE` (`1 GiB`) for
  companion draft KV cache, DeltaNet state, and verification slots.

## RAM-Resident MoE Foundation (`Tensor3D`, `AIAH_ENABLE_MOE`, `moe.h`)

Future RAM-resident Mixture-of-Experts model families build on three zero-bloat primitives:

- **Feature gate (`config.h`):** `AIAH_ENABLE_MOE` defaults to `0` for dense families (`qwen35`,
  `gemma4`), ensuring `moe.h` compiles out cleanly with **0 bytes** emitted into dense ELFs via
  `--gc-sections`.
- **Stacked 3D expert tensors (`core.h`):** `Tensor3D`, `tensor_row_bytes_for_type`,
  `tensor3d_from_gguf`, and `tensor3d_slice` map GGUF v3 stacked expert tensors
  `[in_dim, expert_ffn_dim, n_experts]` (`blk.%u.ffn_{gate,up,down}_exps.weight`) across
  `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K` into standard 2D `Tensor` slices for
  existing `quant.h` kernels.
- **0-ULP routing, CSR grouping, and reduction (`moe.h`):**
  - `moe_route_token` / `moe_route_batch`: zero-allocation routing for both `MOE_GATE_SOFTMAX`
    and `MOE_GATE_SIGMOID` (with optional `router_bias` selection and unbiased probability gather
    matching `llama.cpp`), strict lowest-expert-ID tie-breaking, optional `norm_topk_prob`, and
    optional `routed_scaling_factor`.
  - `moe_group_tokens`: L1d-friendly O(`batch_n * top_k + n_experts`) CSR grouping table
    (`MoeExpertGroup`) so each active expert's `gate`/`up`/`down` weights stream from DRAM once
    across all routed tokens in strictly ascending token order.
  - `moe_weighted_reduce`: accumulates expert outputs in strict ascending rank order
    `r = 0..top_k-1`, guaranteeing 0-ULP bit-exactness independent of 4-vCPU expert execution
    order.

## Model-Family Contract (`main.c`)

Any model file included by `main.c` only needs to define these nine symbols:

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

`main.c` owns everything else: Multiboot verification, CPU feature checks, cmdline parsing,
AP bring-up (`start_aps` / `stop_aps`), checkpoint stride management (every 1,024 tokens),
greedy argmax or host-driven sampling (`SAMPLER_LOGITS` + `SAMPLER_SYNC`), and serial I/O.

## Spawning a New Model Family

Follow these steps to add a new architecture (for example, `gemma5` or `qwen4`):

1. **Register the family in [`config.h`](config.h):**
   Add `#define AIAH_MODEL_<NAME> 3` and set only the `AIAH_ENABLE_*` flags its GGUF tensors
   actually use.
2. **Add any missing quantizer in [`quant.h`](quant.h):**
   Guard new quant kernels behind `#if AIAH_ENABLE_<QUANT>` so existing builds stay unaffected.
3. **Implement `<family>.c`:**
   Use `qwen35.c` (hybrid SSM + GQA) or `gemma4.c` (sliding-window + global GQA) as a template
   and implement the 9 contract symbols above.
4. **Wire compilation:**
   Include `<family>.c` in [`main.c`](main.c) and add the family key to
   [`scripts/boot/metal/build/release.mts`](../build/release.mts).
5. **Verify token-for-token parity & binary hygiene:**
   - Compile `<family>.c` natively against a host harness and verify greedy tokens match
     `llama-server` 1-for-1 across both direct and thinking prompts.
   - Inspect `llvm-nm` on the resulting `aiah-metal.elf` to verify zero dead symbols from
     other families.
   - Run `pnpm exec vitest run test/unit/scripts/metal`.
6. **Mirror in Browser WebGPU (`src/browser/`):**
   Add any new WGSL shader builder to [`src/browser/webgpu/shaders.mts`](../../../../src/browser/webgpu/shaders.mts),
   defaults to [`src/browser/gguf.mts`](../../../../src/browser/gguf.mts), and architecture dispatch
   in [`src/browser/webgpu/backend.mts`](../../../../src/browser/webgpu/backend.mts).

## Optimization Roadmap (Qwen3.5-4B `Q6_K`)

With bounded thinking (`<= 256` tokens) and token-for-token parity verified, future iterations
can optimize directly inside `qwen35.c` and `quant.h` without touching `main.c`:

- **Batched prefill (`prefill_batch = 32..64`):** Reuse `Q6_K`/`Q8_0` weight tiles across prompt
  tokens during `GUEST_PHASE_PREFILL_PREFIX` (chunk-wise parallel DeltaNet + batched GEMM).
- **Fused QKV + gate projections & SIMD DeltaNet recurrence:** Vectorize the `128x128` state
  rank-1 update with AVX2/AVX-512 FMA to cut linear-attention decode latency.
- **Adaptive reasoning budgets:** Keep optional bounded thinking (`reasoning_budget <= 256`) for
  multi-step reasoning/code tasks while allowing `reasoning_budget = 0` fast-paths for simple
  classification or extraction prompts.
