# Bare-Metal KVM Inference Kernel Playbook (Qwen, Gemma & Future Model Families)

## Mission & North Star

**Goal:** Cut CI wait time and runner cost for real user jobs—**Pullfrog PR reviews, weekly dep updates, and Pulk repo tasks**—using **Aiah** on **free default Linux CI runners** (`ubuntu-24.04`, 4 vCPUs, no GPU, no custom runners, no paid API keys).

Every speedup in this guide serves that path:

- **Low CI cost and wait time:** Every second saved in `prepare-gemma`, prefix load, prefill, or spec decode cuts CI minutes and PR wait time.
- **Default Linux hardware only:** Everything runs out of the box on standard Linux CI runners (Intel Xeon AVX-512 VNNI and AMD EPYC AVX2) with `/dev/kvm`, zero Docker overhead, and no special setup.
- **Zero quality loss:** Every speedup stays 0-ULP bit-exact with `llama-server` so reviews, dep checks, and tool calls stay trustworthy.
- **Fast user path, strict publish safety:** Push user runtime paths (`prepare-gemma`, `guest.mts`, `serve.mts`) to the hardware floor. Keep `packages: write` locked in its own `publish` job on internal workflows.
- **Minimal Python — `.mts` first:** Write scripts, helpers, and tests in Node `.mts` (`vitest`, `tsc`, `oxlint`, `oxfmt`). Use `.py` only when talking directly to a Python runtime.

---

This is our step-by-step guide (SOP) to bring a new LLM family onto Aiah's bare-metal x86-64 KVM unikernel (`aiah-metal.elf`), prove **0-ULP bit-exact match** with `llama-server`, and tune inference and CI overhead down to the hardware floor.

It captures all lessons from **Gemma 4 E2B** (`gemma4.c`, Tier 2 SIMD `Q4_0`/`BF16` + 4-vCPU batch prefill & spec verify), **Qwen3.5-4B** (`qwen35.c`, `qwen35_draft.c`, `qwen35_mtp.c`, `quant_amx.c`, `q6k_tile4.h`, `batch_slots.h`, `diff_trie.h`), and **RAM-Resident MoE Phase 3** (`moe_model.c` + `moe.h`, `OLMoE-1B-7B` & `Qwen3/3.5-MoE` with frequency-sorted CSR batching + L2 prefetch) across **35+ rounds (Waves 1 & 2)**:

- Cut 6-call CI review time from `>3m` → `1m 30s` (R19) → `59s` (R20) → `48s` (R21B) → `45s` (R25B) → `41s` (R26C) → **`37.9s` active / `39–42s` UI** on `avx512-vnni`.
- Cut 6-call inference sum to **`26.27–26.48s`** (`48239488889`, `48243469177`, `48243883701` `us-west-2`): Call 1 `sample_ms: 12.2 ms` (`4.2×` down from `51.7 ms`), Call 2 **`4.59s` at `17.7 GB/s`**, Call 3 **`2.30s` (`prefix_wait_ms: 0`)**, Call 4 **`4.06s` (`91.7–93.8%` draft hit)**, Calls 5–6 **`923.8–925.3 ms` (`62.7–62.8 tok/s`)**.
- Cut `publish-metal` from `4m 20s + 26s` → **`1m 5s–1m 18s`**.
- Shipped Wave 1 + Wave 2 wins: **`AIAH_SNAP_V2` CoW `mmap` instant forks (`--snapshot-cow`)**, **in-flight parallel `Q6K_TILE4` repack (`--repack-tile4`, `840 B` zero bloat)**, **Intel AMX-INT8 for `Q8_0`/`Q6_K`/`Q6K_TILE4` (`quant_amx.c`, `XCR0[17:18]`, `ARCH_REQ_XCOMP_GUEST_PERM`)**, **multi-request speculative batching with Shared-Prefix Radix KV (`batch_slots.h`, `model_forward_batch_multi_req_spec`, `serve/batch-scheduler.mts`)**, **PR-diff symbol prefix trie (`diff_trie.h` + `diff-trie.mts`) + top-2 logit-margin adaptive MTP**, **MoE hot-expert sorting + L2 prefetch (`2.82×–4.57×` fewer expert reads)**, **`rdtsc` profiler + SHA-256 Proof-of-Inference (`X-Aiah-Proof`)**, and **Roofline X-Ray `$GITHUB_STEP_SUMMARY` & `/metrics/roofline`**.

---

## Cross-Family Comparison Matrix

| Dimension           | Gemma 4 E2B (`gemma4.c`, Tier 2 SIMD/batch/spec)                 | Qwen3.5-4B (`qwen35.c` + `qwen35_mtp.c`, Tier 2 R34B floor)                    | RAM-Resident MoE (`moe_model.c` + `moe.h`, Phase 3 R33)                   |
| ------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| `AIAH_MODEL_FAMILY` | `2` (`AIAH_MODEL_GEMMA4`, `10.9 MB` ELF)                         | `1` (`AIAH_MODEL_QWEN35`, default & CI-published, `30.4 MB` ELF)               | `3` (`AIAH_MODEL_MOE`, `OLMoE-1B-7B` & `Qwen3/3.5-MoE`, `30.4 MB`)        |
| Weight formats      | `Q4_0` (AVX-512 VNNI/AVX2), `Q8_0`, `BF16` (AVX-512/AVX2), `F32` | `Q6_K`, `Q6K_TILE4` (`840 B`), `Q8_0` (+AMX-INT8 `quant_amx.c`), `F32`         | `Q6_K`, `Q4_K`, `Q8_0`, `Q4_0`, `F16`, `F32` (`Tensor3D` `*_exps`)        |
| Layer mix           | 35 layers: 12 SWA + 3 global + 20 shared-KV                      | 32 layers: 24 Gated DeltaNet + 8 Gated GQA                                     | Dynamic `n_layers` MHA/GQA + sparse MoE (`<= 128` experts, `top_k<=16`)   |
| Normalization       | RMSNorm (`+1.0f` folded), per-head Q/K norm                      | RMSNorm (`+1.0f` folded), Q/K/V/O norms                                        | RMSNorm, optional full-width (OLMoE) or per-head (Qwen3-MoE) QK-norm      |
| Position encoding   | Full RoPE (precomputed `inv_freq`, local `10k`, global `1M`)     | Partial NeoX RoPE (`64/256`, `10M`)                                            | Dynamic GGUF `rope_freq_base` + `head_dim`                                |
| Attention quirks    | KV-shared layers, `O(n*12)` ring-window rollback, soft-cap `30`  | Interleaved `[Q, gate]` projection, sigmoid gate, multi-req slots `1..4`       | Standard GQA/MHA + optional QKV bias, tied/untied `output.weight`         |
| FFN / Embeddings    | GeGLU, tied `token_embd` + PLE table                             | SwiGLU, tied `token_embd` (`248,320` vocab)                                    | SwiGLU CSR expert-coalesced (`moe_group_tokens`) + optional shared expert |
| Speculative draft   | Batched prefill (`32`) + `model_forward_batch_spec` + rollback   | Grammar + n-gram + diff-anchor + **native 1-layer MTP (`98.98 MB`)**           | Expert-coalesced `model_forward_batch_spec` + `moe_adaptive_draft_limit`  |
| Persistent prefix   | 3-layer global + sliding-window KV                               | `50.25 MiB` DeltaNet + 8-layer KV + **`3.06 MiB` MTP KV+`last_h`** + snapshots | Dynamic FP16 KV cache in `CACHE_BASE`; `4..16 GiB` 12 GiB weight window   |
| Stop / Reasoning    | `<eos>=1`, `<turn\|>=106`; direct output                         | `248044`, `248046`; bounded `<think>` (`<=256`); continuous batching (`1..4`)  | Runtime `tokenizer.ggml.eos_token_id` + fallback (`50279/151645/151643`)  |

---

## New-Model Onboarding Scorecard & Scale-Boundary Audit

Check every limit below **before writing code** for a new or bigger model family.

### Hard Scale Boundaries

| Boundary                  |                                            Current Hard Limit | Files That Break If Exceeded                                                                                                            | Required Change                                                                                                                                                                                                   |
| ------------------------- | ------------------------------------------------------------: | --------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary GGUF size         |                       **`12 GiB`** (`MODEL_BASE = 4..16 GiB`) | `entry.S:18-105`, `layout.h:19-38`, `aiah-kvm.c:31-36, 703-720`, `stage.mts`, `serve/constants.mts`                                     | Already widened to `4..16 GiB` (`DRAFT_MODEL_BASE = 16 GiB`, `DRAFT_CACHE_BASE = 17 GiB`, checked on `1 GiB` & `2 MiB` pages). Fail fast via `assertModelSizeWithinWindow()` in `stage.mts` and `weights-dir.sh`. |
| Vocabulary size           |                        **`262,144`** (`1 MiB` float32 exact!) | `guest.ld:9` (`ASSERT(sampler_logits + 1048576 <= sampler_sync)`), `stage.mts`, `serve/model-profile.mts`, `aiah-kvm.c:27`, `guest.mts` | Move `SAMPLER_SYNC_BASE` past `56 MiB + ceil(vocab * 4, 1 MiB)` and widen `/^\d{1,6}$/` if `vocab >= 1,000,000`.                                                                                                  |
| Max FFN / matvec width    |                              **`12,288`** (`QUANT_MAX_WIDTH`) | `quant.h:6`, `quant.h:55` (`QUANT_Q8_0_T_MAX_WIDTH = 4096`)                                                                             | Raise `QUANT_MAX_WIDTH` / `QUANT_Q8_0_T_MAX_WIDTH` and check `.bss < 56 MiB`.                                                                                                                                     |
| Max context length        |                               **`65,535`** (`uint16_t` index) | `main.c:166, 169` (`ngram_hist_prev[MODEL_CONTEXT]`)                                                                                    | Widen `ngram_hist_prev` from `uint16_t` to `uint32_t` for `>= 64k` context.                                                                                                                                       |
| Kernel `.bss` + Low RAM   |                                 **`< 56 MiB`** (`0x03800000`) | `guest.ld:8`, `aiah-kvm.c:27`                                                                                                           | Put big caches and state tables in `CACHE_STORAGE_BASE` or `DRAFT_CACHE_BASE`, never `.bss`.                                                                                                                      |
| Tensor rank / Untied head | **1D/2D + `Tensor3D` (`AIAH_ENABLE_MOE`), tied `token_embd`** | `core.h` (`tensor3d_from_gguf`, `tensor3d_slice`), `moe.h`, `gemma4.c:172`, `qwen35.c:301`, `src/browser/gguf.mts:441`                  | Use `Tensor3D` (`[in, out, n_experts]`, up to `MOE_MAX_EXPERTS=256`) + `dot_q6_k_4rows_strided_*_bx` for MoE; add `output.weight` fallback if untied.                                                             |
| EOS / Family IDs          |          **Parameterized (`config.h` + `model-profile.mts`)** | `kernel/config.h` (`aiah_is_eos_id`, `aiah_eos_tile_mask`), `serve/model-profile.mts`, `codec/main.cpp` (`ready`/`model-info`)          | Add `AIAH_EOS_ID_*` in `config.h` and a `ModelFamilyProfile` entry; live tokenizer fills `vocab_size`, `eog_ids`, `endoftext`, and `end_think`.                                                                   |

### Complete File-Touch Checklist for a New Model Family

- [ ] **Pins & Licenses**: `scripts/smolmaxxing/model.pin`, `scripts/smolmaxxing/mtp.pin` (if native MTP), `patches/smolmaxxing/LICENSE-<family>`, `agents/metal-weights.md`
- [ ] **Kernel**: `scripts/boot/metal/kernel/config.h`, `layout.h`, `quant.h` (if new quant), `<family>.c`, `<family>_mtp.c` (if MTP), `main.c`, `entry.S` / `guest.ld` (only if a boundary grows)
- [ ] **Build & Pack**: `scripts/boot/metal/build/release.mts`, `scripts/boot/metal/build/mtp-pack.c` (if MTP)
- [ ] **Host Runtime & OCI**: `scripts/boot/metal/aiah-kvm.c`, `serve/model-profile.mts`, `stage.mts`, `guest.mts`, `publish-oci.mts`, `scripts/boot/weights-dir.sh`, `scripts/boot/metal/codec/main.cpp`
- [ ] **CI & Checks**: `scripts/boot/metal/check/index.mts`, `check/review.mts`, `check/tools.mts`, `.github/actions/prepare-gemma/prepare.sh`, `.github/workflows/gemma-boot.yml`
- [ ] **Browser WebGPU Mirror**: `src/browser/gguf.mts`, `src/browser/webgpu/shaders.mts`, `src/browser/webgpu/backend.mts`, `src/browser/webgpu/decode.mts`, `src/browser/webgpu/tokenizer.mts`

---

## Phase 0 — Non-Negotiable Engineering Laws & Regression Policy (Steps 1–10)

### Performance Regression Policy (`> 3%` Gate)

Keep a hard **`<= 3%` slowdown cap**:

- **Hard `> 3%` cap:** No change may slow same-ISA user latency (`sweep=review` wall time, 6-call sum, `prepare-gemma` time, or prefill/decode ms) by more than `3%` vs. the pinned baseline. Fix any `> 3%` slowdown before pinning unless it is a must-have bug or security fix.
- **Same-ISA comparisons only:** Compare `avx512-vnni` to `avx512-vnni` and `avx2` to `avx2`. Use `metal-generation` logs (`first_token_ms`, `total_ms`, `spec_events`, `draft_accepted / draft_drafted`) to split runner noise from kernel speed.
- **Keep clean neutral changes (`<= 3%`); revert clear slowdowns and study why:** A revert protects `main`, but still ask whether the idea hit a hard wall or just had a fixable bug or wrong knob direction. Never re-run unchanged benchmarks on a reverted state.
- **Local codegen budgets:** Before pushing, check `vec_spills == 0`, `calls == 0` in hot dot loops, `.bss < 56 MiB`, and zero cross-family symbols via `llvm-objdump` / `llvm-readelf` / `llvm-nm`.
- **Port wins to sibling paths:** When a trick wins on one ISA or projection (`AVX-512 VNNI`, `Q6_K`, `qwen35.c`), check siblings (`AVX2`, `Q8_0`, `qwen35_mtp.c`, `gemma4.c`) too.

1. **Keep target math 0-ULP bit-exact.** Build target kernels with `-ffp-contract=off -fno-math-errno -fno-trapping-math`. Even 1–3 ULP of FP32 sum-order drift (`use_avx512_dual_fma = 1`) passes a 517-token prefill test yet flips a verdict after 256 `<think>` tokens (Round 21A `00d7753`).
2. **Keep integer sums exact inside a block, and FP32 sums in exact order across blocks.** `int32` dot sums (`vpdpbusd` / `vpmaddwd`) inside a block are exact in any order. FP32 `sum += scale * (float)acc` across blocks is not, so keep the reference order.
3. **Compute the hardware floor BEFORE coding:**
   - Weight bytes per step ÷ runner RAM speed (`~22–28 GB/s` on 4-vCPU GHA).
   - Port-0 VNNI uops (`vpdpbusd` + `vpmaddwd`) ÷ clock × 4 vCPUs.
   - Download bytes ÷ runner NIC cap (`~550–620 MB/s` on Azure GHA).
     Tag each part as **On the Floor**, **Near the Floor**, or **Off the Floor**. Fix **Off/Near** items first; only change **On the Floor** parts with a new algorithm (like MTP) that lowers the floor.
4. **Never re-test reverted states.** Log why an idea failed in the [Graveyard](#graveyard-of-proven-dead-ends-steps-154174--do-not-re-try-without-new-evidence) and move on (`agents/benchmarking.md`).
5. **Emit zero dead bytes per ELF.** Guard every family and quantizer with `#if AIAH_MODEL_FAMILY == ...` and `#if AIAH_ENABLE_*`, build with `-ffunction-sections -fdata-sections -Wl,--gc-sections`, and check with `llvm-nm` ([Runbook 2](#runbook-2-disassembly-spill-bss-and-dead-symbol-hygiene)).
6. **Enforce coupled pins in code.** Check `model.pin`, `mtp.pin`, `guest.pin`, and OCI Layer 2 `mtp.bin` digests in `.mts` (`verifyWeightPinCoupling()`) so drift fails fast instead of loading stale weights.
7. **Keep user speed and publish safety separate.** Tune `prepare-gemma`, `guest.mts`, and `serve.py` for speed. Keep `packages: write` isolated in the `publish` job.
8. **Draft changes never risk target accuracy.** Drafts (`mtp.bin`, n-grams, grammar) only guess tokens; the target checks every token with 0-ULP math.
9. **Check `git status` before every commit.** Never stage stray lockfiles or unrelated files.
10. **Pin every verified milestone.** After `publish-metal` passes parity, review, and tool checks, update `scripts/boot/metal/guest.pin` and run `sweep=review` on that pin.

---

## Phase 1 — Model Selection, Pinning & Architecture Audit (Steps 11–22)

11. **Inspect the GGUF header first.** Dump metadata keys (`general.architecture`, `*.block_count`, `*.embedding_length`, `*.attention.*`, `*.rope.*`, `*.ssm.*`, `tokenizer.ggml.*`) and every tensor's name, shape, and `ggml_type` (`gguf-dump` or `src/browser/gguf.mts`).
12. **Check each tensor's quant type.** Never assume one quant type everywhere. `Qwen3.5-4B-Q6_K` uses `Q8_0` for `ssm_beta`/`ssm_alpha`/`ssm_out`, `F32` for norms/`conv1d`/`ssm_a`/`ssm_dt`, and `Q6_K` for the rest. Enable only the `AIAH_ENABLE_*` flags you need in `kernel/config.h`.
13. **Look for a native draft head (`mtp.*`, EAGLE-3, Medusa) in upstream safetensors.** A 1-layer native MTP head (`98.98 MB`) is `2–3×` faster and more accurate than a separate 0.8B draft model (`639 MB`).
14. **Pin the primary GGUF (`scripts/smolmaxxing/model.pin`):**
    ```sh
    python3 scripts/smolmaxxing/update-model.py <owner/repo> <40-hex-commit> <file.gguf> [--source local.gguf]
    ```
    Format (`model.pin`):
    - Line 1: `<owner>/<repo>`
    - Line 2: `<40-hex commit>`
    - Line 3: `<filename.gguf>`
    - Line 4: `<64-hex full-file sha256>`
    - Line 5: `<exact byte size>`
    - Line 6: `ranges 33554432 16` (`ranges <chunk_bytes> <workers>`)
    - Lines `7..N`: one `<64-hex sha256>` per 32 MiB range (`ceil(size / 33554432)` lines).
15. **Pin native MTP byte ranges in `scripts/smolmaxxing/mtp.pin` (if present).** See [Runbook 3](#runbook-3-computing-exact-safetensors-byte-ranges-for-a-new-mtppin). Format (4 lines, checked by `stage.mts:51-92`):
    - Line 1: `<owner>/<repo>`
    - Line 2: `<40-hex commit>`
    - Lines 3–4: `<shard_filename> <inclusive_start> <inclusive_end> <byte_count> <64-hex-sha256>` where `end - start + 1 === byte_count`.
      _(Update all 4 places if shard count or sizes change: `mtp.pin`, `mtp-pack.c`, `stage.mts`, and `<family>_mtp.c`.)_
16. **Understand `scripts/boot/metal/guest.pin` formats:**
    - 4-field (legacy / `--no-mtp`): `ghcr.io/<repo>@sha256:<manifest> <elf_sha> <model_sha> <tok_sha>`
    - 6-field (GHCR OCI Layer 2 MTP): `ghcr.io/<repo>@sha256:<manifest> <elf_sha> <model_sha> <tok_sha> <mtp_sha> <mtp_pin_sha>`
17. **Guard unverified digests in `stage.mts`.** `stageGuest()` must reject an unknown `modelDigest` until shapes, quants, and caches are verified.
18. **Match tokenizer, chat template, thinking, and tools against `llama-server` (`scripts/boot/metal/codec/main.cpp`):**
    - `common_chat_templates_init` parses the Jinja template identically.
    - `COMMON_REASONING_FORMAT_AUTO` and `<think>`/`</think>` tags match.
    - Both OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) tool schemas and parsers match.
19. **Check all 7 Scale Boundaries in the Scorecard above** (`<= 12 GiB` weights, `<= 262,144` vocab, `<= 12,288` FFN, `<= 65,535` context, `< 56 MiB` `.bss`, 2D vs 3D MoE tensors, tied vs untied `output.weight`).
20. **Verify RAM math for weights, KV, state, RAM cache slots, and draft.** Ensure `CACHE_GLOBAL_BYTES(context) + LOCAL_CHECKPOINT_BYTES * 2 + ram_slots <= cache_capacity(model_size)` (`layout.h`, `serve.py`).
21. **Add upstream license files.** Put `LICENSE-<family>` in `patches/smolmaxxing/` and pack it into GHCR OCI Layer 0 (`publish-oci.mts`).
22. **Update `agents/metal-weights.md` whenever pins or OCI layers change.**

---

## Phase 2 — 64-Bit Guest Memory Layout, IPC Wire Contracts & KVM VMM (Steps 23–35)

23. **Keep the 64-bit identity-mapped guest layout clear (`scripts/boot/metal/layout.h`):**
    - `0x00000000 .. 0x04000000` (`0..64 MiB`): Low RAM — kernel `.text`/`.rodata`/`.bss`, `SAMPLER_LOGITS` (`56..57 MiB`), `SAMPLER_SYNC` (`57 MiB`), prompt `TOKEN_BASE` (`62..64 MiB`).
    - `0x04000000 .. 0x80000000` (`64 MiB..2 GiB`): Writable `CACHE_BASE` (`1,984 MiB`) — `CACHE_MARKER`, live KV/state, Slot 0 mirror, 8 RAM prefix slots.
    - `0xffe00000` → `0xfee00000`: xAPIC MMIO window for 1–4 vCPU SMP.
    - `0x100000000 .. 0x200000000` (`4..8 GiB`, widened to `4..16 GiB`): Read-only `MODEL_BASE` for GGUF weights above the PCI hole.
    - `0x200000000 .. 0x240000000` (widened to `16..17 GiB`): Read-only `DRAFT_MODEL_BASE` (`mtp.bin` or `draft.gguf`).
    - `0x240000000 .. 0x280000000` (widened to `17..18 GiB`): Writable `DRAFT_CACHE_BASE` (`MtpPersistHeader` at offset `0`, FP16 hidden states, draft KV cache, draft RAM slots).
24. **Keep the exact Shared-Memory IPC & I/O Port wire layout (`main.c:22-54`, `codec/main.cpp:23-50`, `aiah-kvm.c:458-495`):**
    - `SAMPLER_LOGITS` (`0x03800000`, `56 MiB`, max `1 MiB` = `262,144` floats).
    - `SAMPLER_SYNC` (`0x03900000`, `57 MiB`, 4 KiB control page):
      - `+0`: `sampled_token` (`0xffffffffu` = guest waiting; host writes ID; guest spins 64× `pause` then yields with `outl(3, 0xf5)`)
      - `+4`: `guest_argmax` (`SAMPLER_ARGMAX_ID`)
      - `+8`: `guest_argmax_magic` (`0x4152474du` = `"ARGM"`, enables O(1) greedy fast path in `codec/main.cpp:691-702`)
      - `+12`: `spec_cap` (`1` only when pure greedy: `(temp==0 || top_k==1) && pres==0 && freq==0`)
      - `+16`: `spec_count`, `+20`: `spec_nan_mask`
      - `+64..+115` (13 × `uint32_t`): `PersistentRequest` (`count, ignore_eos, sampler_enabled, reuse_checkpoint, save_checkpoint, stop_early, reuse_slot, save_ram_slot, save_checkpoint_2, save_ram_slot_2, reasoning_budget, end_think_token, write_logits`)
      - `+128`: `spec_argmax[13]`, `+192`: `spec_draft[13]`
      - `+256`: `grammar_draft_count`, `+260`: `grammar_draft[12]`
      - `+508`: `SAMPLER_HINT_COUNT`, `+512`: `SAMPLER_HINT_TOKENS[512]`
    - `TOKEN_BASE` (`0x03e00000`, `62..64 MiB`): ASCII CSV token IDs + NUL.
    - I/O ports: `0x3f8` UART out, `0x3fd` UART LSR (`0x60`), `0xf4` guest exit (`((status & 0x7f) << 1) | 1`), `0xf5` hypercalls (`0`=wait request, `1`=AP park, `2`=idle, `3`=yield).
25. **Verify `.bss` + Low RAM ceiling on every edit.** Run `llvm-readelf -S` / `llvm-nm --size-sort` ([Runbook 2](#runbook-2-disassembly-spill-bss-and-dead-symbol-hygiene)) and assert `end_of_bss < 0x03800000`.
26. **Keep 16-byte stack alignment on every vCPU (`entry.S`, `core.h`).** Enter C from the AP trampoline with `call`, never `jmp` (`8382ee7`). Bad stack alignment `#GP`-faults aligned `vmovaps`/`vmovdqa64`.
27. **Turn on identical SIMD state (`CR0`/`CR4`/`XCR0`) on BSP and all APs.** Set `XCR0` bits `0..2` and `5..7` (opmask + ZMM0–31) on every core before parallel work.
28. **Use Transparent Huge Pages (THP) everywhere:**
    - Mount weights on `/dev/shm` tmpfs with `-o huge=always` (`scripts/boot/weights-dir.sh`).
    - Skip `posix_fallocate()` on `/dev/shm` (`download-model.py`) so range writes fault 2 MiB hugepages.
    - Call `madvise(..., MADV_HUGEPAGE)` on anonymous `MAP_PRIVATE` `high_ram` in `aiah-kvm.c`; stream checkpoints via `sync-file-in/out` instead of non-THP `MAP_SHARED` files.
29. **Pre-fault weights at 2 MiB stride, not 4 KiB.** Step by `2 * 1024 * 1024` across 4 vCPUs in `model_fault_weights()` (including `token_embd`).
30. **Do not call `MADV_POPULATE_READ` on draft/MTP weights at warm-guest boot.** Lazy tmpfs faulting on first draft call takes only `~10 ms`.
31. **Fuzz `aiah-kvm.c`'s ELF loader on every build.** Run `fuzz-kvm-elf.c` with `-O1 -fsanitize=address,undefined` (`nice -n 19`) and bounds-check all stdin sync commands (`sync-file-in/out`, `sync-in/out-batch`, `sync-draft-in/out-slices`).
32. **Use spin-then-PAUSE-yield barriers (`smp_barrier_reset`).** Stops KVM `PAUSE`-exit storms on busy 4-vCPU runners while keeping `<1 µs` wake times.
33. **Use one persistent `run_parallel_tid` entry per forward step.** Sync layers with `smp_barrier_reset()` instead of launching APs per matvec.
34. **Harden host IPC pipes.** Retry `read`/`write` on `EINTR`, guard `vm.stdin` on `EPIPE`, and flush `stdout` line-by-line under a lock.
35. **Support `stride=<N>` on guest cmdline.** Lets CI prove crash recovery at `stride=64` without waiting for `1,024` tokens.

---

## Phase 3 — Scalar Reference Graph, Capability Contract & 0-ULP Oracle Parity (Steps 36–49)

36. **Build the Tier-1 Scalar Contract (9 symbols) first to hit bit-exact parity fast:**
    - `MODEL_CONTEXT` (via `-DMODEL_CONTEXT` in `release.mts`), `vocab_logits[VOCAB]`
    - `model_vocab_size()`, `model_end_of_generation(id)`, `model_index()`, `model_init_cache(base, cap, ctx)`, `model_fault_weights()`, `model_checkpoint(restore)`, `model_forward(tok, pos, compute_logits)`
    - Shared argmax globals from `quant.h`: `model_logits_dst`, `model_argmax_valid`, `model_argmax_id`, `model_argmax_val`, `model_argmax_has_nan`, `model_argmax_ignore_eos`.
37. **Add the Tier-2 Floor Contract (+8 symbols) behind feature flags — NOT `#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35`:**
    - Gate on `AIAH_ENABLE_BATCH_PREFILL`, `AIAH_ENABLE_RAM_SLOTS`, `AIAH_ENABLE_SPEC_DECODE`, `AIAH_ENABLE_NEURAL_DRAFT`, `AIAH_ENABLE_FUSED_LAST_LOGITS` in `config.h`:
      - `model_forward_batch(tokens, n, start_pos)`
      - `model_forward_batch_last_logits(tokens, n, start_pos)`
      - `model_forward_batch_last_logits_cp(tokens, n, start_pos, ...)` (single-pass mid-batch checkpoint)
      - `model_checkpoint_slot(restore, slot, tokens)` & `model_checkpoint_slot_kv_only(slot, tokens)`
      - `model_forward_batch_spec(tokens, n, start_pos, ...)`
      - `model_spec_commit_full()` & `model_spec_rollback(accepted)`
38. **Match `ggml` activation rounding exactly (`f3d5ca8`, `quant.h:375-408, 4208-4233`):**
    - **`Q8_K`**: signed `max = x[argmax_i |x[i]|]` (first tie wins), `iscale = -127.0f / max`, `q = clamp(nearest_int_even(iscale * x[j]), -128, 127)`, `*d_dst = 1.0f / iscale`, `bsums[k] = sum_{16} q`.
    - **`Q8_0`**: FP16 round-tripped scale `d = half_value[float_half(amax / 127.0f)]`, `id = d ? 1.0f / d : 0.0f`, round-half-away-from-zero `q = clamp((int)(v >= 0 ? v + 0.5f : v - 0.5f), -127, 127)`.
39. **Match `llama.cpp` FP16 LUT and math helpers (`core.h`).** Build the 65,536-entry `half_value[]` table once at boot; check `exp`, `log`, `silu`, `gelu`, `softplus`, `sincos`, `sqrt` to `<1 ULP`.
40. **Check norm epsilon (`1e-6f`) and `+1.0f` weight offset.** See if the GGUF already added `+1.0f` (raw HF BF16 weights packed by `mtp-pack.c` must add `+1.0f` during packing).
41. **Check RoPE pairing and precompute `inv_freq`.** NeoX pairs `(i, i + rotary_dim/2)`; standard pairs `(2i, 2i+1)`. Precompute `inv_freq[]` once in `model_index()`, never inside the token loop.
42. **Compare layers on the host before KVM bring-up.** Use `-DAIAH_HOST_TEST=1` ([Runbook 1](#runbook-1-bisecting-a-1-ulp--first-diverging-token-parity-failure)) to compare Layer 0, Layer N, and top-5 logits against `llama-server`.
43. **Run the full multi-case parity suite (`scripts/boot/metal/check/index.mts`):** prefix save → warm reuse → Cases 0–2 → cold Case 3 → short edge Cases 4–6 → changed-prefix drop → cold `SIGTERM` crash recovery (`stride=64`, bit-exact resume) → warm-guest MTP/draft parity when `mtp.bin` is present.
44. **Cache the deterministic `temp=0` `llama-server` oracle (`metal-oracle-v1`).** Hash `model.pin`, `images.pin`, and `check/index.mts` into `oracle_key` so CI skips starting `llama-server` on hit (`-30s+`).
45. **Verify scalar == AVX2 == AVX-512 VNNI to 0-ULP (`98bfccd`).** Assert `memcmp(&simd, &scalar, 4) == 0` in a micro-test on random and real blocks.
46. **Gate on 256-token `<think>` reasoning + OpenAI and Anthropic tool checks (`check/review.mts --with-tools`).** Long chains expose tiny 1-ULP bugs.
47. **Never optimize before the scalar graph hits 100% parity.**
48. **Support `reuse_checkpoint > 0 && save_checkpoint == 0` everywhere (`180b8d2`).** Keep `% 16` checkpoint alignment consistent in `main.c`, `serve.py`, and `guest.mts`.
49. **Emit clean `metal-generation` telemetry (`serve.py:2757-2785`):** `input_tokens`, `reused_prefix_tokens`, `saved_prefix_tokens`, `prefill_suffix_tokens`, `first_token_ms`, `first_sample_ms`, `sample_ms`, `output_tokens`, `sample_events`, `total_ms`, `vcpus`, `isa`, `warm_guest`, `spec_events`, `spec_accepted_drafts`, `draft_events`, `draft_accepted`, `draft_drafted`, `reuse_slot`, `prefix_mismatch_at`.

---

## Phase 4 — Quantized GEMM & SIMD Kernel Engineering (Steps 50–69)

50. **Never hardcode Qwen EOS IDs (`248044u || 248046u`) in `quant.h` — use `model_end_of_generation(id)`.**
51. **Enforce `vec_spills = 0` and `calls = 0` in hot dot loops via `llvm-objdump` ([Runbook 2](#runbook-2-disassembly-spill-bss-and-dead-symbol-hygiene)).**
52. **Put `__attribute__((noinline, target(...)))` on outer row/tile kernels and `always_inline` on inner block steps.** Saves L1i cache (R10 `45ebc4a`) while cutting call and STLF overhead (R21A `f711b03`).
53. **Use quad-interleaved 5-uop `u8` VNNI for `Q6_K` (`vpdpbusd`):**
    - Shift signed `Q6_K` weights `q in [-32, 31]` by `+32` (or `Q8_K` acts by `+128`) and subtract the exact scale-weighted bias (`scm * -32`, `674e4dd`).
    - Unpack 4→2 with `vpaddb` → `4× vpdpbusd + 1× vpmaddwd` = 5 Port-0 uops per 256-elem block.
    - Check `vpshufd`/`vperm` masks (`0xb1` vs `0x4e`, `89a221f`) against scalar.
54. **Stream weights ONCE across all `batch_n = 2..13` spec-verify tokens.** Unpack 4 rows once and multiply against all `batch_n` quantized acts in 4-token groups.
55. **Give secondary quants (`Q8_0`, `Q4_0`, `BF16`, `Q4_K`) full 4-row VNNI + AVX2 kernels too.** Once `Q6_K` hits the floor, unvectorized secondary projections dominate.
56. **Pad transposed activation buffers with odd strides (`AIAH_Q8K_QS_STRIDE = 129`, `AIAH_Q8_0_T_STRIDE = 129`)** to avoid 4 KiB L1d aliasing.
57. **Keep `bi`-outer L1d-resident activation tiles with 2-row weight-shared microkernels for prefill (`b_step <= 96u`).** Never stream activations wider than L1d per row.
58. **Support both AVX-512 VNNI (Intel Xeon) and spill-free AVX2 (AMD EPYC)** on 100% of projections.
59. **Fuse memory-bound ops into neighbor matvecs and norms:**
    - `residual_add + rms_norm + prepare_q8_k` (and `prepare_q8_0` only when needed).
    - `gate_proj + up_proj + silu/gelu_mul + prepare_q8_k_block`.
    - `attention_output + prepare_q8_k_batch_block`.
    - `deltanet_step + prepare_q8_0_batch_slice`.
60. **Keep barriers at the bare minimum (`7`/layer = `226`/step across 32 layers, `~0.23 ms/step`).** Hide pointer swaps inside `smp_barrier_reset_swap_q8k_batch`.
61. **Use 2-row paired ILP for DeltaNet state updates (`deltanet_replay_head_pair_avx512`)** with prefetching to hide 4-cycle FMA latency.
62. **Use `_mm512_stream_ps` for write-only spec scratch buffers.** Drop unused slices (`q_off` in `spec_qkv_conv`) and run `_mm_sfence()` once per layer.
63. **Vectorize grouped FP16 GQA attention across tokens (`dot16_f32_f16`, `accum8_v_gated_f16`).**
64. **Track SIMD top-1 / top-2 inside LM-head workers** (`matvec_q6k_16rows_track_avx512`) instead of writing and re-reading `1 MiB` `vocab_logits[]`.
65. **Use the fastest 0-ULP `u8` VNNI kernel for BOTH `n=1` (`compute_lm == 2`) and `batch_n` LM heads.**
66. **Set `write_logits = 0` on pure-greedy unconstrained steps (`serve.py`).** Write only `SAMPLER_ARGMAX_ID` and the single winning logit (saving `~155 MB` of writes).
67. **Measure `prefetcht0`/`prefetcht1`/`prefetchnta` on real CI runners** (shared L3 acts differently than local machines).
68. **Never re-enable `-ffp-contract=fast` or `use_avx512_dual_fma = 1`.**
69. **Rebuild both `gemma4` and `qwen35` ELFs after any shared `quant.h` edit.**

---

## Phase 5 — Prefill Optimization & Multi-Slot Prefix Caching (Steps 70–81)

70. **Fuse the last prompt token into batched prefill (`model_forward_batch_last_logits`, R20 `A6`).** Saves a full `3.51 GB` weight read (`~100 ms`/call).
71. **Save mid-batch checkpoints in one weight pass (`A5` R22A).** Snapshot recurrent state right from live ZMMs at `save_cp_rel` inside `deltanet_batch_fused_worker` and delay KV slot copies until after Token 0 (`-81 ms/call` on 17/35/69-tok prompts).
72. **Match `QWEN_DN_STRIP = 128` to common suffix lengths** so a 69-token prompt never streams `48 MiB` `dn_state_live` twice.
73. **Keep 8 RAM prefix slots in `CACHE_STORAGE_BASE`** so tool turns never kick out Slot 0's long review prompt.
74. **Persist only non-duplicate prefix slots to CI cache.** Run `_is_prefix_of_persisted_slot0()` and cap `PERSISTENT_RAM_SLOT_LIMIT = 1` (+ Slot 0). Saving a prefix subset bloated cache `125 → 191 MiB` and caused a `22.2s` restore stall in R21A.
75. **Version prefix cache keys with two checks:** prefix (`metal-prefix-v4-`) + `sha256(PREFIX_CACHE_ABI)` + `modelDigest` + `context` (read from `serve.py` in `prepare.sh` and `gemma-boot.yml`).
76. **Keep spec rollback `0.000 ms` on full accept.** Leave `dn_state_live` read-only during verify and commit by pointer swap (`model_spec_commit_full()`).
77. **Delay draft/MTP RAM-slot saves until after Token 0 (`A5` R21A).**
78. **Load `.bin` prefix files straight into `aiah-kvm` memory** via `sync-file-in` / `sync-draft-in-slices`.
79. **Skip cache upload when `post_sig == pre_sig`** (`-2.4s`).
80. **Start `metal-prefix` restore first at `t = 0`** in `prepare.sh` so it overlaps the `3.53 GB` download.
81. **Test prefix save → warm hit → changed-prefix miss in CI.**

---

## Phase 6 — Lossless Speculative Decoding & Native Draft Heads (Steps 82–99)

82. **Run drafters in strict priority order (all 100% lossless via exact target verify):**
    1. **Grammar / Structural Lookahead** (`0 ms`, `100%` acc).
    2. **PR-Diff Symbol Trie (`diff_trie`)** (`< 500 ns`, Priority 1.5, gated on `valid_tk >= 2u`).
    3. **Prompt / History N-gram Lookup** (3/4/5-gram, `0 ms`, `K <= 12`).
    4. **Native Neural Draft Head (MTP / EAGLE)** (or small draft model only if no native head exists).
83. **Watch the `n == 3` `cap_weak = 3` trap in `persist_hist` (`main.c:310`).** If Priority 3 gets `<4` accepted tokens on Step 1, Step 2 hits the 3-gram cap and pays `+230 ms` for an extra verify round (seen on Calls 5–6 in R21B).
84. **Prefer native 1-layer MTP (`98.98 MB`, `~5.8 ms/draft`, `75–85%` acc, `15.05 MB` KV catch-up, `0.000 ms` rollback) over small draft models (`639 MB`, `~12–15 ms/draft`).**
85. **Capture post-norm target hidden states in FP16 (`mtp_target_h_f16`, `5 KiB/tok`, `<0.2 ms`/req).**
86. **Always persist MTP KV cache + `last_h` with target prefix cache (`metal-prefix-v4`).** For Qwen3.5-4B MTP: `4,096 B/tok` K/V + `5,120 B` `last_h` = `2.126 MiB` (`544` tok) + `0.938 MiB` (`240` tok) = **`3.064 MiB`** (`+2.45%` of `125 MiB`), saving **`~4.4–5.3s`** on `sweep=review`.
87. **Put `MtpPersistHeader` (`128 B`) at `DRAFT_CACHE_BASE + 0` (independent of `ctx`), not just in `.bss`.**
88. **Load only the target slot's 8-byte `(tokens, kv_start)` slice** so Slot 0 and RAM slot 5 never overwrite each other.
89. **Skip `mtp_kv_fill_batch()` when grammar or n-grams handled the step (`main.c:1200`).**
90. **Use a bounded draft shortlist (`15,344` base + special + prompt/output/hint tokens = `32.2 MB` vs `521.5 MB`).**
91. **Pick confidence thresholds from break-even math — never copy them between draft models:**
    $$p_{\text{be}} = \frac{c_{\text{draft}} + \Delta c_{\text{verify\_per\_tok}}}{v_{\text{accepted\_tok}}}$$
    - `0.8B` (`~28 ms / 46 ms`): $p_{\text{be}} \approx 0.61$ → `margin >= 1.1` (`sigmoid = 0.75`).
    - `4B` MTP (`~12 ms / 46 ms`): $p_{\text{be}} \approx 0.26$ → `margin >= 0.65`, `cum_conf >= 0.24`, `k_cap = 12`.
92. **Pass `k - 1` (accepted drafts only, not the bonus token) to `draft_update_adaptive_k`.**
93. **Use exact early-mismatch 4B LM-head pruning (`B3` R20)** — compute exact `draft_tok[b]` logits first, then shrink `mv_lm_active_limit` to `b + 1` on the first beating row.
94. **Probe `draft_tok[b]` + top-32 shortlist at row 0 (`0 B` extra RAM)** so tail pruning starts at row 0.
95. **Do not trust synthetic Gaussian tests for exact 0-ULP LM-head screening (`B1` R22B dead end).** Real `d = 2560` hidden states have `||r||_2 * ||x||_2 ≈ 13–20` slack, so 4-bit Q6_K-MSB regressed real spec decode by `+18.8–22.7%` (`47876751109`). Keep R20's fused 4-row `5-uop` Q6_K LM head + `B3` pruning.
96. **Keep `Q6_K` default for 4B MTP weights (do not default to `Q4_K`, `Q4_K_M`, or `Q4_K_FFN` — Round 23 + `49178618170`).** On `avx512-vnni`, `Q4_K_FFN` (`80.73 MB`, `49178618170`) raised Call 1 verify waves `63 → 66` (`+4.8%`, over the `3%` cap; `spec_accept_avg` `4.54 → 4.33`, `draft_hit_pct = 60.3%`, `mtp_draft = 2.59B` cycles). `Q4_K_M` (`78.70 MB`) added `+4` waves (`+720 ms`); `Q4_K` (`67.89 MB`) added `+7` (`+1,260 ms`). Keep `q6k` default and `q4k_ffn` / `q4km` / `q4k` opt-in.
97. **Keep `spec_prune_start = 1` on grammar-constrained steps (`main.c:1236`).**
98. **A/B test MTP hidden-state chaining (`normed_buf` vs `x_buf`) on real prompts before switching.**
99. **Pass schema and tool draft hints into `init-sampler` (`30945fb`).**

---

## Phase 7 — Host Serve, Tokenizer IPC & Eliminating Model Hardcoding (Steps 100–113)

100. **Put per-family host config in `ModelFamilyProfile`** so `serve.py`, `stage.mts`, `guest.mts`, and `publish-oci.mts` never hardcode Qwen3.5 sizes, `VOCAB = 248320`, `</think> = 248069`, XML tool tags, or `stop_ids`.
101. **Ask `TokenizerProcess` at startup for model IDs** (`vocab_size`, `llama_vocab_is_eog`, `endoftext_id`, `end_think_token_id`, thinking tags) instead of hardcoding them.
102. **Keep one warm KVM guest alive across HTTP calls (`serve.py`).**
103. **Pre-boot `TokenizerProcess` via `--range0-ready` + `--wait-for-stage-file` (`A3` R22A).** `download-model.py` touches `--range0-ready` after Range 0 (`32–64 MiB`, full header + vocab) lands at `t ≈ 0.3s`, hiding `~0.85s` of vocab load behind the rest of the download.
104. **Always pass `--pidfile` to `serve.py` and wait on the `$USER`-owned PID.** Checking `kill -0` on a `sudo` PGID leader fails with `EPERM` before prefix flushes finish.
105. **Cache `aiah-metal-codec` on its own key (`aiah-metal-tok-v1-<tok_sha>`).**
106. **Support OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` natively** (`serve.py` + `src/shim/server.mts`).
107. **Keep `prepare.sh` runtime deps tiny (`aiah-rt-v2`: `@sinclair/typebox` + `@socketsecurity/lib`)** and lazy-load heavy tools (`rolldown`, `5371345`).
108. **Use HTTP/1.1 keep-alive pooling (`download-model.py`) with `--group-ranges 2`** (`53` vs `106` Range GETs).
109. **Vectorize `mtp-pack.c` with AVX-512 / AVX2 + `mmap` (`1,359 ms → ~100 ms`).** Compile with `-fno-math-errno -fno-trapping-math` and skip `avx512dq`-only instructions so the cached binary works on every AVX-512F runner.
110. **Size `weights-dir.sh` draft tmpfs by mode:** `128 MiB` when pulling packed `mtp.bin` from GHCR Layer 2 (`256 MiB` RAM saved), vs `384 MiB` when `AIAH_METAL_BUILD_RELEASE=true` / `AIAH_METAL_STAGE_MTP_SHARDS=true` packs raw BF16 shards.
111. **Guard `serve.py` aborts with `PrefixCacheState`** so canceled calls never save partial state.
112. **Poll `/health` and `/input_tokens` with tight bounded timeouts.**
113. **Keep `test/scripts/test_metal_serve.py` and `test/scripts/test_metal_guest.py` green** on every host change.

---

## Phase 8 — Build System, Direct GHCR OCI Layer 2, Weight Coupling & CI Security (Steps 114–123)

114. **Build the kernel across 3–4 parallel `clang -O3` TUs (`release.mts` with `Promise.all`)** and use preinstalled GNU `ld`/`objcopy` (no `apt-get install lld`), cutting compile time from `10–14s` → `~3–4.5s`.
115. **Keep legacy draft engines behind `#if AIAH_ENABLE_LEGACY_DRAFT` (default `0`).**
116. **Push (`publish-oci.mts`) and pull (`guest.mts`) GHCR OCI v2 directly — no Docker daemon:**
     - **Layer 0** (`tar+gzip`, `~90 KB`): `aiah-metal.elf`, `LICENSE*` (incl. `LICENSE-qwen`), `model.sha256`, `mtp.sha256`, `mtp.pin.sha256`.
     - **Layer 1** (`tar+gzip`, `~3 MB`): `/usr/local/bin/aiah-metal-codec` (`HEAD`-deduped on push, skipped on pull on `aiah-metal-tok-v1` hit).
     - **Layer 2** (**uncompressed `application/vnd.oci.image.layer.v1.tar`**, `98.98 MB`): `mtp.bin` (`HEAD`-deduped on push = `0 ms` on kernel-only publishes, pulls from GHCR in `~0.3s`).
117. **Enforce 6-field `guest.pin` coupling (`verifyWeightPinCoupling()` in `stage.mts` + `guest.mts`).** Editing `model.pin` or `mtp.pin` without republishing and updating `guest.pin` throws `PinCouplingError` right away.
118. **Keep `publish` as its own least-privilege job (`gemma-boot.yml`).** `metal` gets `packages: read`; `publish` gets `packages: write` + `concurrency: gemma-metal-publication`. Set `compression-level: 0` on `actions/upload-artifact` for incompressible `mtp.bin`.
119. **Use `curl | tar` tarball fetch in `metal` and `review` jobs** instead of `actions/checkout` (`-1.5s`).
120. **Start `metal-prefix-v4` restore during `Compare`** so it runs while the NIC is idle (`-3.15s` free).
121. **Speed up `Compare` (`check/index.mts`) without dropping coverage:** put `prefix` (`129` tok, `save=128`) before Case 0 (`517` tok, `-1.4s`), set `AIAH_CONTEXT=2048` (`-0.4s`), and use `stride=64` (`129` tok, `interruptAt=64`) for the cold `SIGTERM` crash test (`-2.0s`).
122. **Run `tokenizer.test.mts` while `serve.py` boots, and upload independent `save.mts` caches in parallel.**
123. **Check `.gitignore` allowlists for new files.** Aiah ignores everything by default (`*` on line 2). Allow new folders/patterns explicitly or verify with `git check-ignore`.

---

## Phase 9 — Browser WebGPU Mirror & Gemma 4 Upgrade Checklist (Steps 124–133)

### Browser WebGPU Mirror (`src/browser/`)

Update all 5 browser files when adding a model family:

124. **`src/browser/gguf.mts`**: Add new `GGML_TYPE_LAYOUTS` (currently 7: `F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q6_K`), use a `Record<string, ArchDefaults>` map instead of `arch.startsWith('gemma')` (`gguf.mts:554`), and size 3D `[d0, d1, n_experts]` tensors in `planTensorBuffers()` (`gguf.mts:441`).
125. **`src/browser/webgpu/shaders.mts`**: Add WGSL compute shaders for any new quantizer (`Q4_K`, `BF16`) or layer op (MoE router/top-k, sliding-window attention, soft-cap).
126. **`src/browser/webgpu/backend.mts`**: Pick matvec shaders from `header.tensors[].ggmlType` and layer paths from `config` instead of an `isGemma` check (`backend.mts:387-409`).
127. **`src/browser/webgpu/decode.mts`**: Size KV/state buffers from `config.headDim` (not `embeddingLength / headCount`, which gives `160` instead of `256` on Qwen3.5-4B) and real full-attention layer count (`8` vs `32`), add DeltaNet/SSM buffers, and wire full layer dispatch.
128. **`src/browser/webgpu/tokenizer.mts`**: Pick chat format (`formatChatMessages()`, `354-363`) and BOS/EOS defaults (`456-469`) from GGUF metadata instead of hardcoding Qwen3.5 ChatML (`<|im_start|>`, `248044`/`248046`).

### Bringing `gemma4.c` Up to the Round-22 Floor (Reusable Template)

129. **Quantization SIMD (`quant.h`)**: Add AVX-512 VNNI + AVX2 4-row and batch kernels for `Q4_0` (`act_q4_sum8` is already built in `prepare_q8_0`) and `BF16`.
130. **Single-Epoch Persistent SMP (`gemma4.c`)**: Collapse `~352` `run_parallel_tid` launches/token into 1 worker loop with `smp_barrier_reset()`, precompute RoPE `inv_freq[]` once in `model_index()`, and parallelize norms, 8-head attention, fused GeGLU, PLE scaling, and logit soft-cap.
131. **Shared EOS & `matvec_lm_head`**: Replace hardcoded `248044u`/`248046u` in `quant.h` with `model_end_of_generation(id)`, use `matvec_lm_head` + `write_logits=0`, and fault `g_embeddings`/`g_per_projection` at `2 MiB` stride.
132. **Tier-2 Batch, RAM Slots & Spec Verify**: Implement `model_forward_batch[_last_logits_cp]`, `model_checkpoint_slot`, and `model_forward_batch_spec` behind `config.h` flags so Gemma 4 gets 0-ms grammar and n-gram spec decode automatically.
133. **Multi-TU & Host Profile**: Turn on `AIAH_MULTI_TU` for Gemma 4 in `config.h` and register its KV/sliding-window layout in `ModelFamilyProfile`.

---

## Phase 10 — Debugging, Bisect & Triage Runbooks (Steps 134–145)

### Runbook 1: Bisecting a 1-ULP / First-Diverging-Token Parity Failure

134. **Reproduce against live `llama-server`** to get `{ prompt, isa, guest, reference }`:
     ```sh
     AIAH_CONTEXT=2048 AIAH_REQUIRE_KVM=true AIAH_REQUIRE_SMP=true AIAH_METAL_VCPUS=4 \
       AIAH_METAL_KVM_BIN="$AIAH_METAL_KVM_BIN" \
       node scripts/boot/metal/check/index.mts "$GUEST_DIR" http://127.0.0.1:8402
     ```
135. **Check for accidental FMA (`-ffp-contract=off`) and `use_avx512_dual_fma == 0`:**
     ```sh
     llvm-objdump -d "$GUEST_DIR/aiah64.elf" | grep -E 'vfmadd|vfnmadd|vfmsub' | head -n 40
     ```
136. **Build a scalar `-DAIAH_HOST_TEST=1` host bisect binary** (`core.h`, `quant.h`, `qwen35.c`, `qwen35_mtp.c`):
     ```sh
     clang -O2 -ffp-contract=off -fno-math-errno -fno-trapping-math \
       -DAIAH_HOST_TEST=1 -DAIAH_MODEL_FAMILY=1 -DMODEL_CONTEXT=2048u \
       -I scripts/boot/metal/kernel /tmp/bisect_harness.c -o /tmp/bisect_harness -lm
     ```
     _(`AIAH_HOST_TEST=1` turns off SIMD for a pure scalar check. On Linux x86-64, test SIMD microkernels with `-mavx512f -mavx512bw -mavx512vl -mavx512vnni -ffp-contract=off` and assert `memcmp(&simd_val, &scalar_val, 4) == 0`.)_
137. **Bisect layer by layer:** Print L2 norm + first 4 floats (`%.9g` + hex `as_u32()`) after embed, `attn_norm`, attention/SSM, `post_attention_norm`, FFN, `output_norm`, and top-5 logits. Check in order: (1) `Q8_K`/`Q8_0` signed-max/rounding, (2) `+1.0f` RMSNorm offset, (3) RoPE pairing/`rotary_dim`, (4) FP32 sum order, (5) checkpoint offset drift.

### Runbook 2: Disassembly, Spill, `.bss`, and Dead-Symbol Hygiene

138. **Check `.bss` and Low RAM (`end_of_bss < 0x03800000` = `56 MiB`, enforced by `guest.ld:8`):**
     ```sh
     llvm-readelf -S "$GUEST_DIR/aiah64.elf"
     llvm-size "$GUEST_DIR/aiah64.elf"
     llvm-nm --size-sort --reverse-sort --print-size "$GUEST_DIR/aiah64.elf" | head -n 30
     ```
139. **Check for zero cross-family dead symbols (both must print 0 lines):**
     ```sh
     llvm-nm "$QWEN_DIR/aiah64.elf"  | grep -iE 'gemma|ple_|geglu|q4_0|bf16|swa'
     llvm-nm "$GEMMA_DIR/aiah64.elf" | grep -iE 'qwen|deltanet|ssm_|q6_k|q4_k|mtp_|swiglu'
     ```
140. **Check hot kernels for vector spills (`vec_spills == 0`) and inner calls (`calls == 0`):**
     ```sh
     FN=dot_q6_k_4rows_spec_u8_avx512_vnni
     llvm-objdump -d --disassemble="$FN" "$OBJ_FILE" > /tmp/fn.asm
     grep -E 'vmov(ups|aps|dqu|dqa|dqu8|dqu32|dqu64).*\(%rsp\)' /tmp/fn.asm | wc -l
     grep -E '\bcallq?\b' /tmp/fn.asm | wc -l
     grep -E 'sub[lq]?\s+\$0x[0-9a-f]+,\s*%rsp' /tmp/fn.asm
     ```

### Runbook 3: Computing Exact Safetensors Byte Ranges for a New `mtp.pin`

141. **Find `mtp.*` tensors in `model.safetensors.index.json`:**
     ```sh
     curl -fsSL "https://huggingface.co/${REPO}/resolve/${COMMIT}/model.safetensors.index.json" \
       | python3 -c 'import json,sys; wm=json.load(sys.stdin)["weight_map"]; print("\n".join(f"{v}\t{k}" for k,v in sorted(wm.items()) if k.startswith("mtp.")))'
     ```
142. **Fetch only each shard's 8-byte header size + JSON header** via HTTP `Range` to compute `abs_start = 8 + hdr_len + lo`, `abs_end = 8 + hdr_len + hi - 1`, `byte_len = abs_end - abs_start + 1`, and `shard_rel_off = data_offsets[0] - lo`:
     ```sh
     python3 - <<'PY'
     import json, struct, urllib.request
     repo, commit = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
     for shard in ["model.safetensors-00001-of-00002.safetensors",
                   "model.safetensors-00002-of-00002.safetensors"]:
         url = f"https://huggingface.co/{repo}/resolve/{commit}/{shard}"
         hdr_len = struct.unpack("<Q", urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-7"})).read())[0]
         meta = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes=8-{8+hdr_len-1}"})).read())
         data_start = 8 + hdr_len
         mtp = {k: v for k, v in meta.items() if k.startswith("mtp.")}
         lo = min(v["data_offsets"][0] for v in mtp.values())
         hi = max(v["data_offsets"][1] for v in mtp.values())
         print(f"{shard} {data_start+lo} {data_start+hi-1} {hi-lo}")
         for k, v in sorted(mtp.items(), key=lambda kv: kv[1]["data_offsets"][0]):
             print(f"  {k}: dtype={v['dtype']} shape={v['shape']} rel_off={v['data_offsets'][0]-lo} bytes={v['data_offsets'][1]-v['data_offsets'][0]}")
     PY
     ```
143. **Download each slice, hash it, and update all 4 coupled files:**
     ```sh
     curl -fsSL -H "Range: bytes=${START}-${END}" "https://huggingface.co/${REPO}/resolve/${COMMIT}/${SHARD}" -o /tmp/shard.bin
     wc -c /tmp/shard.bin && sha256sum /tmp/shard.bin
     ```
     Update `scripts/smolmaxxing/mtp.pin`, `mtp-pack.c` (`SHARD*_EXPECTED_BYTES` + `rel_off`), `stage.mts` (`mtpExpectedBytes`), and `<family>_mtp.c`, then run `publish-metal` and update `scripts/boot/metal/guest.pin`.

### Runbook 4: Diagnosing CI Wall-Clock Regressions from `metal-generation` Telemetry

144. **Check `metal-generation {...}` fields (`serve.py:2757-2785`):**

| Bottleneck             | Formula (`metal-generation` JSON)                                | Healthy Baseline (Qwen3.5-4B, 4-vCPU AVX-512)                        | Slowdown Sign & Fix                                                                                                                          |
| ---------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **Prefill / TTFT**     | `first_token_ms / prefill_suffix_tokens`                         | `~6–8 ms/tok` batched (`>=16` tok); `~150–250 ms` on 1-tok hit       | `prefill_suffix_tokens == input_tokens` (prefix miss) or `+80 ms` jump (extra weight pass / mid-batch checkpoint bug).                       |
| **Prefix Cache**       | `reused_prefix_tokens`, `reuse_slot`, `prefix_mismatch_at`       | Call 1: `reused_prefix_tokens >= 544`; tool turns: `reuse_slot >= 1` | `reused_prefix_tokens == 0` → check `metal-prefix-v4` hit, `PREFIX_CACHE_ABI`, or `prefix_mismatch_at` (template drift).                     |
| **Decode Speed**       | `(total_ms - first_token_ms) / max(output_tokens - 1, 1)`        | `~45–52 ms/tok` novel `<think>` with MTP (`~140–170 ms` unspec)      | Jump to `~150 ms/tok` → check `isa` (AMD EPYC AVX2 vs Xeon AVX-512) or missing `draft_events` (`mtp.bin` did not load).                      |
| **MTP Acceptance**     | `draft_accepted / draft_drafted`, `draft_drafted / draft_events` | `0.75–0.85` acc, `avg_k = 5–8`                                       | `~0.50` acc on Call 1 → MTP KV+`last_h` missing from `metal-prefix-v4`! `avg_k < 4` at `80%+` acc → thresholds too tight or `cap_weak` trap. |
| **Host Sampler**       | `sample_ms / sample_events`                                      | `< 1 ms/event` (`write_logits=0` + top-512 heap)                     | `> 50 ms/event` → full 248k grammar scan ran (check `is_pure_greedy`, `SAMPLER_ARGMAX_MAGIC`, `write_logits`).                               |
| **Prepare / Download** | `Prepare` wall-clock vs `3,526 MB / NIC_MBps`                    | `~5.8–6.5s` download, `~0.3s` GHCR Layer 2 pull                      | `> 15s` → check `metal-prefix-v4` size (`>140 MiB` = duplicate slot), `--range0-ready`, or `aiah-metal-tok-v1` miss.                         |

145. **Always compare same-ISA runs (`avx512-vnni` vs `avx2`)** before calling a kernel faster or slower.

---

## Phase 11 — Pre-Push Verification Commands & Graveyard (Steps 146–185)

### Pre-Push Local Verification Commands (Steps 146–152)

146. **Compile both families locally (no 3.5 GB download) via `buildGuest()`:**
     ```sh
     node -e "import('./scripts/boot/metal/build/release.mts').then(async m => {
       const fs = await import('node:fs/promises');
       await fs.mkdir('/tmp/aiah-qwen35', { recursive: true });
       await fs.mkdir('/tmp/aiah-gemma4', { recursive: true });
       await m.buildGuest('/tmp/aiah-qwen35', 'qwen35');
       await m.buildGuest('/tmp/aiah-gemma4', 'gemma4');
     })"
     ```
     Then run [Runbook 2](#runbook-2-disassembly-spill-bss-and-dead-symbol-hygiene) on `/tmp/aiah-qwen35/aiah64.elf` and `/tmp/aiah-gemma4/aiah64.elf`.
147. **Build and run `mtp-pack.c` and `fuzz-kvm-elf.c` (Linux):**
     ```sh
     cc -O3 -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror -pthread \
       scripts/boot/metal/build/mtp-pack.c -o /tmp/aiah-mtp-pack -lm
     # On Linux x86-64:
     nice -n 19 gcc -O1 -fsanitize=address,undefined -Wall -Wextra \
       scripts/boot/metal/fuzz-kvm-elf.c -o /tmp/fuzz-kvm-elf && /tmp/fuzz-kvm-elf
     ```
148. **Run metal and smolmaxxing tests plus typecheck:**
     ```sh
     pnpm exec vitest run test/unit/scripts/metal test/unit/scripts/smolmaxxing test/unit/boot/metal-oci-coupling.test.mts test/integration/metal/serve-fuzz.test.mts
     pnpm exec tsc --noEmit
     ```
149. **Check shell scripts and workflow YAML:**
     ```sh
     bash -n .github/actions/prepare-gemma/prepare.sh scripts/boot/metal/setup-kvm.sh scripts/boot/weights-dir.sh
     python3 -c 'import yaml; yaml.safe_load(open(".github/workflows/gemma-boot.yml"))'
     ```
150. **Check `git status` and `git check-ignore`** so new files are tracked and unrelated files stay clean.
151. **Run the CI publish → pin → benchmark loop:**
     ```sh
     gh workflow run gemma-boot.yml -f sweep=publish-metal
     # After green publish: update scripts/boot/metal/guest.pin, commit & push, then:
     gh workflow run gemma-boot.yml -f sweep=review
     ```
152. **Log step timings (`gh run view <id> --json jobs`) and `metal-generation` stats** before starting the next round.

### Graveyard of Proven Dead Ends (Steps 154–185 — DO NOT RE-TRY WITHOUT NEW EVIDENCE)

154. **`use_avx512_dual_fma = 1` in 4B target `Q6_K` (`00d7753`)**: Two-lane FP32 sums add 1–3 ULP drift and flip a 256-token reasoning verdict. Keep `0`.
155. **1-bit, 2-bit, 4-bit Q6_K-MSB, SVD, or Cluster-MIPS exact 0-ULP LM-head screening in $\mathbb{R}^{2560}$ (`5ad8deb` / `47876751109`)**: Real hidden states have `||r||_2 * ||x||_2 ≈ 13–20` slack, forcing scattered Q6_K reloads and `+18.8–22.7%` slowdown on Calls 5–6. Keep R20's fused 4-row `5-uop` Q6_K LM head + `B3` pruning.
156. **`Q4_0` for MTP weights**: Same `144 B / 256` size as `Q4_K` with worse quality. Use `Q6_K` or `Q4_K`.
157. **Persisting prefix-subset RAM slots with Slot 0**: Bloated `metal-prefix-v3` `125 → 191 MiB` and caused a `22.2s` restore stall (R21A). Always dedupe with `_is_prefix_of_persisted_slot0()`.
158. **`MADV_POPULATE_READ` on draft weights at warm boot**: Slowed warm startup; lazy tmpfs faulting wins.
159. **Polling `kill -0` on a `sudo` PGID leader**: Fails with `EPERM` before prefix flushes end. Always use `--pidfile`.
160. **Restoring disk prefixes without MTP KV**: Drops MTP acceptance `75–85% → 51.8%` (`+4.4–5.3s`) and triggers the `cap_weak = 3` trap (`+250 ms × 2`).
161. **Unaligned AP trampoline `jmp` (`8382ee7`)**: Breaks 16-byte stack alignment and `#GP`-faults SIMD ops. Always use `call`.
162. **Externalizing `@sinclair/typebox` or full `pnpm install` in `review`**: Slows import/startup (`docs/perf/design.md`). Keep minimal `aiah-rt-v2` deps.
163. **1-row `bi`-inner `b_step = 128` AVX-512 prefill GEMM (`B2`, `5ad8deb` / `47876751109`)**: Thrashed L1d (`174–627 KiB >> 48 KiB`), slowing prefill TTFT by `+18.5%` (Call 2), `+28.7%` (Call 3), and `+31.0%` (Call 4). Keep `bi`-outer L1d tiling + 2-row microkernels.
164. **Moving 4B MTP confidence thresholds off `0.65 / 0.24` (`0.94` decay) either way (`5ad8deb` / `47876305959`, `dd7b2c4` / `47879620406`)**:
     - Tighter (`0.85 / 0.28`): cut good chains short (`+13` verifies / `+5.2%` on `avx2-f16c`, `+2` on `avx512-vnni` Call 1).
     - Baseline (`0.65 / 0.24`, `0.94` decay): best point (`25.28s` across Calls 1+2+3+5+6, `173/270 = 64.1%` Call 1 acc).
     - Looser (`0.35 / 0.14`, `0.95` decay): `+4.5%` slower (`26.43s`; Call 1 `14.24s → 15.14s`) because `+121` extra drafts won only `+2` tokens (`1.65%`).
165. **Defaulting 4B MTP weights to `Q4_K` (`67.89 MB`, `47897513578`), `Q4_K_M` (`78.70 MB`, `47898691634`), or `Q4_K_FFN` (`80.73 MB`, `49178618170`)**: Added `+3` (`+4.8%`), `+4` (`+5.4%`), and `+7` extra 4B verify waves (`~180 ms` each), erasing the `~1 ms/draft` savings. Keep `q6k` default and others opt-in.
166. **Order A-first Tree-2 spec verify on Qwen3.5-4B-MTP (`e0c0dad` / `47941009040`, reverted `b4543f4`)**: 0-ULP exact, but slowed `avx512-vnni` by `+18.1%` (Call 1), `+14.4%` (Call 2), `+9.4%` (Call 3). `+202` extra drafts won only `+3` tokens (`1.49%` acc). Keep linear MTP (`0.65 / 0.24`, `0.94`).
167. **Capping Qwen3.5's ASCII MTP shortlist below `15,344` (`9a9bd7d` `8,192` cap, fixed R26A `597b7cf`)**: Dropped `~4,500` real reasoning tokens, adding `+2` verifies on AVX-512 and `+2.4s` on AVX2 Call 1. Keep `15,344` rows (`32.22 MB`, `spec_events: 71 → 68` AVX-512, `67` AVX2).
168. **Switching 1-token MTP (`mtp_forward_1tok_worker`) from `i8` to `u8`, or chaining MTP on pre-norm `x_buf`**: `i8` is `24.2%` faster on Ice Lake (`19.59` vs `24.33 cyc/blk`) and `40.7%` faster on Zen 3 (`21.57` vs `30.34 cyc/blk`) for `n=1`. MTP is trained on post-norm `normed_buf`. Keep both as-is.
169. **Intel `vpxord + vpdpbusd + vpsubd` in AVX-512 `Q6_K` (`8869e00` / `48171645315`, reverted `e6a7e30`)**: Real Ice Lake-SP / Sapphire Rapids runs 512-bit `vpsubd` on `{P0, P5}`, fighting `vpdpbusd` and slowing prefill `+9.8%` (`904 → 994 ms`) and `+11.1%` (`5,296 → 5,885 ms`). Keep R27C's `u8` `vmovdqa64` kernel.
170. **AVX-512 `Quad-i8` 4-row `MEM-bx` `Q6_K` (`384 B` slots + `volatile vmovdqa64` + `b_step = 64`, `54e569a` / `48200073679`, reverted `e6a7e30`)**: Split 69-tok Call 4 into two weight passes (`1,001.6 ms`) and overloaded load ports (`30.27s` vs `26.93s`, `+12.4%`). Keep `256 B` `u8` acts and `b_step <= 96u`.
171. **Post-MTP `extend_mtp_with_ngram` tail (`8b3c08e` / `48184761763`, reverted `e6a7e30`)**: Pushed `batch_n` past `16`, slowing Call 4 by `+1.2s` and Call 1 by `+0.75s`. Keep natural `</think>` hint splicing only.
172. **Unroll-off `for (pair = 0..1)` inside `bi` + 7-way `switch (batch_n)` in AVX-512 `spec` (`a85e428` / `48225441712`, fixed `929c198`)**: Caused **20 ZMM spills** and `+9–17%` slowdown on `batch_n = 2..16`. Always check `vec_spills == 0`.
173. **Using `1 KiB` `Q6kAvx2PairBlk` unpack buffer for `batch_n <= 16` on AVX2 (`a85e428` / `48227598290`, fixed `0475e87`)**: Wins at `batch_n >= 17` (`1.93s` Calls 5–6), but slows `batch_n = 2..16` by `+10–25%`. Keep register-direct `q6k_avx2_2rows_u8_quarter` for `batch_n <= 16`.
174. **Writing `prepare_q8_0_batch_slice` / `prepare_q8_k_batch_block` in-place inside fused head workers (`0475e87` / `48230516046`, fixed `fdb7e77`)**: Overwrites input acts still read by sibling heads. Read flat `act_q8_0_batch` for single-row `ssm_beta`/`ssm_alpha` and write `attended` Q8_K into the alt bank swapped at `smp_barrier_reset_swap_q8k_batch`.
175. **Scalar `silu_f()` tails in `silu_mul_avx512`/`silu_mul_avx2` and uneven FMA in `dot_q8_0_4tok_*` (`48345904676`, fixed `afdc813`)**: Flipped a close top-2 logit on non-16-multiple `batch_n >= 17`. Always handle tails with masked AVX-512 / stack-padded AVX2 `silu`, and keep FMA uniform.
176. **AMX-INT8 `Q6_K` assuming flat `act_q8_k_qs` when `quant_batch_u8_act == 1` (`48326127917`, fixed `fd2b6e4`)**: Under `quant_batch_u8_act == 1`, acts are quad-interleaved; `quant_amx.c` must read via `amx_pack_x_q6k_strip_u8` for 0-ULP match.
177. **KVM `AIAH_SNAP_V2` CoW restore quirks (`48330543720`, `48331947039`, fixed `9662e54`, `1649acd`)**: Under `KVM_CREATE_IRQCHIP`, call `KVM_SET_MP_STATE(KVM_MP_STATE_RUNNABLE)` on every restored vCPU (`0..vcpus-1`). Also do not pre-call `persistent_wait_for_go()` on `--snapshot-cow` resume because `KVM_EXIT_IO` re-enters `complete_fast_pio_out`.
178. **Enabling `--repack-tile4` (`AIAH_METAL_REPACK_TILE4=1`) by default on non-AMX `avx512-vnni` (`48350007983` vs `48349324699`)**: 0-ULP exact, but `+1.3%..+6.0%` slower without AMX plus `+1.30s` repack time. Keep `0` by default (opt-in for AMX-INT8).
179. **Using FMA inside `Q4_0` dot products (`48607555861`, fixed `dbe7183`)**: Mixing FMA with non-FMA scalar flipped a tight top-2 logit on `OLMoE-1B-7B` token 25. Keep strict non-FMA `_mm_add_ps(..., _mm_mul_ps(...))` on `Q4_0`.
180. **Skipping `reasoning_budget` in `SAMPLER_MULTIREQ` or `SMP`/`ISA` banner on `--snapshot-cow` (`48615240193`, `48616033493`, fixed `efdfef9`, `8030504`)**: Multi-req slots must run the same `reasoning_budget` (`count < 320 ? min(256, max(0, count - 64)) : 256`) as `main.c`, and CoW resume must print `SMP workers ready:` and `ISA:` before `guest-ready\n` so `X-Aiah-Proof` hashes match cold boots.
181. **Putting `diff_trie_lookup` after `O(hist_len)` n-gram scan (`48614053303`, fixed `1ad021a`)**: N-grams starved `diff_trie` (`0` hits). Keep `diff_trie_lookup` at **Priority 1.5** (`valid_tk >= 2u`, `8` hits / `45` drafted, zero cost on non-diff prompts).
182. **In-place `MAP_PRIVATE` weight repack over `/dev/shm` tmpfs (`48637549438`, `48637587738`, fixed `05609e9`)**: CoW-split 2 MiB pages into 4 KiB pages (`921,600` on `OLMoE`), slowing TTFT `11–14×`. Always overlay dirty 2 MiB ranges with `MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED` + `MADV_HUGEPAGE`/`MADV_COLLAPSE` and repack out-of-place (`40.8 tok/s` OLMoE = `1.34×`, `38.1 tok/s` Gemma 4 = `2.65×`). Keep `publish-oci.mts` standalone (zero repo imports).
183. **Default-on Top-2 Self-Spec Decode on 64-expert MoE (`OLMoE-1B-7B`, `48672681913`, opt-in `f87ae51`)**: 0-ULP exact, but cut decode `41.3 → 28.0 tok/s` (`-32%`) because verifying `k+1` tokens reads `~1.7–2.2×` unique experts on top of draft reads. Keep `moe_self_spec` opt-in (`AIAH_METAL_MOE_SELF_SPEC=1`) and prompt n-gram spec default (`41.3 tok/s` AVX-512 = `1.33×`). Also save `SNAPSHOT_V2_FLAG_MTP_READY` + `SNAPSHOT_V2_FLAG_MTP_KNOWN` in CoW snapshots so `OP_DRAFT_MTP_BATCH` runs live on CoW forks (`4.30×` HTTP speedup).
184. **Auto-enabling `--repack-in-place` (`MAP_SHARED`) over default `/dev/shm` tmpfs (`48737543130`, opt-in `051d545`)**: Ubuntu `/dev/shm` lacks `huge=always`, keeping `3.66 GiB` on 4 KiB pages and knocking OLMoE from `1.30–1.35×` down to `0.94×` (`54.9` vs `58.6 tok/s`). Keep `--repack-in-place` opt-in and default to 2 MiB `anon_thp` (`39.7` vs `29.6 tok/s` = `1.34×`, `48742913256`).
185. **Default `Q4_K` MTP shortlist & spawning CoW guest before sidecar attach (`48737553450`, fixed `051d545`)**: (a) Boot-time `Q4_K` shortlist raised AVX2 `mtp_draft` cycles `+19.6%` (`3.20B → 3.82B`) and dropped hit rate `56.5% → 53.1%` (`+5` waves); keep `Q6_K` shortlist default and `AIAH_MTP_Q4K_SHORTLIST=1` opt-in. (b) In `adapter.mts`, attaching `--tokenizer-sock` (~1 ms) before spawning `aiah-kvm --snapshot-cow` (plus clearing `g_sampler_ipc_sock = NULL` on first connect fail) cut a `3.5–4.0s` reconnect stall to **`cowReadyMs: 62.5 ms`** (`7.13×` faster, `2.42×` 4-way HTTP speedup, `48742923330`).

### Priority 1–3 Real-Silicon Verification Benchmarks (`afdc813` / `0c1443a`)

| Feature / Check                                                 | CI Run                        | Silicon / ISA          | Measured Result                                                                                                                                                                                        | 0-ULP Parity                                  |
| :-------------------------------------------------------------- | :---------------------------- | :--------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------- |
| **Sparse MoE (`OLMoE-1B-7B-Q4_0`, 3.66 GiB, 64E top-8)**        | `48328144099`                 | `avx2-f16c`, 4 vCPUs   | **`28.7 ms`** boot, **`208.8 ms`** TTFT, **`23.9 tok/s`** decode (`29s` total CI job)                                                                                                                  | **32/32 tokens exact** vs `llama-server`      |
| **KVM CoW Snapshot V2 (`AIAHSNP2`)**                            | `48349324699`                 | `avx512-vnni`, 4 vCPUs | Cold boot `51.2 ms` → CoW fork **`10.0 ms`** (**5.1× faster**, **`0.04 ms`** 64 MiB `mmap`)                                                                                                            | **4/4 tokens exact** `[760,4087,369,2972]`    |
| **4-Way `SAMPLER_MULTIREQ` Lockstep Batching**                  | `48349324699`                 | `avx512-vnni`, 4 vCPUs | **`141.3 ms/wave`** (`35.3 ms/tok`, **`28.3 tok/s`** aggregate unspec decode, 1 weight read)                                                                                                           | **4/4 slots exact** (`4/4` divergent prompts) |
| **Live `rdtsc` Phase Profiler & Review (`repack_tile4=false`)** | `48349324699`                 | `avx512-vnni`, 4 vCPUs | Call 1 **`13.73 s`** (`20.7 tok/s`), Call 3 **`2.67 s`**, Replays **`1.10 s`** (`52.8 tok/s`); Call 1 cycles: `90.5%` `spec_verify`, `8.1%` `mtp_draft`, `1.25%` `prefill`, `0.12%` `sampler_wait`     | Exact oracle + review + tool pass             |
| **Live `Q6K_TILE4` A/B (`repack_tile4=true`)**                  | `48350015667` / `48350007983` | `avx512-vnni`, 4 vCPUs | Repack `1.30 s`; `metal-check` `~113 ms/tok` 1-tok; Review Call 1 **`14.56 s`** (`+6.0%`), Replays **`1.14 s`** (`+3.1–4.3%`) → **keep opt-in**                                                        | **100% 0-ULP exact** (`62/221/174/308` spec)  |
| **Live `rdtsc` Review Baseline (AVX2)**                         | `48349997894`                 | `avx2-f16c`, 4 vCPUs   | Call 1 **`26.49 s`** (`10.7 tok/s`), Call 3 **`4.53 s`**, Replays **`2.53–2.57 s`** (`22.5 tok/s`); Call 1 cycles: `90.8%` `spec_verify`, `7.0%` `mtp_draft`, `2.1%` `prefill`, `0.07%` `sampler_wait` | Exact review + tool pass                      |

### Roadmap 2 → 1 → 3 Real-Silicon Benchmarks (`5e57c37` / `60c8d24`)

| Feature / Check                                               | CI Run        | Silicon / ISA          | Measured Result                                                                                                                                                                                               | 0-ULP Parity                                                                                                  |
| :------------------------------------------------------------ | :------------ | :--------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------ |
| **Gemma 4 E2B (`gemma-4-E2B-it-Q4_0`, 2.65 GiB)**             | `48362558867` | `avx2-f16c`, 4 vCPUs   | **`25.3 ms`** boot, **`162.1 ms`** TTFT, **`37.0 tok/s`** prefill, **`12.1 tok/s`** decode (`22 s` total CI job)                                                                                              | **PASS** (`[9079,236761,106]` exact vs `llama-server`)                                                        |
| **4-Way Shared-Prefix Radix KV + Speculative Lockstep**       | `48367125067` | `avx512-vnni`, 4 vCPUs | **`1,443.7 ms`** vs **`3,196.5 ms`** 4× serial (**`2.21×` speedup**; shared 32-tok `463.6 ms`, DN snap `40.4 ms`, 4×8 suffix wave `563.7 ms`, spec decode `162.3–169.6 ms/wave`, `accept=4, reject=2`)        | **4/4 slots exact** (`OP_PREFILL_SHARED` + `OP_SNAPSHOT_DN_SLOT` + `OP_RUN_LOCKSTEP_SPEC` + `OP_COMMIT_SPEC`) |
| **Live `spec_verify` Top-2 Margin `adaptive_mtp_horizon`**    | `48367125067` | `avx512-vnni`, 4 vCPUs | Call 1 **`13.43 s`** (`21.4 tok/s`, **`+3.4%`**, `draft_hit_pct` `56.5% → 59.0%`), Call 4 **`4.50 s`** (**`-3.75%`**, `draft_hit_pct` `84.6% → 91.8%`), Replays **`1.09 s`** (`53.1 tok/s`); **0 ZMM spills** | Exact oracle + review + tool pass                                                                             |
| **Sparse MoE N-Gram Speculative Verify (`OLMoE-1B-7B-Q4_0`)** | `48367132340` | `avx2-f16c`, 4 vCPUs   | **`30.0 ms`** boot, **`25.0 tok/s`** decode (`+4.6%` vs `23.9 tok/s` unspec; `specEvents: 4`, `specAccepted: 8`, `33 s` total CI job)                                                                         | **32/32 tokens exact** vs `llama-server`                                                                      |

### 3-Family & Live HTTP/CoW/Proof Real-Silicon Benchmarks (`c3ed7f3`–`24c1926`)

| Feature / Check                                                                                          | CI Run                        | Silicon / ISA                        | Measured Result                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 0-ULP Parity                                       |
| :------------------------------------------------------------------------------------------------------- | :---------------------------- | :----------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------- |
| **Gemma 4 E2B (`gemma-4-E2B-it-Q4_0`, 2.65 GiB)**                                                        | `48613379002`                 | `avx512-vnni`, 4 vCPUs               | **`19.6 ms`** boot, **`85.5 ms`** TTFT (`70.2 tok/s` prefill), **`44.1 tok/s`** decode vs **`22.8 tok/s`** `llama-server` (**`1.93×` faster**; `specEvents: 4`, `specAccepted: 23`, `17 s` job)                                                                                                                                                                                                                                                                  | **32/32 tokens exact** vs `llama-server`           |
| **Sparse MoE (`OLMoE-1B-7B-Q4_0`, 3.66 GiB, 64E top-8)**                                                 | `48611917162`                 | `avx2-f16c`, 4 vCPUs                 | **`29.2 ms`** boot, **`163.3 ms`** TTFT (`30.6 tok/s` prefill, **`+32.5%`**), **`28.6 tok/s`** decode (**`+14.4%`** vs `25.0`; 2-row YMM `Q4_0` + `Q6_K` 1-barrier spec LM head, `28 s` job)                                                                                                                                                                                                                                                                     | **32/32 tokens exact** vs `llama-server`           |
| **Live 4-Way HTTP Batch + `X-Aiah-Proof` + CoW + `diff_trie`**                                           | `48617036352`                 | `avx512-vnni`, 4 vCPUs               | **`3,823.7 ms`** vs **`9,527.0 ms`** serial (**`2.49×` HTTP speedup**, `avgBatchSize: 4`, **`75%`** weight-read savings); CoW warm HTTP **`409.8 ms`** (`cowBootMs: 9.3 ms`); live PR-diff **`diffTrieHits: 8` / `diffTrieDrafted: 45`**; `/metrics/roofline` `count: 4`                                                                                                                                                                                         | **4/4 outputs & 4/4 `X-Aiah-Proof` SHA-256 exact** |
| **Qwen3.5-4B Standalone Review & Pinned `review` Sweep**                                                 | `48617036352` / `48617898137` | `avx512-vnni`, 4 vCPUs               | `publish-metal`: Call 1 **`13.35 s`** (`21.5 tok/s`), Call 3 **`2.66 s`**, Call 4 **`4.31 s`** (`93%` draft hit), Replays **`1.09–1.10 s`** (`52.8–53.1 tok/s`); pinned `review` job **`45 s`** total                                                                                                                                                                                                                                                            | **100% 0-ULP exact** (`qwen35` ELF `q4_0_syms=0`)  |
| **Gemma 4 E2B `Q4_0_4X8` 2 MiB THP Repack (`--repack-q4-0`)**                                            | `48643264317`                 | `avx512-vnni`, 4 vCPUs               | **`113.4 ms`** repack (`999.4 MiB`), **`81.3 ms`** TTFT (`73.8 tok/s` prefill), **`38.1 tok/s`** decode vs **`14.4 tok/s`** `llama-server` (**`2.65×` faster**; `specAccepted: 23`, `34 s` job)                                                                                                                                                                                                                                                                  | **32/32 tokens exact** vs `llama-server`           |
| **Sparse MoE `Q4_0_4X8` 2 MiB THP Repack (`OLMoE-1B-7B`)**                                               | `48643207035`                 | `avx512-vnni`, 4 vCPUs               | **`343.0 ms`** repack (`3.60 GiB`), **`122.1 ms`** TTFT (`40.9 tok/s` prefill), **`40.8 tok/s`** decode vs **`30.4 tok/s`** `llama-server` (**`1.34×` faster**, `+42.7%` vs `28.6`; `specAccepted: 8`, `36 s` job)                                                                                                                                                                                                                                               | **32/32 tokens exact** vs `llama-server`           |
| **Qwen3.5-4B + `publish-oci.mts` Standalone Publish (AVX2)**                                             | `48643301974`                 | `avx2-f16c`, 4 vCPUs                 | Call 1 **`24.44 s`** (`11.6 tok/s`, faster than `26.49 s` AVX2 baseline), `httpBatchLiveVerification` **`1.78×`** (`4/4` `X-Aiah-Proof`, `diffTrieHits: 5`), `publish` **`9 s`**                                                                                                                                                                                                                                                                                 | **100% 0-ULP exact** (`qwen35` ELF `q4_0_syms=0`)  |
| **Wave A+B: Gemma 4 E2B (Pre-Packed `Q4_0_4X8` + Single-Epoch Batch SMP)**                               | `48661312774`                 | `avx512-vnni`, 4 vCPUs               | **`77.3 ms`** TTFT (`77.6 tok/s` prefill), **`41.9 tok/s`** decode vs **`14.8 tok/s`** `llama-server` (**`2.83×` faster**; `818.4 ms` total, `-8.5%`, `0` Port-5 broadcasts / `0` spills)                                                                                                                                                                                                                                                                        | **32/32 tokens exact** vs `llama-server`           |
| **Wave A+B: Sparse MoE (`OLMoE-1B-7B`, Pre-Packed `Q4_0_4X8` + Single-Epoch SMP)**                       | `48661280924`                 | `avx512-vnni`, 4 vCPUs               | **`112.4 ms`** TTFT (`44.5 tok/s` prefill, `+8.8%`), **`41.3 tok/s`** decode vs **`31.1 tok/s`** `llama-server` (**`1.33×` faster**; `864.0 ms` total, fused Gate+Up+SwiGLU)                                                                                                                                                                                                                                                                                     | **32/32 tokens exact** vs `llama-server`           |
| **Wave A+B: Qwen3.5-4B `publish-metal` + Parallel CoW/Tokenizer**                                        | `48661351407`                 | `avx512-vnni`, 4 vCPUs               | Call 1 **`13.68 s`** (`21.0 tok/s`, `16.5 GB/s`), Replays **`1.12 s`**, `httpBatchLiveVerification` **`2.25×`** (`4/4` `X-Aiah-Proof`, `diffTrieHits: 8` / `45` drafted), `publish` **`17 s`**                                                                                                                                                                                                                                                                   | **100% 0-ULP exact** (`qwen35` ELF `q4_0_syms=0`)  |
| **Wave C: Live 4-Slot Batched MTP (`OP_DRAFT_MTP_BATCH` on CoW HTTP)**                                   | `48676900447`                 | `avx512-vnni`, 4 vCPUs               | **`2,139.4 ms`** vs **`9,195.3 ms`** serial (**`4.30×` superlinear HTTP speedup**; `totalWaves: 5 → 2`, `avgBatchSize: 10`, **`90%` weight-read savings**); Call 1 **`9.33 s`** (`30.7 tok/s`), Replays **`0.64 s`** (`90.3 tok/s`), `diffTrieHits: 8` / `45`                                                                                                                                                                                                    | **4/4 outputs & 4/4 `X-Aiah-Proof` SHA-256 exact** |
| **Wave C: Gemma 4 E2B & Sparse MoE (`OLMoE`, AVX2 EPYC)**                                                | `48672711005` / `48676859273` | `avx2-f16c`, 4 vCPUs                 | Gemma 4: **`33.4 tok/s`** vs **`18.9 tok/s`** `llama-server` (**`1.77×` faster on AVX2**, `82.8 ms` TTFT); OLMoE (`moe_self_spec=0` default): **`109.8 ms`** TTFT (`45.5 tok/s`, `+48.7%`), **`37.2 tok/s`** decode (`+30.1%` vs `28.6` pre-Wave A+B)                                                                                                                                                                                                            | **32/32 tokens exact** vs `llama-server`           |
| **Wave D+E: Fused `OP_DRAFT_AND_RUN_LOCKSTEP` + Slot 0 + `k=7` + Per-Slot `diff_trie`**                  | `48700389267`                 | `avx512-vnni`, 4 vCPUs               | `wave2Live`: **`cowBootMs: 7.4 ms`** (new record), `snapshotDnMs: 17.1 ms`, `lockstepAvgWaveMs: 131.7 ms`; `httpBatchLiveVerification`: `totalWaves: 2`, `avgBatchSize: 10`, **`90%` weight-read savings**, `diffTrieHits: 8` / `45`, `publish` **`7 s`**                                                                                                                                                                                                        | **4/4 outputs & 4/4 `X-Aiah-Proof` SHA-256 exact** |
| **Wave D+E: Sparse MoE (`OLMoE`, 0-Spill AVX2 + `token_embd`) & Gemma 4 (B3 LM Prune)**                  | `48700336979` / `48700359287` | `avx512-vnni`, 4 vCPUs               | OLMoE: **`35.4 tok/s`** vs **`26.2 tok/s`** `llama-server` (**`1.35×` faster**, new best ratio, `113` repacked tensors, `0` vector spills); Gemma 4: **`41.4 tok/s`** vs **`14.8 tok/s`** `llama-server` (**`2.80×` faster**, `78.4 ms` TTFT, 0-ULP FMA B3 pruning)                                                                                                                                                                                              | **32/32 tokens exact** vs `llama-server`           |
| **Wave F+G+#6: Multi-Req B3 Prune + Auto-Commit + Vocab Cache + Bundle + AMX Dispatch**                  | `48721535766`                 | `avx512-vnni`, 4 vCPUs               | Call 1 **`13.71 s`** (`20.9 tok/s`, `16.5 GB/s`); `wave2Live` `radixSpec` **`1,465.1 ms`** (**`2.21×`**, decode waves `173.2 / 155.8 ms`, `-11.5%`); `httpBatchLiveVerification` `cowReadyMs` `445.8 → 428.6 ms` (with `--vocab-cache`), `totalWaves: 2`, `90%` weight-read savings, `diffTrieHits: 8 / 45`, `publish` **`10 s`**                                                                                                                                | **4/4 outputs & 4/4 `X-Aiah-Proof` SHA-256 exact** |
| **Wave F+G: Temporal Repack + No `MADV_COLLAPSE` + 4-Way Multi-Req (`Gemma 4` & `OLMoE`)**               | `48721531294` / `48721527366` | `avx512-vnni`, 4 vCPUs               | Gemma 4: repack **`165 → 117.7 ms`** (**`-28.7%`**), `bootMs: 151 ms`, **`42.0 tok/s`** vs `14.7` `llama-server` (**`2.86×`**, new high, `79.0 ms` TTFT); OLMoE: repack **`495 → 362.7 ms`** (**`-26.7%`**), `bootMs: 402.9 ms`, **`41.6 tok/s`** vs `32.1` `llama-server` (**`1.30×`**, new high, `113.7 ms` TTFT)                                                                                                                                              | **32/32 tokens exact** vs `llama-server`           |
| **Wave H+I: `--control-sock` Sidecar + `metal-serve.mjs` + Active-Lane Compaction + `Q5_K`/`Q4_K` SIMD** | `48742923330` / `48737553450` | `avx512-vnni` / `avx2-f16c`, 4 vCPUs | **`cowReadyMs: 62.5 ms`** (`avx512-vnni`, **`7.13×` faster** than `445.8 ms`) & **`86.0 ms`** (`avx2-f16c`, **`7.10×` faster** than `610.6 ms`); `radixSpec` **`2.23×`** (`1,504.5 ms`), `httpBatchLiveVerification` **`2.42×`** (`4,014.1 ms` vs `9,707.8 ms`, `totalWaves: 2`, `90%` weight-read savings, `diffTrieHits: 8 / 45`), Call 1 **`13.91 s`** (`59.0%` draft hit), `publish` **`11 s`**                                                              | **4/4 outputs & 4/4 `X-Aiah-Proof` SHA-256 exact** |
| **Wave H+I: Live 4-Way `SAMPLER_MULTIREQ` + B3 Pruning (`OLMoE` & `Gemma 4`, `anon_thp` Default)**       | `48742913256` / `48742918498` | `avx512-vnni` / `avx2-f16c`, 4 vCPUs | OLMoE (`anon_thp=3666.1 MiB`): **`39.7 tok/s`** vs **`29.6 tok/s`** `llama-server` (**`1.34×` faster**), live 4-way `SAMPLER_MULTIREQ` **`passed: true`** (`479.3 ms` vs `592.9 ms`); Gemma 4 (`anon_thp=1003.8 MiB`, `96.0 ms` repack): **`32.5 tok/s`** vs **`19.1 tok/s`** `llama-server` (**`1.70×` on AVX2**), live 4-way `SAMPLER_MULTIREQ` **`passed: true`** (`489.5 ms` vs `647.9 ms`)                                                                  | **32/32 + 4/4 slots exact** vs `llama-server`      |
| **1→2→3: Direct-Commit Lockstep + `le16` Compaction + Two-Stage MTP Shortlist (`margin=5.5f`)**          | `49052141236` / `49050177941` | `avx512-vnni`, 4 vCPUs               | Non-spec 4-way `lockstep`: **`0.89× → 1.45–1.75×`** (`1,642.4 ms` vs `2,872.5 ms`); `radixSpec`: **`2.29×`** (`1,421.7 ms`, new high); `httpBatchLiveVerification`: `concurrentWallMs` **`4,014.1 → 3,333.1 ms`** (**`-17.0%`**, `3.48×` speedup, `W1=2,676.6 ms`, `W2=631.1 ms`, `cowReadyMs: 61.0–65.3 ms`); Two-stage Top-4,096 MTP (`5.5f`): `mtp_draft` cycles **`-27.5%`** (`3.47B → 2.51B`), `spec_events: 63` (zero extra waves), `draft_hit_pct: 58.0%` | **4/4 outputs & 4/4 `X-Aiah-Proof` SHA-256 exact** |
| **1→2→3: Gemma 4 E2B (Granite Rapids) & Sparse MoE (`OLMoE`, AVX2 EPYC)**                                | `49050175412` / `49050172878` | `avx512-vnni` / `avx2-f16c`, 4 vCPUs | Gemma 4: `anon_thp` repack **`67.8 ms`**, **`52.8 ms`** TTFT (`113.6 tok/s` prefill), **`53.7 tok/s`** vs `24.9` `llama-server` (**`2.16×`**, new raw decode record), 4-way `SAMPLER_MULTIREQ` **`passed: true`** (`284.6 ms`); OLMoE AVX2: **`100.3 ms`** TTFT, **`37.5 tok/s`** (new AVX2 high), 4-way `SAMPLER_MULTIREQ` **`passed: true`** (`452.1 ms`)                                                                                                      | **32/32 + 4/4 slots exact** vs `llama-server`      |
| **3A A/B: Qwen3.5-4B `publish-metal` (`mtp_quant=q4k_ffn`)**                                             | `49178618170`                 | `avx512-vnni`, 4 vCPUs               | Call 1 **`spec_events: 66`** (`+3` verify waves / **`+4.8%`** vs `63` `q6k` baseline, exceeding `> 3%` ceiling), `spec_accept_avg: 4.33` (vs `4.54`), `draft_hit_pct: 60.3%`, `mtp_draft: 2.59B` cycles → **keep `q6k` default & `q4k_ffn` opt-in**                                                                                                                                                                                                              | **100% 0-ULP + 4-way HTTP exact**                  |
