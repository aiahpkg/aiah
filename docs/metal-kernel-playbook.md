# Bare-Metal KVM Inference Kernel Playbook (Qwen, Gemma & Future Model Families)

## Mission & North Star

**Goal:** Minimize end-to-end CI turnaround time and runner cost for real user workflows — **Pullfrog PR reviews, automated dependency updates, and Vowen repository automation** — using **Aiah** on **default, free-tier Linux CI runners** (`ubuntu-24.04`, 4 vCPUs, no GPUs, no custom runners, no paid API keys).

Every optimization in this playbook exists to serve that user path:

- **Ultra-low user CI cost & turnaround:** Every second shaved off `prepare-gemma`, prefix restore, prefill, or speculative decode directly cuts billed CI minutes and PR wait time.
- **Default Linux hardware only:** Everything must run out-of-the-box on standard hosted Linux runners (both Intel Xeon AVX-512 VNNI and AMD EPYC AVX2) with `/dev/kvm`, zero Docker daemon overhead, and zero special provisioning.
- **Zero quality loss:** Speedups are strictly 0-ULP bit-exact with `llama-server` so PR reviews, dependency checks, and tool calls remain deterministic and trustworthy.
- **User-path speed vs. internal security:** Optimize the user execution path (`prepare-gemma`, `guest.mts`, `serve.mts`) aggressively to the hardware floor, while keeping strict least-privilege isolation (`packages: write` in a separate `publish` job) on internal build/publish workflows.
- **Minimal Python — `.mts`-first:** Keep Python strictly minimal. Default all scripts, helpers, tooling, and tests to Node `.mts` (tested with `vitest`, checked with `tsc`/`oxlint`/`oxfmt`). Only use `.py` when explicitly testing or interfacing with a Python runtime.

---

This document is the end-to-end **Standard Operating Procedure (SOP)** for bringing a new LLM architecture onto Aiah's bare-metal x86-64 KVM unikernel (`aiah-metal.elf`), verifying **strict 0-ULP bit-exact parity** with `llama-server`, and driving both inference and CI/runtime overhead all the way to the hardware floor.

It codifies every engineering lesson learned across **Gemma 4 E2B** (`gemma4.c`) and **Qwen3.5-4B** (`qwen35.c`, `qwen35_draft.c`, `qwen35_mtp.c`) over **31 optimization rounds + MoE Phase 1–2 prep** (cutting end-to-end 6-call CI review wall-clock from `>3m` → `1m 30s` (R19) → `59s` (R20) → `48s` (R21B) → `45s` (R25B) → `41s` (R26C, `48127758828`) → **`37.9s` active / `39s` UI** on `avx512-vnni` (`48158737580` `us-east-1`, `48234738824` `us-east-1` R31C!) and **sub-minute `58.3s` active** on `avx2-f16c` (`48213081881`), driving **`prepare-gemma`** down to **`5.42s`** on AWS `us-west-2` (`48218983010`, `35 ms` gap after `model.gguf` download, `5.53s` `index_to_sh=7 ms` in `48234738824`, `codeload` `0.33s`, QD=8 EBS `node24` pre-warm, 12-socket hedged streaming zstd/tar + 8-socket hedged single-pass SHA-256 Layer 2 `mtp.bin`, split `metal-prefix-slot0-v6` + `nice -n 19` detached `metal-prefix-slots-v6` with `prefix_wait_ms: 0 ms` on Call 1 & Call 2 + background RAM-slot hydration, `0.08s` `Post Run`), driving **6-call inference sum** to **`26.83s`–`27.79s`** on AWS `us-east-1` (`48234738824` R31C beating R30B `48212036330` on all 6 calls by `-2.90s` / `-9.5%`) and cutting **AVX2 `517`-tok prefill `-11.6%`** (`11,528 → 10,193 ms`, `48234146741`) via `kh`/`kvh`-fused projections (`-32` SMP barriers/verify with zero-clobber flat `act_q8_0_batch` for `ssm_beta`/`ssm_alpha` and `act_q8_k_batch` alt-bank swap), residual epilogue fusion (`-64` `tmp_batch` roundtrips/verify), `conv1d_silu_batch_128_local` + 0-ULP vectorized `dn_beta_gexp_batch`, `vpsubb` quad unpack + `store_tile16_avx512` (`4,997 ms` Intel / `3,121 ms` Zen 4 `517`-tok prefill), `QWEN_SPEC_MAX_BATCH = 64` (`K_MAX = 63`) zero-ABI split-bank + exact `36 µs` 2-level full-vocab grammar subset & fast `forced_mask` — pushing Call 1 to **`13.55–14.08s`** (`58` spec events, `prefix_wait_ms: 0`), Call 2 to **`4.95s`** (`-9.7%`), Call 3 to **`2.47s`** (`9` spec, `0.4 ms` `sample_ms`), Call 4 to **`3.60–4.22s`** (`272`-tok `# Tools` RAM-slot reuse + tightened `strict_mtp_think` n-gram gating), and **Calls 5–6 to sub-1s `0.995–1.02s` AWS / sub-2s `1.93–1.94s` AVX2** (**`1` spec event, `56` accepted drafts!**) — while closing all 5 MoE `6–10 GiB` host blockers, adding the **RAM-resident MoE Phase 1–2 foundation** (`4..16 GiB` 12 GiB GPA window, `Tensor3D`, `AIAH_ENABLE_MOE`, `MOE_MAX_EXPERTS=256`, `rank_stride` L1d stagger, `0 B` bloat in dense ELFs), and cutting `publish-metal` from `4m 20s + 26s` → **`1m 28s + 7s`** (`48227189038`, split `aiah-llama-libs-v1` cutting tokenizer rebuilds `-125s` + `mtp-layer2.json` descriptor + pre-seeded `aiah-metal-tok-v1`) on free 4-vCPU GitHub Actions runners with **zero quality loss**).

---

## Cross-Family Comparison Matrix

| Dimension           | Gemma 4 E2B (`gemma4.c`, Tier 1 scalar)         | Qwen3.5-4B (`qwen35.c` + `qwen35_mtp.c`, Tier 2 Round-22 floor)    | Future Family (Qwen4, Gemma 5, MoE, Hybrid SSM)                      |
| ------------------- | ----------------------------------------------- | ------------------------------------------------------------------ | -------------------------------------------------------------------- |
| `AIAH_MODEL_FAMILY` | `2` (`AIAH_MODEL_GEMMA4`, optional)             | `1` (`AIAH_MODEL_QWEN35`, default & CI-published)                  | Add `#define AIAH_MODEL_<NAME> <N>` in `kernel/config.h`             |
| Weight formats      | `Q4_0` (scalar), `Q8_0`, `BF16` (scalar), `F32` | `Q6_K`, `Q8_0`, `F32` (MTP: `Q6_K`, `F32`)                         | Audit every GGUF tensor `ggml_type`; gate via `AIAH_ENABLE_*`        |
| Layer mix           | 35 layers: 32 sliding-window + 3 global GQA     | 32 layers: 24 Gated DeltaNet + 8 Gated GQA                         | Compute recurrent/SSM state bytes vs KV cache bytes early            |
| Normalization       | RMSNorm (`+1.0f` folded), per-head Q/K norm     | RMSNorm (`+1.0f` folded), Q/K/V/O norms                            | Verify `+1.0f` offset in GGUF vs raw HF BF16 weights                 |
| Position encoding   | Full RoPE (local `10k`, global `1M`)            | Partial NeoX RoPE (`64/256`, `10M`)                                | Verify NeoX split-half vs interleaved & precompute `inv_freq`        |
| Attention quirks    | KV-shared layers, logit soft-cap (`30.0f`)      | Interleaved `[Q, gate]` projection, sigmoid gate                   | Check attention scale (`1/sqrt(d)` vs custom) & gating               |
| FFN / Embeddings    | GeGLU, tied `token_embd` + PLE table            | SwiGLU, tied `token_embd` (`248,320` vocab)                        | Check tied vs untied `output.weight`; for RAM-resident MoE (`<= 12 GiB` in `4..16 GiB`), enable `AIAH_ENABLE_MOE`, `Tensor3D`, `moe.h`, and `MoeProfileConfig` |
| Speculative draft   | None yet (gated to Qwen in `main.c`)            | Grammar + n-gram + **native 1-layer MTP (`98.98 MB`)**             | Prefer native MTP/EAGLE hidden-state head over separate model        |
| Persistent prefix   | 3-layer global + sliding-window KV              | `50.25 MiB` DeltaNet + 8-layer KV + **`3.06 MiB` MTP KV+`last_h`** | ALWAYS persist draft/MTP KV + `last_h` alongside target state        |
| Stop / Reasoning    | `<eos>=1`, `<turn\|>=106`; direct output        | `248044`, `248046`; bounded `<think>` (`<=256`)                    | Query `TokenizerProcess` dynamically; never hardcode global stop IDs |

---

## New-Model Onboarding Scorecard & Scale-Boundary Audit

Complete this scorecard **before writing code** when onboarding a 3rd model family (or upgrading an existing family):

### Hard Scale Boundaries (Must Check Before Implementation)

| Boundary                  |                     Current Hard Limit | Files That Break If Exceeded                                                                                                             | Required Change                                                                                                                                             |
| ------------------------- | -------------------------------------: | ---------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary GGUF size         | **`12 GiB`** (`MODEL_BASE = 4..16 GiB`) | `entry.S:18-105`, `layout.h:19-38`, `aiah-kvm.c:31-36, 703-720`, `stage.mts`, `serve/constants.mts`                                      | Already widened to `4..16 GiB` (`DRAFT_MODEL_BASE = 16 GiB`, `DRAFT_CACHE_BASE = 17 GiB`, verified on `1 GiB` & `2 MiB` pages); fail-fast via `assertModelSizeWithinWindow()` in `stage.mts` and `MemAvailable` tmpfs sizing in `weights-dir.sh`. |
| Vocabulary size           | **`262,144`** (`1 MiB` float32 exact!) | `guest.ld:9` (`ASSERT(sampler_logits + 1048576 <= sampler_sync)`), `stage.mts`, `serve/model-profile.mts`, `aiah-kvm.c:27`, `guest.mts`  | Move `SAMPLER_SYNC_BASE` past `56 MiB + ceil(vocab * 4, 1 MiB)` and widen `/^\d{1,6}$/` if `vocab >= 1,000,000`.                                            |
| Max FFN / matvec width    |       **`12,288`** (`QUANT_MAX_WIDTH`) | `quant.h:6`, `quant.h:55` (`QUANT_Q8_0_T_MAX_WIDTH = 4096`)                                                                              | Bump `QUANT_MAX_WIDTH` / `QUANT_Q8_0_T_MAX_WIDTH` and verify `.bss < 56 MiB`.                                                                               |
| Max context length        |        **`65,535`** (`uint16_t` index) | `main.c:166, 169` (`ngram_hist_prev[MODEL_CONTEXT]`)                                                                                     | Widen `ngram_hist_prev` from `uint16_t` to `uint32_t` for `>= 64k` context.                                                                                 |
| Kernel `.bss` + Low RAM   |          **`< 56 MiB`** (`0x03800000`) | `guest.ld:8`, `aiah-kvm.c:27`                                                                                                            | Place all multi-MiB caches/states/screening tables in `CACHE_STORAGE_BASE` or `DRAFT_CACHE_BASE`, never `.bss`.                                             |
| Tensor rank / Untied head | **1D/2D + `Tensor3D` (`AIAH_ENABLE_MOE`), tied `token_embd`** | `core.h` (`tensor3d_from_gguf`, `tensor3d_slice`), `moe.h`, `gemma4.c:172`, `qwen35.c:301`, `src/browser/gguf.mts:441`                 | Use `Tensor3D` (`[in, out, n_experts]`, up to `MOE_MAX_EXPERTS=256`) + `dot_q6_k_4rows_strided_*_bx` for MoE families; add optional `output.weight` fallback if untied. |
| EOS / Family IDs          | **Parameterized (`config.h` + `model-profile.mts`)** | `kernel/config.h` (`aiah_is_eos_id`, `aiah_eos_tile_mask`), `serve/model-profile.mts`, `tokenizer/main.cpp` (`ready`/`model-info`)       | Add `AIAH_EOS_ID_*` in `config.h` and register a `ModelFamilyProfile` entry; live tokenizer overlays `vocab_size`, `eog_ids`, `endoftext`, and `end_think` automatically. |

### Complete File-Touch Checklist for a New Model Family

- [ ] **Pins & Licenses**: `scripts/smolmaxxing/model.pin`, `scripts/smolmaxxing/mtp.pin` (if native MTP), `patches/smolmaxxing/LICENSE-<family>`, `agents/metal-weights.md`
- [ ] **Kernel**: `scripts/boot/metal/kernel/config.h`, `layout.h`, `quant.h` (if new quant), `<family>.c`, `<family>_mtp.c` (if MTP), `main.c`, `entry.S` / `guest.ld` (only if scale boundary exceeded)
- [ ] **Build & Pack**: `scripts/boot/metal/build/release.mts`, `scripts/boot/metal/build/mtp-pack.c` (if MTP)
- [ ] **Host Runtime & OCI**: `scripts/boot/metal/aiah-kvm.c`, `serve/model-profile.mts`, `stage.mts`, `guest.mts`, `publish-oci.mts`, `scripts/boot/weights-dir.sh`, `scripts/boot/metal/tokenizer/main.cpp`
- [ ] **CI & Verification**: `scripts/boot/metal/check/index.mts`, `check/review.mts`, `check/tools.mts`, `.github/actions/prepare-gemma/prepare.sh`, `.github/workflows/gemma-boot.yml`
- [ ] **Browser WebGPU Mirror**: `src/browser/gguf.mts`, `src/browser/webgpu/shaders.mts`, `src/browser/webgpu/backend.mts`, `src/browser/webgpu/decode.mts`, `src/browser/webgpu/tokenizer.mts`

---

## Phase 0 — Non-Negotiable Engineering Laws & Regression Policy (Steps 1–10)

### Performance Regression Policy (`> 3%` Gate)

Adopt a strict **`<= 3%` regression ceiling** (combining an explicit `> 3%` feature-regression bar with Acorn AG's correctness-first, isolated-measurement, and disassembly-budget discipline):

- **Hard `> 3%` regression ceiling:** No new feature, refactor, or optimization may regress same-ISA user-path latency (`sweep=review` total wall-clock, 6-call inference sum, `prepare-gemma` wall-clock, or per-call prefill/decode ms) by **more than `3%`** against the pinned baseline. Any `> 3%` regression must be investigated and recovered before pinning, unless explicitly justified for a mandatory correctness or security fix.
- **Same-ISA apples-to-apples comparison:** Always compare `isa: "avx512-vnni"` against `"avx512-vnni"` (and `"avx2"` against `"avx2"`). Separate hosted-runner startup/NIC jitter from kernel cost using `metal-generation` telemetry (`first_token_ms`, `total_ms`, `spec_events`, `draft_accepted / draft_drafted`).
- **Keep useful neutral changes (`<= 3%`, no consistent regression); revert clear regressions to protect `main` AND triage for improvement opportunities** — do not treat a revert as automatically burying the whole idea. Diagnose whether the failure is a fundamental limit or a fixable flaw / inverted tuning direction (e.g., tightening a parameter regressed → test relaxing it); pursue the improved variant if viable, and never re-run unchanged benchmarks on a reverted state.
- **Mechanical codegen budgets (Acorn AG Tier-6 pattern):** Enforce `vec_spills == 0`, `calls == 0` in hot dot loops, `.bss < 56 MiB`, and zero cross-family symbols locally via `llvm-objdump` / `llvm-readelf` / `llvm-nm` before pushing to CI.
- **Port wins to sibling paths (Acorn AG `benchmarking.md`):** Whenever an optimization wins on one ISA or projection (`AVX-512 VNNI`, `Q6_K`, `qwen35.c`), audit sibling targets (`AVX2`, `Q8_0`, `qwen35_mtp.c`, `gemma4.c`) before moving on.

1. **Enforce strict 0-ULP bit-exactness on the target model.** Compile all target kernels with `-ffp-contract=off -fno-math-errno -fno-trapping-math`. Never trust "close enough" logits: even **1–3 ULP of FP32 accumulation-order drift** (e.g., `use_avx512_dual_fma = 1`) passes a 517-token prefill parity test yet silently flips a review verdict after 256 autoregressive `<think>` steps (proven in Round 21A commit `00d7753`).
2. **Keep integer accumulation exact inside a block, and FP32 accumulation strictly ordered across blocks.** `int32` dot products (`vpdpbusd` / `vpmaddwd`) inside a quant block are associative and exact; floating-point `sum += scale * (float)acc` across blocks is NOT associative and must preserve the reference reduction order.
3. **Compute the physical hardware floor BEFORE coding.** Calculate:
   - Weight bytes read per step ÷ runner DRAM bandwidth (`~22–28 GB/s` effective on 4-vCPU GHA).
   - Port-0 VNNI uops (`vpdpbusd` + `vpmaddwd`) ÷ core clock × 4 vCPUs.
   - Network download bytes ÷ runner NIC ceiling (`~550–620 MB/s` on Azure GHA).
     Classify every subsystem as **On the Floor**, **Near the Floor**, or **Off the Floor**. Attack **Off/Near the Floor** items first; only rework **On the Floor** items when an algorithmic change (e.g., native MTP, exact residual-bounded screening) lowers the floor itself.
4. **Never re-test reverted states.** Per `agents/benchmarking.md`, record why a failed hypothesis was reverted in the [Graveyard](#graveyard-of-proven-dead-ends-steps-154164) and move to the next hypothesis.
5. **Keep zero dead bytes in every ELF.** Gate every model family and quantizer via `#if AIAH_MODEL_FAMILY == ...` and `#if AIAH_ENABLE_*`, compile with `-ffunction-sections -fdata-sections`, link with `--gc-sections`, and verify zero cross-family symbols via `llvm-nm` ([Runbook 2](#runbook-2-disassembly-spill-bss-and-dead-symbol-hygiene)).
6. **Enforce code-as-law for coupled artifacts.** Whenever weights or pins must move together (`model.pin`, `mtp.pin`, `guest.pin`, GHCR OCI Layer 2 `mtp.bin`), enforce cryptographic digest equality in `.mts` (`verifyWeightPinCoupling()`) so drift throws loudly instead of silently loading stale weights.
7. **Separate user-path speed from internal-publish security.** Optimize the user/runtime path (`prepare-gemma`, `guest.mts`, `serve.py`) aggressively for wall-clock latency, while preserving strict least-privilege isolation (`packages: write` isolated to the separate `publish` job with `concurrency`) on internal `publish-metal` CI jobs.
8. **Isolate draft changes from target parity.** Draft models (`mtp.bin`, n-grams, grammar lookahead) only propose candidate tokens; the target verifies every token with exact 0-ULP math. Draft optimizations trade acceptance rate vs draft latency, never target quality.
9. **Never leave pre-existing dirty repo files staged.** Inspect `git status` before every commit; never stage unrelated lockfiles or workspace files.
10. **Pin every verified milestone.** After every `publish-metal` run passes 100% parity + standalone review + OpenAI/Anthropic tool checks, update `scripts/boot/metal/guest.pin` with the emitted pin and benchmark `sweep=review` on that exact pin.

---

## Phase 1 — Model Selection, Pinning & Architecture Audit (Steps 11–22)

11. **Inspect the GGUF header before writing any code.** Dump metadata keys (`general.architecture`, `*.block_count`, `*.embedding_length`, `*.attention.*`, `*.rope.*`, `*.ssm.*`, `tokenizer.ggml.*`) and every tensor's name, shape, and `ggml_type` (using `gguf-dump` or `node -e` against `src/browser/gguf.mts`).
12. **Audit exact per-projection quantization types.** Never assume uniform quantization: `Qwen3.5-4B-Q6_K` uses `Q8_0` for `ssm_beta`/`ssm_alpha`/`ssm_out`, `F32` for norms/`conv1d`/`ssm_a`/`ssm_dt`, and `Q6_K` for everything else. Enable ONLY required `AIAH_ENABLE_*` flags in `kernel/config.h`.
13. **Check upstream safetensors for a native hidden-state draft head (`mtp.*` / EAGLE-3 / Medusa).** A native 1-layer MTP head (`98.98 MB`) beats a companion small model (`639 MB` 0.8B) by `2–3×` on both speed and acceptance.
14. **Pin the primary GGUF using `update-model.py` (`scripts/smolmaxxing/model.pin`).**
    ```sh
    python3 scripts/smolmaxxing/update-model.py <owner/repo> <40-hex-commit> <file.gguf> [--source local.gguf]
    ```
    Exact format (`model.pin`):
    - Line 1: `<owner>/<repo>`
    - Line 2: `<40-hex commit>`
    - Line 3: `<filename.gguf>`
    - Line 4: `<64-hex full-file sha256>`
    - Line 5: `<exact byte size>`
    - Line 6: `ranges 33554432 16` (`ranges <chunk_bytes> <workers>`)
    - Lines `7..N`: one `<64-hex sha256>` per 32 MiB range (`ceil(size / 33554432)` lines).
15. **Pin native MTP safetensor byte ranges in `scripts/smolmaxxing/mtp.pin` (if present).** Compute exact ranges using [Runbook 3](#runbook-3-computing-exact-safetensors-byte-ranges-for-a-new-mtppin). Exact format (4 non-empty lines, validated by `stage.mts:51-92`):
    - Line 1: `<owner>/<repo>`
    - Line 2: `<40-hex commit>`
    - Lines 3–4: `<shard_filename> <inclusive_start> <inclusive_end> <byte_count> <64-hex-sha256>` where `end - start + 1 === byte_count`.
      _(Note: `stage.mts` currently assumes 2 shards and `mtpExpectedBytes = 98_975_744`, and `mtp-pack.c` hardcodes shard byte lengths and per-tensor relative offsets — update all 4 places: `mtp.pin`, `mtp-pack.c`, `stage.mts`, and `<family>_mtp.c`!)_
16. **Pin `scripts/boot/metal/guest.pin` format (transitional 4-field & coupled 6-field).**
    - 4-field (legacy / `--no-mtp`): `ghcr.io/<repo>@sha256:<manifest> <elf_sha> <model_sha> <tok_sha>`
    - 6-field (GHCR OCI Layer 2 MTP): `ghcr.io/<repo>@sha256:<manifest> <elf_sha> <model_sha> <tok_sha> <mtp_sha> <mtp_pin_sha>`
17. **Add a hard model-digest guard in `stage.mts`.** Require `stageGuest()` to reject an unvalidated `modelDigest` until graph shapes, quantizations, and cache layouts are verified.
18. **Audit tokenizer, chat template, and reasoning/tool markers against `llama-server`.** Check `scripts/boot/metal/tokenizer/main.cpp`:
    - Verify `common_chat_templates_init` parses the model's Jinja template identically.
    - Verify `COMMON_REASONING_FORMAT_AUTO` and thinking delimiters (`<think>` / `</think>` vs model-specific markers).
    - Verify native OpenAI (`/v1/chat/completions`) AND Anthropic (`/v1/messages`) tool-call schemas & parsing.
19. **Verify all 7 Scale Boundaries in the Scorecard above** (`<= 4 GiB` weights, `<= 262,144` vocab, `<= 12,288` FFN, `<= 65,535` context, `< 56 MiB` `.bss`, 2D vs 3D MoE tensors, tied vs untied `output.weight`).
20. **Calculate exact memory budgets for target + KV + state + multi-slot RAM cache + draft.** Verify `CACHE_GLOBAL_BYTES(context) + LOCAL_CHECKPOINT_BYTES * 2 + ram_slots <= cache_capacity(model_size)` (`layout.h`, `serve.py`).
21. **Add upstream license attribution.** Place `LICENSE-<family>` in `patches/smolmaxxing/` and embed it in GHCR OCI Layer 0 (`publish-oci.mts`).
22. **Update `agents/metal-weights.md` whenever pin files or OCI layers change.**

---

## Phase 2 — 64-Bit Guest Memory Layout, IPC Wire Contracts & KVM VMM (Steps 23–35)

23. **Keep the 64-bit identity-mapped guest memory map explicit (`scripts/boot/metal/layout.h`):**
    - `0x00000000 .. 0x04000000` (`0..64 MiB`): Low RAM — kernel `.text`/`.rodata`/`.bss`, `SAMPLER_LOGITS` (`56..57 MiB`), `SAMPLER_SYNC` (`57 MiB`), prompt `TOKEN_BASE` (`62..64 MiB`).
    - `0x04000000 .. 0x80000000` (`64 MiB..2 GiB`): Writable `CACHE_BASE` (`1,984 MiB`) — `CACHE_MARKER` + live KV/recurrent state + Slot 0 checkpoint mirror + 8 RAM prefix slots.
    - `0xffe00000` → `0xfee00000`: xAPIC MMIO window for 1–4 vCPU SMP.
    - `0x100000000 .. 0x200000000` (`4..8 GiB`): Read-only `MODEL_BASE` mapping GGUF weights above the PCI hole.
    - `0x200000000 .. 0x240000000` (`8..9 GiB`): Read-only `DRAFT_MODEL_BASE` (`mtp.bin` or `draft.gguf`).
    - `0x240000000 .. 0x280000000` (`9..10 GiB`): Writable `DRAFT_CACHE_BASE` (`MtpPersistHeader` at offset `0`, FP16 target hidden states, draft KV cache, draft RAM slots).
24. **Preserve the exact Shared-Memory IPC & I/O Port Wire Contract (`main.c:22-54`, `tokenizer/main.cpp:23-50`, `aiah-kvm.c:458-495`):**
    - `SAMPLER_LOGITS` (`0x03800000`, `56 MiB`, max `1 MiB` = `262,144` floats).
    - `SAMPLER_SYNC` (`0x03900000`, `57 MiB`, 4 KiB control page):
      - `+0`: `sampled_token` (`0xffffffffu` = guest waiting; host writes ID; guest spins 64× `pause` then `outl(3, 0xf5)` yield)
      - `+4`: `guest_argmax` (`SAMPLER_ARGMAX_ID`)
      - `+8`: `guest_argmax_magic` (`0x4152474du` = `"ARGM"`, enables O(1) pure-greedy fast-path in `tokenizer/main.cpp:691-702`)
      - `+12`: `spec_cap` (`1` iff pure greedy: `(temp==0 || top_k==1) && pres==0 && freq==0`)
      - `+16`: `spec_count`, `+20`: `spec_nan_mask`
      - `+64..+115` (13 × `uint32_t`): `PersistentRequest` (`count, ignore_eos, sampler_enabled, reuse_checkpoint, save_checkpoint, stop_early, reuse_slot, save_ram_slot, save_checkpoint_2, save_ram_slot_2, reasoning_budget, end_think_token, write_logits`)
      - `+128`: `spec_argmax[13]`, `+192`: `spec_draft[13]`
      - `+256`: `grammar_draft_count`, `+260`: `grammar_draft[12]`
      - `+508`: `SAMPLER_HINT_COUNT`, `+512`: `SAMPLER_HINT_TOKENS[512]`
    - `TOKEN_BASE` (`0x03e00000`, `62..64 MiB`): ASCII CSV prompt token IDs + NUL.
    - I/O ports: `0x3f8` UART out, `0x3fd` UART LSR (`0x60`), `0xf4` guest exit (`((status & 0x7f) << 1) | 1`), `0xf5` hypercalls (`0`=wait request/stdin loop, `1`=AP park, `2`=mark idle, `3`=yield).
25. **Check `.bss` + Low RAM ceiling after every kernel edit.** Run `llvm-readelf -S` / `llvm-nm --size-sort` ([Runbook 2](#runbook-2-disassembly-spill-bss-and-dead-symbol-hygiene)); assert `end_of_bss < 0x03800000`.
26. **Preserve 16-byte SysV ABI stack alignment on every vCPU (`entry.S`, `core.h`).** Enter C from the AP trampoline via `call` (never `jmp`, commit `8382ee7`). Misaligned AP stacks `#GP`-fault on aligned `vmovaps`/`vmovdqa64`.
27. **Enable identical SIMD state (`CR0`/`CR4`/`XCR0`) on BSP and ALL APs.** Set `XCR0` bits `0..2` and `5..7` (opmask + ZMM0–31) on every vCPU before parallel dispatch.
28. **Enforce Transparent Huge Pages (THP) end-to-end:**
    - Mount weights on `/dev/shm` tmpfs with `-o huge=always` (`scripts/boot/weights-dir.sh`).
    - Skip `posix_fallocate()` on `/dev/shm` (`download-model.py`) so range writes fault 2 MiB hugepages.
    - Apply `madvise(..., MADV_HUGEPAGE)` on anonymous `MAP_PRIVATE` `high_ram` in `aiah-kvm.c`; stream checkpoints via host `sync-file-in/out` instead of non-THP `MAP_SHARED` files.
29. **Pre-fault model weights at 2 MiB stride, never 4 KiB.** Step by `2 * 1024 * 1024` across 4 vCPUs in `model_fault_weights()` (including `token_embd` — watch out for accidental `4096u` loops!).
30. **Never call `MADV_POPULATE_READ` on draft/MTP weights at warm-guest boot.** Let tmpfs fault `mtp.bin` lazily on first draft call (`~10 ms`).
31. **Fuzz `aiah-kvm.c`'s ELF loader on every build.** Run `fuzz-kvm-elf.c` with `-O1 -fsanitize=address,undefined` (`nice -n 19`) and bounds-check every host stdin sync command (`sync-file-in/out`, `sync-in/out-batch`, `sync-draft-in/out-slices`) against mapping sizes.
32. **Use spin-then-PAUSE-yield barriers (`smp_barrier_reset`).** Prevents KVM `PAUSE`-exit storms on oversubscribed 4-vCPU runners while keeping `<1 µs` barrier wake latency.
33. **Use one persistent `run_parallel_tid` entry per forward step.** Synchronize all layers with `smp_barrier_reset()` instead of spawning/joining APs per projection (note: `gemma4.c` currently pays ~352 `run_parallel_tid` launches/token!).
34. **Harden host IPC pipes.** Wrap every `read`/`write` in `EINTR` loops, guard `vm.stdin` against `EPIPE`, and flush `stdout` line-by-line under mutex.
35. **Support `stride=<N>` on guest cmdline.** Allows CI crash-recovery proofs at `stride=64` instead of waiting for `1,024` tokens.

---

## Phase 3 — Scalar Reference Graph, Capability Contract & 0-ULP Oracle Parity (Steps 36–49)

36. **Implement the Tier-1 Scalar Contract (9 symbols) first to reach bit-exact parity quickly:**
    - `MODEL_CONTEXT` (passed via `-DMODEL_CONTEXT` in `release.mts`), `vocab_logits[VOCAB]`
    - `model_vocab_size()`, `model_end_of_generation(id)`, `model_index()`, `model_init_cache(base, cap, ctx)`, `model_fault_weights()`, `model_checkpoint(restore)`, `model_forward(tok, pos, compute_logits)`
    - Plus shared argmax globals from `quant.h`: `model_logits_dst`, `model_argmax_valid`, `model_argmax_id`, `model_argmax_val`, `model_argmax_has_nan`, `model_argmax_ignore_eos`.
37. **Promote to the Tier-2 Production Floor Contract (+8 symbols) behind explicit capability flags — NOT `#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35`!**
    - Gate on `AIAH_ENABLE_BATCH_PREFILL`, `AIAH_ENABLE_RAM_SLOTS`, `AIAH_ENABLE_SPEC_DECODE`, `AIAH_ENABLE_NEURAL_DRAFT`, `AIAH_ENABLE_FUSED_LAST_LOGITS` in `config.h`:
      - `model_forward_batch(tokens, n, start_pos)`
      - `model_forward_batch_last_logits(tokens, n, start_pos)`
      - `model_forward_batch_last_logits_cp(tokens, n, start_pos, ...)` (single-pass mid-batch checkpoint)
      - `model_checkpoint_slot(restore, slot, tokens)` & `model_checkpoint_slot_kv_only(slot, tokens)`
      - `model_forward_batch_spec(tokens, n, start_pos, ...)`
      - `model_spec_commit_full()` & `model_spec_rollback(accepted)`
38. **Match `ggml` activation quantization rounding EXACTLY (`f3d5ca8`, `quant.h:375-408, 4208-4233`):**
    - **`Q8_K`**: find **signed** `max = x[argmax_i |x[i]|]` (first tie wins), `iscale = -127.0f / max`, `q = clamp(nearest_int_even(iscale * x[j]), -128, 127)`, `*d_dst = 1.0f / iscale`, `bsums[k] = sum_{16} q`.
    - **`Q8_0`**: FP16 round-tripped scale `d = half_value[float_half(amax / 127.0f)]`, `id = d ? 1.0f / d : 0.0f`, **round-half-away-from-zero** `q = clamp((int)(v >= 0 ? v + 0.5f : v - 0.5f), -127, 127)`.
39. **Match `llama.cpp` FP16 LUT and transcendental math (`core.h`).** Precompute the 65,536-entry IEEE-754 `half_value[]` table once at boot; verify `exp`, `log`, `silu`, `gelu`, `softplus`, `sincos`, `sqrt` to `<1 ULP`.
40. **Verify norm epsilon (`1e-6f`) and `+1.0f` weight offset.** Check whether GGUF already pre-added `+1.0f` (vs raw HF BF16 weights packed by `mtp-pack.c`, which MUST add `+1.0f` during packing!).
41. **Verify RoPE pairing & precompute `inv_freq`.** NeoX splits `(i, i + rotary_dim/2)`; standard interleaves `(2i, 2i+1)`. Always precompute `inv_freq[]` once at `model_index()` — never call `power_d()` inside the per-token/per-head loop (fix in `gemma4.c:247-261`).
42. **Validate layer-by-layer tensors on host before KVM bring-up.** Use `-DAIAH_HOST_TEST=1` ([Runbook 1](#runbook-1-bisecting-a-1-ulp--first-diverging-token-parity-failure)) to compare Layer 0, Layer N, and final top-5 logits against `llama-server`.
43. **Stand up the full multi-case parity suite (`scripts/boot/metal/check/index.mts`):**
    - Prefix save → warm reuse → Case 0 (reusing prefix) → Case 1 → Case 2 → Cold Case 3 → short edge Cases 4–6 → changed-prefix invalidation → cold `SIGTERM` crash-recovery (`stride=64`, resume bit-exact) → **warm-guest MTP/draft parity run** (ensure `check/index.mts` also validates MTP-enabled runs when `mtp.bin` is present!).
44. **Cache the deterministic `temp=0` `llama-server` oracle (`metal-oracle-v1`).** Hash `model.pin`, `images.pin`, and `check/index.mts` into `oracle_key` so CI skips pulling/starting `llama-server` on oracle hit (`-30s+`).
45. **Verify scalar == AVX2 == AVX-512 VNNI to 0-ULP (`98bfccd`).** Never assume AVX2 and AVX-512 match; assert `memcmp(&simd, &scalar, 4) == 0` in a micro-test on random + real weight blocks.
46. **Gate on 256-token `<think>` reasoning + OpenAI + Anthropic tool parity (`check/review.mts --with-tools`).** Long reasoning chains amplify 1-ULP errors exponentially.
47. **Never optimize before the scalar baseline passes 100% parity.**
48. **Support `reuse_checkpoint > 0 && save_checkpoint == 0` everywhere (`180b8d2`).** Enforce the same guard in BOTH `main.c` AND `guest.mts:595` (unify checkpoint alignment to `% 16` across `main.c`, `serve.py`, and `guest.mts`).
49. **Verify `metal-generation` telemetry keys are emitted cleanly (`serve.py:2757-2785`):** `input_tokens`, `reused_prefix_tokens`, `saved_prefix_tokens`, `prefill_suffix_tokens`, `first_token_ms`, `first_sample_ms`, `sample_ms`, `output_tokens`, `sample_events`, `total_ms`, `vcpus`, `isa`, `warm_guest`, `spec_events`, `spec_accepted_drafts`, `draft_events`, `draft_accepted`, `draft_drafted`, `reuse_slot`, `prefix_mismatch_at`.

---

## Phase 4 — Quantized GEMM & SIMD Kernel Engineering (Steps 50–69)

50. **Replace hardcoded Qwen3.5 EOS IDs (`248044u || 248046u`) in `quant.h` with `model_end_of_generation(id)`.** Currently 16+ tracked LM-head / spec-verify sites in `quant.h` hardcode Qwen's IDs — mandatory fix before reusing `matvec_lm_head` on Gemma or any 3rd family.
51. **Enforce `vec_spills = 0` and `calls = 0` in hot dot loops via `llvm-objdump` ([Runbook 2](#runbook-2-disassembly-spill-bss-and-dead-symbol-hygiene)).**
52. **Put `__attribute__((noinline, target(...)))` on outer row/tile kernels and `always_inline` on inner block steps.** Protects L1i icache (R10 `45ebc4a`) while killing call + STLF overhead inside hot loops (R21A `f711b03`).
53. **Use quad-interleaved 5-uop `u8` VNNI for `Q6_K` (`vpdpbusd`):**
    - Shift signed `Q6_K` weights `q in [-32, 31]` by `+32` (or `Q8_K` activations by `+128`), subtracting the exact scale-weighted bias (`scm * -32`, commit `674e4dd`).
    - Use `vpaddb` 4→2 unpack → `4× vpdpbusd + 1× vpmaddwd` = 5 Port-0 uops per 256-elem block.
    - Verify `vpshufd`/`vperm` lane-swap masks (`0xb1` vs `0x4e`, commit `89a221f`) against scalar.
54. **Stream weights ONCE across all `batch_n = 2..13` tokens (spec verify).** Unpack 4 rows once, multiply against all `batch_n` quantized activations in `pi`-inner 4-token groups before advancing. Never re-stream weights for `batch_n > 4`.
55. **Give secondary quantizations (`Q8_0`, `Q4_0`, `BF16`, `Q4_K`) full 4-row VNNI + AVX2 kernels too.** A `271 MB` `Q8_0` projection or scalar `Q4_0` (`gemma4.c`) dominates once primary GEMM is on the floor.
56. **Pad transposed activation buffers with odd strides (`AIAH_Q8K_QS_STRIDE = 129`, `AIAH_Q8_0_T_STRIDE = 129`).** Eliminates 4 KiB / L1d set-aliasing.
57. **Use `bi`-inner register-resident tiles for `batch_n >= 14` prefill.** Avoid `bi`-outer / `rr`-inner layouts that stride weights by `>4 KiB` (`ffn_down` = `7,560 B`) and issue `288–512` `noinline` calls per 16 rows. Use `1×64` or `2×32` `bi`-inner tiles with `b_step >= batch_n` (up to `128`) so blocks are never unpacked twice.
58. **Verify 100% of projections use AVX-512 VNNI AND spill-free AVX2 fallbacks.** GHA runners can land on AMD EPYC (AVX2-only) as well as Intel Xeon (AVX-512 VNNI).
59. **Fuse memory-bound elementwise passes into adjacent matvecs/norms:**
    - `residual_add + rms_norm + prepare_q8_k` (and `prepare_q8_0` only when needed).
    - `gate_proj + up_proj + silu/gelu_mul + prepare_q8_k_block`.
    - `attention_output + prepare_q8_k_batch_block`.
    - `deltanet_step + prepare_q8_0_batch_slice`.
60. **Hold barrier count to the structural minimum (`7`/layer = `226`/step across 32 layers, `~0.23 ms/step`).** Hide pointer swaps inside `smp_barrier_reset_swap_q8k_batch`.
61. **Use paired 2-row ILP for recurrent state updates (`deltanet_replay_head_pair_avx512`)** with software prefetching to hide 4-cycle FMA latency.
62. **Use non-temporal stores (`_mm512_stream_ps`) for write-only speculative scratch buffers.** Drop dead slices (`q_off` in `spec_qkv_conv`), and hoist `_mm_sfence()` to **once per layer** (not `768×`/step).
63. **Vectorize grouped FP16 GQA attention across tokens (`dot16_f32_f16`, `accum8_v_gated_f16`).**
64. **Track SIMD top-1 / top-2 directly inside LM-head workers** (`matvec_q6k_16rows_track_avx512`) instead of writing and re-scanning `1 MiB` `vocab_logits[]`.
65. **Use the fastest proven 0-ULP `u8` VNNI kernel on BOTH `n=1` (`compute_lm == 2`) AND `batch_n` LM heads.**
66. **Set `write_logits = 0` on pure-greedy thinking/unconstrained steps (`serve.py`).** Write only `SAMPLER_ARGMAX_ID` + the single 4-byte `SAMPLER_LOGITS[best] = best_val` (saving `~155 MB` wasted NT writes and unblocking exact LM-head screening).
67. **Test `prefetcht0`/`prefetcht1`/`prefetchnta` empirically on CI runners** (shared L3 behaves differently from local workstations).
68. **Never re-enable `-ffp-contract=fast` or `use_avx512_dual_fma = 1`.**
69. **Re-check `gemma4` + `qwen35` ELF builds after any shared `quant.h` edit.**

---

## Phase 5 — Prefill Optimization & Multi-Slot Prefix Caching (Steps 70–81)

70. **Fuse the trailing prompt token into batched prefill (`model_forward_batch_last_logits`, R20 `A6`).** Eliminates an entire `3.51 GB` weight pass (`~100 ms`/call).
71. **Capture mid-batch checkpoints in a single weight pass (`A5` R22A).** Snapshot recurrent state directly from live ZMMs at `save_cp_rel` inside `deltanet_batch_fused_worker` and defer KV slot copies until after Token 0 — eliminates forced 2nd weight passes (`+81 ms/call` on 17/35/69-tok prompts).
72. **Align SSM/DeltaNet strip size (`QWEN_DN_STRIP = 128`) with typical suffix lengths** so a 69-token prompt never streams `48 MiB` `dn_state_live` twice.
73. **Maintain multi-slot in-RAM prefix cache (`8` slots in `CACHE_STORAGE_BASE`)** so tool turns never evict Slot 0's long review prompt.
74. **Persist ONLY non-redundant prefix slots to CI cache.** Run `_is_prefix_of_persisted_slot0()` dedup and cap `PERSISTENT_RAM_SLOT_LIMIT = 1` (+ Slot 0). Persisting a prefix-subset slot bloated cache `125 → 191 MiB` and triggered a `22.2s` restore stall in R21A.
75. **Version prefix cache keys with two-level safety:** key prefix (`metal-prefix-v4-`) + `sha256(PREFIX_CACHE_ABI)` + `modelDigest` + `context` (read dynamically from `serve.py` in `prepare.sh` and `gemma-boot.yml`).
76. **Keep spec rollback `0.000 ms` on full acceptance.** Keep `dn_state_live` read-only during verify; commit via pointer swap (`model_spec_commit_full()`).
77. **Defer draft/MTP RAM-slot checkpoint saves until after Token 0 (`A5` R21A).**
78. **Hydrate persistent `.bin` prefix files directly into `aiah-kvm` memory** via `sync-file-in` / `sync-draft-in-slices`.
79. **Skip cache save when `post_sig == pre_sig`** (`-2.4s`).
80. **Launch `metal-prefix` restore FIRST at `t = 0`** in `prepare.sh` so it hides behind the `3.53 GB` download.
81. **Test prefix save → warm hit → changed-prefix invalidation in CI.**

---

## Phase 6 — Lossless Speculative Decoding & Native Draft Heads (Steps 82–99)

82. **Stack drafters in strict priority order (all 100% lossless via exact target verify):**
    1. **Grammar / Structural Lookahead** (zero-clone grammar probe, `0 ms`, `100%` acc).
    2. **Prompt / History N-gram Lookup** (3/4/5-gram, `0 ms`, `K <= 12`).
    3. **Native Neural Draft Head (MTP / EAGLE)** (or companion small model only if no native head exists).
83. **Watch the `n == 3` `cap_weak = 3` trap in `persist_hist` n-gram lookup (`main.c:310`).** If Priority 3 drafts `<4` accepted tokens on Step 1, Step 2 falls into the 3-gram cap and pays an extra `+230 ms` target verify round (observed on Calls 5 & 6 in R21B).
84. **Prefer native 1-layer MTP (`98.98 MB`, `~5.8 ms/draft`, `75–85%` acc, `15.05 MB` KV-only catch-up, `0.000 ms` KV rollback) over companion small models (`639 MB`, `~12–15 ms/draft`).**
85. **Capture post-norm target hidden states in FP16 (`mtp_target_h_f16`, `5 KiB/tok`, `<0.2 ms`/req).**
86. **ALWAYS persist MTP/draft KV cache + `last_h` alongside target prefix cache (`metal-prefix-v4`)!**
    - Exact size for Qwen3.5-4B MTP: `4,096 B/tok` K/V + `5,120 B` `last_h` → `544` tok = `2.126 MiB`, `240` tok = `0.938 MiB`, combined **`3.064 MiB`** (`+2.45%` of `125 MiB`), saving **`~4.4–5.3s`** on `sweep=review`!
87. **Place `MtpPersistHeader` (`128 B`) at `DRAFT_CACHE_BASE + 0` (offset `0`, independent of `ctx`), NOT only in guest `.bss`.**
88. **Hydrate only the target slot's 8-byte `(tokens, kv_start)` slice when loading a RAM slot** so Slot 0 and RAM slot 5 metadata never clobber each other.
89. **Skip `mtp_kv_fill_batch()` when Priority 1/2 (grammar/n-gram) handles the step (`main.c:1200`).**
90. **Use a bounded shortlist LM head for the draft (`15,344` base + special + dynamic prompt/output/hint tokens = `32.2 MB` vs `521.5 MB`).**
91. **Derive confidence-gating thresholds from break-even economics — never copy them across draft models:**
    $$p_{\text{be}} = \frac{c_{\text{draft}} + \Delta c_{\text{verify\_per\_tok}}}{v_{\text{accepted\_tok}}}$$
    - `0.8B` (`~28 ms / 46 ms`): $p_{\text{be}} \approx 0.61$ → `margin >= 1.1` (`sigmoid = 0.75`).
    - `4B` MTP (`~12 ms / 46 ms`): $p_{\text{be}} \approx 0.26$ → use `margin >= 0.65`, `cum_conf >= 0.24`, `k_cap = 12`.
92. **Pass `k - 1` (accepted drafts only, excluding the target's bonus token) to `draft_update_adaptive_k`.**
93. **Use exact early-mismatch 4B LM-head pruning (`B3` R20)** — precompute exact `draft_tok[b]` logits, then shrink `mv_lm_active_limit` to `b + 1` on first beating row.
94. **Probe `draft_tok[b]` + top-32 shortlist at row 0 (`0 B` extra RAM)** to trigger tail pruning immediately at row 0 instead of mid-vocab.
95. **Never trust synthetic Gaussian planted-winner tests for exact 0-ULP LM-head screening (`B1` R22B dead end).** Even 4-bit Q6_K-MSB (`146/210 = 0.695` bandwidth ratio, `363.5 MiB`) regressed real `Qwen3.5-4B` spec decode by `+18.8–22.7%` (`47876751109`) because real `d = 2560` hidden states have `||r||_2 * ||x||_2 ≈ 13–20` Cauchy-Schwarz slack, forcing frequent scattered Q6_K row reloads on top of the 4-bit scan. Keep R20's fused 4-row streaming `5-uop` Q6_K LM-head + `B3` early-mismatch pruning.
96. **Keep `Q6_K` for 4B MTP weights (do NOT drop to `Q4_K` or `Q4_K_M` on Qwen3.5-4B — Round 23 empirical proof).** On `avx512-vnni`, even `Q4_K_M` (`78.70 MB`) added `+4` extra 4B verifies (`103 → 107`, `+720 ms`), and pure `Q4_K` (`67.89 MB`) added `+7` verifies (`103 → 110`, `+1,260 ms`), wiping out the `~300–450 ms` MTP bandwidth savings (`29.40s` `Q6_K` vs `30.98s` `Q4_K_M`).
97. **Keep `spec_prune_start = 1` on grammar-constrained steps (`main.c:1236`).**
98. **A/B test MTP hidden-state chaining (`normed_buf` vs pre-norm `x_buf`) on real prompts before switching.**
99. **Pass schema/tool draft hints into `init-sampler` (`30945fb`).**

---

## Phase 7 — Host Serve, Tokenizer IPC & Eliminating Model Hardcoding (Steps 100–113)

100. **Centralize per-family host config into a `ModelFamilyProfile` abstraction** before onboarding a 3rd family so `serve.py`, `stage.mts`, `guest.mts`, and `publish-oci.mts` stop hardcoding Qwen3.5 dimensions, KV slice math, `VOCAB = 248320`, `</think> = 248069`, XML tool tags, and `stop_ids = {1,50,106,248044,248046}`.
101. **Query `TokenizerProcess` at startup for model-derived token IDs** (`vocab_size`, `llama_vocab_is_eog` stop IDs, `endoftext_id`, `end_think_token_id`, reasoning delimiters) instead of hardcoding IDs in `serve.py` and `tokenizer/main.cpp`.
102. **Keep one warm persistent KVM guest alive across HTTP requests (`serve.py`).**
103. **Pre-boot `TokenizerProcess` via `--range0-ready` + `--wait-for-stage-file` (`A3` R22A).** `download-model.py` writes directly to `model.gguf` and touches `--range0-ready` once Range 0 (`32–64 MiB`, containing the full GGUF header + vocab) completes at `t ≈ 0.3s`, hiding `~0.85s` of vocab parsing 100% behind the remaining download!
104. **Always pass `--pidfile` to `serve.py` and signal/wait on the `$USER`-owned Python PID.** Non-root `kill -0` on a `sudo`-owned PGID leader fails with `EPERM` at iteration `0` before async prefix flushes complete.
105. **Cache `aiah-metal-tokenizer` separately (`aiah-metal-tok-v1-<tok_sha>`).**
106. **Support both OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` natively** (`serve.py` + `src/shim/server.mts`).
107. **Keep `prepare.sh` runtime deps minimal (`aiah-rt-v2`: only `@sinclair/typebox` + `@socketsecurity/lib`)** and lazy-import heavy optional tools (`rolldown`, `5371345`).
108. **Use HTTP/1.1 keep-alive pooling (`download-model.py`) with `--group-ranges 2`** (`53` vs `106` Range GETs).
109. **Vectorize `mtp-pack.c` with runtime-dispatched AVX-512 / AVX2 + `mmap` (`1,359 ms → ~100 ms`).** Always compile with `-fno-math-errno -fno-trapping-math` and avoid `avx512dq`-only instructions so the cached binary works on every AVX-512F runner.
110. **Size `weights-dir.sh` tmpfs safely for pull vs pack modes:** `128 MiB` draft tmpfs when pulling pre-packed 6-field `mtp.bin` from GHCR Layer 2 (`256 MiB` RAM freed), vs `384 MiB` when `AIAH_METAL_BUILD_RELEASE=true` / `AIAH_METAL_STAGE_MTP_SHARDS=true` packs raw BF16 shards.
111. **Guard `serve.py` cancellation via `PrefixCacheState`** so cancelled requests never commit partial state.
112. **Verify `/health` and `/input_tokens` readiness with bounded polling.**
113. **Keep `test/scripts/test_metal_serve.py` and `test/scripts/test_metal_guest.py` green** on every host change.

---

## Phase 8 — Build System, Direct GHCR OCI Layer 2, Weight Coupling & CI Security (Steps 114–123)

114. **Compile the bare-metal kernel across 3–4 parallel `clang -O3` TUs (`release.mts` with `Promise.all`)** and auto-detect preinstalled GNU `ld`/`objcopy` (no `apt-get install lld`), cutting `Prepare`'s compile time from `10–14s` → `~3–4.5s`.
115. **Gate legacy draft engines behind `#if AIAH_ENABLE_LEGACY_DRAFT` (default `0`).**
116. **Use direct GHCR OCI v2 push (`publish-oci.mts`) and pull (`guest.mts`) — zero Docker daemon:**
     - **Layer 0** (`tar+gzip`, `~90 KB`): `aiah-metal.elf`, `LICENSE*` (incl. `LICENSE-qwen`), `model.sha256`, `mtp.sha256`, `mtp.pin.sha256`.
     - **Layer 1** (`tar+gzip`, `~3 MB`): `/usr/local/bin/aiah-metal-tokenizer` (`HEAD`-deduped on push, skipped on pull on `aiah-metal-tok-v1` hit).
     - **Layer 2** (**uncompressed `application/vnd.oci.image.layer.v1.tar`**, `98.98 MB`): `mtp.bin` (`HEAD`-deduped on push = `0 ms` on kernel-only publishes, zero gzip CPU, pulls from Azure-local GHCR in `~0.3s`).
117. **Enforce code-as-law 6-field `guest.pin` coupling (`verifyWeightPinCoupling()` in `stage.mts` + `guest.mts`).** Changing `model.pin` or `mtp.pin` without running `publish-metal` and updating `guest.pin` throws `PinCouplingError` immediately.
118. **Keep `publish` as a separate least-privilege CI job (`gemma-boot.yml`).** `metal` holds only `packages: read`; `publish` holds `packages: write` + `concurrency: gemma-metal-publication`. Pass `compression-level: 0` to `actions/upload-artifact` so `99 MB` incompressible `mtp.bin` transfers at wire speed.
119. **Use fast `curl | tar` tarball fetch in `metal` and `review` jobs** (instead of `actions/checkout`, `-1.5s`).
120. **Hoist `metal-prefix-v4` restore into `Compare`** so it downloads during the idle-NIC parity phase (`-3.15s` free).
121. **Optimize `Compare` (`check/index.mts`) without reducing coverage:** reorder `prefix` (`129` tok, `save=128`) before Case 0 (`517` tok, `-1.4s`), set `AIAH_CONTEXT=2048` (`-0.4s`), and use `stride=64` (`129` tok, `interruptAt=64`) for the cold `SIGTERM` crash-recovery proof (`-2.0s`).
122. **Overlap `tokenizer.test.mts` with `serve.py` startup and run independent `save.mts` cache uploads in parallel.**
123. **Check `.gitignore` allowlist whenever adding new files.** Aiah's `.gitignore` ignores files by default (`*` on line 2); explicitly allow new directories/patterns (e.g., `!/agents/**/*.md`, `!/patches/smolmaxxing/LICENSE-*`, `!/docs/*.md`) or check with `git check-ignore`.

---

## Phase 9 — Browser WebGPU Mirror & Gemma 4 Upgrade Checklist (Steps 124–133)

### Browser WebGPU Mirror (`src/browser/`)

When onboarding any new model family, mirror it cleanly across all 5 browser touchpoints: 124. **`src/browser/gguf.mts`**: Register any new `GGML_TYPE_LAYOUTS` (currently 7 types: `F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q6_K`), replace binary `arch.startsWith('gemma')` ternary (`gguf.mts:554`) with an explicit `Record<string, ArchDefaults>` map, and handle 3D `[d0, d1, n_experts]` tensor buffer sizing in `planTensorBuffers()` (`gguf.mts:441`). 125. **`src/browser/webgpu/shaders.mts`**: Add WGSL compute shaders for any new quantizer (`Q4_K`, `BF16`, etc.) and layer ops (MoE router/top-k, sliding-window attention, logit soft-cap). 126. **`src/browser/webgpu/backend.mts`**: Replace binary `isGemma` dispatch (`backend.mts:387-409`) with dynamic matvec shader selection from `header.tensors[].ggmlType` and layer dispatch from `config` capabilities. 127. **`src/browser/webgpu/decode.mts`**: Size KV/recurrent buffers from `config.headDim` (NOT `embeddingLength / headCount` — for Qwen3.5-4B that computes `160` instead of `256`!) and actual full-attention layer count (`8` vs `32`), allocate DeltaNet/SSM buffers, and wire full transformer layer dispatch. 128. **`src/browser/webgpu/tokenizer.mts`**: Dispatch `formatChatMessages()` (`tokenizer.mts:354-363`) and BOS/EOS defaults (`456-469`) by GGUF architecture/metadata rather than hardcoding Qwen3.5 ChatML (`<|im_start|>`, `248044`/`248046`).

### Bringing `gemma4.c` Up to the Round-22 Floor (Reusable Template)

129. **Quantization SIMD (`quant.h`)**: Implement AVX-512 VNNI + AVX2 4-row & batched kernels for `Q4_0` (currently 100% scalar; `act_q4_sum8` is already precomputed in `prepare_q8_0`!) and `BF16` (currently 100% scalar).
130. **Single-Epoch Persistent SMP (`gemma4.c`)**: Collapse `~352` `run_parallel_tid` launches/token into 1 persistent worker loop with `smp_barrier_reset()`; precompute RoPE `inv_freq[]` once at `model_index()`; parallelize RMSNorm, 8-head attention, fused GeGLU, PLE scaling, and parallel logit soft-cap.
131. **Shared EOS & `matvec_lm_head`**: Replace hardcoded `248044u`/`248046u` in `quant.h` with `model_end_of_generation(id)`, switch `gemma4.c` LM head to `matvec_lm_head` + `write_logits=0`, and parallelize `g_embeddings`/`g_per_projection` faulting at `2 MiB` stride.
132. **Tier-2 Batch, RAM Slots & Spec Verify**: Implement `model_forward_batch[_last_logits_cp]`, `model_checkpoint_slot`, and `model_forward_batch_spec` behind capability flags in `main.c` so Gemma 4 automatically unlocks 0-ms grammar + n-gram speculation immediately.
133. **Multi-TU & Host Profile**: Enable `AIAH_MULTI_TU` for Gemma 4 in `config.h` and register Gemma 4's KV/sliding-window profile in `ModelFamilyProfile`.

---

## Phase 10 — Debugging, Bisect & Triage Runbooks (Steps 134–145)

### Runbook 1: Bisecting a 1-ULP / First-Diverging-Token Parity Failure

134. **Reproduce against live `llama-server`** to capture `{ prompt, isa, guest, reference }`:
     ```sh
     AIAH_CONTEXT=2048 AIAH_REQUIRE_KVM=true AIAH_REQUIRE_SMP=true AIAH_METAL_VCPUS=4 \
       AIAH_METAL_KVM_BIN="$AIAH_METAL_KVM_BIN" \
       node scripts/boot/metal/check/index.mts "$GUEST_DIR" http://127.0.0.1:8402
     ```
135. **Check accidental FMA contraction (`-ffp-contract=off`) & `use_avx512_dual_fma == 0`:**
     ```sh
     llvm-objdump -d "$GUEST_DIR/aiah64.elf" | grep -E 'vfmadd|vfnmadd|vfmsub' | head -n 40
     ```
136. **Compile a pure-scalar `-DAIAH_HOST_TEST=1` bisect harness** (leverages `#ifdef AIAH_HOST_TEST` in `core.h`, `quant.h`, `qwen35.c`, `qwen35_mtp.c`):
     ```sh
     clang -O2 -ffp-contract=off -fno-math-errno -fno-trapping-math \
       -DAIAH_HOST_TEST=1 -DAIAH_MODEL_FAMILY=1 -DMODEL_CONTEXT=2048u \
       -I scripts/boot/metal/kernel /tmp/bisect_harness.c -o /tmp/bisect_harness -lm
     ```
     _(`AIAH_HOST_TEST=1` disables SIMD to give a pure scalar reference. To verify AVX-512/AVX2 microkernels on Linux x86-64, compile a standalone micro-test with `-mavx512f -mavx512bw -mavx512vl -mavx512vnni -ffp-contract=off` and assert `memcmp(&simd_val, &scalar_val, 4) == 0` on random + real blocks.)_
137. **Bisect layer-by-layer**: Print L2 norm + first 4 floats (`%.9g` + hex `as_u32()`) after embedding lookup, each `attn_norm`, attention/SSM output, `post_attention_norm`, FFN output, `output_norm`, and top-5 logits. Check in priority order: (1) `Q8_K`/`Q8_0` signed-max/rounding, (2) `+1.0f` RMSNorm offset, (3) RoPE pairing / `rotary_dim`, (4) FP32 block-reduction reassociation, (5) checkpoint restore offset drift.

### Runbook 2: Disassembly, Spill, `.bss`, and Dead-Symbol Hygiene

138. **Check `.bss` and total Low RAM (`end_of_bss < 0x03800000` = `56 MiB`, enforced by `guest.ld:8`):**
     ```sh
     llvm-readelf -S "$GUEST_DIR/aiah64.elf"
     llvm-size "$GUEST_DIR/aiah64.elf"
     llvm-nm --size-sort --reverse-sort --print-size "$GUEST_DIR/aiah64.elf" | head -n 30
     ```
139. **Verify zero cross-family dead symbols (both commands MUST return 0 lines):**
     ```sh
     llvm-nm "$QWEN_DIR/aiah64.elf"  | grep -iE 'gemma|ple_|geglu|q4_0|bf16|swa'
     llvm-nm "$GEMMA_DIR/aiah64.elf" | grep -iE 'qwen|deltanet|ssm_|q6_k|q4_k|mtp_|swiglu'
     ```
140. **Check hot kernels for vector register spills (`vec_spills == 0`) and inner calls (`calls == 0`):**
     ```sh
     FN=dot_q6_k_4rows_spec_u8_avx512_vnni
     llvm-objdump -d --disassemble="$FN" "$OBJ_FILE" > /tmp/fn.asm
     grep -E 'vmov(ups|aps|dqu|dqa|dqu8|dqu32|dqu64).*\(%rsp\)' /tmp/fn.asm | wc -l
     grep -E '\bcallq?\b' /tmp/fn.asm | wc -l
     grep -E 'sub[lq]?\s+\$0x[0-9a-f]+,\s*%rsp' /tmp/fn.asm
     ```

### Runbook 3: Computing Exact Safetensors Byte Ranges for a New `mtp.pin`

141. **Locate `mtp.*` tensors in `model.safetensors.index.json`:**
     ```sh
     curl -fsSL "https://huggingface.co/${REPO}/resolve/${COMMIT}/model.safetensors.index.json" \
       | python3 -c 'import json,sys; wm=json.load(sys.stdin)["weight_map"]; print("\n".join(f"{v}\t{k}" for k,v in sorted(wm.items()) if k.startswith("mtp.")))'
     ```
142. **Fetch ONLY each shard's 8-byte header length + JSON header** via HTTP `Range` to compute exact `abs_start = 8 + hdr_len + lo`, `abs_end = 8 + hdr_len + hi - 1`, `byte_len = abs_end - abs_start + 1`, and each tensor's `shard_rel_off = data_offsets[0] - lo`:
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
143. **Fetch each contiguous slice, hash it, and wire all 4 coupled files:**
     ```sh
     curl -fsSL -H "Range: bytes=${START}-${END}" "https://huggingface.co/${REPO}/resolve/${COMMIT}/${SHARD}" -o /tmp/shard.bin
     wc -c /tmp/shard.bin && sha256sum /tmp/shard.bin
     ```
     Update `scripts/smolmaxxing/mtp.pin`, `mtp-pack.c` (`SHARD*_EXPECTED_BYTES` + `rel_off`), `stage.mts` (`mtpExpectedBytes`), and `<family>_mtp.c`, then run `publish-metal` and update `scripts/boot/metal/guest.pin`.

### Runbook 4: Diagnosing CI Wall-Clock Regressions from `metal-generation` Telemetry

144. **Inspect exact `metal-generation {...}` keys (`serve.py:2757-2785`):**

| Bottleneck             | Exact Formula (`metal-generation` JSON)                          | Healthy Baseline (Qwen3.5-4B, 4-vCPU AVX-512)                        | Regression Signature & Fix                                                                                                                               |
| ---------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Prefill / TTFT**     | `first_token_ms / prefill_suffix_tokens`                         | `~6–8 ms/tok` batched (`>=16` tok); `~150–250 ms` on 1-tok hit       | `prefill_suffix_tokens == input_tokens` (prefix miss) or `+80 ms` step jump (2nd weight pass / mid-batch checkpoint regression).                         |
| **Prefix Cache**       | `reused_prefix_tokens`, `reuse_slot`, `prefix_mismatch_at`       | Call 1: `reused_prefix_tokens >= 544`; tool turns: `reuse_slot >= 1` | `reused_prefix_tokens == 0` → check `metal-prefix-v4` cache hit, `PREFIX_CACHE_ABI`, or `prefix_mismatch_at` (template drift).                           |
| **Decode Speed**       | `(total_ms - first_token_ms) / max(output_tokens - 1, 1)`        | `~45–52 ms/tok` novel `<think>` with MTP (`~140–170 ms` unspec)      | Jump to `~150 ms/tok` → check `isa` (AMD EPYC AVX2 vs Xeon AVX-512) or missing `draft_events` (`mtp.bin` failed to load).                                |
| **MTP Acceptance**     | `draft_accepted / draft_drafted`, `draft_drafted / draft_events` | `0.75–0.85` acc, `avg_k = 5–8`                                       | `~0.50` acc on Call 1 → MTP KV+`last_h` not hydrated from `metal-prefix-v4`! `avg_k < 4` at `80%+` acc → thresholds too tight or `n==3` `cap_weak` trap. |
| **Host Sampler**       | `sample_ms / sample_events`                                      | `< 1 ms/event` (`write_logits=0` + top-512 heap)                     | `> 50 ms/event` → full 248k grammar scan triggered (check `is_pure_greedy`, `SAMPLER_ARGMAX_MAGIC`, `write_logits`).                                     |
| **Prepare / Download** | `Prepare` wall-clock vs `3,526 MB / NIC_MBps`                    | `~5.8–6.5s` download, `~0.3s` GHCR Layer 2 pull                      | `> 15s` → check `metal-prefix-v4` restore size (`>140 MiB` = redundant slot), `--range0-ready`, or `aiah-metal-tok-v1` miss.                             |

145. **Always compare same-ISA runs (`isa: "avx512-vnni"` vs `"avx2"`)** before concluding a kernel regressed or improved.

---

## Phase 11 — Pre-Push Verification Commands & Graveyard (Steps 146–164)

### Pre-Push Local Verification Commands (Steps 146–153)

146. **Compile-only check for BOTH families (no 3.5 GB download!)** by calling `buildGuest()` directly:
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
147. **Compile & test `mtp-pack.c` and `fuzz-kvm-elf.c` (on Linux):**
     ```sh
     cc -O3 -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror -pthread \
       scripts/boot/metal/build/mtp-pack.c -o /tmp/aiah-mtp-pack -lm
     # On Linux x86-64:
     nice -n 19 gcc -O1 -fsanitize=address,undefined -Wall -Wextra \
       scripts/boot/metal/fuzz-kvm-elf.c -o /tmp/fuzz-kvm-elf && /tmp/fuzz-kvm-elf
     ```
148. **Run metal & smolmaxxing Vitest suites, typecheck & linters:**
     ```sh
     pnpm exec vitest run test/unit/scripts/metal test/unit/scripts/smolmaxxing test/unit/boot/metal-oci-coupling.test.mts test/integration/metal/serve-fuzz.test.mts
     pnpm exec tsc --noEmit
     ```
150. **Validate shell scripts & GitHub Actions workflow YAML:**
     ```sh
     bash -n .github/actions/prepare-gemma/prepare.sh scripts/boot/metal/setup-kvm.sh scripts/boot/weights-dir.sh
     python3 -c 'import yaml; yaml.safe_load(open(".github/workflows/gemma-boot.yml"))'
     ```
151. **Inspect `git status` and `git check-ignore`** to verify new files are tracked and unrelated dirty files (`pnpm-lock.yaml`, `pnpm-workspace.yaml`) remain untouched.
152. **Run the CI publish → pin → benchmark loop:**
     ```sh
     gh workflow run gemma-boot.yml -f sweep=publish-metal
     # After green publish: update scripts/boot/metal/guest.pin, commit & push, then:
     gh workflow run gemma-boot.yml -f sweep=review
     ```
153. **Record exact step timings (`gh run view <id> --json jobs`) and `metal-generation` telemetry** before starting the next round.

### Graveyard of Proven Dead Ends (Steps 154–174 — DO NOT RE-TRY WITHOUT NEW EVIDENCE)

154. **`use_avx512_dual_fma = 1` in 4B target Q6_K (`00d7753`)**: Splitting FP32 accumulation across 2 interleaved lanes adds 1–3 ULP drift; passes 517-tok prefill parity yet silently flips a 256-token reasoning verdict. **Keep permanently `0`.**
155. **1-bit, 2-bit, 4-bit Q6_K-MSB, SVD, or Cluster-MIPS Cauchy-Schwarz exact 0-ULP LM-head screening in $\mathbb{R}^{2560}$ (`5ad8deb` / `47876751109`)**: Because $\sqrt{2560} = 50.6$, even 4-bit Q6_K-MSB (`146/210 B = 0.695` bandwidth ratio, `363.5 MiB` DRAM) leaves `||r||_2 * ||x||_2 ≈ 13–20` logit slack on real `Qwen3.5-4B` hidden states (vs `99%` on synthetic planted-winner vectors), causing scattered exact Q6_K row fetches on top of the 4-bit scan and `4×` more `batch_n=13` activation reloads than R20's fused 4-row `5-uop` Q6_K kernel (`+301/+354 ms` / `+18.8–22.7%` on Calls 5–6).
156. **`Q4_0` quantization for MTP weights**: Exact same `144 B / 256` footprint as `Q4_K`, worse accuracy, and scalar-only in `quant.h`. Use `Q6_K` or `Q4_K` only.
157. **Persisting prefix-subset RAM slots alongside Slot 0**: Bloated `metal-prefix-v3` `125 → 191 MiB` and triggered a `22.2s` restore stall (R21A). Always deduplicate with `_is_prefix_of_persisted_slot0()`.
158. **`MADV_POPULATE_READ` on draft weights during warm-guest boot**: Stalled warm-guest startup; lazy tmpfs faulting is faster.
159. **Polling `kill -0` on a `sudo`-launched PGID leader**: Fails with `EPERM` for non-root `$USER`, exiting shutdown wait loops on iteration `0` before async prefix flushes finish. Always use `--pidfile`.
160. **Blind disk-restored prefixes without MTP KV persistence**: Drops MTP acceptance `75–85% → 51.8%` (`+4.4–5.3s`) and contaminates RAM slot 3 into the `n == 3` `cap_weak = 3` trap (`+250 ms × 2`).
161. **Unaligned AP trampoline `jmp` (`8382ee7`)**: Violates 16-byte SysV ABI and `#GP`-faults on aligned SIMD instructions. Always enter C via `call`.
162. **Externalizing `@sinclair/typebox` helpers or running full `pnpm install` in `review`**: Increases import/startup time (`docs/perf/design.md`). Keep minimal `aiah-rt-v2` deps and lazy-import optional build tools.
163. **1-row `bi`-inner `b_step = 128` AVX-512 VNNI prefill GEMM (`B2`, `5ad8deb` / `47876751109`)**: Replacing 2-row `bi`-outer tiled GEMM with 1-row `bi`-inner doubled activation loads per row and streamed `nb * batch_n * 256 B` (`174–627 KiB >> 48 KiB` L1d) through L1d on every single row, regressing prefill TTFT by `+18.5%` (Call 2), `+28.7%` (Call 3), and `+31.0%` (Call 4). Keep `bi`-outer L1d-resident activation tiling + 2-row weight-shared microkernels.
164. **Moving 4B MTP confidence gating off `0.65 / 0.24` (`0.94` decay) in EITHER direction (`5ad8deb` / `47876305959` & `dd7b2c4` / `47879620406`)**: Empirical 3-point U-curve on CI:
     - **Tighter (`0.85 / 0.28`)**: truncated valid chains, adding `+13` verifies on `avx2-f16c` (`+5.2%`) and `+2` on `avx512-vnni` Call 1.
     - **Baseline (`0.65 / 0.24`, `0.94` decay)**: global minimum (`25.28s` across deterministic Calls 1+2+3+5+6, `173/270 = 64.1%` Call 1 acc).
     - **Looser (`0.35 / 0.14`, `0.95` decay)**: `+4.5%` slower (`26.43s` across Calls 1+2+3+5+6; Call 1 `14.24s → 15.14s`) because `+121` extra self-chained drafts (`270 → 391`) yielded only `+2` extra accepted tokens (`1.65%` marginal acceptance due to self-chain drift).
165. **Quantizing Qwen3.5-4B MTP weights to `Q4_K` (`67.89 MB`, `47897513578`) or Mixed `Q4_K_M` (`78.70 MB`, `47898691634`)**: Monotonic `avx512-vnni` verify-count degradation vs `Q6_K` (`98.98 MB`): `103` (`Q6_K`) → `107` (`Q4_K_M`, `+4` verifies, `29.40s → 30.98s` / `+5.4%`) → `110` (`Q4_K`, `+7` verifies). Because each extra 4B spec-verify costs `~180 ms` while `20–31 MB` less MTP traffic saves only `~1.0–1.2 ms/draft`, `+3` extra verifies erases 100% of the bandwidth savings. Keep `Q6_K` default for 4B MTP (`--q4km`/`--q4k` retained as CLI options in `mtp-pack.c`).
166. **Order A-first Tree-2 speculative verify on Qwen3.5-4B-MTP (`e0c0dad` / `47941009040`, reverted in `b4543f4`)**: Verified 100% 0-ULP bit-exact on first CI run, but regressed normalized `avx512-vnni` latency by `+18.1%` (Call 1), `+14.4%` (Call 2), and `+9.4%` (Call 3). Across all 85 draft events in Calls 1–3, `+202` extra drafted tokens (`306→454`, `122→159`, `62→77`) yielded only `+3` extra accepted tokens (`1.49%` marginal acceptance; `3.5%` empirical top-2 hit rate — well below even 0-MTP-step leaf-only break-even of `7.3%–10.3%`), while carrying alt slots through all 32 target layers and weakening B3 LM-head pruning when primary won. Keep linear confidence-gated MTP (`0.65 / 0.24`, `0.94` decay).
167. **Truncating Qwen3.5's packed ASCII MTP shortlist below `15,344` (`9a9bd7d` `8,192` cap, fixed in R26A `597b7cf`)**: Because `~80–90%` of Qwen3.5 `0..15,343` is ASCII English/code, an `8,192`-row cap fills up by raw ID `~9,500–10,500` and drops `~4,500` real reasoning tokens. Each resulting extra 4B spec-verify (`+180 ms` AVX-512 / `+350–380 ms` AVX2) dwarfs the `-0.68 / -1.07 ms/draft` Pass-1 bandwidth saving (causing `+2` verifies on AVX-512 and `+2.4s` Call-1 regression on AVX2). Always keep `15,344`-row packed ASCII+punctuation shortlist (`llama_token_to_piece`), which is a strict superset reaching raw ID `~18,000–20,500` at identical `32.22 MB` bandwidth (`spec_events: 71 → 68` AVX-512, `67` AVX2).
168. **Switching 1-token MTP (`mtp_forward_1tok_worker`) from `i8` to `u8` activations, or self-chaining MTP on pre-norm `x_buf`**: `llvm-mca` proves `i8` (`bsums[16]` reused) is **`24.2%` faster on Ice Lake** (`19.59` vs `24.33 cyc/blk`) and **`40.7%` faster on Zen 3** (`21.57` vs `30.34 cyc/blk`) for `n=1` because `u8` cannot amortize `128 * sum(w)`; and Qwen3.5's official MTP architecture trains `pre_fc_norm_hidden` on post-`output_norm`/`final_norm` `normed_buf`. Keep both unchanged.
169. **Intel `vpxord + vpdpbusd + vpsubd` in AVX-512 Q6_K (`8869e00` / `48171645315`, reverted in `e6a7e30`)**: `llvm-mca` models 512-bit `vpsubd zmm` on Port 1 (`0.33` RThroughput), predicting `-5–10%` on Ice Lake-SP; on real Ice Lake-SP / Sapphire Rapids silicon, Port 1 is disabled for 512-bit ZMM operations, so `vpsubd zmm` contends on `{P0, P5}` alongside `vpdpbusd` and regressed `us-west-2` prefill (`904 → 994 ms`, `+9.8%`) and `517`-tok prefill (`5,296 → 5,885 ms`, `+11.1%`). Keep R27C's `u8` `vmovdqa64` kernel.
170. **AVX-512 `Quad-i8` 4-row `MEM-bx` Q6_K (`384 B` slots + `volatile vmovdqa64` + `b_step = 64`, `54e569a` / `48200073679`, reverted in `e6a7e30`)**: Verified 100% 0-ULP on silicon and predicted `-14%..-16%` by `llvm-mca`, but dropping `b_step: 96 → 64` split `69`-tok Call 4 prefill into two `3 GB` weight passes (`1,001.6 ms`) and `4× volatile` `vmovdqa64` loads + `1.5×` L1d footprint saturated 2-HT Load ports on Ice Lake-SP (`30.27s` vs `26.93s` R27C, `+12.4%`). Keep `256 B` `u8` activations and `b_step <= 96u`.
171. **Post-MTP `extend_mtp_with_ngram` tail continuation (`8b3c08e` / `48184761763`, reverted in `e6a7e30`)**: Appending n-gram matches after MTP stopped early inflated `draft_drafted` (`333 → 404` on Call 1, `63 → 102` on Call 4) and pushed `batch_n` past `16`, regressing Call 4 by `+1.2s` and Call 1 by `+0.75s`. Keep natural `</think>` hint splicing only.
172. **Unroll-disabled `for (pair = 0..1)` inside `bi` + 7-way `switch (batch_n)` hoisting in AVX-512 `spec` (`a85e428` / `48225441712`, fixed in `929c198`)**: Bloated `dot_q6_k_4rows_spec_u8_strided_avx512_vnni` (`1,440 → 3,372` insns) and `dot_q8_0_4rows_spec_strided_avx512_vnni` (`1,348 → 3,021` insns) with **20 ZMM vector spills** and `+9–17%` regression on `batch_n = 2..16`. Always inspect `llvm-objdump` for `vec_spills == 0` on every `spec` microkernel edit.
173. **Using `1 KiB` `Q6kAvx2PairBlk` unpack buffer for `batch_n <= 16` on AVX2 (`a85e428` / `48227598290`, fixed in `0475e87`)**: Writing/re-reading 32 YMM stores + 32 YMM loads per 2 rows/block amortizes cleanly at **`batch_n >= 17`** (`dot_q6_k_tile_batch_avx2`, pushing Calls 5–6 sub-2s to `1.93s`!), but regresses `batch_n = 2..16` by **`+10–25%`** (AVX2 Calls 2 & 4). Keep register-direct `q6k_avx2_2rows_u8_quarter` for `batch_n <= 16` and `Q6kAvx2PairBlk` exclusively for `batch_n >= 17`.
174. **Writing `prepare_q8_0_batch_slice` / `prepare_q8_k_batch_block` in-place inside `kh`/`kvh`-fused workers (`0475e87` / `48230516046`, fixed in `fdb7e77`)**: When `deltanet_batch_fused_worker` and `full_attn_heads_worker` compute QKV/gate/beta/alpha projections concurrently per head, writing `act_q8_0_t_*` or `act_q8_k_batch` in-place clobbers the input activation buffer still being read by other heads (`kh >= 1` / concurrent `kvh`). Fix with **zero extra barriers and zero extra `.bss`** by reading flat `act_q8_0_batch` for single-row `ssm_beta`/`ssm_alpha` and writing `attended` Q8_K into the alt bank swapped at the barrier (`smp_barrier_reset_swap_q8k_batch`).
