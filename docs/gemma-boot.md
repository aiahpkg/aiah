# Bare-metal boot

The **Boot Gemma on metal** workflow runs our pinned bare-metal guest (`aiah-metal.elf`, built for Qwen3.5-4B `Q6_K`) by default. Pullfrog uses `metal` for focused reviews, prose checks, dep checks, and supervised repair with standalone OpenCode v2. Pick `runtime: llama-server` for the Pullfrog repair path on `llama-server`. General Pullfrog tasks default to the patched server and can opt into `runtime: metal`. Setting `AIAH_RUNTIME_IMAGE` keeps auto-review jobs on that server image.

## Run Qwen3.5-4B directly on x86

The `metal` guest boots Qwen3.5-4B `Q6_K` (`3.28 GiB`) in 64-bit long mode. On Linux x86-64 with `/dev/kvm` and `aiah-kvm` (`AIAH_METAL_KVM_BIN`), it boots on our native KVM runner. Otherwise it falls back to QEMU (`qemu-system-x86_64`, or `AIAH_METAL_VMM=qemu`). The VMM maps the pinned GGUF read-only at `MODEL_BASE = 4 GiB` (`0x100000000`–`8 GiB`) above the PCI hole. It maps `1,984 MiB` of writable state and KV cache RAM at `64 MiB`–`2 GiB`. Tensors are read right in place with no address wraparound.

The kernel lives in `scripts/boot/metal/kernel/`. Shared files (`config.h`, `core.h`, `quant.h`, `main.c`) support `qwen35` (default, `AIAH_MODEL_FAMILY=1`) and `gemma4` (optional, `AIAH_MODEL_FAMILY=2`) via `AIAH_METAL_MODEL_FAMILY=qwen35|gemma4`. Building with `-ffunction-sections -fdata-sections -Wl,--gc-sections` drops all unused code from the other model family. See the [Bare-Metal Kernel Foundation guide](../scripts/boot/metal/kernel/README.md) for the Qwen3.5 vs. Gemma 4 breakdown, the 9-symbol contract, and how to add a new model family.

Without KVM, the guest uses 1 CPU. With KVM, `AIAH_METAL_VCPUS` accepts `1` to `4` and defaults to `4` (capped at host CPUs) to split matrix rows, DeltaNet heads, and GQA heads across cores. The guest uses AVX-512 VNNI (`vpdpbusd` on `Q6_K`/`Q8_K`) when present, and falls back to AVX2/FMA/F16C. Qwen3.5-4B has 32 hybrid layers: 24 Gated DeltaNet layers (`conv1d + SiLU`, `Q8_0` weights, fixed 50.25 MiB state) mixed with 8 gated GQA full-attention layers (partial NeoX RoPE on 64/256 dims, fp16 KV cache), SwiGLU FFN, and a tied `Q6_K` LM head (`248,320` vocab).

The prebuilt guest lives on GHCR at `ghcr.io/aiahpkg/aiah-llama:gemma-metal`. The launcher pulls the pinned digest from `scripts/boot/metal/guest.pin` and checks the SHA-256 of both `aiah-metal.elf` and the host tokenizer. Weights (`scripts/smolmaxxing/model.pin`) download separately.

To start from scratch, log Docker in to read the package, and install Node, Python, and `aiah-kvm` or QEMU:

```sh
node scripts/boot/metal/guest.mts fetch /tmp/aiah-metal
printf '248045,846,198,17,488,220,17,284,248046,198,248045,74455,198,248068,198,248069,271\n' | node scripts/boot/metal/guest.mts run /tmp/aiah-metal --tokens-stdin 3
```

`fetch` downloads the guest and verifies every pinned byte range. It copies the unaligned tail and maps the rest straight from the verified file on each boot. On Linux KVM, the launcher aligns that map to 2 MiB. Hosted metal jobs download straight into a private tmpfs with transparent huge pages when allowed. Locally, you can point the fetch folder at a tmpfs mounted with `huge=always`.

If the GGUF is already on disk, run `prepare /tmp/aiah-metal /path/to/model.gguf` instead of `fetch /tmp/aiah-metal`. This checks the full SHA-256. Keep the GGUF at that path. Every boot checks its file identity and timestamps.

The sample passes the ChatML token IDs for `2+ 2=` (with an empty think block) and asks for 3 greedy tokens (`760, 4087, 369`). The guest prints each token ID to serial out and stops at `<|endoftext|>=248044` or `<|im_end|>=248046`. You can pass token IDs on stdin with `--tokens-stdin` or as a comma list arg. The guest supports up to 32,768 positions per boot with fixed DeltaNet state and an 8-layer GQA KV cache. Its machine code matches the exact digest in `scripts/smolmaxxing/model.pin`. The host prefers KVM (`aiah-kvm`, then QEMU) and falls back to software emulation. Set `AIAH_REQUIRE_KVM=true` for fair speed tests.

The default workflow checks a 3-token reply using only the prebuilt guest. Release builds also compare every token against the pinned server across 3 prompts (normal stop and forced continuation). Run that check locally against a running `llama-server`:

```sh
node scripts/boot/metal/check/index.mts /tmp/aiah-metal http://127.0.0.1:8402
```

## Serve Aiah and Pullfrog with metal

The metal runtime serves Aiah's local chat API using the pinned Qwen3.5-4B `Q6_K` weights. The guest runs inference. A host binary loads the GGUF vocab and chat template, formats messages, enforces the `<= 256` thinking cap (inserting `</think>\n\n` before structured grammar starts), and parses native tool calls. Actions downloads both binaries from GHCR and runs the adapter when `runtime: metal` is set.

On Linux x86-64, prepare the guest and start the server:

```sh
node scripts/boot/metal/guest.mts prepare /tmp/aiah-metal /path/to/model.gguf
node scripts/boot/metal/serve.mts --model /path/to/model.gguf \
  --guest-dir /tmp/aiah-metal --tokenizer-bin /tmp/aiah-metal/aiah-metal-codec \
  --port 8403 --context 32768
```

Point Aiah at `AIAH_LLAMA_URL=http://127.0.0.1:8403`. Clients can keep using the `llama-server` model name. One reply runs at a time. Between requests, the server compares formatted prompt token IDs. When prompts share a saved prefix, the guest reloads that checkpoint (all 24 DeltaNet states and 8 GQA KV caches) and only runs the new tail. Long prompts also save checkpoints every 1,024 tokens. If a client drops out and retries with the same tokens, it reuses the last complete checkpoint. Half-written checkpoints are thrown away. Checkpoints stay private to the server process unless `AIAH_METAL_PREFIX_CACHE_DIR` is set to share them across restarts. The first cold prompt runs in full. The `metal-generation` log records `reused_prefix_tokens` and `prefill_suffix_tokens`.

On macOS or other hosts, build the host tokenizer and pass it with `--tokenizer-bin`:

```sh
bash scripts/smolmaxxing/runtime.sh prepare /tmp/aiah-llama-src
node scripts/boot/metal/build/codec.mts /tmp/aiah-llama-src /tmp/aiah-metal-codec
```

To test the published guest with a safe diff and a streaming call, run **Boot Gemma on metal** with `review`, or run it locally:

```sh
node scripts/boot/metal/check/review.mts http://127.0.0.1:8403/v1
```

### Pullfrog rollout checks

General task runs must pass on both OpenCode client versions. The ordered-read canary checks the real tool order, the value read from the file, and our limits: 120s to first output, 180s total. Supervised repair has 3 minutes to propose a valid patch. On November 27, 2026, OpenCode v2 sent a retry-limit fix in 63.3s on the pinned guest. The validator re-ran the failing test and passed repo checks. [Hosted repair run](https://github.com/aiahpkg/aiah/actions/runs/46093307502)

On November 27, 2026, the single-core guest passed the focused boundary review, the harmless review, OpenAI and Anthropic tool calls, and the prose and dep automation clients. A 4,996-token repair prompt hit the 120s first-token limit. The 131,072-position memory check proves capacity; use client canaries to measure real speed.

## Rebuild the GHCR guest

Dispatch **Boot Gemma on metal** with `publish-metal`. It builds the guest, checks every token against the pinned server on KVM, runs the review and tool checks, and publishes the guest and tokenizer together. Copy the image digest and all checksums from the job summary into `scripts/boot/metal/guest.pin`, then dispatch `metal` to test the pull.

## Flows

Two main CI flows run on Node `27.0.0-alpha.0.2.0`:

- **External-User Flow** (`pullfrog.yml`): `prepare-gemma` -> `aiah serve` -> inlined `pullfrog` action.
- **Unit & Integration Testing Flow** (`ci.yml`): `pnpm run check`, `llama-cpp-conformance`, `agent-clients`, plus `gemma-boot.yml` for KVM guest checks.
