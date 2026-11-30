# Gemma boot

The **Boot Gemma on metal** workflow runs the pinned metal guest by default.
Pullfrog uses metal for focused reviews. Prose and dependency reviews also use
metal by default. Supervised repair uses standalone OpenCode v2 on metal.
Select `runtime: llama-server` for the Pullfrog repair path. General Pullfrog
tasks default to the patched server and can select `runtime: metal` explicitly.
An explicit `AIAH_RUNTIME_IMAGE` keeps automatic review jobs on that server image.

## Run Gemma directly on x86

The experimental `metal` guest boots Gemma 4 E2B in 64-bit long mode. On Linux
x86-64 with `/dev/kvm` and a configured `aiah-kvm` binary
(`AIAH_METAL_KVM_BIN`), the launcher boots via the native `/dev/kvm` VMM and
falls back to QEMU (`qemu-system-x86_64`, or `AIAH_METAL_VMM=qemu`). The VMM
maps the pinned GGUF into a 3.5 GiB guest address space and reads tensors in
place. Without KVM, the guest uses one CPU by default. On KVM,
`AIAH_METAL_VCPUS` supports `1` to `4` and defaults to `4` (clamped by host
CPUs) to run matrix rows in parallel. The guest uses AVX-512 VNNI when
available and falls back to AVX2/F16C. Before inference it touches the pages used
by dense weight matrices. During prompt processing it skips layers whose output
is unnecessary for later tokens. It processes up to `prefill_batch = 64` prompt
tokens together and writes each token's local attention state in order so older
tokens stay available until their last use. Global attention decodes each
stored half-precision value row once and shares it across the query heads.

The prebuilt guest is published to GHCR as `ghcr.io/aiahpkg/aiah-llama:gemma-metal`.
The launcher pulls the immutable digest in `scripts/boot/metal/guest.pin` and
checks the guest kernel and host tokenizer against their SHA-256 pins. Gemma weights are downloaded separately.

To start fresh, authenticate Docker for read access to the package and install
Node, Python, and `aiah-kvm` or QEMU:

```sh
node scripts/boot/metal/gemma.mts fetch /tmp/aiah-metal
printf '2,236778,900,236743,236778,578\n' | node scripts/boot/metal/gemma.mts run /tmp/aiah-metal --tokens-stdin 3
```

`fetch` retrieves the prebuilt guest while the downloader verifies every pinned range.
Once the download completes, it copies the unaligned tail and maps the rest
directly from the verified file on each boot. On Linux with KVM, the launcher
aligns this mapping to 2 MiB. The hosted metal workflow downloads directly
to a private tmpfs with transparent huge pages when memory and mount permissions
allow it. Local runs can use an existing tmpfs mounted with `huge=always`
as the parent of the fetch directory.

If the GGUF is already on disk, use `prepare /tmp/aiah-metal /path/to/model.gguf`
in place of `fetch /tmp/aiah-metal`. This verifies the full SHA-256. Keep the
file at its original path. Each launch checks its identity and timestamps.

The example supplies the token IDs for `2 + 2 =` including the beginning of
sequence and requests three greedy output tokens. The guest prints each ID to
its serial console and stops at an end-of-generation token. Token IDs can be
provided on stdin with `--tokens-stdin`; the previous comma-separated argument
form remains available. The guest accepts up to 131,072 input and decoding
positions per boot. The machine code and math specialize the exact model digest in
`gemma.pin`. The host chooses KVM (preferring `aiah-kvm` when configured, with QEMU as
fallback) and otherwise uses software emulation. Set `AIAH_REQUIRE_KVM=true` for
performance comparisons.

The default workflow checks a three-token answer using only the prebuilt guest.
Release builds also compare every output token against the pinned server across
three prompts, including normal stopping and forced continuation.
To run the same check locally against an existing llama-server:

```sh
node scripts/boot/metal/check/index.mts /tmp/aiah-metal http://127.0.0.1:8402
```

## Serve Aiah and Pullfrog with metal

The metal runtime serves Aiah's loopback chat endpoint using the pinned
Gemma weights. The guest runs inference. A host executable loads the GGUF
vocabulary and chat template, formats messages, and parses native tool calls.
The Actions job downloads both executables from the pinned GHCR image and
starts the adapter with `runtime: metal`.

On x86-64 Linux, prepare the image and start the service:

```sh
node scripts/boot/metal/gemma.mts prepare /tmp/aiah-metal /path/to/model.gguf
python3 scripts/boot/metal/serve.py --model /path/to/model.gguf \
  --guest-dir /tmp/aiah-metal --tokenizer-bin /tmp/aiah-metal/aiah-metal-tokenizer \
  --port 8403 --context 32768
```

Point Aiah at `AIAH_LLAMA_URL=http://127.0.0.1:8403`. Clients can keep the
existing `llama-server` model identifier. One generation runs at a time.
For successive requests, the server compares the formatted prompt token IDs.
When they share a saved prefix, Gemma resumes at that checkpoint and processes
the suffix. A long prompt also saves progress every 1,024 tokens. After a client
disconnects, its retry can reuse the last complete checkpoint if the token IDs
match. An interrupted copy is discarded. Checkpoints are private to the serving
process by default, and setting `AIAH_METAL_PREFIX_CACHE_DIR` enables
cross-run persistent prefix caching across server restarts. The first uncached
request processes the full prompt. The `metal-generation` log records
`reused_prefix_tokens` and `prefill_suffix_tokens` for each request.

On other host operating systems, build the tokenizer for the host and pass
the resulting executable to `--tokenizer-bin`:

```sh
bash scripts/smolmaxxing/runtime.sh prepare /tmp/aiah-llama-src
node scripts/boot/metal/build/tokenizer.mts /tmp/aiah-llama-src /tmp/aiah-metal-tokenizer
```

To exercise the published guest with a harmless diff and a streaming request,
dispatch **Boot Gemma on metal** with `review`, or run the same check locally:

```sh
node scripts/boot/metal/check/review.mts http://127.0.0.1:8403/v1
```

### Pullfrog rollout checks

General task runs must finish through both OpenCode client generations. The
ordered-read canary checks the actual tool sequence, the value from the file,
and the existing 120-second first-output and 180-second completion limits.
Supervised repair has a three-minute budget for a valid patch proposal. On
November 27, 2026, OpenCode v2 submitted a retry-limit fix in 63.3 seconds on
the pinned guest. The validator replayed the failing assertion and passed the
repository checks. [Hosted repair run](https://github.com/aiahpkg/aiah/actions/runs/46093307502)

On November 27, 2026, the single-core guest passed the focused boundary review,
the harmless review, OpenAI and Anthropic tool calls, and the prose and
dependency automation clients. A 4,996-token repair request reached the
120-second client deadline before its first token. The 131,072-position guest
memory check establishes capacity. Use the client canaries to measure latency.

## Rebuild the GHCR guest

Dispatch **Boot Gemma on metal** with `publish-metal`. It compiles the guest,
compares its generated tokens with the pinned server on KVM, and publishes the
guest and tokenizer together after the review and tool checks pass. Copy the
image digest and the guest, model, and tokenizer checksums from the job summary into
`scripts/boot/metal/guest.pin` and dispatch `metal` to test the registry pull.

## Flows

Two consolidated CI flows run on Node `27.0.0-alpha.0.2.0`:

- **External-User Flow** (`pullfrog.yml`): `prepare-gemma` -> `aiah serve` ->
  inlined `pullfrog` action.
- **Unit & Integration Testing Flow** (`ci.yml`): `pnpm run check`,
  `llama-cpp-conformance`, `agent-clients`, plus `gemma-boot.yml` for KVM guest
  checks.
