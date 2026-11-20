# Aiah’s smolmaxxing runtime

Aiah distributes [one combined patch](aiah.patch) and [build-time includes](includes/) containing Hyperion AI’s smolmaxxing TV-box changes and Aiah’s additions. Apply it once to the [pinned llama.cpp commit](../../scripts/repo/smolmaxxing/runtime.pin) using `scripts/repo/smolmaxxing/runtime.sh prepare NEW_DIRECTORY`. The script applies the patch and copies the includes into the source tree. The CPU sources include these files directly. The patch embeds the original MIT copyright and license notices, including Mohamed Rashad’s smolmaxxing notice. Keep these notices with redistributed copies.

Maintainers edit the small overlays below and track Hyperion through the [pinned submodule](../../upstream/smolmaxxing). Run `scripts/repo/smolmaxxing/runtime.sh generate` to refresh the combined patch and `scripts/repo/smolmaxxing/runtime.sh check` to verify it against its inputs.

The [v1.0.0 port](llama-v1-port.diff) adapts five files in Hyperion’s v0.8.0 patch during generation. It preserves the newer graph and model APIs, including state embeddings, rotary position handling, and shared-expert weight scales. Builds still apply only the combined patch.

## What Hyperion contributed

- **Lower memory during model loading.** After copying weights into a backend buffer, the Linux loader releases the corresponding mapped source pages. With the same Gemma 4 E2B binary, releasing those pages reduced cold peak memory from 3.87 to 2.96 GiB. Both cold repeats reproduced the difference. [Controlled experiment](https://github.com/jdalton/aiah/actions/runs/44632977572)
- **Optional ways to run models larger than available RAM.** Hyperion added disk-backed weight streaming, a mixture-of-experts pager, prefetching and a reusable repack cache. The validated Gemma configuration leaves explicit weight streaming off. [Hyperion’s implementation guide](https://github.com/hyperionaidev/smolmaxxing/blob/8d12bb17fd389c25f3c6167a5b73f93034d6324f/docs/how-it-works.md)
- **Device and model optimizations.** Hyperion added low-bit CPU kernels, guided matrix scheduling, pruned output heads for selected architectures, and device-specific tuning. Which paths execute depends on the hardware, model and quantization. [Full upstream patch](https://github.com/hyperionaidev/smolmaxxing/blob/8d12bb17fd389c25f3c6167a5b73f93034d6324f/patches/llama.cpp-v0.8.0-tvbox.patch)

## What Aiah adds

| Overlay, in application order                      | Purpose                                                                                                                                                                                              |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [linux-cpu.patch](linux-cpu.patch)                 | Guard the ARM-only half-precision router storage on x64. Include the standard C++ header required by the graph builder. Together these fixes let GCC compile the full patch on Ubuntu.               |
| [chunk-multiplier.patch](chunk-multiplier.patch)   | Validate `GGML_CHUNK_MULT` before dividing work. Zero, malformed and out-of-range inputs emit a warning and use four chunks per thread. Compute the thread product in 64 bits.                       |
| [retain-file-cache.patch](retain-file-cache.patch) | When `AIAH_KEEP_MODEL_FILE_CACHE=1`, release the process’s temporary mapping but allow Linux to cache the GGUF for later processes. Unset or `0` preserves Hyperion’s original reclamation behavior. |

### Choosing the file-cache setting

For single-use CI jobs and 3 GiB workers, keep the default. For repeated launches of the same GGUF on a persistent worker with memory headroom, set `AIAH_KEEP_MODEL_FILE_CACHE=1` when starting the server. On a two-core runner with a 5 GiB service limit, warm startup fell from 7.17–7.19 seconds to 2.79 seconds in both repeats. Cold peak memory rose from 2.96 to 3.87 GiB. At a 3 GiB cap, the switch saved about 0.2 seconds on warm startup and hit the limit during cold load. All 16 profiles produced the same greedy 80-token continuation. File cache is host memory, and the warm process’s cgroup can exclude pages already charged elsewhere. [Matched cold and warm trials](https://github.com/jdalton/aiah/actions/runs/44635421892)

Aiah also supplies the sparse update review, provider-independent prebake recipe, stripped binary, license files, checksums and live Gemma JSON check. The 24% memory reduction above is attributable to Hyperion. Our experimental scheduler tweak did not run on the tested Gemma kernel. [Independent scheduler test](https://github.com/jdalton/aiah/actions/runs/44634424448)

For build commands, runner selection and pin updates, see the [prebake guide](../../docs/smolmaxxing.md).
