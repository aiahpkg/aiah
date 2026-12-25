# Aiah’s smolmaxxing runtime

Aiah ships [one combined patch](aiah.patch) and [build includes](includes/) with Hyperion AI's smolmaxxing changes plus Aiah's fixes. Apply it to the [pinned llama.cpp commit](../../scripts/smolmaxxing/runtime.pin) with `scripts/smolmaxxing/runtime.sh prepare NEW_DIRECTORY`. That script applies the patch and copies the includes into the source tree. Keep the embedded MIT copyright and license notices (including Mohamed Rashad's smolmaxxing notice) on any shared copy.

Maintainers edit the small overlays below and track Hyperion via the [pinned submodule](../../upstream/smolmaxxing). Run `scripts/smolmaxxing/runtime.sh generate` to rebuild `aiah.patch` and `scripts/smolmaxxing/runtime.sh check` to verify it.

[llama-v1-port.diff](llama-v1-port.diff) updates five files from Hyperion's v0.8.0 patch during generation so newer graph and model APIs (state embeddings, RoPE, shared-expert scales) keep working.

## What Hyperion contributed

- **Lower load-time RAM.** After copying weights into a backend buffer, Linux drops the mapped source pages. On Gemma 4 E2B, cold peak RAM fell from 3.87 GiB to 2.96 GiB across both cold runs. [Controlled experiment](https://github.com/aiahpkg/aiah/actions/runs/44632977572)
- **Optional modes for models bigger than RAM.** Adds disk weight streaming, an MoE pager, prefetching, and a repack cache. Our verified Gemma setup leaves weight streaming off. [Hyperion's guide](https://github.com/hyperionaidev/smolmaxxing/blob/c600635b4e23d8c53ee84e35b7d3c320c7b13ed6/docs/how-it-works.md)
- **CPU and model speedups.** Adds low-bit CPU kernels, guided matrix scheduling, pruned heads, and device tuning. Active paths depend on CPU, model, and quant type. [Upstream patch](https://github.com/hyperionaidev/smolmaxxing/blob/c600635b4e23d8c53ee84e35b7d3c320c7b13ed6/patches/llama.cpp-v0.8.0-tvbox.patch)

## What Aiah adds

| Overlay (in order)                                 | Purpose                                                                                                                                        |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| [linux-cpu.patch](linux-cpu.patch)                 | Guard ARM-only fp16 router storage on x64 and add a missing C++ header so GCC builds cleanly on Ubuntu.                                        |
| [chunk-multiplier.patch](chunk-multiplier.patch)   | Check `GGML_CHUNK_MULT` before dividing work. Warn and default to `4` chunks/thread on bad values, and compute the thread count in 64 bits.    |
| [retain-file-cache.patch](retain-file-cache.patch) | When `AIAH_KEEP_MODEL_FILE_CACHE=1`, unmap the process view but let Linux keep the GGUF in page cache. Default `0` keeps Hyperion's drop mode. |

### Choosing the file-cache setting

Keep the default (`0`) on one-shot CI jobs and 3 GiB machines. On a long-lived worker with extra RAM that restarts the same GGUF often, set `AIAH_KEEP_MODEL_FILE_CACHE=1`. On a 2-core 5 GiB runner, warm startup dropped from 7.17–7.19s to 2.79s while cold peak RAM rose from 2.96 to 3.87 GiB. On a 3 GiB cap it saved only ~0.2s and hit the limit on cold load. All 16 runs gave the exact same 80 greedy tokens. Page cache lives in host RAM and may not count inside a warm cgroup. [Matched cold and warm trials](https://github.com/aiahpkg/aiah/actions/runs/44635421892)

Aiah also provides sparse update checks, the CI-neutral prebake script, stripped binary, licenses, checksums, and live JSON check. Hyperion deserves credit for the 24% RAM drop; our test scheduler tweak did not trigger on Gemma. [Independent scheduler test](https://github.com/aiahpkg/aiah/actions/runs/44634424448)

See the [prebake guide](../../docs/smolmaxxing.md) for build commands, runners, and pin updates.
