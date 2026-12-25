# Benchmarking and iteration

- **Hard `> 3%` slowdown cap:** Never let a change slow down same-ISA user paths (`sweep=review` wall time, 6-call sum, `prepare-gemma`, or per-call prefill/decode ms) by more than `3%` over the pinned baseline. Recover the speed first, or write down why a correctness or security fix requires it.
- **Revert to guard the baseline, then learn from it:** Reverting a `> 3%` slowdown protects `main`, but does not kill the idea. Check if you hit a real hardware limit or a fixable bug (for example, a threshold set the wrong way). If you see a clear fix, test the better idea. Only put the disproven variant in the Graveyard.
- **Compare apples to apples:** Compare same-ISA runs (`avx512-vnni` vs `avx512-vnni`, `avx2` vs `avx2`) in isolation. Check 0-ULP parity before timing. Follow the [bare-metal kernel playbook](../docs/metal-kernel-playbook.md).
- **Skip re-testing reverted code:** When you revert back to a state you already measured, do not run it again. Move right to the next idea.
- **Port wins to siblings:** When a change speeds up one ISA or model path, check sibling targets (`AVX2`, `qwen35_mtp.c`, `gemma4.c`, `src/browser/webgpu/`) and port the win there too.
