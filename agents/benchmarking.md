# Benchmarking and iteration

- Enforce a hard **`> 3%` regression ceiling**: no new feature or refactor may regress same-ISA user-path latency (`sweep=review` wall-clock, 6-call inference sum, `prepare-gemma`, or per-call prefill/decode ms) by more than `3%` over the pinned baseline without either recovering it before pinning or documenting a mandatory correctness/security justification.
- Always compare same-ISA runs (`avx512-vnni` vs `avx512-vnni`, `avx2` vs `avx2`) in isolation, verify 0-ULP parity before timing, and follow the [bare-metal kernel playbook](../docs/metal-kernel-playbook.md) for disassembly budgets and triage.
- When you revert a failed optimization or experiment back to a previously measured state, do not re-benchmark or re-test the reverted state — move directly to the next hypothesis.
- When an optimization wins on one ISA or model path, audit sibling targets (`AVX2`, `qwen35_mtp.c`, `gemma4.c`, `src/browser/webgpu/`) to port the win before moving on.
