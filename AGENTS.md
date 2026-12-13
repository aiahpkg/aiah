# Aiah repository guidance

- [Vowen sync](agents/vowen-sync.md) — Preview and apply Vowen repository command updates.
- [API and naming](agents/api-and-naming.md) — Sync `src/`, `docs/`, and `test/`, and keep Aiah public naming.
- [Dependencies and patches](agents/dependencies.md) — Review `patchedDependencies` on updates and verify compatibility contracts.
- [Benchmarking and iteration](agents/benchmarking.md) — Enforce the `> 3%` regression ceiling, skip re-testing reverted states, and port wins across sibling targets.
- [Metal weights and OCI coupling](agents/metal-weights.md) — Republish GHCR Layer 2 `mtp.bin` and update `guest.pin` whenever `model.pin` or `mtp.pin` changes.
- [Bare-metal kernel playbook](docs/metal-kernel-playbook.md) — End-to-end 164-step SOP, 0-ULP laws, triage runbooks, and dead-ends graveyard for Qwen, Gemma, and future model families.
