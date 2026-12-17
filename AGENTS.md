# Aiah repository guidance

- [Vowen sync](agents/vowen-sync.md) — Preview and apply Vowen repository command updates.
- [API and naming](agents/api-and-naming.md) — Sync `src/`, `docs/`, and `test/`, and keep Aiah public naming.
- [Dependencies and patches](agents/dependencies.md) — Review `patchedDependencies` on updates and verify compatibility contracts.
- [Benchmarking and iteration](agents/benchmarking.md) — Enforce the `> 3%` regression ceiling, skip re-testing reverted states, and port wins across sibling targets.
- [Metal weights and OCI coupling](agents/metal-weights.md) — Republish GHCR Layer 2 `mtp.bin` and update `guest.pin` whenever `model.pin` or `mtp.pin` changes.
- [Bare-metal kernel playbook](docs/metal-kernel-playbook.md) — End-to-end 164-step SOP, 0-ULP laws, triage runbooks, and dead-ends graveyard for Qwen, Gemma, and future model families.

<!-- scripts-catalog:start -->

## Action → Exact Script

Auto-generated from `package.json` and `SCRIPT_META` via `pnpm run scripts --sync-docs` (verified by `pnpm run check:law`). Use `pnpm run scripts --find "<intent>"` to search all scripts.

| Action                    | Exact script                | Purpose                                                                                                                                           |
| ------------------------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Run full check suite      | `pnpm run check`            | Run format:check, lint, typecheck, check:law, test, and build in sequence.                                                                        |
| Enforce repository laws   | `pnpm run check:law`        | Enforce Aiah code-as-law guardrails (weight pins, release sync, formatter guards, lockfile sync, API sync, Actions SHA pins, and script catalog). |
| Validate packed tarballs  | `pnpm run check:package`    | Build and verify the packed package in isolated Node, browser, and TypeScript consumers.                                                          |
| Auto-format & lint fix    | `pnpm run fix`              | Format scoped files, apply oxlint fixes, and verify format:check and lint.                                                                        |
| Format source & docs      | `pnpm run format`           | Format scoped JS/TS/JSON/MD/YAML files with oxfmt (never touches C/C++/asm/.inc/patches).                                                         |
| Check formatting          | `pnpm run format:check`     | Verify formatting of scoped JS/TS/JSON/MD/YAML files without writing.                                                                             |
| Lint code (zero warnings) | `pnpm run lint`             | Run oxlint --deny-warnings across scoped JS/TS files.                                                                                             |
| Apply lint fixes          | `pnpm run lint:fix`         | Apply supported oxlint auto-fixes across scoped JS/TS files.                                                                                      |
| Type-check TypeScript     | `pnpm run typecheck`        | Run tsc --noEmit against tsconfig.json.                                                                                                           |
| Run coverage gate         | `pnpm run coverage`         | Collect cumulative V8 coverage and enforce configured thresholds.                                                                                 |
| Update coverage badge     | `pnpm run coverage:badge`   | Generate or update the repository coverage SVG badge.                                                                                             |
| Run Vowen fuzz lane       | `pnpm run fuzz`             | Run the configured coverage-guided fuzz suite via Vowen.                                                                                          |
| Run Vitest test suite     | `pnpm run test`             | Run the full Vitest unit and integration test suite.                                                                                              |
| Run llama.cpp conformance | `pnpm run test:conformance` | Runs llama.cpp's server test suite against aiah's shim and classifies every result against the allowlist.                                         |
| Run coverage-guided fuzz  | `pnpm run test:fuzz`        | Runs the coverage-guided fuzz targets with an isolated Vitest process.                                                                            |
| Build bundles & types     | `pnpm run build`            | Build the runtime bundles and their declaration dependencies.                                                                                     |
| Run benchmark scenarios   | `pnpm run bench`            | Runs the Aiah benchmark scenarios against one selected backend.                                                                                   |
| Measure bundle footprint  | `pnpm run perf:footprint`   | Measure generated JavaScript bytes and complete entry import closures without writing dist.                                                       |
| Preflight npm publish     | `pnpm run check:publish`    | Run Vowen local npm publish preflight against .config/publish.json and package.json.                                                              |
| Preflight GitHub release  | `pnpm run check:release`    | Validate .config/release.json tag, assets, and version lockstep with package.json.                                                                |
| List staged npm releases  | `pnpm run npm:staged`       | List pending staged npm package releases awaiting approval.                                                                                       |
| Orchestrate npm publish   | `pnpm run publish:npm`      | Run OIDC staged npm publish orchestrator with auto-resume journal support.                                                                        |
| Verify GitHub release     | `pnpm run release:github`   | Run GitHub release provenance preflight and npm registry verification.                                                                            |
| Run gated update stages   | `pnpm run update`           | Run gated dependency and Vowen update stages (supports --dry-run).                                                                                |
| Preview Vowen sync plan   | `pnpm run vowen:plan`       | Run the adjacent Vowen CLI against Aiah (plan, inline, and sync repository commands).                                                             |
| Apply Vowen command sync  | `pnpm run vowen:sync`       | Run the adjacent Vowen CLI against Aiah (plan, inline, and sync repository commands).                                                             |
| Set up GitHub App bots    | `pnpm run setup:actions`    | Walk through least-privilege GitHub App bot setup for an Actions repository.                                                                      |
| Set up E2E fixtures       | `pnpm run setup:e2e`        | Provisions the pinned llama.cpp conformance prerequisites.                                                                                        |
| Enable repo Git hooks     | `pnpm run setup:hooks`      | Configure git core.hooksPath to .git-hooks (pre-commit and pre-push law guards).                                                                  |
| Discover & search scripts | `pnpm run scripts`          | Discover, search, validate, and sync the self-describing Aiah script catalog.                                                                     |

<!-- scripts-catalog:end -->
