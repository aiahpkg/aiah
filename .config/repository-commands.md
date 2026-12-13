# Repository commands

Vowen setup includes this snippet for repositories with `package.json`. Existing repositories can add it with `vowen inline repository/commands --apply`. Preview first with `--dry-run`; the plan includes manifest changes and exact development tool versions. Applying setup does not install packages or run scripts. Run `pnpm install`, review the lockfile, then `pnpm run check`.

| Command                   | Default behavior                                                                                                                                                    |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `check`                   | Check formatting, lint, then run tests; stop on the first failure.                                                                                                  |
| `fix`                     | Format files, then apply lint fixes. Review the diff.                                                                                                               |
| `lint` / `lint:fix`       | Check code / apply supported fixes.                                                                                                                                 |
| `format` / `format:check` | Write formatting / check without writing.                                                                                                                           |
| `test`                    | Run the existing test script, detected Vitest, or discovered Node tests.                                                                                            |
| `fuzz`                    | Run existing `test:fuzz`, or tests under `test/fuzz/`.                                                                                                              |
| `coverage`                | Collect `check`, integration and E2E scripts when present; merge and gate at the configured threshold. Existing `cover` is retained as the coverage implementation. |
| `check:docs`              | Validate doc placement (no free-floating `.md`, no `.md` in `.vowen/`), relative links, 3rd–6th grade reading level (`<= 6.9`), and Google developer prose style.   |
| `check:deopt` / `check:deopt:{js,rs,go,cpp}` | Run opt-in deoptimization and allocation checks configured in `.config/deopt.json` (pass `--strict` to enforce finding budgets). |
| `check:lockstep`          | Validate `.vowen/lockstep.json` or `.vowen/lockstep/*.json` schema, cross-references, rejected anti-patterns (exit 2), and optional live source-symbol parity.      |
| `report:lockstep`         | Generate an interactive HTML lockstep parity report (`reports/lockstep.html`, with optional report-local assets under `reports/assets/`) and OS-synced light/dark mode; pass `--serve` for `portless`. |
| `update`                  | Gate all configured update categories, apply dependency/tool and Vowen updates, then verify each category.                                                          |

Existing script names, dependency versions, and coverage settings are preserved. ESLint, Prettier and Vitest are reused when declared; otherwise defaults use pinned Oxlint, Oxfmt, c8 and Istanbul tooling. No runtime dependency is added. The Node fallback requires a modern Node runtime with native TypeScript support and `fs.globSync` (Vowen's Node 26 baseline).

Edit `.config/repository-commands.json` for repository-specific arguments or commands. Recipes are arrays of argument arrays, executed without a shell; do not put shell pipelines or redirects in them. Existing package scripts retain their normal package-manager shell semantics. Test/fuzz patterns select real test files. Empty corpora fail with instructions rather than reporting a passing run. Add seeded property tests for your actual APIs; Vowen does not invent properties or install a fuzzing framework.

`update` is the umbrella for all configured update categories. `pnpm run update --dry-run` runs only their gates. Each entry in `updateStages` has `gate`, `apply`, and `verify` command arrays. All gates must pass before any update starts; each category must verify before the next applies. A failing command stops the run and leaves changes available for review, without automatic commits or rollback.

Setup reuses the shared `.vowen/scripts/update.mts` updater when installed, or the repository’s `update:check` / `update:dependencies` scripts. That existing updater owns release-age, security, ecosystem and version-pin gates. Vowen refresh uses `vowen plan`, `vowen inline --apply`, installation, and coverage verification; install the Vowen CLI or configure its approved local entrypoint. No bare `pnpm update` fallback bypasses these policies. If no gated updater exists yet, setup creates empty dependency gate/apply slots and `update` fails before mutations with the config field to complete. Connect the repository-approved updater before treating updates as ready. Add native toolchain or other categories with their own gates. Both generated configs and the package manifest are preserved on later adoption runs. Generic commands do not install Git hooks or connect an agent: those remain explicit setup capabilities.

Keep the original coverage inventory and test suites when adopting into an existing project. For a new project, review the generated `src/` and `scripts/` inventory, declarations excluded from runtime coverage, and the 98% line/branch threshold. Use the cumulative collector for separately scheduled shards. Do not assume JavaScript coverage includes native code.

## One scoped lint and format flow

`lint`, `lint:fix`, `format`, and `format:check` select modified and new files by default. `--staged` restricts the run to index-selected files; `--all` selects all tracked and nonignored files. Deleted files, symlinks, generated outputs and Vowen-owned files recorded in the snippet lock are excluded. Partially staged files are rejected rather than checking or rewriting the wrong content. Existing repository scripts are preserved and retain their own scope behavior until explicitly migrated.

The editable `fileTools` configuration routes selected files to their language tools. JavaScript/TypeScript uses Oxlint or existing ESLint. Selecting Clang settings adds C/C++ routes to the same commands, using the repository's installed Clang tools. There is no generated `lint:native` or `test:watch`. Commands use a `{files}` argument placeholder; file names are passed literally without a shell. Keep tool versions pinned through the repository toolchain policy.

Generated `check` and `fix` forward scope only to lint/format steps, not to test runners. Generated `check` selects the full scope in CI. `fix` formats, applies lint fixes, then verifies formatting and lint again. Existing `check` implementations are preserved; review their scope explicitly. Before generated `check` runs its recipes, it rejects package scripts that only forward to another script; package-manager built-ins such as `pnpm install` are not treated as aliases.

## Checks, releases and publishing

`check` is the ordinary validation umbrella. `check:publish` and `check:release` are explicitly selected categories because a private repository need not be publishable and normal development need not have release assets built.

- **Publish:** distribute a package through npm, crates.io, Homebrew or another package channel. The built-in local npm preflight checks a declared `.config/publish.json`, for example `{"registry":"npm","manifest":"dist/package.json"}`. It rejects private or incomplete manifests. This is not a registry permission, provenance, tarball or vulnerability audit; configure those gates in the category's recipe. Cargo and Homebrew require explicit repository check recipes rather than being silently treated as npm.
- **Release:** create a GitHub release with its assets. `.config/release.json` declares `tag` and `assets`, for example `{"tag":"v1.0.0","assets":["artifacts/package.tgz"]}`. The local preflight validates the tag and asset paths. Remote tag state, checksums and release policy belong in the repository's full category recipe.

Neither built-in check uploads, publishes, creates tags or creates releases. Override `tasks["check:publish"]` / `tasks["check:release"]` with the repository's existing read-only gates. Publication and GitHub-release workflows must call their relevant checks before performing their separate operation. Missing configuration fails explicitly; these commands do not imply a release is ready merely because package metadata exists.
