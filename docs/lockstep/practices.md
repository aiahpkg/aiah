# Lockstep assistance

`aiah lockstep` reviews one lockstep row from the manifest. It works the same way for full and sparse checkouts. It either suggests a patch or explains why it cannot. It never edits pins or your working tree.

## Prepare evidence

Build a work item from fixed Git commits. Pass the row id and the old upstream commit. The target defaults to the pin in the manifest. Use `--local`, `--tests`, and `--upstream-path` to narrow the files. Sparse files must stay inside the sparse cone.

```sh
pnpm run lockstep:assist prepare --row <row-id> --base <commit-sha> --output <work-item.json>
aiah lockstep --input <work-item.json>
```

Keep work items and results in a temp folder outside the repo. Each work item holds both upstream commits, local code, tests, and known diffs. If evidence is missing or cut off, Aiah abstains without calling the model. Narrow the file list if a file is too big for the budget.

## Validate the response

`parseLockstepInput` and `validateLockstepAnalysis` check inputs and replies. Every reply has one verdict: `port`, `no-change`, or `abstain`.

- `port` needs a target-commit citation, a code patch, and an additive test patch.
- `no-change` must cite every target excerpt given.
- `abstain` needs a reason.

The older upstream commit is only context. Matching it does not prove local code matches the new target.

Validation checks citation IDs and line ranges against the given evidence. It does not prove the model's logic is right. All edited paths must stay inside the declared local and test paths. The patch parser blocks bad hunks, `..` paths, renames, and file mode edits. Protected files (like pins and generated files) must be updated by hand.

The model gets at most 3 tries. Each failed try gets its exact error message on the next try in a fresh session. Internal JSON retries are off for this task. You can also pass an async `validate` callback that returns an error string to reject or `undefined` to accept (for example, to apply the patch in memory and parse it). Passing `validate` does not mean the full test suite passed.

## Verify the proposed change

Run trusted repo checks against the original work item and model reply. Commands are fixed argv arrays that the model cannot change. Pass the same path overrides you used during `prepare`.

```sh
pnpm run lockstep:assist verify --input <work-item.json> --result <analysis.json> --checks <checks.json> --json
```

The verifier rebuilds the manifest scope and checks that local files and evidence did not go stale. It copies tracked files and the target upstream commit into a temp folder, applies the patch with Git, runs the trusted commands, saves exit codes and output, and deletes the temp folder. Install deps inside that copy if a check needs them.

This temp copy keeps your checkout clean, but it is **not** an OS sandbox. Proposed code and install scripts run with your host permissions. Use a real sandbox for untrusted code. Passing a command proves only what that command tests. Review the patch and run conformance tests before applying it.

## Select and evaluate a model

Run the pinned Qwen3.5-4B `Q6_K` GGUF on a local `llama-server`. An explicit `--backend` beats the default. Batch mode reuses one backend across all entries.

```sh
aiah lockstep --backend llama-server --input <work-item.json>
pnpm run bench --scenario=lockstep --backend=llama-server --timeout=45000 --json
pnpm run bench --scenario=lockstep --routed --json
```

<details>
<summary>How model proposals are checked and scored</summary>

The prompt gives one shared example, clear evidence borders, and an abstain rule. Full and sparse modes share the same format, so one example is enough. The model lists each edit by evidence id, inclusive line range, action, and new text. `aiah` reads the old lines from trusted evidence and builds the unified diff. That keeps headers and unchanged code out of the model reply. This is prompt scaffolding only; it never trains weights.

Full and sparse eval cases use values different from the prompt example. Passing requires valid citations, clean patch apply, the right value, and a regression test that uses the changed export. The scorer parses the files, so minor formatting and import alias diffs still pass. Separate tests apply the patches with Git, including files with no trailing newline. These tests do not prove upstream conformance or skill on brand-new ports.

By default, `bench` uses the fake simulator to test the harness. Pass an explicit backend to score a real model and report its real name. A missing model or setup timeout is not a quality score. Every selected case must pass for the benchmark to pass. Package checks also test the published Node types and browser bench bundle.

</details>

See [performance practices](../perf/practices.md) for repeated measurements and the retained-context test.
