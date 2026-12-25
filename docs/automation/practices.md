# Automation practices

Scripts must run on their own without an AI choosing the next step. Each script finds its inputs, checks local state, does bounded work, verifies the result, and prints a clear fix when it fails. Public commands support JSON output and exit nonzero when a task is incomplete.

Use plain code before calling a model. Formatting, linting, types, deps, paths, cache space, model checks, and cleanup have exact answers. Save AI calls for small language tasks like summaries or lockstep patch picks. Always validate every model answer before using it.

Git hooks use plain rules only. A hook must never start Aiah to allow or block a command. Model-backed fixes stay as manual commands that run after a normal checker reports an error.

The [Gemma preparation action](../../.github/actions/prepare-gemma/action.yml) downloads the pinned GGUF and starts a job-only local server in GitHub Actions.

Tests use temp home dirs for child tools. Python setup and conformance share packages and Python builds under `.cache/python/`. The shared helper owns the Python version, dep flags, and clean env. It reads the cache root from `scripts/paths/python-cache.mts`, clears personal cache vars, and turns off project auto-discovery. Conformance still writes test files, reports, and home files inside its temp dir. If you clear `.cache/python/`, run `pnpm run setup:e2e --conformance` to warm it again. Package checks build a temp test app and use `npm pack`, so they do not depend on Corepack's pnpm shim.

## Verify prepared Python caches

Run setup once, then force conformance to use only cached Python packages:

```sh
pnpm run setup:e2e --conformance
UV_OFFLINE=1 pnpm run test:conformance
```

`UV_OFFLINE=1` applies to `uv`. Conformance tests still talk to the local shim server. If a Python package is missing from cache, this check must fail instead of downloading it.

The checked run got 5 passes, 75 expected failures, and 0 unexpected failures. Expected failures are upstream features Aiah does not support. They are not setup errors and do not count as passes.

## Automation boundaries

| Entrypoint                               | Plain code job                                                          | Model use                                        |
| ---------------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------ |
| Package setup                            | Install locked deps and use checked-in project tools.                   | None.                                            |
| Hooks, lint, formatting, and type checks | Parse inputs and enforce rules.                                         | None for pass or fail.                           |
| `setup:e2e --conformance`                | Set up pinned upstream files and shared Python deps.                    | None.                                            |
| `setup:e2e --check`                      | Check the pinned upstream tree and verify Python deps offline.          | None.                                            |
| Gemma preparation action                 | Build the pinned GGUF and wait until the server is ready.               | Inference starts only after the server is ready. |
| Packed-package checks                    | Build, install in a temp app, and test public exports.                  | Fake providers only.                             |
| Lockstep assistance                      | Check evidence, limit edits, build patches, and reject bad output.      | Small patch proposals.                           |
| Conversation checks                      | Alternate kept and replayed sessions with the same history and check it | Live model calls, with failures kept in report.  |

Pulk owns shared repo scripts and quality config. Aiah-only workflows stay in this repo.
