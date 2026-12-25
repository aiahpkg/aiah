# Command Reference

The `aiah` CLI runs task commands, backend tools, and a local server. Task names live in [`src/cli/commands.mts`](../src/cli/commands.mts). Common flags like `--input`, `--timeout`, `--backend`, `--raw`, `--proof`, and `--instruction` are parsed in [`src/cli/args.mts`](../src/cli/args.mts).

## Task commands

| Command         | Purpose                                            | Input                              |
| --------------- | -------------------------------------------------- | ---------------------------------- |
| `classify-deps` | Mark a dependency change as routine or unexpected. | Dependency diff JSON or text.      |
| `commit-msg`    | Suggest a Conventional Commit title.               | Diff text.                         |
| `dedupe`        | Find package versions you can merge.               | JSON on stdin.                     |
| `hoist`         | Check if a cross-major version bump is safe.       | Changelog evidence as JSON.        |
| `lockfile`      | Explain a lockfile diff or snippet.                | Lockfile text or JSON.             |
| `lockstep`      | Review full or sparse upstream lockstep evidence.  | JSON on stdin.                     |
| `patch`         | Create a unified diff for one file.                | File plus `--instruction`.         |
| `pricing`       | Pull per-token model prices from a pricing page.   | Page content as JSON.              |
| `release-bump`  | Pick major, minor, or patch from commits.          | Commit evidence as JSON.           |
| `security-fix`  | Pick a safe package update for a security alert.   | Advisory and package info as JSON. |
| `summarize`     | Return a short summary and key points.             | Text.                              |
| `triage`        | Explain grouped security findings.                 | Findings JSON or text.             |
| `triage-font`   | Check font telemetry JSON for threats.             | Font telemetry JSON.               |
| `weekly-update` | Plan soak-gated dependency updates.                | JSON on stdin.                     |

`src/cli/commands.mts` marks `lockstep` and `patch` as heavy tasks. See [`src/cli/dispatch.mts`](../src/cli/dispatch.mts) for command routing and input shapes.

For `weekly-update`, pass `patchedDependencies` with the package names from pnpm's `patchedDependencies` map. If an update matches a patched package, the result adds a `patchReview` note. Check whether the patch still applies and is still needed. Update the patch for the new version, or drop it if the unpatched package passes our checks. The planner never assumes a patch carries over on its own.

```json
{
  "outdated": "brace-expansion current 5.0.12 latest 5.0.13 published 10 days ago",
  "soakWindowDays": 7,
  "patchedDependencies": ["brace-expansion"]
}
```

## Backend and server commands

| Command        | What it does                                              | Options                                             |
| -------------- | --------------------------------------------------------- | --------------------------------------------------- |
| `backends`     | Show which local backends work on this machine.           | None.                                               |
| `serve`        | Start the local OpenAI and Anthropic server.              | `--port`, `--backend`.                              |
| `batch`        | Run many JSONL tasks over one backend start.              | `--input`, `--timeout`; `--raw` is rejected.        |
| `title`        | Name a chat or prompt offline on CPU (no backend needed). | `--input`, `--max-length`, `--min-length`, `--raw`. |
| `verify-proof` | Verify `X-Aiah-Proof` headers or transcripts offline.     | `--input`; `--proof` is rejected; no backend needed |

`aiah serve` listens on `127.0.0.1`. Pass `--port 0` to pick any free port. See the [service reference](./service.md) for routes and payloads.

## Input, output, and exit codes

Tasks read from stdin or `--input`. Results print as JSON unless the command supports `--raw`. Errors and logs go to stderr. `batch` prints one JSON line per entry, including per-task failures.

| Exit code | Meaning                                            |
| --------- | -------------------------------------------------- |
| `0`       | Command succeeded.                                 |
| `1`       | Model or task error, bad reply, timeout, or crash. |
| `2`       | Bad CLI flags, invalid task JSON, or bad manifest. |
| `69`      | No local backend is available.                     |

The default timeout is `120000` ms. Change it with `--timeout <ms>` or `AIAH_TIMEOUT_MS`. In `batch` mode, the timeout applies to each task.

## Examples

```sh
git diff | aiah commit-msg
aiah summarize --input README.md
aiah triage-font --input font-telemetry.json
aiah patch --input src/greet.js --instruction 'Use a template literal.'
printf '%s\n' '{"id":"review","task":"commit-msg","input":"diff content"}' '{"id":"font","task":"triage-font","input":{"container":"woff2","hasWasmTable":false}}' | aiah batch
aiah backends
printf '%s\n' 'Why is this SQL query so slow?' | aiah title --max-length 30
aiah serve --port 0
```
