# Service Reference

`aiah serve` starts a local HTTP server that lets Anthropic Messages and OpenAI Chat Completions clients use any local Aiah backend. See [`src/cli/serve.mts`](../src/cli/serve.mts) and [`src/shim/server.mts`](../src/shim/server.mts) for route handlers and request parsing.

## Start the service

```sh
aiah serve
aiah serve --port 0
aiah serve --backend llama-server
```

It binds to `127.0.0.1` on port `8402` by default. `--port 0` picks any free port. `--backend` forces a backend; otherwise Aiah picks the first working backend in its probe order.

## Routes

| Method | Path                                | Purpose                                         |
| ------ | ----------------------------------- | ----------------------------------------------- |
| `GET`  | `/health`                           | Check that the HTTP server is up.               |
| `GET`  | `/ready`                            | Check that the active backend can handle calls. |
| `GET`  | `/v1/models`                        | List the model name for OpenAI clients.         |
| `POST` | `/v1/chat/completions`              | Handle OpenAI Chat Completions requests.        |
| `POST` | `/v1/chat/completions/input_tokens` | Estimate input tokens for OpenAI requests.      |
| `POST` | `/v1/messages`                      | Handle Anthropic Messages requests.             |
| `POST` | `/v1/messages/count_tokens`         | Estimate input tokens for Anthropic requests.   |

See [`src/shim/server.mts`](../src/shim/server.mts) for exact status codes and JSON shapes. `/ready` returns HTTP 503 if the backend check fails (2s default timeout). Parallel `/ready` calls share one probe, and the next call probes fresh. All `/ready` replies send `no-store`.

When `llama-server` is picked explicitly, `aiah serve` can start before `llama-server` is up and turn ready once it answers. A healthy `llama-server` reply can be empty, plain text `ok`/`ready`, or JSON status. Pullfrog caps each startup probe at 5s and stops retrying after 30s.

Streaming calls send normal text right away, even when tools are defined. The shim buffers text that looks like a tool call until it knows whether it is prose or tool JSON. It emits an Anthropic `tool_use` block only after generation finishes and args parse cleanly. Client disconnects cancel the backend call. If a stream stops with no finish marker, the client gets a protocol error. Text-only backends emulate tools with the control-token protocol from the README.

## Authentication and limits

Local clients need no real auth. Point Anthropic clients to the printed URL via `ANTHROPIC_BASE_URL` with any non-empty `ANTHROPIC_API_KEY`. Point OpenAI clients to `<url>/v1` with any non-empty API key.

The generic path uses the backend's own output cap for `max_tokens`. Native OpenAI tool calls forward `max_tokens` straight to `llama-server`. Both keep partial text when a token limit hits (OpenAI sends `length`, Anthropic sends `max_tokens`). Native tool calls must name a declared function, use unique call IDs, and pass JSON object args. Streamed tool calls wait for the finish marker. Cut-off streams or half-written tool calls return protocol errors. Native replies cap at 32 MiB. Generic text streams close the session as soon as a stop sequence hits. Stopping `aiah serve` closes open sockets and cancels running calls.

Both OpenAI paths honor `tool_choice` (`required`, named, or allowlisted tools). The generic path lists only allowed tools in the prompt and returns at most one call. The native path also checks `parallel_tool_calls`. Replies that break `tool_choice` return a protocol error.

When `llama-server` returns an HTTP error, Aiah reads up to 1,200 bytes of detail for up to 500 ms and keeps the upstream status code if the body stalls.

Errors keep rate-limit headers and tell overloaded apart from timed-out servers. Before headers go out, Aiah forwards valid `Retry-After` values. Unavailable backends return HTTP 503 to OpenAI clients and HTTP 529 (`overloaded_error`) to Anthropic clients. Once a stream starts, Aiah emits a protocol error event with no completion marker and lets the client decide whether to retry.

The generic `llama-server` backend uses one deadline through the whole response body and caps success bodies at 32 MiB. It rejects mixed error payloads, bad choice indices, and broken text or end markers.

## Local review pilot

Run the static assertion canary without a model:

```sh
node scripts/pullfrog/smoke/review-canary.mts
```

To score Gemma on sample JS, TS, and Python diffs, start the model using [the README setup](../README.md#install), then run Aiah:

```sh
AIAH_LLAMA_URL=http://127.0.0.1:8080 node src/cli.mts serve --backend llama-server --port 8402
```

Run the pilot in another shell:

```sh
node scripts/pullfrog/pilot/review.mts
```

Pass a custom local server via `AIAH_REVIEW_BASE_URL`. Each language has two clean tricky cases and one known bug. The scorer checks proposed inputs against real outputs and prints confirmed bugs, wrong bugs, false alarms, duplicates, abstentions, misses, and time per language. Each language gets one-third of the 3-minute budget so one stall never starves the others. No API key, cloud model, or Pullfrog account is needed. If GPU `llama-server` hangs, restart it with `--device none --n-gpu-layers 0` to run on CPU.

## Pullfrog on GitHub Actions

Aiah's [Pullfrog workflow](../.github/workflows/pullfrog.yml) starts the model on the runner, starts `aiah serve` with `llama-server`, and points Pullfrog's OpenCode client at Aiah's local Chat Completions URL. It calls `scripts/pullfrog/adapter.mts` to configure OpenCode and `scripts/pullfrog/check/finish-reason.mts` to verify completion logs. The API key is a local dummy value; normal GitHub Actions minutes still apply.

Pullfrog tasks turn on native tool calling with `AIAH_LLAMA_NATIVE_TOOLS=true`. OpenCode sends tool schemas and results as OpenAI messages. Aiah forwards them to `llama-server` (started with `--jinja`) so the model uses its native chat template and tool parser. [llama.cpp function calling](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)

Use **Actions -> Pullfrog -> Run workflow** for a short read-only task. Prompts go through Pullfrog's plain-text file input; PR dispatch metadata is rejected. Use the `review` input for a job summary of verified assertion bugs. Model notes stay in the run log.

Pullfrog's built-in **Review PRs** feature can post on its own from the Pullfrog console. Keep it off on repos that require this evidence gate.

For a quick task, include the diff in the prompt:

```sh
git diff --unified=1 HEAD^ HEAD -- .github/workflows/pullfrog.yml |
  jq -Rs '{name: "Summarize workflow change", prompt: ("Summarize the user-visible effect of this diff in one sentence.\n" + .)}' |
  gh workflow run pullfrog.yml --ref main --json
```

The workflow sets the same context window on server and client. Keep the tool list small on 2-core runners. A 45-tool prompt exceeded 16,384 tokens and timed out at 32,768. Scoped OpenCode v1 advertised 2 tools (~6,435 tokens). OpenCode v2 is the default and advertised 6 tools (~5,233 tokens). Pick `opencode: v1` to compare.

On streamed calls, Aiah sends text chunks as they arrive and holds ambiguous tool prefixes until it knows if they are text or tool JSON. OpenCode v2 counts text deltas as progress and logs the reply when the block ends, though prompt prefill still finishes before the first token. [Pullfrog event handler](https://github.com/pullfrog/pullfrog/blob/1f9a2b759b9328677661afb465550adeff6e5b58/agents/opencode2.ts#L372-L391)

The read-only adapter lets Pullfrog pick review mode, read files, and report progress. **Verify Pullfrog reached Aiah** measures `first_output_ms` (handler start to first text/tool chunk) and `stream_duration_ms` (through completion). The ordered-read canary enforces 120s for first output and 180s for full completion across index, missing-path, and fallback reads.

Read the answer in **Run Pullfrog against Aiah**. **Verify Pullfrog reached Aiah** proves the local model answered; check accuracy yourself. Dispatch with `smoke: true` to assert exact reply text, or `tool_smoke: true` for a read-only task that reads a fresh random value via native tool calls and returns it in schema-checked JSON.

A weekly **Pullfrog canary** (or manual `canary: true`) runs OpenCode v2 on random temp files: an index points to a missing path and a fallback file with a fresh secret. `AIAH_TOOL_TRACE` logs ordered `read` steps, truncated SHA-256 hashes of call IDs and paths, request IDs, and status (`success`, `missing`, `unknown`)—never raw paths, args, or file text. The canary requires one index hit, one expected missing path, and one fallback hit in exact order, rising sequence numbers, unique call IDs, and the exact secret/source JSON. It also runs the review CLI on clean, known-bug, and unsupported Git refs: clean must have zero findings, broken must report the known bug, and unsupported must report uncertainty. Synthetic review tests still run even if the ordered-read task fails after model startup. Completion checks match exact Aiah request IDs so old replies cannot pass new checks. The canary runs no untrusted code and posts nothing.

Auto post-run reflection is off. Save real review lessons as tests or docs linked to their source. Focused summaries still need hard evidence for every finding.

You can also use the [versioned review policy](pullfrog-review-instructions.md) as custom Pullfrog instructions.

CI pulls the pinned runtime and downloads verified model ranges in parallel. `prepare-gemma` logs setup and server startup separately. Set `AIAH_RUNTIME_IMAGE` to override the image digest.

To update the pinned model, run `node scripts/smolmaxxing/update-model.mts REPO COMMIT_SHA FILE.gguf` (add `--source PATH` to reuse a local GGUF). It verifies the SHA-256 and writes per-range hashes.

### Review a pull request one change at a time

In **Actions -> Pullfrog -> Run workflow**, pass a PR number in `review` (or a full commit SHA to diff against its first parent). Add `contract` for expected behavior and `path` to focus on one file:

```sh
gh workflow run pullfrog.yml -f review=123 -f path=src/example.mts -f 'contract=A configured zero must be preserved.'
```

Focused reviews run static committed-assertion checks without a model. Turn on `diagnostics` to also run the model and save its hints in the run log. Both phases pin base and head commits up front, so static findings survive even if model setup fails. Passing `contract` requires the model. Locally, run `scripts/pullfrog/review.mts --verify-only` to check assertions with no model server.

For JS and TS, static discovery follows committed relative imports (multiline, aliases, namespaces) and can look through one unchanged wrapper function.

The summary lists unverified hunks and skipped files separately, with reasons (no tests, changed tests, unsupported assertions, or unclear test config). Zero findings means zero bugs in the assertions Aiah could check—if it checked none, the summary says so clearly.

Static replay supports literal assertions in ESM and CommonJS using `node:test` + `node:assert/strict` (including `deepStrictEqual` on flat arrays up to 32 primitives) and simple Vitest `toBe` / primitive `toEqual` (skipping when a Vitest/Vite config could alter behavior). For package-root CJS arrow exports and explicit ESM default functions, it also supports AVA `t.true`, `t.false`, and string `t.is` when entry and runner config are unchanged, including unchanged literal assertions inside an edited AVA file. Static replay reads committed files without executing code.

Language runners can pass repeated base/head test runs via `--differential-evidence FILE`. Each file pins base/head SHAs, gives at least 2 runs per input on each side, includes clean control cases that pass on both sides, and names an independent oracle (assertion, round-trip rule, or caller contract—not base output alone). Aiah reports a bug only when base matches the oracle, head always differs, controls pass, and the line changed in the diff. Unstable runs and groups without controls are dropped. This option validates existing runner output and never executes diff code.

In GitHub Actions, set `REVIEW_DIFFERENTIAL_EVIDENCE` to pass a file from an earlier step:

```sh
node scripts/pullfrog/review.mts --base BASE_SHA --head HEAD_SHA \
  --verify-only --differential-evidence differential.json
```

Run the standalone checker to verify the file and print JSON findings:

```sh
node scripts/pullfrog/check/differential.mts differential.json
```

To post verified findings, manually run **Publish verified Aiah review** on `main` with a PR number and full head SHA. It rechecks committed assertions, locks per PR, skips duplicate reviews for the same commits, rechecks live base/head, and posts a comment-only review tied to that commit. A new push marks the review outdated while GitHub keeps the reviewed commit on the comment. [GitHub review API](https://docs.github.com/en/rest/pulls/reviews)

To publish locally with authenticated `gh` from a trusted checkout:

```sh
node scripts/pullfrog/publish.mts --local PR_NUMBER HEAD_SHA
```

Run local publishing one PR at a time. Duplicate checks match reviews from your GitHub account.

Focused reviews use a 2,400-token context window by default. The outer review budget is 3 minutes, while Aiah's llama backend caps each call at 120s. At ~20 prefill tok/s, 2,400 tokens leaves 512 tokens for the reply, 256 for chat framing, and 1,632 for the prompt (~82s prefill, ~38s startup and decode). Both the byte estimate and native token count check this cap. Set `AIAH_CONTEXT` to raise it up to the model limit. Regular Pullfrog prompts use 32,768 tokens; `prepare-gemma` defaults to 4,096. Qwen3.5-4B `Q6_K` supports up to 262,144 tokens, which is too slow for normal CI. [Qwen3.5-4B GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)

On 2026-11-22, fresh 2-core `ubuntu-24.04` stress runs (no prompt cache, synthetic prompts) timed first token at 7–8s for 511 tokens, 16–17 min for 31,999 tokens, ~52 min for 64,003 tokens, and 108 min for 130,504 tokens (130,497 tokens timed out at 120s through Aiah). Focused diagnostics share a 3-minute deadline covering token counting, inference, and body reads, and exit nonzero with partial counts on timeout. Replies cap at 256 KiB and tokenizer replies at 16 KiB.

Each prompt reserves 512 answer tokens and 256 chat tokens, then counts 1 token per UTF-8 byte as a safe upper bound. If a hunk exceeds that bound, Aiah asks the local server for an exact token count before skipping it. Model diagnostics check at most 10 hunks per run (source code first, then config, tests, fixtures, docs, spread evenly across files). Static assertion checks have their own 100-hunk budget. Anything past either cap is logged as a coverage gap.

Aiah checks a bounded set of related tests and callers, supporting multiple literal tests in one file and one pure direct wrapper caller. New/edited tests, side-effecting callers, unsupported syntax, and unclear control flow stay unsupported. If extra context crowds out the hunk, Aiah retries with the hunk alone. Set `AIAH_REVIEW_BASE_URL` to a local `/v1` server for exact local token counts; tokenizer errors are logged separately.

Focused reviews aim for zero false alarms. A bug is reported only when an unchanged test calls the changed function through a verified import, passes on base, and fails on head under static replay (pure JS/TS expressions and guard/return flows, plus our Python subset). Free-form contracts override tests, so those runs emit model notes only.

### Native regression checks in shadow mode

For Rust or code outside static replay, run a maintainer-written shell probe against both Git archives inside an offline, non-root, read-only Docker container with a pinned local image. Pre-install build deps in the image. Limits: 10 minutes, 4 CPUs, 8 GiB RAM, 6 GiB temp workspace, and last 4 KiB of stdout/stderr logged on exit.

```sh
node scripts/pullfrog/check/regression.mts --repo path/to/repo \
  --base BASE_SHA --head HEAD_SHA --image sha256:IMAGE_ID --probe probe.sh
```

The probe starts inside the archived repo. Exit `0` for pass, `10` for the target assertion failure, or any other code for build/setup failure. Use `--expect fix` (base fails, head passes) or `--expect clean` (both pass). Git export attributes are ignored so raw tracked bytes reach the probe; submodules must be provided separately if needed. Shadow results are advisory and do not replace static replay for publishing.

Pass `--unchanged-test test/path.js` to verify that the file is an identical tracked blob in both commits and log its blob ID (this proves file identity, not that the probe ran it).

For built-in Node tests, pass `--node-test "exact test name"` with `--unchanged-test test/path.test.js` instead of `--probe`. One pass passes; one Node assertion fail marks a regression; missing, duplicate, skipped, or setup errors mark inconclusive. This stays advisory.

To score saved named-test replays against frozen full reviews, run `node scripts/check/native-rollout.mts native-review.json`. It runs no tests; it verifies one image per PR range, matching commits, test path/name, and unchanged blob IDs. Clean controls count as clean coverage, not false alarms. Output is advisory.

To run native shadow checks during manual Pullfrog reviews, set `AIAH_NATIVE_PROBE` (probe script path in the workflow checkout) and `AIAH_NATIVE_IMAGE` (`ghcr.io/OWNER/IMAGE@sha256:DIGEST`). Uncheck `native_shadow` to skip one run. Local runs also accept a local Docker image ID. A failing head after a passing base flags a regression; inconclusive runs record why.

The Actions summary lists each failed assertion's file, input, expected value, and actual value, deduplicated across hunks, along with replayed, unsupported, and capped hunk counts. Unverified model notes stay in the run log.

## Agent client compatibility

| Client             | Local API               | Configuration                                                                                                    |
| ------------------ | ----------------------- | ---------------------------------------------------------------------------------------------------------------- |
| OpenCode v1 and v2 | OpenAI Chat Completions | Use `@ai-sdk/openai-compatible`, base URL `http://127.0.0.1:8402/v1`, and the model ID from `GET /v1/models`.    |
| Claude Code        | Anthropic Messages      | Set `ANTHROPIC_BASE_URL=http://127.0.0.1:8402` and `ANTHROPIC_API_KEY=local`. The client appends `/v1/messages`. |

Both clients talk straight to Aiah. OpenCode v2 may reuse a background server, so pass `opencode run --standalone` for a clean config. CI tests real client binaries against a mock local server for text output and a file-read tool loop. Locally, set `AIAH_TEST_OPENCODE_V1`, `AIAH_TEST_OPENCODE_V2`, and `AIAH_TEST_CLAUDE`, then run `pnpm exec vitest run test/integration/agent-clients.test.mts`.

Run `node test/scripts/official-client-conformance.mts` to test our HTTP routes against official OpenAI and Anthropic SDKs. On first run it fetches sparse submodules into a temp dir and runs 6 unmodified upstream tests (chat completions, messages, token counting). Regular shim unit tests run offline.

### Refresh upstream protocol references

Run `node scripts/update/submodule/pins.mts check` to compare pins against the latest stable tags (exits `1` if stale). Run `update` to refresh gitlinks, tag metadata, links, and versions. Run `init` (optionally with a name like `init opencode-v2`) for a shallow sparse checkout. Review upstream diffs and rerun SDK and real-client tests before changing protocol behavior.

## Related references

- [Command reference](./commands.md) — CLI tasks and server flags.
- [API reference](./api.md) — Public JS/TS exports.
- [Keyless CI guidance](./keyless-ci-ai.md) — Running models in CI.

## Review, repair, and maintenance

Run **Aiah ship observer** on `main` with a PR number and exact head SHA (or run `node scripts/ship/run.mts PR_NUMBER [EXPECTED_HEAD]` locally). It checks committed assertions, CI status, coverage gaps, and human review status, with no model download needed. GitHub branch rules decide merge approval. Missing checks, moved heads, or workflow/CI edits hold the PR for a human. Use the local pilot to track false positives, misses, abstentions, and speed—any false positive blocks rollout.

**Aiah supervised repair** takes the same PR, SHA, and file path when CI fails with one verified regression in that file. On `metal` (default), a scoped OpenCode agent proposes one exact replacement and Aiah builds a Git patch against the PR head. Pick `llama-server` for Pullfrog's patch path. A separate job replays the unchanged test and runs repo checks. Pass `open-draft` to open a draft PR on a bot branch targeting the PR branch, with proof and undo steps. If a draft job fails after pushing the branch, rerun it in the same Actions run; it reuses the validated artifact and branch only if parent and tree still match.

### Enable writes after validating protections

Keep `AIAH_SHIP_ENABLED` unset or `false` while testing. Read checks and repair previews still work, while weekly dep runs skip opening PRs.

Before turning writes on, protect the repo: require fresh approval on the latest push, human code-owner review, stale review dismissal, and the `Check`, `Agent client compatibility`, and `llama.cpp server conformance` jobs. Enforce rules for admins, block force pushes, and give the PR bot zero bypass. The live gate checks classic branch protection and zero-bypass rulesets using a short-lived read-only token from the Check bot (`AIAH_CHECK_BOT_APP_ID` / `AIAH_CHECK_BOT_PRIVATE_KEY`, `administration: read` + `actions-variables: read`, no write access, no PAT). Set `AIAH_SHIP_WEEKLY_MINUTES` for the weekly CI budget, verify rules in a test repo, then turn on `AIAH_SHIP_ENABLED`. Missing protection or budget data keeps writes off. Flip it back to `false` to stop new writes, cancel running jobs, and cancel any pending GitHub auto-merge requests yourself.

Run **Aiah ship rehearsal** to check protections, the kill switch, weekly budget, and auto-merge readiness. Test the full flow in a protected test repo: start from a PR with a failing `Check` and a verified bug, confirm the preview fixes it, confirm a stopped run opens no draft, confirm retry opens one draft, and test merging with missing checks, stale approval, and fresh approval.

After rehearsal passes, run **Aiah guarded native auto-merge** on `main` with a PR number and exact head SHA. It rechecks the kill switch, protections, CI, and fresh human approval before asking GitHub for native squash auto-merge. If GitHub says no, the PR stays for a human.

Releases still use the Release bot, which checks the version tag, `main` ancestry, and green CI before minting a write token. Protect release tags first.

### Turn harness feedback into maintenance work

The weekly manager checks the oldest active bot PR first, then open `aiah-maintenance` issues, and logs runner minutes and minutes per merged bot PR. When idle, it scans open same-repo PRs for failed required checks on the live head and prints one draft issue with a dedupe key (skipping moved heads or seen keys). Humans still triage and file issues.

To turn review fixes or harness notes into a draft issue, redact secrets and pipe JSON (`category`, `repository`, `proof`, `summary`, `acceptance`) into `node scripts/ship/feedback.mts`. Categories: `false-positive`, `missed-regression`, `ci-failure`, `flaky-ci`, `slow-run`, `workflow-friction`. `proof` must link to a PR, issue, or Actions run in that repo. Review the draft, check its dedupe key, and label it when ready.

### Schedule approved repairs

Create three labels: `aiah-maintenance`, `aiah-repair-ready`, and `aiah-repair-dispatched`. To approve a scheduled repair, a maintainer (owner, member, or collaborator) puts this JSON block at the top of an issue body and adds the first two labels:

```text
<!-- aiah-repair
{"pr":17,"head":"0123456789abcdef0123456789abcdef01234567","path":"src/example.mts"}
-->
```

The weekly manager handles active bot PRs first, then claims one approved repair when the kill switch, protections, budget, and PR head all pass. Scheduled runs preview by default; set `AIAH_SHIP_SCHEDULED_DRAFTS=true` after rehearsal to let them open draft PRs (the repair job still rechecks the kill switch before writing).

`aiah-repair-dispatched` prevents duplicate launches. If dispatch stops after labeling, check Actions runs for that issue and head SHA before removing the label. Open a new issue for a new head SHA.
