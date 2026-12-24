# Service Reference

`aiah serve` starts a loopback server that adapts an available local model to Anthropic Messages and OpenAI Chat Completions clients. The route handlers and request parsing are implemented in [`src/cli/serve.mts`](../src/cli/serve.mts) and [`src/shim/server.mts`](../src/shim/server.mts).

## Start the service

```sh
aiah serve
aiah serve --port 0
aiah serve --backend llama-server
```

The default bind address is `127.0.0.1`, and the default port is `8402`. Port `0` lets the operating system select an available port. Backend selection follows the explicit `--backend` value when provided; otherwise the registry chooses from its configured probe order.

## Routes

| Method | Path                                | Purpose                                                                         |
| ------ | ----------------------------------- | ------------------------------------------------------------------------------- |
| `GET`  | `/health`                           | Confirm the HTTP service is running.                                            |
| `GET`  | `/ready`                            | Confirm the configured backend can accept requests.                             |
| `GET`  | `/v1/models`                        | List the model identity exposed by the OpenAI-compatible API.                   |
| `POST` | `/v1/chat/completions`              | Accept OpenAI Chat Completions requests.                                        |
| `POST` | `/v1/chat/completions/input_tokens` | Estimate input token information using the server's supported request handling. |
| `POST` | `/v1/messages`                      | Accept Anthropic Messages requests.                                             |
| `POST` | `/v1/messages/count_tokens`         | Count message input tokens using the server's supported request handling.       |

The exact response shapes and status codes are defined in [`src/shim/server.mts`](../src/shim/server.mts). Readiness returns HTTP 503 with a reason when the selected backend probe fails. Its default timeout is two seconds. Concurrent requests share the active probe, and the next request checks again. Readiness responses are marked `no-store`.

When llama-server is explicitly configured, the shim can start while the backend is unavailable and report readiness once it recovers. A successful llama-server health response can be empty or report `ok` or `ready` as plain text or a JSON status. Pullfrog bounds each startup attempt to five seconds and stops starting retries after 30 seconds.

Chat Completions and Messages streams forward ordinary text as it arrives, including on requests with tools. The shim holds a possible tool call until it can distinguish prose from tool JSON. It emits a Messages `tool_use` block only after generation completes and the arguments parse. Disconnecting cancels backend work for streaming requests. If a backend stream ends without a successful completion marker, the client receives a protocol error. Plain-text backends emulate tool calls through the control-token protocol described in the README.

## Authentication and limits

The server accepts loopback clients without authentication. Point Anthropic clients at the printed base URL with `ANTHROPIC_BASE_URL` and a non-empty `ANTHROPIC_API_KEY`. Point OpenAI clients at the printed base URL followed by `/v1`; a non-empty API key value is accepted by compatible clients.

The generic adapter uses the backend's output limit for requests that specify `max_tokens`. Native OpenAI tool requests pass the requested output limit through to llama-server. Both paths preserve partial text when the backend reports a token limit. OpenAI reports `length` and Anthropic reports `max_tokens`. Native tool calls must use functions declared in the request, have unique call IDs within the completion, and supply arguments that parse as JSON objects. The shim withholds streamed calls until it receives the completion marker. Interrupted streams and tool calls cut short by a token limit surface as protocol errors. Native responses are limited to 32 MiB. The generic text streams release the generation session when they reach a requested stop sequence. Stopping the shim closes active connections and cancels their model requests.

Both OpenAI paths honor `tool_choice`, including required, named, and allowlisted functions. The generic path offers only the eligible functions in the prompt and emits at most one call. The native path also checks `parallel_tool_calls`. A completed response that violates the tool settings returns a protocol error.

When llama-server returns an HTTP error, Aiah reads at most 1,200 bytes of optional detail for up to 500 ms and retains the upstream status in the diagnostic if the body stalls.

Inference failures preserve rate limiting and distinguish unavailable or timed-out upstreams. Before response headers are sent, Aiah forwards valid `Retry-After` values. Unavailability returns HTTP 503 for OpenAI clients and HTTP 529 with `overloaded_error` for Anthropic clients. Once a stream has started, Aiah sends a protocol error event and omits the successful completion marker. Aiah leaves retry decisions to the client.

The generic llama-server backend uses a single request deadline through the end of the response body and limits successful bodies to 32 MiB. It rejects contradictory error envelopes, unexpected choice indices, and malformed text or completion markers.

## Local review pilot

Run the committed-assertion canary without loading a model:

```sh
node scripts/pullfrog/smoke/review-canary.mts
```

To measure Gemma on synthetic JavaScript, TypeScript, and Python changes,
start Gemma with [the local setup in the README](../README.md#install), then
start Aiah:

```sh
AIAH_LLAMA_URL=http://127.0.0.1:8080 node src/cli.mts serve --backend llama-server --port 8402
```

Run the pilot in a second terminal:

```sh
node scripts/pullfrog/pilot/review.mts
```

The pilot accepts a loopback endpoint via `AIAH_REVIEW_BASE_URL`. Each
language has two clean changes that can look suspicious and one known
regression. The scorer checks proposed counterexamples against the supported
inputs and observed outputs, then reports confirmed findings, incorrect
findings, clean cases flagged, duplicates, abstentions, misses, and elapsed
time by language. Each language gets an equal share of the three-minute
pilot deadline, so a stalled response leaves time for the other languages.
The pilot needs no API key, hosted inference, or Pullfrog account. The
committed-assertion verifier runs independently. If GPU-backed
`llama-server` stalls, restart it with `--device none --n-gpu-layers 0`
to run the pilot on CPU.

## Pullfrog on GitHub Actions

Aiah’s [Pullfrog workflow](../.github/workflows/pullfrog.yml) starts Gemma on
the job runner, starts Aiah with the llama-server backend, and directs
Pullfrog’s OpenCode client to Aiah’s loopback Chat Completions endpoint.
The workflow calls `scripts/pullfrog/adapter.mts` to configure OpenCode and
`scripts/pullfrog/check/finish-reason.mts` to check Aiah’s completion log.
The provider key is a local placeholder. GitHub Actions runner usage still
applies.

Pullfrog task runs enable llama.cpp's native function calling with
`AIAH_LLAMA_NATIVE_TOOLS=true`. OpenCode sends its tool schemas and tool
results to Aiah as OpenAI Chat Completions messages. Aiah forwards them to
the local llama-server so Gemma can use its chat template and tool parser.
The Gemma action starts llama-server with `--jinja` for this path.
[llama.cpp function calling](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)

Use **Actions → Pullfrog → Run workflow** for a short, read-only task. The
task prompt goes through Pullfrog's plain-text file input. PR dispatch
metadata is rejected. Use the `review` input for an Actions summary of
committed-assertion findings. Model diagnostics stay in the run log.

Pullfrog's native **Review PRs** automation is controlled in its console
and can publish on its own. Leave it disabled for repositories that
require this evidence gate.

For a short task, include the diff in the prompt. For example, from the
Aiah checkout:

```sh
git diff --unified=1 HEAD^ HEAD -- .github/workflows/pullfrog.yml |
  jq -Rs '{name: "Summarize workflow change", prompt: ("Summarize the user-visible effect of this diff in one sentence.\n" + .)}' |
  gh workflow run pullfrog.yml --ref main --json
```

The job sets the server and client context window from the same value.
Keep the tool list small on the two-core runner. The initial 45-tool prompt
exceeded 16,384 tokens, and at 32,768 it hit Pullfrog’s first-response
deadline. The scoped OpenCode v1 run advertised two tools and used about
6,435 input tokens. OpenCode v2 is the workflow default. Its verified run
advertised six tools and used about 5,233 input tokens. Select v1 with the
workflow’s `opencode` input to compare the clients.

On a streaming Chat Completions request, Aiah forwards ordinary text as it
arrives. The generic tool adapter holds ambiguous prefixes until it can
choose between text and a structured tool call.
The pinned Pullfrog OpenCode v2 runner counts text deltas as progress and
logs the answer when the text block ends. Prompt processing still happens
before the first text arrives. [Pullfrog event handler](https://github.com/pullfrog/pullfrog/blob/1f9a2b759b9328677661afb465550adeff6e5b58/agents/opencode2.ts#L372-L391)

The read-only adapter allows Pullfrog to select its review mode, read files,
and report progress. In **Verify Pullfrog reached Aiah**, `first_output_ms`
measures time from the streaming handler starting to Aiah writing the first
content or tool delta. `stream_duration_ms` measures through the end of that
response. The ordered-read canary checks these timings on the streaming
requests that carry the index, missing-path, and fallback results. The limits
are 120 seconds for first output and 180 seconds for a complete response.

Check the answer in **Run Pullfrog against Aiah**. The **Verify Pullfrog
reached Aiah** step confirms the local model received a request and
finished a completion. Review the answer separately for accuracy.
Dispatch with `smoke: true` to require the expected final text. Dispatch with
`tool_smoke: true` to require a completed read-only task. The workflow generates
a file with a fresh random value. It checks that Aiah used native function
calling for the tool requests and that Pullfrog's schema-validated result
contains the exact value from the file.

The workflow also runs a weekly **Pullfrog canary** and accepts `canary: true`
for a manual run. It uses OpenCode v2 and randomized files: an index points to
a deliberately missing path and a fallback file with a fresh secret. Aiah's
opt-in `AIAH_TOOL_TRACE` log records ordered `read` outcomes, truncated
SHA-256 hashes of tool-call IDs and paths, request IDs, and success, missing,
or unknown status. The trace omits paths, arguments, and file contents. The canary requires
exactly one index success, one expected missing-path result, and one fallback
success in that order. Unknown or malformed outcomes fail the canary. It also
checks increasing sequence numbers and unique call IDs, then requires the exact
schema-checked secret/source output. The workflow runs the real review CLI on
synthetic clean, known-regression, and unsupported/abstention Git refs. The clean ref must have
supported assertion coverage and no findings; the broken ref must produce the
known verified finding; the unsupported case must be reported as uncertainty.
The synthetic review cases still run if the ordered-read task fails after Gemma starts.
When the model endpoint is available, the broken synthetic ref also records
Gemma's diagnostic counts separately from independently verified findings.
The smoke checks match completion logs to individual Aiah request IDs, so a
late response from an earlier request cannot satisfy the final-answer check.
The canary runs no proposed code and does not post or push a review.

The workflow disables Pullfrog’s automatic post-run reflection. Capture
confirmed review feedback as a maintainer-reviewed test or documented contract
with a link to its source. Scope it to the affected code and use it to guide
future reviews. The verifier still requires independent evidence before a
finding appears in a focused review summary.

The [versioned review policy](pullfrog-review-instructions.md) also works as
custom instructions for teams already using Pullfrog on GitHub.

CI pulls the pinned direct runtime and downloads the verified model ranges in
parallel. The prepare action reports setup and server startup separately.
`AIAH_RUNTIME_IMAGE` overrides the selected digest for the repository.

To update the model, run
`node scripts/smolmaxxing/update-model.mts REPO COMMIT_SHA FILE.gguf`.
The script verifies the published SHA-256 and writes the per-range hashes.
Pass `--source PATH` to use a GGUF you already have.

### Review a pull request one change at a time

In **Actions → Pullfrog → Run workflow**, enter a PR number in `review`.
A full commit SHA with a parent reviews the commit against its first parent. Use `contract`
for the caller’s expected behavior and `path` to limit the review to one file.
For example, run `gh workflow run pullfrog.yml -f review=123 -f path=src/example.mts -f 'contract=A configured zero must be preserved.'`.

Focused reviews check supported committed assertions without a model. Enable
`diagnostics` to run Gemma after that check and record its suggestions in the
run log. Both phases use the base and head commits pinned at the start of the
workflow. The assertion results remain available if Gemma setup or diagnostics
fail. Supplying a `contract` makes the review depend on Gemma. Use
`--verify-only` with the local `scripts/pullfrog/review.mts` CLI to run the
assertion check without a model server.

For JavaScript and TypeScript, evidence discovery follows committed relative
imports, including multiline imports, aliases, and namespace calls. It uses
the enclosing function to find related calls, and it can look through one
unchanged wrapper. The verifier applies the same strict assertion checks to
every candidate.

The focused summary lists unsupported hunks and skipped areas separately. It
explains why each hunk was unverified, such as missing related tests,
changed tests, unsupported assertions, or ambiguous runner configuration.
A result with zero verified findings covers only the assertions Aiah could
evaluate. If it could evaluate none, the summary says so explicitly.

The static verifier accepts literal assertions in explicit ESM and CommonJS
files. It recognizes `node:test` with `node:assert/strict` and simple Vitest
`toBe` or primitive `toEqual` assertions. Node's `deepStrictEqual` can also
compare flat arrays of up to 32 primitive literals. It can follow an unchanged wrapper
that forwards every argument directly. For Vitest, it abstains when a
conventional Vitest or Vite project config is present because that config can
change test behavior. For package-root CommonJS arrow exports and explicit ESM
default functions, the static verifier can use AVA `t.true`, `t.false`, and
string `t.is` assertions when the package entry point and runner configuration
are unchanged and supported. It can match an unchanged literal assertion
inside an edited AVA suite when both versions fit the static grammar and the
assertion has the same location, input, and expected value.
These checks read committed source and tests without
running them.

Language-specific runners can supply repeated base/head observations to the
ordinary review path with `--differential-evidence FILE`. Each report pins the
same base and head SHAs, includes candidate inputs with at least two outputs
per revision, and pairs each candidate group with clean controls that preserve
their expected output on both revisions. Every report names an independent
assertion, round-trip rule, or caller contract as its expected-value oracle;
the base output alone is not treated as the specification. Aiah reports a
case only when its base output matches the expected value, its head output
differs consistently, the clean controls pass, and the cited line is changed
in the reviewed diff. Unstable cases and groups without clean controls are
suppressed. The evidence file must come from the language-specific runner that
actually executed the cases; this option validates and reports those
observations but does not run code from the diff.

The GitHub Actions review wrapper passes through a file named by
`REVIEW_DIFFERENTIAL_EVIDENCE`, allowing a preceding language-specific check
to supply its report.

```sh
node scripts/pullfrog/review.mts --base BASE_SHA --head HEAD_SHA \
  --verify-only --differential-evidence differential.json
```

The standalone checker accepts the same evidence file and prints its verified
findings as JSON:

```sh
node scripts/pullfrog/check/differential.mts differential.json
```

To post findings, manually run **Publish verified Aiah review** from the
default branch with a PR number and its full current head SHA. The workflow
recomputes evidence from committed assertions, serializes runs for the same
PR, and skips a review it has already posted for the same comparison.
It rechecks the PR's base and head before posting a comment-only review
bound to the verified commit. A concurrent push can make the posted review
outdated, and GitHub retains the reviewed commit on the comment. [GitHub review API](https://docs.github.com/en/rest/pulls/reviews)

To run the same publisher without an Actions runner, authenticate `gh` and
use a trusted checkout of the repository:

```sh
node scripts/pullfrog/publish.mts --local PR_NUMBER HEAD_SHA
```

Run local publication serially for each PR. Duplicate detection recognizes
reviews by the authenticated account.

Focused Pullfrog reviews use a 2,400-token context window by default. The
three-minute target is the outer review-request budget, but Aiah's llama
backend currently stops each request after 120 seconds. At the measured 20
input tokens per second, that stricter deadline allows 2,400 tokens total.
Subtracting 512 tokens for the answer and 256 for chat formatting leaves a
1,632-token prompt budget. This budgets roughly 82 seconds for prefill and
leaves about 38 seconds of the request deadline for startup and generation;
the 20 tokens/second measurement is a prefill estimate, not a generation
speed guarantee. The review fit check enforces this prompt budget for both
its conservative byte estimate and Gemma's native token count. The
`AIAH_CONTEXT` repository variable can override the focused default up to the
model limit. Ordinary Pullfrog prompts keep the generic 32,768-token default.
The shared model action defaults to 4,096 tokens. The pinned Qwen3.5-4B `Q6_K` GGUF
supports up to 262,144 tokens, though that maximum is too slow for routine CI
reviews.
[Qwen3.5-4B GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)

On 2026-11-22, context stress tests on fresh two-core `ubuntu-24.04` runners
measured time to first text with prompt caching disabled. A 511-token prompt
took 7–8 seconds, 31,999 tokens took 16–17 minutes, 64,003 tokens took about
52 minutes, and 130,504 tokens took 108 minutes. A 130,497-token request
through Aiah produced no text before its 120-second request deadline. The
focused diagnostics share a three-minute deadline covering token counting and
inference. The deadline starts inside the review script, after runner and model
setup. If it expires, the script prints the partial diagnostic counts and exits
with an error. The same deadline covers reading response bodies. Diagnostic
responses are capped at 256 KiB, and tokenizer responses at 16 KiB. These
context stress measurements used synthetic prompts.

Each request reserves 512 tokens for the answer
and 256 for chat formatting, then budgets one token per UTF-8 byte of the
instructions and JSON-encoded path, contract, and patch. This conservative
estimate handles Unicode and JSON escaping without an extra request. Before
skipping a hunk that exceeds the estimate, Aiah asks the same Gemma server
to count the formatted prompt. A hunk fits when that count plus the answer
reserve fits the model window. Gemma diagnostics are limited to ten hunks per
run. Diagnostics prioritize runtime source over configuration, tests, fixtures,
and documentation, and spread requests across files of equal priority.
Deterministic assertion verification has a separate, bounded 100-hunk
budget, so it can still confirm a later finding after the model-request budget
is full. Hunks beyond either limit are reported as coverage gaps.

Aiah searches a bounded set of related tests and callers in the reviewed
revision and tries eligible unchanged assertions. It
can check several literal tests in one file and one unchanged, side-effect-free
caller that directly forwards its arguments to the changed function. New or
modified assertions, indirect or effectful callers, unsupported expressions,
and ambiguous control flow remain unsupported. If evidence would displace the
hunk, Aiah retries the budget check with the hunk alone. The workflow uses its
native Gemma endpoint for focused diagnostics. To enable exact counting locally,
set `AIAH_REVIEW_BASE_URL` to the native server’s loopback `/v1` URL. If a count
is unavailable, the reviewer reports the tokenizer failure separately. A
prompt is recorded as over budget when the tokenizer’s count plus the answer
reserve exceeds the model window.

Focused reviews prioritize avoiding false alarms. Aiah reports an assertion
mismatch only when an unchanged assertion calls the changed function through a
verified import, the same literal input satisfied it before, and replay shows it
fails afterward. This applies to a narrow set of pure JavaScript and TypeScript
expressions and guard/return flows, plus the existing Python assertion subset.
The verifier reads committed source without
running code from the proposed change. A free-form review contract can
supersede a test, so those runs produce model diagnostics only.

### Native regression checks in shadow mode

Use a maintainer-written probe for Rust and other runtimes outside static
replay. The same probe runs against both Git archives with an offline,
non-root, read-only container and a pinned local Docker image. Prepare any
build dependencies in the trusted image before running the check. Each probe
has a ten-minute deadline, four CPUs, an 8 GiB memory cap, and up to 6 GiB of
temporary workspace for the checkout and build outputs. The runner keeps logs
in that workspace and forwards the last 4 KiB of each stream when the probe exits.

```sh
node scripts/pullfrog/check/regression.mts --repo path/to/repo \
  --base BASE_SHA --head HEAD_SHA --image sha256:IMAGE_ID --probe probe.sh
```

The probe starts in the archived repository. Exit `0` when the behavior
passes, `10` when the specific assertion fails, and another code for a
build, setup, or infrastructure failure. The report records both outcomes,
the commit IDs, and the probe hash. For a fix, add `--expect fix` to require
the base to fail the assertion and the head to pass. For a clean control,
`--expect clean` requires both snapshots to pass. Git export attributes
are ignored so tracked file bytes reach the probe unchanged. Submodule
contents must be available separately if the probe needs them. These results are for shadow
evaluation. Publishing still uses committed assertion replay.

For additional provenance, pass `--unchanged-test test/path.js`. Aiah checks
that this exact path is a regular tracked blob with the same object ID in both
commits and records the path and IDs in the advisory result. This records file
identity only; it does not prove the probe executed that test.

For a built-in Node test runner check, use `--node-test "exact test name"`
with `--unchanged-test test/path.test.js` instead of `--probe SCRIPT`. Aiah
runs only that exact top-level test name from the archived file. One passing
test passes; one Node assertion failure is reported as a regression. Missing
or duplicate names, setup errors, skipped tests, and non-assertion failures are
inconclusive. This mode remains advisory and does not change publication
verification.

To score already-run named-test evidence against frozen full-review selections,
run `node scripts/check/native-rollout.mts native-review.json`. Each review
record carries the PR range, paired full-review times, baseline and add-on
selection IDs, and the corresponding native replay reports. The scorer runs no
tests. A replay must use one image per PR range and match its pinned commits,
test path/name, and unchanged blob IDs. Unmatched selection IDs remain
unresolved. Selecting a replayed clean control counts as clean coverage; it is
not a false alarm. The output is marked advisory and is separate from the
publication gate.

To enable native regression checks for manually dispatched Pullfrog reviews, set
`AIAH_NATIVE_PROBE` to the path of a maintainer-owned shell probe in the
workflow checkout and `AIAH_NATIVE_IMAGE` to a probe image pinned by registry
digest, such as `ghcr.io/OWNER/IMAGE@sha256:DIGEST`. Reviews run the check
by default when both variables are set. Uncheck `native_shadow` to skip it
for an individual run. The workflow keeps the
probe in its original checkout, then runs it against the reviewed merge base
and PR head. For a local run, the native shadow entry point also accepts a
preloaded Docker image ID. The summary records the probe hash, image ID, and each
snapshot's outcome and elapsed time. An assertion failure on the head after a
passing base is a regression. Inconclusive results include a reason, such as a
setup failure, deadline, or output limit.

The Actions summary shows the failed assertion's location, input, expected
value, and observed value. It counts selected hunks where an unchanged committed
assertion could be replayed on both versions, along with unsupported hunks and
confirmed findings. Aiah reports each failing assertion once, even when multiple
hunks independently reproduce the same failure. Other coverage gaps, such as capped or oversized hunks, are
reported separately. Assertion checks can still run when Gemma skips a hunk.
Unverified suggestions stay in the run log.

## Agent client compatibility

| Client             | Local API               | Configuration                                                                                                                                   |
| ------------------ | ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| OpenCode v1 and v2 | OpenAI Chat Completions | Configure a project provider with `@ai-sdk/openai-compatible`, the base URL `http://127.0.0.1:8402/v1`, and the model ID from `GET /v1/models`. |
| Claude Code        | Anthropic Messages      | Set `ANTHROPIC_BASE_URL=http://127.0.0.1:8402` and `ANTHROPIC_API_KEY=local`. The client appends `/v1/messages`.                                |

Both clients send requests directly to Aiah. OpenCode v2 can reuse a
background service, so use `opencode run --standalone` to exercise a fresh
project configuration. The client compatibility CI job runs real binaries
against a scripted loopback backend. Each client must display the model’s
text and complete a file-read tool round trip. To repeat those tests locally,
set `AIAH_TEST_OPENCODE_V1`, `AIAH_TEST_OPENCODE_V2`, and `AIAH_TEST_CLAUDE`
to their executable paths and run
`pnpm exec vitest run test/integration/agent-clients.test.mts`.

Run `node test/scripts/official-client-conformance.mts` to check the HTTP routes
against the official SDKs. On first use it fetches pinned, sparse Git submodules
and installs the matching SDK releases in a temporary directory. It runs six
unmodified upstream tests covering chat completion creation, message creation,
and token counting. These tests check request and response handling. The real
client tests above exercise streamed text and tool calls. The ordinary shim unit
tests run offline.

### Refresh upstream protocol references

Run `node scripts/update/submodule/pins.mts check` to compare pins with the
latest stable release tags (within each supported OpenCode major). A stale pin
returns exit code 1. Use `update` to stage the new gitlinks and refresh the
tag metadata, source links and CLI versions. Use `init` to inspect the pinned
files in a depth-one sparse checkout. Each command accepts optional names,
for example `init opencode-v2`. The Claude Code checkout supplies public
release notes. The Anthropic SDK supplies the Messages protocol reference.

Review upstream changes and rerun the SDK and real-client tests before
accepting changes to Aiah’s protocol behavior.

## Related references

- See the [command reference](./commands.md) for CLI task and server options.
- See the [API reference](./api.md) for exported backend and model interfaces.
- See [keyless CI guidance](./keyless-ci-ai.md) for backend provisioning constraints.

## Review, repair, and maintenance

Run **Aiah ship observer** from the default branch with a PR number and an
exact head SHA. From the checkout, `node scripts/ship/run.mts PR_NUMBER`
resolves the current head and opens the Actions run. Supply a second argument
to require an expected head before dispatching. The observer reads the
committed assertions and lists verified regressions, coverage gaps, and CI
state in the run summary. It separately reports whether a human reviewer
approved that head or requested changes. GitHub branch rules remain the
authority on whether an approval counts toward a merge. A missing result,
a moved commit, or a change to the workflow or its CI controls holds the PR
for human review. The workflow needs no Gemma download. Use the local review
pilot to track false positives, missed
regressions, abstentions, and elapsed time separately. A false positive
blocks promotion of the pilot results.

**Aiah supervised repair** takes the same PR and SHA plus the affected source
path. It requires failed CI and one verified regression in that file. The
default `metal` runtime uses a scoped OpenCode agent to submit one exact source
replacement; Aiah turns it into a Git patch against the approved PR head.
Select `llama-server` to use Pullfrog's patch proposal path. A separate job
replays the unchanged assertion and runs the repository checks. The optional
`open-draft` input opens a follow-up on a bot-owned branch targeting the
original PR branch. The draft describes the verification and how to undo
the change. Repairs leave the original branch available for human review.
If a draft write stops after pushing its branch, retry the failed job in the
same Actions run. It uses the successful validation job's artifact and
reuses the existing branch only if its parent and tree still match.

### Enable writes after validating protections

Keep `AIAH_SHIP_ENABLED` unset or false while testing. Reads and repair
previews remain available. The weekly dependency workflow reports its queue
without starting a dependency PR while writes are paused.

For an authorized rollout, use an eligible repository and require independent
approval of the latest push, human code-owner review, dismissal of stale
reviews, and the `Check`,
`Agent client compatibility`, and `llama.cpp server conformance` jobs from
GitHub Actions. Apply the rules to administrators, disallow force pushes, and
give the PR bot no bypass. The live gate reads classic branch protection and
active zero-bypass repository rulesets by minting a short-lived read-only token
from the dedicated check bot (`AIAH_CHECK_BOT_APP_ID` /
`AIAH_CHECK_BOT_PRIVATE_KEY`) scoped only to repository administration
(`read`) and Actions variables (`read`), with zero write permissions and no
static PAT. Set `AIAH_SHIP_WEEKLY_MINUTES` to the
weekly Actions budget and enable the switch after verifying the rules and
stop behavior in a test repository. Missing or unreadable protection and
budget data keep writes paused. Set the switch back to false to stop new
writes. Cancel active runs to stop their remaining tests. Cancel pending
native auto-merge requests on GitHub as well if you want to stop those
merges. GitHub processes requests that it already accepted independently
of the Aiah stop switch.

Run **Aiah ship rehearsal** to report branch protections, the live stop
switch, the configured budget, and GitHub native auto-merge readiness.
Rehearse the full flow in a protected test repository. Start from a PR with
a failing `Check` job and a verified regression. Confirm the preview applies
the expected fix, a stopped run opens no draft, and a retry creates one draft
from the validated tree. Try to merge with missing checks, stale approval,
and fresh independent approval.

Once the repository passes rehearsal, run **Aiah guarded native auto-merge**
from the default branch with a PR number and the exact head SHA. It repeats
the live stop, protection, CI, and independent human approval checks before
requesting native squash auto-merge. If GitHub rejects the request, it leaves
the PR for the maintainer. GitHub applies its repository rules at merge time.

GitHub releases still use the release app. The release workflow verifies the
version tag, its ancestry on the live default branch, and trusted CI before
minting a write token. Protect release tags before granting unattended
release access.

### Turn harness feedback into maintenance work

The weekly manager follows the oldest active bot PR before choosing an issue.
It uses open issues labeled `aiah-maintenance` as the queue and reports its
next item, runner minutes, and runner minutes per merged bot PR in the
summary. When the queue is idle, it looks for a failed required CI check on
the exact current head of an open same-repository PR. It prints one draft
issue with the failed checks, workflow run, and deduplication key. A newer PR
head or a previously recorded key is skipped. The manager leaves triage and
issue filing to the maintainer.

To bring over reviewer corrections or MCP harness feedback, redact the note
and pass a JSON object to `node scripts/ship/feedback.mts` on stdin. Use
`category`, `repository`, `proof`, `summary`, and `acceptance`. Supported
categories are `false-positive`, `missed-regression`, `ci-failure`, `flaky-ci`,
`slow-run`, and `workflow-friction`. The proof must link to a PR, issue, or Actions run in
that repository. The command prints a draft issue and a stable key to search
for before filing it. Review the draft and add the label when the evidence
is ready. The acceptance check becomes a regression test, a measurable
improvement, or a small guidance PR.

### Schedule approved repairs

Create three repository labels named `aiah-maintenance`,
`aiah-repair-ready`, and `aiah-repair-dispatched`. To approve a repair for
scheduling, a maintainer opens or reviews a maintenance issue, puts the
exact target at the beginning of the issue body, and applies the first two
labels together. Use a JSON object with the PR number, 40-character head
SHA, and source path. The issue author's repository association must be
owner, member, or collaborator.

```text
<!-- aiah-repair
{"pr":17,"head":"0123456789abcdef0123456789abcdef01234567","path":"src/example.mts"}
-->
```

The weekly manager follows an active bot PR first. It claims one approved
repair when the stop switch, protection, weekly budget, and PR head checks
all pass. The dispatch previews the repair by default. Set
`AIAH_SHIP_SCHEDULED_DRAFTS` to `true` after a protected live rehearsal to
allow validated scheduled repairs to open drafts. The repair job still
rechecks the stop switch before its writes.

The `aiah-repair-dispatched` label records the claim so a retry cannot launch
the same repair twice. If dispatch stops after claiming, check the Actions
run list for that issue number and head SHA before removing the claim label.
A run for that exact issue and head is still treated as dispatched. Use a
new approved issue for a new head.
