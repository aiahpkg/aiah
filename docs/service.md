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
| `GET`  | `/health`                           | Report service health.                                                          |
| `GET`  | `/v1/models`                        | List the model identity exposed by the OpenAI-compatible API.                   |
| `POST` | `/v1/chat/completions`              | Accept OpenAI Chat Completions requests.                                        |
| `POST` | `/v1/chat/completions/input_tokens` | Estimate input token information using the server's supported request handling. |
| `POST` | `/v1/messages`                      | Accept Anthropic Messages requests.                                             |
| `POST` | `/v1/messages/count_tokens`         | Count message input tokens using the server's supported request handling.       |

The exact body fields, response shapes, and status codes are defined in the route handlers in `src/shim/server.mts`. Streaming responses adapt the backend stream to the protocol event format. Plain-text backends emulate tool calls through the control-token protocol described in the README.

## Authentication and limits

The server accepts loopback clients without authentication. Point Anthropic clients at the printed base URL with `ANTHROPIC_BASE_URL` and a non-empty `ANTHROPIC_API_KEY`. Point OpenAI clients at the printed base URL followed by `/v1`; a non-empty API key value is accepted by compatible clients.

The adapter ignores `max_tokens` because the model session interface has no output-token budget. It does not emit a `max_tokens` stop reason. Backend-level output limits may still end a reply.

## Pullfrog on GitHub Actions

Aiah’s [Pullfrog workflow](../.github/workflows/pullfrog.yml) starts Gemma on
the job runner, starts Aiah with the llama-server backend, and directs
Pullfrog’s OpenCode client to Aiah’s loopback Chat Completions endpoint.
The workflow calls `scripts/pullfrog/adapter.mts` to configure OpenCode and
`scripts/pullfrog/check/finish-reason.mts` to check Aiah’s completion log.
The provider key is a local placeholder. GitHub Actions runner usage still
applies.

Use **Actions → Pullfrog → Run workflow** for a short, read-only task. To
review a small change, include the diff in the prompt. For example, from
the Aiah checkout:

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

On a streaming Chat Completions request, Aiah forwards ordinary text from
a streaming backend as it arrives. It holds ambiguous prefixes and possible
tool calls until it can safely choose between text and a structured tool call.
The pinned Pullfrog OpenCode v2 runner counts text deltas as progress and
logs the answer when the text block ends. Prompt processing still happens
before the first text arrives. [Pullfrog event handler](https://github.com/pullfrog/pullfrog/blob/1f9a2b759b9328677661afb465550adeff6e5b58/agents/opencode2.ts#L372-L391)

The read-only adapter allows Pullfrog to select its review mode, read files,
and report progress. In **Verify Pullfrog reached Aiah**, `first_output_ms`
measures time from the streaming handler starting to Aiah writing the first
content or tool delta. `stream_duration_ms` measures through the end of that
response. Pullfrog can make several requests per review.

Check the answer in **Run Pullfrog against Aiah**. The **Verify Pullfrog
reached Aiah** step confirms the local model received a request and
finished a completion. Review the answer separately for accuracy.
Dispatch with `smoke: true` to require Pullfrog to return the expected final
text in the last completed response from Aiah.

The workflow disables Pullfrog’s automatic post-run reflection. Capture
confirmed review feedback as a maintainer-reviewed test or documented contract
with a link to its source. Scope it to the affected code and use it to guide
future reviews. The verifier still requires independent evidence before a
finding appears in a focused review summary.

Prebake publishes `aiah-llama` and `aiah-llama:gemma-preload` from the same
runtime layers. `gemma-preload` adds up to eight verified model ranges and
is the CI default. Set `AIAH_BAKE_MODEL_RANGES` to `false` to use the
runtime-only image. Prebake and the downloader share `gemma.pin`. The runner
reserves the baked ranges in that pin and pulls the image while it downloads
the other ranges. It checks the image's pin label before using any baked data
and fetches a baked range over
HTTP only if a matching image is missing that range or it fails verification.
The baked-range cache key includes the pin and the scripts that generate and
bake it. The budget is at most 256 MiB before image compression. Run
**Smolmaxxing runtime prebake** on `main` after changing the model pin, then
update the image digests in `images.pin` from the verified run summary.
`AIAH_RUNTIME_IMAGE` overrides the selected digest for the repository.

To update the model, run
`python3 scripts/repo/smolmaxxing/update-model.py REPO COMMIT_SHA FILE.gguf`.
The script verifies the published SHA-256, writes the per-range hashes, and
selects which ranges to bake. Repeated ranges share one baked copy. For ranges
that save the same download volume, the script favors ones that compress well.
Pass `--source PATH` to use a GGUF you already have.

### Review a pull request one change at a time

In **Actions → Pullfrog → Run workflow**, enter a PR number in `review`.
A full commit SHA with a parent reviews the commit against its first parent. Use `contract`
for the caller’s expected behavior and `path` to limit the review to one file.
For example, run `gh workflow run pullfrog.yml -f review=123 -f path=src/example.mts -f 'contract=A configured zero must be preserved.'`.

Focused reviews check supported committed assertions by default. Enable
`diagnostics` to start Gemma and record its review suggestions in the run log.
Supplying a `contract` also starts Gemma. Use `--verify-only` with the local
`scripts/pullfrog/review.mts` CLI to run the verifier without a model server.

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
The shared Gemma action defaults to 4,096 tokens. The pinned Gemma 4 E2B GGUF
supports up to 131,072 tokens, though that maximum is too slow for routine CI
reviews.
[Gemma model card](https://huggingface.co/google/gemma-4-E2B-it#models-overview)

On 2026-11-22, context stress tests on fresh two-core `ubuntu-24.04` runners
measured time to first text with prompt caching disabled. A 511-token prompt
took 7–8 seconds, 31,999 tokens took 16–17 minutes, 64,003 tokens took about
52 minutes, and 130,504 tokens took 108 minutes. A 130,497-token request
through Aiah produced no text before its 120-second request deadline. The
focused diagnostics share a three-minute deadline covering token counting and
inference. The deadline starts inside the review script, after runner and model
setup. These context stress measurements used synthetic prompts.

Each request reserves 512 tokens for the answer
and 256 for chat formatting, then budgets one token per UTF-8 byte of the
instructions and JSON-encoded path, contract, and patch. This conservative
estimate handles Unicode and JSON escaping without an extra request. Before
skipping a hunk that exceeds the estimate, Aiah asks the same Gemma server
to count the formatted prompt. A hunk fits when that count plus the answer
reserve fits the model window. The ten-hunk run cap is separate.

Aiah looks in the reviewed revision for one related test or caller and includes
a short excerpt and its location when it finds a match. If the excerpt would
displace the hunk, Aiah retries the budget check with the hunk alone. The
workflow uses its native Gemma endpoint for focused diagnostics. To enable exact
counting locally, set `AIAH_REVIEW_BASE_URL` to the native server’s loopback
`/v1` URL. If a count is unavailable, the reviewer keeps the conservative
limit and reports the reason for any skip.

Focused reviews prioritize avoiding false alarms. Aiah reports an assertion
mismatch only when an unchanged test imports the changed function, the same
literal input satisfied its assertion before the change, and replay shows it
fails afterward. This applies to a narrow set of single-return JavaScript,
TypeScript, and Python functions. The verifier reads committed source without
running code from the proposed change. A free-form review contract can
supersede a test, so those runs produce model diagnostics only.

The Actions summary contains the independently checked assertion and its
location, input, expected value, and observed value. It also reports coverage
gaps and how many eligible hunks received model requests. Committed assertion
checks still cover selected hunks when Gemma skips them. Unverified model
suggestions stay in the run log. The assertion verifier supports a limited set
of functions and test expressions.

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
