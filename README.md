# 🐦‍🔥 aiah

<picture><img src="https://raw.githubusercontent.com/aiahpkg/aiah/HEAD/assets/coverage.svg?v=66258ab9f3b4" height="20" alt="Coverage" /></picture>

Aiah runs local AI tasks with Qwen3.5-4B (`Q6_K`, bounded thinking ≤256 tokens) across Node, browsers, and bare-metal Linux
KVM. It validates structured output, exposes OpenAI/Anthropic loopback HTTP
endpoints for agent clients, and provides a benchmark harness for testing local
models on real tasks.

## Packages

| Package                                       | Description                                                                                                                                                           |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`@aiah/core`](README.md)                     | Runtime-agnostic core API (`createAiahModel`, structured tasks, conversation API, streaming, `./bench`) with zero `node:*` imports.                                   |
| [`@aiah/node`](packages/node/README.md)       | Node.js runtime, `aiah` CLI (`serve`, `batch`, `lockstep`, etc.), Kev local decision client, and native macOS Apple Foundation Models shim.                           |
| [`@aiah/browser`](packages/browser/README.md) | Browser-safe bundle with a chunked WebGPU + OPFS Qwen3.5 streaming backend (`createWebGpuBackend`), zero-WASM GGUF BPE tokenizer, and `Q6_K`/`Q8_0`/DeltaNet shaders. |

## Install

```sh
pnpm install @aiah/core        # runtime-agnostic core
pnpm install @aiah/node        # Node runtime + `aiah` CLI
pnpm install @aiah/browser     # browser WebGPU Qwen3.5 streaming
```

From the Aiah checkout, download the pinned Qwen3.5-4B `Q6_K` GGUF and serve it with
`llama-server` on your machine:

```sh
python3 scripts/smolmaxxing/download-model.py ./model.gguf
llama-server --model ./model.gguf --host 127.0.0.1 --port 8080 --jinja --reasoning-budget 256
```

## Model builds & runtimes

- **Smolmaxxing `llama-server`** — Linux x64 prebake with Hyperion's mapped-page reclamation and optional warm-start cache (`AIAH_KEEP_MODEL_FILE_CACHE=1`) serving the pinned Qwen3.5-4B `Q6_K` (`3.28 GiB`, `--reasoning-budget 256`). See [patch credits](patches/smolmaxxing/README.md) and [prebake guide](docs/smolmaxxing.md).
- **Bare-metal boot (`metal` + `aiah-kvm`)** — Modular 64-bit x86-64 unikernel (`aiah-metal.elf`, compile-time model family selection `qwen35` default / `gemma4` optional with zero dead code via `--gc-sections`) booting Qwen3.5-4B `Q6_K` directly on `/dev/kvm` (QEMU fallback) with 1–4 vCPUs, AVX-512 VNNI / AVX2, `Q6_K`/`Q8_0` kernels, Gated DeltaNet + partial-RoPE GQA, 2 MiB hugepages, `32,768` context, and persistent prefix checkpoints. See [Bare-metal boot](docs/gemma-boot.md).
- **GitHub Action (`aiahpkg/setup-gemma` / `prepare-gemma`)** — Zero-key CI action for both `metal` and `llama-server` with parallel 32 MiB SHA-256-verified downloads from `scripts/smolmaxxing/model.pin`. Pin by commit SHA from [`aiahpkg/setup-gemma`](https://github.com/aiahpkg/setup-gemma/releases).
- **Browser WebGPU (`@aiah/browser`)** — `32–256 MiB` chunked HTTP `Range`/shard streaming into OPFS, zero-WASM GGUF GPT-2 BPE (and SentencePiece) tokenizer, bounded thinking (`≤256` tokens), and WGSL `Q6_K`/`Q8_0`/DeltaNet/SwiGLU compute shaders (with tree-shakeable Gemma 4 `Q4_0`/GeGLU fundamentals). See [`@aiah/browser`](packages/browser/README.md).

## Usage

```js
import { createAiahModel } from '@aiah/core'

const model = await createAiahModel()
const { raw } = await model.promptStreaming(
  'Summarize this page in one sentence.',
)
console.log(raw)
```

`createAiahModel` picks a backend by precedence: the explicit `backend`
option, then the `AIAH_BACKEND` env var, then the availability probe order of
`llama-server`, `apple-fm`, then `windows-phi-silica`.
Select `simulator` explicitly for testing.

### Command suggestions

<!-- wh:fold allow -->

Node consumers can classify a request against their own action catalog:

```js
import { classifyIntent, withAiahModel } from '@aiah/core'

const result = await withAiahModel(
  model =>
    classifyIntent(model, {
      query: 'Inspect this project for dependency risks.',
      candidates: [
        { id: 'inspect-project', description: 'Inspect project dependencies.' },
        {
          id: 'repair-project',
          description: 'Apply dependency security repairs.',
        },
      ],
    }),
  { timeoutMs: 5000 },
)
```

A successful result contains an allowed `actionId` or `null` for abstention.
The caller owns argument validation and execution.
Invalid output returns a failed task result.
Cancellation and backend errors reject the operation.

`withAiahModel` requires an already running, cancellable loopback `llama-server` backend.
It performs no model installation or backend preparation.
Its shared deadline covers discovery, prompts, and session cleanup.
The callback's second argument supplies `abortSignal` for additional cancellable work.
`probeBackendAvailability` checks the same eligible backend without creating a model session.

### CLI

[`@aiah/node`](packages/node/README.md) ships an `aiah` bin for single-shot,
keyless AI steps in scripts and CI. Input arrives on stdin or `--input`; the
parsed result prints as one JSON line on stdout, diagnostics go to stderr.

<details>
<summary>Command examples, the exit-code contract, and batch mode</summary>

```sh
git diff | aiah commit-msg
printf 'Critical: 2\nHigh: 5\n' | aiah triage
aiah summarize --input README.md
aiah patch --input src/greet.js --instruction "use a template literal"
aiah classify-deps --input narrowed-dep-diff.json
aiah lockstep --input prepared-lockstep.json
aiah backends
printf '%s\n' '{"id":"a","task":"summarize","input":"release notes..."}' '{"id":"b","task":"commit-msg","input":"diff --git..."}' | aiah batch
```

Every prompt runs under a hard budget - `--timeout <ms>` or the
`AIAH_TIMEOUT_MS` env var, default 120000 - so a wedged engine can never hang
a job. Exit codes are the CI contract:

| code | meaning                                                         |
| ---- | --------------------------------------------------------------- |
| 0    | success - parsed JSON on stdout                                 |
| 1    | model or task failure - invalid reply, timeout, or engine error |
| 2    | usage error                                                     |
| 69   | no backend available - treat as a clean skip in CI              |

When nothing is provisioned the CLI prints the exact provisioning steps for
each backend and exits 69; `aiah backends` prints per-backend availability
JSON with the reason for every unavailable engine.

`aiah batch` reads a JSONL manifest (stdin or `--input`), runs every task over a single backend launch, and prints one JSON line per entry in manifest order - `{"id","ok":true,"value":…}` or `{"id","ok":false,"error":…}`. It exits 0 when the batch ran even if every task failed (failures are in-band lines), 2 on a malformed manifest (checked in full before any task runs), and 69 when no backend is available. `--timeout` is the per-task budget; `--raw` is not accepted.

</details>

### Lockstep

`aiah lockstep` analyzes one lockstep row with full or sparse materialization.
It validates cited evidence and proposed patches before returning a result.
Vowen checks changes with the repository's configured commands.
See [lockstep assistance](docs/lockstep/practices.md) for preparation, verification, and model evaluation.

Use the [conversation API](docs/conversation/practices.md) when requests need shared context.
It supports transcript restore, streaming, cancellation, and bounded history across native and replay providers.

### Serve

`aiah serve` turns any backend into a loopback HTTP server speaking both wire
formats `llama-server` does, on one port: the Anthropic Messages API
(`POST /v1/messages`, `/v1/messages/count_tokens`) and the OpenAI
chat-completions API (`POST /v1/chat/completions`,
`/v1/chat/completions/input_tokens`, `GET /v1/models`), plus `/health`. aiah
already talks to `llama-server` as a client, so serving the same routes lets
anything pointed at a local OpenAI base URL treat aiah as the server it would
otherwise run. Tool calling works on both sides and is emulated for plain-text
engines: the shim teaches the model a one-line JSON tool-call protocol in the
system prompt and reads the reply back into `tool_use` blocks or `tool_calls`,
with the same JSON repair hardening the tasks use.

```sh
aiah serve                  # 127.0.0.1:8402, backend from the registry probe
aiah serve --port 0         # let the OS pick a free port
aiah serve --backend llama-server
```

<details>
<summary><b>Pointing a client at it</b> - the two base-URL forms, and the one request field the shim ignores</summary>

Point any Anthropic-speaking client at the printed URL with
`ANTHROPIC_BASE_URL` and any non-empty `ANTHROPIC_API_KEY` (loopback only, no
auth). For example, [communique](https://github.com/jdx/communique) runs its
release-notes agent loop against local inference with no code changes:

```sh
communique --provider anthropic --model local \
  --base-url http://127.0.0.1:8402
```

An OpenAI-speaking client points at the same port's `/v1` prefix, the way it
would at `llama-server`:

```sh
OPENAI_BASE_URL=http://127.0.0.1:8402/v1 OPENAI_API_KEY=anything
```

The generic shim uses the backend's output-token budget. If the backend
reports that it reached the limit, the shim returns the partial text with
OpenAI's `length` finish reason or Anthropic's `max_tokens` stop reason.

</details>

### Bench

Run the `bench` evaluation harness against the built-in simulator, or score a
real backend with `--backend`:

```sh
pnpm run bench
pnpm run bench --backend=llama-server
pnpm run bench --scenario=lockstep --backend=llama-server --json
```

The default simulator checks the evaluation harness. Use an explicit backend to measure a real model.
The lockstep cases check response contracts. Run `pnpm run test:conformance` to verify upstream behavior.

See the [performance practices](docs/perf/practices.md) for package measurements and local model evaluation.
The [performance journal](docs/perf/journal.md) records measured results, rejected changes, and model limitations.
The [automation practices](docs/automation/practices.md) define deterministic setup, validation, and model fallback boundaries.

### Documentation

See the [API reference](./docs/api.md) for package exports and runtime guidance, the [command reference](./docs/commands.md) for every `aiah` subcommand and task, and the [service reference](./docs/service.md) for loopback HTTP routes and protocol behavior.

## Development

<details>
<summary>Contributor commands</summary>

```sh
pnpm install
pnpm run check
pnpm run test
```

Refresh the source coverage badge with a Vitest coverage summary.

```sh
pnpm exec vitest run --coverage --coverage.include='src/**/*.{mts,ts,mjs,cjs,js}' --coverage.exclude='**/*.d.{ts,mts,cts}' --coverage.reporter=json-summary
pnpm run coverage:badge
```

</details>

## License

MIT
