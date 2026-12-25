# 🐦‍🔥 aiah

<picture><img src="https://raw.githubusercontent.com/aiahpkg/aiah/HEAD/assets/coverage.svg?v=4b7ce6d0e5bf" height="20" alt="Coverage" /></picture>

Aiah runs local AI with Qwen3.5-4B (`Q6_K`, thinking capped at 256 tokens). It works in Node, browsers, and bare-metal Linux KVM. It checks JSON output, serves local OpenAI and Anthropic HTTP APIs, and runs model benchmarks.

## Packages

| Package                                       | What it does                                                                                                                               |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| [`@aiah/core`](README.md)                     | Core API (`createAiahModel`, structured tasks, chat, streaming, `./bench`). Uses zero `node:*` imports.                                    |
| [`@aiah/node`](packages/node/README.md)       | Node.js runtime, `aiah` CLI (`serve`, `batch`, `lockstep`), Kev client, and macOS Apple Foundation Models shim.                            |
| [`@aiah/browser`](packages/browser/README.md) | Browser bundle with WebGPU + OPFS Qwen3.5 streaming (`createWebGpuBackend`), zero-WASM GGUF tokenizer, and `Q6_K`/`Q8_0`/DeltaNet shaders. |

## Install

```sh
pnpm install @aiah/core        # core library
pnpm install @aiah/node        # Node runtime + `aiah` CLI
pnpm install @aiah/browser     # browser WebGPU Qwen3.5 streaming
```

From this repo, download the pinned Qwen3.5-4B `Q6_K` GGUF and run `llama-server`:

```sh
python3 scripts/smolmaxxing/download-model.py ./model.gguf
llama-server --model ./model.gguf --host 127.0.0.1 --port 8080 --jinja --reasoning-budget 256
```

## Model builds & runtimes

- **Smolmaxxing `llama-server`** — Prebuilt Linux x64 server with fast page reuse and optional warm cache (`AIAH_KEEP_MODEL_FILE_CACHE=1`). Serves pinned Qwen3.5-4B `Q6_K` (`3.28 GiB`, `--reasoning-budget 256`). See [patch credits](patches/smolmaxxing/README.md) and [prebake guide](docs/smolmaxxing.md).
- **Bare-metal boot (`metal` + `aiah-kvm`)** — Small 64-bit x86-64 guest (`aiah-metal.elf`, `qwen35` default or `gemma4` optional, trimmed with `--gc-sections`). Boots Qwen3.5-4B `Q6_K` on `/dev/kvm` (or QEMU) with 1–4 vCPUs, AVX-512 VNNI / AVX2, `Q6_K`/`Q8_0` kernels, Gated DeltaNet + GQA, 2 MiB hugepages, `32,768` context, and saved prefix state. See [Bare-metal boot](docs/gemma-boot.md).
- **GitHub Action (`aiahpkg/setup-gemma` / `prepare-gemma`)** — Keyless CI action for `metal` and `llama-server`. Downloads 32 MiB SHA-256-checked chunks from `scripts/smolmaxxing/model.pin`. Pin it by commit SHA from [`aiahpkg/setup-gemma`](https://github.com/aiahpkg/setup-gemma/releases).
- **Browser WebGPU (`@aiah/browser`)** — Streams `32–256 MiB` chunks into OPFS. Ships a zero-WASM GGUF GPT-2 BPE (and SentencePiece) tokenizer, 256-token thinking cap, and WGSL `Q6_K`/`Q8_0`/DeltaNet/SwiGLU shaders (plus tree-shakeable Gemma 4 `Q4_0`/GeGLU shaders). See [`@aiah/browser`](packages/browser/README.md).

## Usage

```js
import { createAiahModel } from '@aiah/core'

const model = await createAiahModel()
const { raw } = await model.promptStreaming(
  'Summarize this page in one sentence.',
)
console.log(raw)
```

`createAiahModel` picks the first ready backend in this order:

1. The `backend` option you pass.
2. The `AIAH_BACKEND` env var.
3. Auto-probe: `llama-server`, `apple-fm`, then `windows-phi-silica`.

Pick `simulator` directly for tests.

### Command suggestions

<!-- wh:fold allow -->

Node apps can match a user request to a fixed list of actions:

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

A good result returns one allowed `actionId`, or `null` if unsure. Your app checks the args and runs the action. Bad model output returns a failed result. Cancel signals and backend errors throw.

`withAiahModel` needs a running local `llama-server`. It does not download or start a model. One shared timeout covers lookup, prompts, and cleanup. The callback's second arg gives you `abortSignal`. Use `probeBackendAvailability` to check the backend without starting a session.

### CLI

[`@aiah/node`](packages/node/README.md) ships the `aiah` CLI for quick, keyless AI steps in scripts and CI. Pass input on stdin or with `--input`. It prints one JSON line to stdout and logs to stderr.

<details>
<summary>Command examples, exit codes, and batch mode</summary>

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

Every call has a hard time limit (`--timeout <ms>` or `AIAH_TIMEOUT_MS`, default `120000`). A stuck model cannot hang CI.

| Code | Meaning                                            |
| ---- | -------------------------------------------------- |
| 0    | Success — JSON printed to stdout                   |
| 1    | Model or task error — bad reply, timeout, or crash |
| 2    | Bad CLI flags or input                             |
| 69   | No backend ready — safe to skip in CI              |

If no backend is ready, `aiah` prints setup steps and exits `69`. Run `aiah backends` to see why each backend is ready or not.

`aiah batch` reads JSONL from stdin or `--input`. It runs all tasks on one backend launch and prints one JSON line per item in order: `{"id","ok":true,"value":…}` or `{"id","ok":false,"error":…}`. It exits `0` when the batch runs (even if items fail), `2` on bad JSONL, and `69` if no backend is ready. `--timeout` sets the per-task limit. `--raw` is not allowed.

</details>

### Lockstep

`aiah lockstep` checks one lockstep row with full or sparse files. It verifies every cited line and patch before it returns. Pulk checks the edits with your repo's commands. See [lockstep guide](docs/lockstep/practices.md).

Use the [conversation API](docs/conversation/practices.md) when turns share history. It handles restore, streaming, cancel signals, and history limits.

### Serve

`aiah serve` puts a local HTTP server in front of any backend. One port speaks both `llama-server` wire formats:

- Anthropic Messages API: `POST /v1/messages`, `/v1/messages/count_tokens`
- OpenAI Chat API: `POST /v1/chat/completions`, `/v1/chat/completions/input_tokens`, `GET /v1/models`
- Health check: `GET /health`

Any tool that talks to a local OpenAI or Anthropic URL can talk to `aiah serve`. Tool calls work on both sides. For plain-text backends, Aiah adds a one-line JSON tool format to the system prompt and turns replies into `tool_use` or `tool_calls`.

```sh
aiah serve                  # 127.0.0.1:8402, auto-picks a backend
aiah serve --port 0         # pick any free port
aiah serve --backend llama-server
```

<details>
<summary><b>Pointing a client at it</b> — base URLs and token limits</summary>

Point Anthropic clients at the server with `ANTHROPIC_BASE_URL` and any non-empty `ANTHROPIC_API_KEY` (loopback only, no auth). For example, [communique](https://github.com/jdx/communique) works out of the box:

```sh
communique --provider anthropic --model local \
  --base-url http://127.0.0.1:8402
```

Point OpenAI clients at the `/v1` path:

```sh
OPENAI_BASE_URL=http://127.0.0.1:8402/v1 OPENAI_API_KEY=anything
```

The shim uses the backend's token cap. When a reply hits the cap, Aiah returns the partial text with OpenAI `length` or Anthropic `max_tokens`.

</details>

### Bench

Run the `bench` suite on the built-in simulator, or test a real backend with `--backend`:

```sh
pnpm run bench
pnpm run bench --backend=llama-server
pnpm run bench --scenario=lockstep --backend=llama-server --json
```

The simulator tests the harness itself. Pass `--backend` to score a real model. Run `pnpm run test:conformance` to test `llama-server` wire rules.

See [performance practices](docs/perf/practices.md), [performance journal](docs/perf/journal.md), and [automation practices](docs/automation/practices.md).

### Documentation

- [API reference](./docs/api.md) — package exports and runtime tips
- [Command reference](./docs/commands.md) — every `aiah` CLI command and task
- [Service reference](./docs/service.md) — local HTTP routes and wire formats

## Development

<details>
<summary>Contributor commands</summary>

```sh
pnpm install
pnpm run check
pnpm run test
```

Update the coverage badge from a Vitest summary:

```sh
pnpm exec vitest run --coverage --coverage.include='src/**/*.{mts,ts,mjs,cjs,js}' --coverage.exclude='**/*.d.{ts,mts,cts}' --coverage.reporter=json-summary
pnpm run coverage:badge
```

</details>

## License

MIT
