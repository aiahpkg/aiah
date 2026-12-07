# Local inference shim

A loopback HTTP server that speaks both wire formats `llama-server` speaks -
the Anthropic Messages API and the OpenAI chat-completions API - over any aiah
registry backend. An Anthropic-speaking agent (Claude Code via
`ANTHROPIC_BASE_URL`) and an OpenAI-speaking one both run against local
inference with no API key, on the same port.

aiah is a `llama-server` client already, through the `llama-server` backend.
Serving the same routes closes the loop: aiah can talk to it, and present as
it to anything else.

## Run it

```sh
node --experimental-strip-types src/shim/serve.mts --port 8402 --backend llama-server
```

Backend selection follows the registry precedence: `--backend` wins, then
`AIAH_BACKEND`, then the availability probe. Point a client at the shim:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8402 ANTHROPIC_API_KEY=anything \
  claude --print --output-format stream-json "your prompt"
```

```sh
OPENAI_BASE_URL=http://127.0.0.1:8402/v1 OPENAI_API_KEY=anything
```

Any non-empty key satisfies client-side checks; the shim ignores auth
entirely. The server binds loopback only and refuses a routable interface,
mirroring the llama-server doctrine.

## Routes

| Route                                    | Notes                                                   |
| ---------------------------------------- | ------------------------------------------------------- |
| `POST /v1/messages`                      | Anthropic Messages, streaming and not                   |
| `POST /v1/messages/count_tokens`         | chars-over-four estimate                                |
| `POST /v1/chat/completions`              | OpenAI chat completions, streaming and not              |
| `POST /v1/chat/completions/input_tokens` | same estimate, `response.input_tokens` shape            |
| `GET /v1/models`                         | one entry, id is the selected backend, `owned_by: aiah` |
| `GET /health`, `GET /v1/health`          | `{"status": "ok"}`                                      |

Out of scope, because aiah has no tokenizer, no embeddings, and no slots to
report: `/completion`, `/tokenize`, `/detokenize`, `/embedding`, `/reranking`,
`/infill`, `/props`, `/slots`, `/metrics`, `/lora-adapters`, `/v1/responses`,
and llama-server's multi-model `/models` family.

## What it implements

- Streaming in each format's own shape. Anthropic gets the full SSE sequence
  (`message_start`, `content_block_start`, `content_block_delta` with
  `text_delta` and `input_json_delta`, `content_block_stop`, `message_delta`
  with `stop_reason` plus usage, `message_stop`); OpenAI gets
  `chat.completion.chunk` frames ending in `data: [DONE]`, with a usage-only
  frame when `stream_options.include_usage` asks for one.
- Incremental text on both APIs, including requests with tools. The shim holds
  prefixes that could be tool calls and sends tool arguments once validated.
  Disconnecting the client cancels the active request.
- System prompts as a string or a block array, plus OpenAI's `developer` role;
  `cache_control` markers are accepted and ignored.
- Tool use over a text-only backend interface: tool definitions become a
  prompt-engineered one-line JSON protocol, replies are scanned for a tool
  call through the shared JSON hardening - code fences, fullwidth
  punctuation, balanced-object extraction, plus an unbalanced-close repair
  for the one-brace-short calls observed live from Qwen2.5-Coder-7B - and a
  detected call comes back as a `tool_use` block or a `tool_calls` entry with
  `finish_reason: "tool_calls"`. Tool results round-trip back as tagged text
  from either an Anthropic `tool_result` block or an OpenAI `tool` turn.
- Native tool forwarding when `AIAH_LLAMA_NATIVE_TOOLS=true` against a backend
  that exposes `nativeChatCompletion` (`llama-server`): both
  `POST /v1/chat/completions` and `POST /v1/messages` (streaming and
  non-streaming) forward tool schemas, `tool_choice` (`auto`, `any`, `none`,
  `tool`, and `disable_parallel_tool_use`), and tool history (`tool_use` /
  `tool_result` blocks) through the backend's native tool-calling path instead
  of the text-only `# Tool protocol`, translating Anthropic requests and SSE
  events to and from the native OpenAI wire format so equivalent OpenAI and
  Anthropic tool requests share the same prompt prefix.
- `stop_sequences` and `stop` with truncation, and each format's own error
  envelope: `{"type": "error", ...}` for Anthropic, `{"error": {"code", ...}}`
  for OpenAI.
- A model-less OpenAI request, the way llama-server tolerates it: a single
  model has nothing to route, so an absent `model` takes the shim's own id.
- One OpenAI completion choice per request. Leave `n` unset or use `n: 1`.
  Requests for multiple choices return HTTP 400. [OpenAI Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- A 32 MiB request body limit for both API formats. Oversized requests return
  HTTP 413 in the format of the requested route.

## What real agent runs would still need

- Prompt caching. Every turn re-prefills the entire conversation; with Claude
  Code's default ~30k-token surface that is 60-70 s per call on a 7B.
- Parallel tool calls: only the first JSON object in a reply is detected.
- Enforced `max_tokens`, request-supplied `temperature` (decoding is pinned
  greedy), real tokenizer counts, images, thinking blocks, and `tool_choice`.

## Measured verdict with Claude Code 2.1.219

Real Claude Code completed turns against Qwen2.5-Coder-7B-Instruct through
the shim. With the default surface - 25 tools, ~30k input tokens - the 7B
ignored the tool protocol and answered in prose, so no tool was ever called.
With the tool list cut to Bash alone, ~10k input tokens, the full agentic
loop worked end to end: `tool_use` emitted, command executed, result consumed,
correct final answer. The shim is not the bottleneck; model capability at
full agent scale is.
