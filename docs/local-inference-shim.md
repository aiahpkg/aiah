# Local inference shim

This is a local HTTP server that speaks both Anthropic Messages and OpenAI Chat Completions over any Aiah backend. Anthropic clients (like Claude Code via `ANTHROPIC_BASE_URL`) and OpenAI clients can both use local AI on the same port with no API key.

Aiah already talks to `llama-server` as a client. Serving the same routes lets Aiah act like `llama-server` for any tool.

## Run it

```sh
node --experimental-strip-types src/shim/serve.mts --port 8402 --backend llama-server
```

Backend pick order: `--backend` first, then `AIAH_BACKEND`, then auto-detect. Point a client at the shim:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8402 ANTHROPIC_API_KEY=anything \
  claude --print --output-format stream-json "your prompt"
```

```sh
OPENAI_BASE_URL=http://127.0.0.1:8402/v1 OPENAI_API_KEY=anything
```

Any non-empty key works because the shim ignores auth headers. Like `llama-server`, it binds to `127.0.0.1` only and refuses public hosts.

## Routes

| Route                                    | Notes                                                 |
| ---------------------------------------- | ----------------------------------------------------- |
| `POST /v1/messages`                      | Anthropic Messages, streaming or not                  |
| `POST /v1/messages/count_tokens`         | Estimate using `chars / 4`                            |
| `POST /v1/chat/completions`              | OpenAI chat completions, streaming or not             |
| `POST /v1/chat/completions/input_tokens` | Same estimate, `response.input_tokens` shape          |
| `GET /v1/models`                         | One entry: id is the active backend, `owned_by: aiah` |
| `GET /health`, `GET /v1/health`          | `{"status": "ok"}`                                    |

Out of scope (Aiah has no tokenizer, embeddings, or slots): `/completion`, `/tokenize`, `/detokenize`, `/embedding`, `/reranking`, `/infill`, `/props`, `/slots`, `/metrics`, `/lora-adapters`, `/v1/responses`, and multi-model `/models` routes.

## What it implements

- **Streaming in both formats**: Anthropic gets full SSE events (`message_start`, `content_block_start`, `content_block_delta` with `text_delta` and `input_json_delta`, `content_block_stop`, `message_delta` with `stop_reason` and usage, `message_stop`). OpenAI gets `chat.completion.chunk` frames ending in `data: [DONE]`, plus a final usage frame when `stream_options.include_usage` is set.
- **Live text with tools**: Both APIs stream text right away. The shim buffers text that looks like a tool call and sends tool args once valid. If the client disconnects, the shim cancels the active request.
- **System prompts**: Accepts a string or block array, plus OpenAI's `developer` role. Accepts and ignores `cache_control`.
- **Tool calls over text backends**: Turns tool specs into a one-line JSON prompt protocol. Cleans replies with shared JSON repair (code fences, fullwidth symbols, balanced objects, and missing closing brace fixes seen on Qwen2.5-Coder-7B). Returns a `tool_use` block or `tool_calls` entry with `finish_reason: "tool_calls"`. Converts Anthropic `tool_result` and OpenAI `tool` messages back into tagged text.
- **Native tool forwarding (`AIAH_LLAMA_NATIVE_TOOLS=true`)**: When the backend supports `nativeChatCompletion` (`llama-server`), both `POST /v1/chat/completions` and `POST /v1/messages` pass tool schemas, `tool_choice` (`auto`, `any`, `none`, `tool`, `disable_parallel_tool_use`), and tool history straight through native tool calling. Anthropic requests and SSE events translate to and from OpenAI format so both APIs share the same prompt prefix.
- **Stop words and error shapes**: Supports `stop_sequences` and `stop` with trimming. Returns `{"type": "error", ...}` for Anthropic and `{"error": {"code", ...}}` for OpenAI.
- **Optional `model` on OpenAI**: If `model` is omitted, the shim uses its own backend id.
- **Single choice only**: Leave `n` unset or set `n: 1`. Larger `n` returns HTTP 400. [OpenAI Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- **32 MiB body limit**: Larger bodies return HTTP 413 in that route's error shape.

## What real agent runs would still need

- Prompt caching (without it, every turn re-reads the whole chat; Claude Code's ~30k tokens took 60–70 s per call on a 7B model).
- Parallel tool calls (only the first JSON object in a reply is parsed).
- Enforced `max_tokens`, request `temperature` (sampling is pinned greedy), real token counts, images, thinking blocks, and `tool_choice`.

## Measured verdict with Claude Code 2.1.219

Claude Code ran real turns against Qwen2.5-Coder-7B-Instruct through the shim. With all 25 default tools (~30k input tokens), the 7B model ignored the tool format and wrote prose instead. With only the Bash tool (~10k input tokens), the full loop worked end to end: it emitted `tool_use`, ran the command, read the output, and gave the right answer. The shim is not the bottleneck; model size at full agent scale is.
