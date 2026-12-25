# Performance design

`@aiah/core` builds separate browser, Node, CLI, and benchmark entries. Node and CLI share common chunks, and public entry paths stay the same. The optional browser benchmark embeds a WebAssembly parser to check generated JS. That parser makes up most of its bundle size.

## Distribution and cache storage

Regular entries depend on `@sinclair/typebox` and bundle the value helpers they use. We tried externalizing those helpers. It shrank emitted bytes but slowed module load time, so we kept them bundled. Size reports count shared chunks and separate installed deps from built files.

`decmpfs` does two different things. Filesystem compression saves disk space while keeping normal files intact. Its binary packer wraps executables in a native launcher, which does not fit importable JS modules.

Copy tests show optional APFS cache compression is worth looking into, not adding a native dep to browser or Node entries. Gemma weights shrank far less than JS files. Compression cost and read speed still need their own tests before turning it on by default.

## Streaming responses

`streamPrompt` merges chunks as they arrive. It calls the early-field callback once as soon as the first target field can be parsed. That callback can fire before the model finishes. Treat it as a preview, not final validated output.

Canceling stops waiting and cleans up the stream. Reader locks always release on finish or error. The `llama-server` adapter forwards abort to the HTTP call. Streaming helpers never destroy a session owned by the caller.

## Persistent conversations

Normal task calls clone or create a fresh session and throw it away after. That keeps tasks from leaking state into each other. Use the [conversation API](../conversation/practices.md) when you want kept chat history.

The `llama-server` adapter sends the saved transcript on each call, so you can save and restore chats across restarts.

<details>
<summary>Conversation guarantees and provider behavior</summary>

| Requirement        | Behavior                                                                                         |
| ------------------ | ------------------------------------------------------------------------------------------------ |
| Initial context    | Bind system instructions once. Do not resend task-level system messages on every turn.           |
| Ordering           | Run turns one at a time in a conversation. Keep different conversations separate.                |
| Committed history  | Save only finished, valid turns. Never save partial or failed output.                            |
| Recovery           | Drop broken native state after cancel or error, then rebuild from saved history.                 |
| Reset and disposal | Ignore late replies after reset or destroy. Make `destroy()` safe to call more than once.        |
| Context limits     | Cap kept history and report native overflow. Saved history can be larger than the native window. |
| Persistence        | Let the caller store history. Return copies from `messages()` and never write chat text to disk. |

Providers must declare native memory clearly. The Apple shim clone starts a new process. The llama adapter sends messages per call without keeping server state. Having a `clone()` method does not prove persistent context.

The simulator has no native memory, so it uses the replay path. Stateful mock providers verify ordering, replay, isolation, and cleanup, not real model quality or speed.

A failed constrained prompt throws its error. The conversation drops uncertain native state and restores saved history before the next try.

</details>
