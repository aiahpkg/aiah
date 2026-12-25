# Persistent conversations

Use a conversation when later prompts need earlier turns. Regular task helpers run each call on its own.

```js
import { createAiahConversation } from '@aiah/core'

const conversation = await createAiahConversation({
  backend: 'llama-server',
  systemPrompt:
    'Help maintain this project. Preserve decisions from earlier turns.',
  maxTurns: 32,
  maxCharacters: 32768,
})

try {
  await conversation.prompt(
    'Our test fixtures must remain outside the checkout.',
  )
  const answer = await conversation.prompt('Where should the next fixture go?')
  console.log(answer)
} finally {
  conversation.destroy()
}
```

Use `createConversation(factory, options)` with a custom provider. Creating the conversation does not call the model yet. The first prompt opens the session.

## Save and restore messages

`messages()` returns a copy of saved turns in order. You pick where to store them. Aiah never writes chat history to disk.

```js
const messages = conversation.messages()
const restored = await createAiahConversation({
  backend: 'llama-server',
  initialPrompts: messages,
})
```

## Name a conversation offline

Import `@aiah/core/title` to name a conversation from its first user turn on CPU (~4 ms, no LLM needed):

```js
import { titleConversation } from '@aiah/core/title'

const label = titleConversation(conversation, { maxLength: 30 })
```

It stays on its own subpath so the main `@aiah/core` bundle adds zero bytes if you do not import it.

The saved list holds the system prompt plus finished user and assistant turns. Do not pass the same system prompt twice when restoring. Partial replies, canceled turns, and failed structured replies are never saved.

`reset()` goes back to the initial messages. `reset([])` clears everything, including the system prompt. Both stop active and queued work. `destroy()` blocks future calls and is safe to call more than once. Each conversation keeps its own history.

## Stream and validate output

```js
const result = await conversation.promptStreaming('Explain the next change.', {
  abortSignal: controller.signal,
  onChunk({ raw }) {
    preview.textContent = raw
  },
})
```

Stream callbacks receive draft text as it arrives. The final reply is saved only after generation finishes. Aborting rejects the call and keeps that turn out of history.

`promptStructured()` takes a schema with a `parse(value)` method. Only a valid reply is saved to history. Retries rebuild from saved history and throw away failed native state.

## Bound retained context

The defaults are 32 turns and 32,768 UTF-16 characters. Set `maxTurns` and `maxCharacters` to fit your app. Aiah rejects extra input instead of silently dropping old messages. These text limits are separate from the model's token window. `contextStatus()` shows native usage and window size when available. If native context overflows, the turn fails and the broken session is dropped.

Calls on one conversation run one by one in order. Canceling drops the active session before the next turn starts. The next call rebuilds native state from saved messages. The same recovery runs after a failed generation or bad schema output.

## Provide a session factory

Set `contextMode: 'native'` only when your provider keeps past turns inside the session. Native sessions must provide `contextStatus()` and report overflow. Aiah does not guess native support from a `clone()` method.

Factories with `contextMode: 'replay'` (or no mode set) receive the full saved history on every call. Replay starts a fresh session each time. It works with the simulator and stateless adapters without relying on provider memory.

## Verify the public API

```sh
pnpm run check:package
```

Package checks test browser and Node imports, restore, streaming, and reset with fake providers. Unit tests cover cancel, order, validation, limits, and cleanup.

## Require exact output explicitly

Chat history keeps past facts, but it does not guarantee strict output format.

Use `promptStructured()` with a schema whenever code needs an exact shape. Validate the value before using it. Never strip random text to fake a pass, and never count a loose answer as an exact format pass. Benchmarks follow this rule and fail when exact output breaks.
