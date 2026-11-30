# Persistent conversations

Use a conversation when later requests need earlier messages. Ordinary task helpers keep each request isolated.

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

Use `createConversation(factory, options)` with a custom provider.
The first prompt creates the provider session. Creating the conversation object does not start generation.

## Save and restore messages

`messages()` returns a copy of committed messages. Choose your own storage and retain the message order.
The library does not write conversation text to disk.

```js
const messages = conversation.messages()
const restored = await createAiahConversation({
  backend: 'llama-server',
  initialPrompts: messages,
})
```

The transcript contains the initial system instructions and completed user and assistant turns.
Do not supply the same system instructions again when restoring that transcript.
Partial output, cancelled turns, and failed structured responses do not enter committed history.

`reset()` restores the original initial messages. `reset([])` clears all messages, including the system instructions.
Both forms cancel active and queued work. `destroy()` also prevents future requests and is safe to repeat.
Separate conversations have separate histories.

## Stream and validate output

```js
const result = await conversation.promptStreaming('Explain the next change.', {
  abortSignal: controller.signal,
  onChunk({ raw }) {
    preview.textContent = raw
  },
})
```

Streaming callbacks receive provisional text. The completed response is committed after generation succeeds.
An abort rejects the operation and prevents its result from appearing in later context.

`promptStructured()` accepts a schema with a `parse(value)` method.
Only a response that passes that schema becomes a completed turn.
Corrective attempts use committed history and discard the failed attempt's native state.

## Bound retained context

The defaults are 32 turns and 32,768 UTF-16 code units. Set `maxTurns` and `maxCharacters` for the application.
The library rejects excess context instead of silently removing earlier messages.
These text limits are separate from a model's token window.
`contextStatus()` reports available native usage and window information.
A reported native overflow rejects the turn and discards the uncertain session.

Calls within one conversation run in order. Cancellation invalidates the active session before another turn continues.
The next request rebuilds native state from committed messages.
This recovery also applies after generation fails or the response fails validation.

## Provide a session factory

A factory declares `contextMode: 'native'` only when its sessions retain submitted messages and generated responses.
Native sessions must provide `contextStatus()` and report overflow.
The library does not infer retained history from a `clone()` method.

Factories with `contextMode: 'replay'`, or no declared mode, receive the full committed transcript for each new request.
The replay path creates a fresh session for each attempt. It works with the existing simulator and stateless adapters.
It preserves conversation behavior while avoiding dependence on provider-owned history.

## Verify the public API

```sh
pnpm run check:package
```

Packed-package checks cover browser and Node imports, transcript restore,
streaming, and reset with deterministic providers. Unit tests cover
cancellation, ordering, validation, bounds, and disposal.

## Require exact output explicitly

Conversation history preserves messages. It does not guarantee that the model follows a requested output format.

Use `promptStructured()` with a schema when downstream code requires a specific format. Validate the value before using it.
Do not silently strip arbitrary prose from a response or treat semantic recall as an exact-format pass.
The benchmark keeps these distinctions and returns failure when an exact-output assertion fails.
