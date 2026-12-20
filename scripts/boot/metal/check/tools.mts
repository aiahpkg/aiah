// Exercise the same Aiah shim and tool history used by agent clients.
import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { createLlamaServerBackend } from '../../../../src/backends/llama-server.mts'
import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Exercise OpenAI and Anthropic tool-calling flows through the Aiah shim against a bare-metal server.',
  help: 'Usage: node scripts/boot/metal/check/tools.mts <metal-base-url>',
  category: 'metal',
  tags: ['metal', 'check', 'tools', 'openai', 'anthropic', 'shim'],
  mutates: false,
}
import { startShimServer } from '../../../../src/shim/server.mts'
import { reviewEndpoint } from '../../../pullfrog/review/tokenizer.mts'

export async function runToolsCheck(base: string) {
  const runtime = reviewEndpoint(base, '/v1/chat/completions')
  const server = await startShimServer({
    backend: createLlamaServerBackend({ url: runtime.origin }),
    env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
  })
  const parameters = {
    type: 'object',
    properties: {},
    required: [],
    additionalProperties: false,
  }
  const name = 'lookup_receipt'
  const messages = [
    {
      role: 'user',
      content:
        'Look up my receipt. After the lookup, return only the receipt number.',
    },
  ]
  async function post<T = Record<string, unknown>>(
    path: string,
    body: object,
  ): Promise<T> {
    const response = await fetch(new URL(path, server.url), {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'anthropic-version': '2023-06-01',
      },
      body: JSON.stringify({ model: 'llama-server', max_tokens: 384, ...body }),
      signal: AbortSignal.timeout(120_000),
    })
    const result = await response.json()
    assert.equal(response.status, 200, JSON.stringify(result))
    return result as T
  }
  try {
    const tools = [
      {
        type: 'function',
        function: { name, description: 'Get the receipt number.', parameters },
      },
    ]
    type OpenAiChoice = {
      finish_reason: string
      message: {
        content: string
        tool_calls: Array<{
          id: string
          function: { name: string; arguments: string }
        }>
      }
    }
    const first = await post<{ choices: OpenAiChoice[] }>(
      '/v1/chat/completions',
      {
        messages,
        tools,
        tool_choice: 'required',
      },
    )
    const choice = first.choices[0]!
    assert.equal(choice.finish_reason, 'tool_calls')
    assert.equal(choice.message.tool_calls.length, 1)
    const [call] = choice.message.tool_calls
    assert.ok(call, 'Expected a tool call entry')
    assert.equal(call.function.name, name)
    assert.deepEqual(JSON.parse(call.function.arguments), {})
    assert.ok(call.id)
    const receipt = randomUUID().slice(0, 8)
    const second = await post<{ choices: OpenAiChoice[] }>(
      '/v1/chat/completions',
      {
        tools,
        tool_choice: 'none',
        messages: [
          ...messages,
          choice.message,
          {
            role: 'tool',
            tool_call_id: call.id,
            content: JSON.stringify({ receipt }),
          },
        ],
      },
    )
    assert.equal(second.choices[0]!.finish_reason, 'stop')
    assert.ok(
      second.choices[0]!.message.content.includes(receipt),
      'Expected the receipt from the tool result',
    )
    const streamed = await fetch(new URL('/v1/chat/completions', server.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        model: 'llama-server',
        messages,
        tools,
        tool_choice: 'required',
        max_tokens: 384,
        stream: true,
      }),
      signal: AbortSignal.timeout(120_000),
    })
    assert.equal(streamed.status, 200)
    const frames = (await streamed.text())
      .split(/\r?\n/)
      .filter(line => line.startsWith('data: '))
    assert.equal(frames.pop(), 'data: [DONE]')
    let streamedName = '',
      streamedArguments = '',
      finishReason = ''
    for (const frame of frames) {
      const [chunkChoice] = JSON.parse(frame.slice(6)).choices
      for (const delta of chunkChoice?.delta?.tool_calls ?? []) {
        assert.equal(delta.index, 0)
        streamedName += delta.function?.name ?? ''
        streamedArguments += delta.function?.arguments ?? ''
      }
      if (chunkChoice?.finish_reason) {
        finishReason = chunkChoice.finish_reason
      }
    }
    assert.equal(streamedName, name)
    assert.deepEqual(JSON.parse(streamedArguments), {})
    assert.equal(finishReason, 'tool_calls')
    const anthropic = await post<{
      stop_reason: string
      content: Array<{ type: string; name?: string; input?: unknown }>
    }>('/v1/messages', {
      messages,
      tools: [
        {
          name,
          description: 'Get the receipt number.',
          input_schema: parameters,
        },
      ],
      tool_choice: { type: 'tool', name },
    })
    assert.equal(anthropic.stop_reason, 'tool_use')
    const toolUse = anthropic.content.find(block => block.type === 'tool_use')
    assert.equal(toolUse?.name, name)
    assert.deepEqual(toolUse?.input, {})
    console.log('OpenAI tool call, tool result, and Anthropic tool use passed.')
  } finally {
    await server.close()
  }
}

if (isMainModule(import.meta.url)) {
  await runMain(async () => {
    const [base] = process.argv.slice(2)
    if (!base) {
      throw new Error('check-tools.mts METAL_BASE_URL')
    }
    await runToolsCheck(base)
  }, SCRIPT_META)
}
