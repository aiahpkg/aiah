import { describe, expect, it } from 'vitest'

import {
  anthropicToNativeOpenAiMessages,
  anthropicToNativeOpenAiRequest,
  anthropicToolChoiceToOpenAi,
  applyAnthropicStopSequences,
  hasAnthropicToolHistory,
  nativeCompletionToAnthropicMessage,
  nativeStreamCallsToAnthropicMessage,
} from '../../../src/shim/anthropic-native.mts'
import type { AnthropicMessagesRequest } from '../../../src/shim/anthropic.mts'

function baseRequest(
  overrides: Partial<AnthropicMessagesRequest> = {},
): AnthropicMessagesRequest {
  return {
    max_tokens: 384,
    messages: [{ content: 'hello', role: 'user' }],
    model: 'llama-server',
    ...overrides,
  }
}

describe('hasAnthropicToolHistory', () => {
  it('returns false for plain text messages', () => {
    expect(
      hasAnthropicToolHistory([
        { content: 'hi', role: 'user' },
        { content: [{ text: 'hello', type: 'text' }], role: 'assistant' },
      ]),
    ).toBe(false)
  })

  it('detects tool_use and tool_result blocks in message history', () => {
    expect(
      hasAnthropicToolHistory([
        {
          content: [
            { id: 'toolu_1', input: {}, name: 'lookup', type: 'tool_use' },
          ],
          role: 'assistant',
        },
      ]),
    ).toBe(true)
    expect(
      hasAnthropicToolHistory([
        {
          content: [
            {
              content: '{"ok":true}',
              tool_use_id: 'toolu_1',
              type: 'tool_result',
            },
          ],
          role: 'user',
        },
      ]),
    ).toBe(true)
  })
})

describe('anthropicToolChoiceToOpenAi', () => {
  it('maps auto, any, none, and named tool choices with disable_parallel_tool_use', () => {
    expect(anthropicToolChoiceToOpenAi(undefined)).toEqual({})
    expect(anthropicToolChoiceToOpenAi(null)).toEqual({})
    expect(anthropicToolChoiceToOpenAi({ type: 'auto' })).toEqual({
      toolChoice: 'auto',
    })
    expect(
      anthropicToolChoiceToOpenAi({
        disable_parallel_tool_use: true,
        type: 'auto',
      }),
    ).toEqual({
      parallelToolCalls: false,
      toolChoice: 'auto',
    })
    expect(anthropicToolChoiceToOpenAi({ type: 'any' })).toEqual({
      toolChoice: 'required',
    })
    expect(
      anthropicToolChoiceToOpenAi({
        disable_parallel_tool_use: true,
        type: 'any',
      }),
    ).toEqual({
      parallelToolCalls: false,
      toolChoice: 'required',
    })
    expect(anthropicToolChoiceToOpenAi({ type: 'none' })).toEqual({
      toolChoice: 'none',
    })
    expect(
      anthropicToolChoiceToOpenAi({ name: 'lookup_receipt', type: 'tool' }),
    ).toEqual({
      toolChoice: { function: { name: 'lookup_receipt' }, type: 'function' },
    })
    expect(
      anthropicToolChoiceToOpenAi({
        disable_parallel_tool_use: true,
        name: 'lookup_receipt',
        type: 'tool',
      }),
    ).toEqual({
      parallelToolCalls: false,
      toolChoice: { function: { name: 'lookup_receipt' }, type: 'function' },
    })
  })
})

describe('anthropicToNativeOpenAiRequest', () => {
  it('matches check/tools.mts OpenAI prompt payload for KV prefix cache compatibility', () => {
    const parameters = {
      additionalProperties: false,
      properties: {},
      required: [],
      type: 'object',
    }
    const prompt =
      'Look up my receipt. After the lookup, return only the receipt number.'
    const translated = anthropicToNativeOpenAiRequest({
      max_tokens: 384,
      messages: [{ content: prompt, role: 'user' }],
      model: 'llama-server',
      tool_choice: { name: 'lookup_receipt', type: 'tool' },
      tools: [
        {
          description: 'Get the receipt number.',
          input_schema: parameters,
          name: 'lookup_receipt',
        },
      ],
    })
    expect(translated).toEqual({
      max_tokens: 384,
      messages: [{ content: prompt, role: 'user' }],
      model: 'llama-server',
      tool_choice: { function: { name: 'lookup_receipt' }, type: 'function' },
      tools: [
        {
          function: {
            description: 'Get the receipt number.',
            name: 'lookup_receipt',
            parameters,
          },
          type: 'function',
        },
      ],
    })
    // Verify no Anthropic-only keys leak and serve.py template normalization
    // reduces tool_choice to the exact same single-tool required template as
    // OpenAI Call 3/5.
    expect(Object.keys(translated).toSorted()).toEqual([
      'max_tokens',
      'messages',
      'model',
      'tool_choice',
      'tools',
    ])
  })

  it('translates system, assistant tool_use, user tool_result, is_error, stop_sequences, temperature, and stream', () => {
    const translated = anthropicToNativeOpenAiRequest({
      max_tokens: 256,
      messages: [
        { content: [{ text: 'Check two items', type: 'text' }], role: 'user' },
        {
          content: [
            { text: 'Checking now.', type: 'text' },
            {
              id: 'call_1',
              input: { item: 'a' },
              name: 'read_item',
              type: 'tool_use',
            },
            {
              id: 'call_2',
              input: { item: 'b' },
              name: 'read_item',
              type: 'tool_use',
            },
          ],
          role: 'assistant',
        },
        {
          content: [
            {
              content: [{ text: '{"value":1}', type: 'text' }],
              tool_use_id: 'call_1',
              type: 'tool_result',
            },
            {
              content: 'not found',
              is_error: true,
              tool_use_id: 'call_2',
              type: 'tool_result',
            },
            { text: 'Summarize the results.', type: 'text' },
          ],
          role: 'user',
        },
      ],
      model: 'llama-server',
      stop_sequences: ['END', '', 'STOP'],
      stream: true,
      system: [
        {
          cache_control: { type: 'ephemeral' },
          text: 'Be brief.',
          type: 'text',
        },
      ],
      temperature: 0.2,
      tool_choice: { disable_parallel_tool_use: true, type: 'auto' },
      tools: [{ name: 'read_item' }],
    })
    expect(translated).toEqual({
      max_tokens: 256,
      messages: [
        { content: 'Be brief.', role: 'system' },
        { content: 'Check two items', role: 'user' },
        {
          content: 'Checking now.',
          role: 'assistant',
          tool_calls: [
            {
              function: { arguments: '{"item":"a"}', name: 'read_item' },
              id: 'call_1',
              type: 'function',
            },
            {
              function: { arguments: '{"item":"b"}', name: 'read_item' },
              id: 'call_2',
              type: 'function',
            },
          ],
        },
        { content: '{"value":1}', role: 'tool', tool_call_id: 'call_1' },
        { content: 'Error: not found', role: 'tool', tool_call_id: 'call_2' },
        { content: 'Summarize the results.', role: 'user' },
      ],
      model: 'llama-server',
      parallel_tool_calls: false,
      stop: ['END', 'STOP'],
      stream: true,
      temperature: 0.2,
      tool_choice: 'auto',
      tools: [{ function: { name: 'read_item' }, type: 'function' }],
    })
  })

  it('sets assistant content to null when assistant turn contains only tool_use blocks', () => {
    const messages = anthropicToNativeOpenAiMessages(
      baseRequest({
        messages: [
          {
            content: [
              { id: 'call_only', input: {}, name: 'ping', type: 'tool_use' },
            ],
            role: 'assistant',
          },
          {
            content: [
              {
                content: '',
                is_error: true,
                tool_use_id: 'call_only',
                type: 'tool_result',
              },
            ],
            role: 'user',
          },
        ],
      }),
    )
    expect(messages).toEqual([
      {
        content: null,
        role: 'assistant',
        tool_calls: [
          {
            function: { arguments: '{}', name: 'ping' },
            id: 'call_only',
            type: 'function',
          },
        ],
      },
      { content: 'Error', role: 'tool', tool_call_id: 'call_only' },
    ])
  })

  it('handles inline system turns, image placeholders, and empty arrays cleanly', () => {
    const messages = anthropicToNativeOpenAiMessages(
      baseRequest({
        messages: [
          { content: 'extra rule', role: 'system' },
          { content: [{ type: 'image' }], role: 'user' },
          { content: [], role: 'user' },
          {
            content: [{ type: 'thinking' }, { text: 'done', type: 'text' }],
            role: 'assistant',
          },
        ],
      }),
    )
    expect(messages).toEqual([
      { content: 'extra rule', role: 'system' },
      { content: '[image omitted]', role: 'user' },
      { content: '', role: 'user' },
      { content: 'done', role: 'assistant' },
    ])
  })
})

describe('nativeCompletionToAnthropicMessage', () => {
  it('translates tool_calls and usage (including cached tokens) into Anthropic message', () => {
    const message = nativeCompletionToAnthropicMessage(
      {
        choices: [
          {
            finish_reason: 'tool_calls',
            index: 0,
            message: {
              content: 'Looking up now.',
              role: 'assistant',
              tool_calls: [
                {
                  function: { arguments: '{"id":42}', name: 'lookup_receipt' },
                  id: 'call_abc',
                  type: 'function',
                },
              ],
            },
          },
        ],
        usage: {
          completion_tokens: 19,
          prompt_tokens: 272,
          prompt_tokens_details: { cached_tokens: 272 },
        },
      },
      baseRequest(),
      { finishReason: 'tool_calls', outputTokens: 19 },
      100,
    )
    expect(message).toMatchObject({
      content: [
        { text: 'Looking up now.', type: 'text' },
        {
          id: 'call_abc',
          input: { id: 42 },
          name: 'lookup_receipt',
          type: 'tool_use',
        },
      ],
      model: 'llama-server',
      role: 'assistant',
      stop_reason: 'tool_use',
      stop_sequence: null,
      type: 'message',
      usage: {
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 272,
        input_tokens: 272,
        output_tokens: 19,
      },
    })
    expect(message.id).toMatch(/^msg_/)
  })

  it('maps finish_reason length to max_tokens and applies stop_sequences on text', () => {
    const truncated = nativeCompletionToAnthropicMessage(
      {
        choices: [
          {
            finish_reason: 'length',
            index: 0,
            message: { content: 'cut off', role: 'assistant' },
          },
        ],
      },
      baseRequest({ stop_sequences: ['cut'] }),
      { finishReason: 'length', outputTokens: 2 },
      50,
    )
    expect(truncated.stop_reason).toBe('max_tokens')
    expect(truncated.stop_sequence).toBeNull()
    expect(truncated.content).toEqual([{ text: 'cut off', type: 'text' }])
    expect(truncated.usage).toEqual({
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 0,
      input_tokens: 50,
      output_tokens: 2,
    })

    const stopped = nativeCompletionToAnthropicMessage(
      {
        choices: [
          {
            finish_reason: 'stop',
            index: 0,
            message: { content: 'keep STOP drop', role: 'assistant' },
          },
        ],
      },
      baseRequest({ stop_sequences: ['STOP'] }),
      { finishReason: 'stop', outputTokens: 4 },
      50,
    )
    expect(stopped.stop_reason).toBe('stop_sequence')
    expect(stopped.stop_sequence).toBe('STOP')
    expect(stopped.content).toEqual([{ text: 'keep ', type: 'text' }])

    // Non-string message content (e.g. null on tool-call completion) falls back to empty text.
    const toolOnly = nativeCompletionToAnthropicMessage(
      {
        choices: [
          {
            finish_reason: 'tool_calls',
            index: 0,
            message: {
              content: null,
              role: 'assistant',
              tool_calls: [
                {
                  function: { arguments: '{}', name: 'ping' },
                  id: 'call_null_content',
                  type: 'function',
                },
              ],
            },
          },
        ],
      },
      baseRequest(),
      { finishReason: 'tool_calls', outputTokens: 3 },
      20,
    )
    expect(toolOnly.stop_reason).toBe('tool_use')
    expect(toolOnly.content).toEqual([
      { id: 'call_null_content', input: {}, name: 'ping', type: 'tool_use' },
    ])
  })
})

describe('applyAnthropicStopSequences and nativeStreamCallsToAnthropicMessage', () => {
  it('ignores empty stop sequences and builds streamed tool_use blocks in index order', () => {
    expect(applyAnthropicStopSequences('abc', ['', 'z'])).toEqual({
      stopSequence: null,
      text: 'abc',
    })
    const calls = new Map([
      [1, { arguments: '{"n":2}', id: 'call_2', name: 'second' }],
      [0, { arguments: '{"n":1}', id: 'call_1', name: 'first' }],
    ])
    const message = nativeStreamCallsToAnthropicMessage({
      completionTokens: 12,
      fallbackInputTokens: 30,
      finishReason: 'tool_calls',
      id: 'msg_test',
      rawOutput: 'first{"n":1}second{"n":2}',
      rawText: '',
      request: baseRequest(),
      toolCalls: calls,
    })
    expect(message).toEqual({
      content: [
        { id: 'call_1', input: { n: 1 }, name: 'first', type: 'tool_use' },
        { id: 'call_2', input: { n: 2 }, name: 'second', type: 'tool_use' },
      ],
      id: 'msg_test',
      model: 'llama-server',
      role: 'assistant',
      stop_reason: 'tool_use',
      stop_sequence: null,
      type: 'message',
      usage: {
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
        input_tokens: 30,
        output_tokens: 12,
      },
    })

    const estimated = nativeStreamCallsToAnthropicMessage({
      completionTokens: undefined,
      fallbackInputTokens: 10,
      finishReason: 'stop',
      id: 'msg_est',
      rawOutput: 'estimated output text',
      rawText: 'estimated output text',
      request: baseRequest(),
      toolCalls: new Map(),
    })
    expect(estimated.usage.output_tokens).toBeGreaterThan(0)
  })

  it('defensively normalizes malformed blocks, missing ids/inputs, assistant images, non-array content, and omitted max_tokens', () => {
    expect(
      hasAnthropicToolHistory([
        {
          content: [null as unknown as { text: string; type: 'text' }],
          role: 'user',
        },
      ]),
    ).toBe(false)

    const translated = anthropicToNativeOpenAiMessages({
      messages: [
        {
          content: [
            null as unknown as { text: string; type: 'text' },
            { text: 123 as unknown as string, type: 'text' },
            { type: 'unknown_extension' } as unknown as {
              text: string
              type: 'text'
            },
            {
              content: 'ok',
              tool_use_id: '',
              type: 'tool_result',
            },
          ],
          role: 'user',
        },
        {
          content: [
            null as unknown as { text: string; type: 'text' },
            { type: 'image' } as unknown as { text: string; type: 'text' },
            { text: 456 as unknown as string, type: 'text' },
            {
              id: '',
              input: ['not-an-object'] as unknown as Record<string, unknown>,
              name: 789 as unknown as string,
              type: 'tool_use',
            },
          ],
          role: 'assistant',
        },
        {
          content: null as unknown as string,
          role: 'user',
        },
      ],
      model: 'llama-server',
    } as AnthropicMessagesRequest)

    expect(translated[0]).toEqual({
      content: 'ok',
      role: 'tool',
      tool_call_id: 'unknown',
    })
    expect(translated[1]).toMatchObject({
      content: '[image omitted]',
      role: 'assistant',
      tool_calls: [
        {
          function: { arguments: '{}', name: '' },
          id: expect.stringMatching(/^call_/),
          type: 'function',
        },
      ],
    })
    expect(translated[2]).toEqual({ content: '', role: 'user' })

    const noMax = anthropicToNativeOpenAiRequest({
      messages: [{ content: 'hi', role: 'user' }],
      model: 'llama-server',
    } as AnthropicMessagesRequest)
    expect(noMax.max_tokens).toBeUndefined()
  })
})
