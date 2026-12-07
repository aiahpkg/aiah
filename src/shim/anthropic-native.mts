/**
 * @file Native tool-forwarding translation between Anthropic Messages
 *   (`/v1/messages`) and OpenAI Chat Completions (`/v1/chat/completions`) wire
 *   formats. Pure functions only, keeping `anthropic.mts` and `openai.mts`
 *   decoupled siblings.
 */

import { flattenContent, flattenSystem } from './anthropic.mts'
import { estimateTokens, newId } from './protocol.mts'
import type {
  AnthropicContentBlock,
  AnthropicMessageResult,
  AnthropicMessagesRequest,
  AnthropicRequestMessage,
  AnthropicToolChoice,
} from './anthropic.mts'
import type {
  OpenAiChatRequest,
  OpenAiFinishReason,
  OpenAiRequestMessage,
  OpenAiTool,
  OpenAiToolCall,
  OpenAiToolChoice,
} from './openai.mts'

export interface NativeToolChoiceTranslation {
  parallelToolCalls?: boolean | undefined
  toolChoice?: OpenAiToolChoice | undefined
}

export interface NativeStreamAnthropicParams {
  completionTokens?: number | undefined
  fallbackInputTokens: number
  finishReason: OpenAiFinishReason
  id: string
  rawOutput: string
  rawText: string
  request: AnthropicMessagesRequest
  toolCalls: ReadonlyMap<
    number,
    { arguments: string; id: string; name: string }
  >
}

export function hasAnthropicToolHistory(
  messages: readonly AnthropicRequestMessage[],
): boolean {
  for (const turn of messages) {
    if (!Array.isArray(turn.content)) {
      continue
    }
    for (const block of turn.content) {
      if (block === null || typeof block !== 'object') {
        continue
      }
      const type = (block as Record<string, unknown>)['type']
      if (type === 'tool_use' || type === 'tool_result') {
        return true
      }
    }
  }
  return false
}

export function anthropicToolChoiceToOpenAi(
  choice: AnthropicToolChoice | null | undefined,
): NativeToolChoiceTranslation {
  if (choice === undefined || choice === null) {
    return {}
  }
  const parallelToolCalls =
    'disable_parallel_tool_use' in choice &&
    choice.disable_parallel_tool_use === true
      ? false
      : undefined
  switch (choice.type) {
    case 'auto':
      return {
        ...(parallelToolCalls === undefined ? {} : { parallelToolCalls }),
        toolChoice: 'auto',
      }
    case 'any':
      return {
        ...(parallelToolCalls === undefined ? {} : { parallelToolCalls }),
        toolChoice: 'required',
      }
    case 'none':
      return { toolChoice: 'none' }
    case 'tool':
      return {
        ...(parallelToolCalls === undefined ? {} : { parallelToolCalls }),
        toolChoice: { function: { name: choice.name }, type: 'function' },
      }
  }
}

function translateAnthropicUserBlocks(
  blocks: readonly unknown[],
): OpenAiRequestMessage[] {
  const toolMessages: OpenAiRequestMessage[] = []
  const textParts: string[] = []
  for (const block of blocks) {
    if (block === null || typeof block !== 'object') {
      continue
    }
    const record = block as Record<string, unknown>
    switch (record['type']) {
      case 'image':
        textParts.push('[image omitted]')
        break
      case 'text':
        if (typeof record['text'] === 'string') {
          textParts.push(record['text'])
        }
        break
      case 'tool_result': {
        const id =
          typeof record['tool_use_id'] === 'string' &&
          record['tool_use_id'] !== ''
            ? record['tool_use_id']
            : 'unknown'
        const body = flattenContent(record['content'])
        const content =
          record['is_error'] === true
            ? body === ''
              ? 'Error'
              : `Error: ${body}`
            : body
        toolMessages.push({
          content,
          role: 'tool',
          tool_call_id: id,
        })
        break
      }
      default:
        break
    }
  }
  if (textParts.length > 0 || toolMessages.length === 0) {
    toolMessages.push({ content: textParts.join('\n'), role: 'user' })
  }
  return toolMessages
}

function toNativeAssistantToolCall(
  record: Record<string, unknown>,
): OpenAiToolCall {
  const id =
    typeof record['id'] === 'string' && record['id'] !== ''
      ? record['id']
      : newId('call', '_')
  const name = typeof record['name'] === 'string' ? record['name'] : ''
  const input =
    record['input'] !== null &&
    typeof record['input'] === 'object' &&
    !Array.isArray(record['input'])
      ? record['input']
      : {}
  return {
    function: { arguments: JSON.stringify(input), name },
    id,
    type: 'function',
  }
}

function translateAnthropicAssistantBlocks(
  blocks: readonly unknown[],
): OpenAiRequestMessage {
  const textParts: string[] = []
  const toolCalls: OpenAiToolCall[] = []
  for (const block of blocks) {
    if (block === null || typeof block !== 'object') {
      continue
    }
    const record = block as Record<string, unknown>
    switch (record['type']) {
      case 'image':
        textParts.push('[image omitted]')
        break
      case 'text':
        if (typeof record['text'] === 'string') {
          textParts.push(record['text'])
        }
        break
      case 'tool_use':
        toolCalls.push(toNativeAssistantToolCall(record))
        break
      default:
        break
    }
  }
  if (toolCalls.length > 0) {
    return {
      // oxlint-disable-next-line socket/prefer-undefined-over-null -- OpenAI assistant tool_calls wire format uses null content when no text accompanies tool calls.
      content: textParts.length > 0 ? textParts.join('\n') : null,
      role: 'assistant',
      tool_calls: toolCalls,
    }
  }
  return { content: textParts.join('\n'), role: 'assistant' }
}

export function anthropicToNativeOpenAiMessages(
  request: AnthropicMessagesRequest,
): OpenAiRequestMessage[] {
  const messages: OpenAiRequestMessage[] = []
  const system = flattenSystem(request.system)
  if (system !== undefined) {
    messages.push({ content: system, role: 'system' })
  }
  for (const turn of request.messages) {
    if (turn.role === 'system') {
      messages.push({ content: flattenContent(turn.content), role: 'system' })
      continue
    }
    if (typeof turn.content === 'string') {
      messages.push({ content: turn.content, role: turn.role })
      continue
    }
    if (!Array.isArray(turn.content)) {
      messages.push({ content: '', role: turn.role })
      continue
    }
    if (turn.role === 'user') {
      messages.push(...translateAnthropicUserBlocks(turn.content))
    } else {
      messages.push(translateAnthropicAssistantBlocks(turn.content))
    }
  }
  return messages
}

/**
 * Translate an Anthropic `/v1/messages` request into an OpenAI native
 * `/v1/chat/completions` payload. Only OpenAI-compatible fields are emitted so
 * strict upstreams (llama-server and metal) accept the request cleanly and
 * share KV prompt prefixes with equivalent OpenAI tool calls.
 */
export function anthropicToNativeOpenAiRequest(
  request: AnthropicMessagesRequest,
): OpenAiChatRequest {
  const tools: OpenAiTool[] | undefined =
    request.tools !== undefined && request.tools.length > 0
      ? request.tools.map(tool => ({
          function: {
            ...(tool.description === undefined
              ? {}
              : { description: tool.description }),
            name: tool.name,
            ...(tool.input_schema === undefined
              ? {}
              : { parameters: tool.input_schema }),
          },
          type: 'function',
        }))
      : undefined
  const { parallelToolCalls, toolChoice } = anthropicToolChoiceToOpenAi(
    request.tool_choice,
  )
  const stops = Array.isArray(request.stop_sequences)
    ? request.stop_sequences.filter(
        (item): item is string => typeof item === 'string' && item !== '',
      )
    : []
  return {
    ...(typeof request.max_tokens === 'number'
      ? { max_tokens: request.max_tokens }
      : {}),
    messages: anthropicToNativeOpenAiMessages(request),
    model: request.model,
    ...(parallelToolCalls === undefined
      ? {}
      : { parallel_tool_calls: parallelToolCalls }),
    ...(stops.length > 0 ? { stop: stops.slice(0, 4) } : {}),
    ...(request.stream === true ? { stream: true } : {}),
    ...(typeof request.temperature === 'number'
      ? { temperature: request.temperature }
      : {}),
    ...(toolChoice === undefined ? {} : { tool_choice: toolChoice }),
    ...(tools === undefined ? {} : { tools }),
  }
}

export function applyAnthropicStopSequences(
  raw: string,
  stopSequences: readonly string[] | undefined,
): { stopSequence: string | null; text: string } {
  let text = raw
  // oxlint-disable-next-line socket/prefer-undefined-over-null -- Anthropic wire format spells absent stop_sequence as null.
  let stopSequence: string | null = null
  for (const sequence of stopSequences ?? []) {
    if (sequence === '') {
      continue
    }
    const at = text.indexOf(sequence)
    if (at !== -1) {
      text = text.slice(0, at)
      stopSequence = sequence
    }
  }
  return { stopSequence, text }
}

function buildNativeAnthropicBlocks(
  rawText: string,
  toolCalls: ReadonlyArray<{
    arguments: string
    id: string
    name: string
  }>,
  finishReason: OpenAiFinishReason,
  stopSequences: readonly string[] | undefined,
): {
  content: AnthropicContentBlock[]
  stopReason: AnthropicMessageResult['stop_reason']
  stopSequence: string | null
} {
  if (toolCalls.length > 0) {
    const content: AnthropicContentBlock[] = []
    if (rawText !== '') {
      content.push({ text: rawText, type: 'text' })
    }
    for (const call of toolCalls) {
      content.push({
        id: call.id,
        input: JSON.parse(call.arguments) as Record<string, unknown>,
        name: call.name,
        type: 'tool_use',
      })
    }
    return {
      content,
      stopReason: 'tool_use',
      // oxlint-disable-next-line socket/prefer-undefined-over-null -- Anthropic wire format spells absent stop_sequence as null.
      stopSequence: null,
    }
  }
  if (finishReason === 'length') {
    return {
      content: [{ text: rawText, type: 'text' }],
      stopReason: 'max_tokens',
      // oxlint-disable-next-line socket/prefer-undefined-over-null -- Anthropic wire format spells absent stop_sequence as null.
      stopSequence: null,
    }
  }
  const { stopSequence, text } = applyAnthropicStopSequences(
    rawText,
    stopSequences,
  )
  return {
    content: [{ text, type: 'text' }],
    stopReason: stopSequence === null ? 'end_turn' : 'stop_sequence',
    stopSequence,
  }
}

/**
 * Translate a validated native OpenAI completion into an Anthropic
 * `message` response.
 */
export function nativeCompletionToAnthropicMessage(
  completion: Record<string, unknown>,
  request: AnthropicMessagesRequest,
  metadata: { finishReason: OpenAiFinishReason; outputTokens: number },
  fallbackInputTokens: number,
): AnthropicMessageResult {
  const choices = completion['choices'] as Array<Record<string, unknown>>
  const message = choices[0]!['message'] as Record<string, unknown>
  const rawText =
    typeof message['content'] === 'string' ? message['content'] : ''
  const rawCalls = Array.isArray(message['tool_calls'])
    ? (message['tool_calls'] as Array<{
        function: { arguments: string; name: string }
        id: string
      }>)
    : []
  const toolCalls = rawCalls.map(call => ({
    arguments: call.function.arguments,
    id: call.id,
    name: call.function.name,
  }))
  const { content, stopReason, stopSequence } = buildNativeAnthropicBlocks(
    rawText,
    toolCalls,
    metadata.finishReason,
    request.stop_sequences,
  )
  const usage = completion['usage'] as
    | {
        completion_tokens?: unknown
        prompt_tokens?: unknown
        prompt_tokens_details?: { cached_tokens?: unknown } | undefined
      }
    | undefined
  const inputTokens =
    typeof usage?.prompt_tokens === 'number'
      ? usage.prompt_tokens
      : fallbackInputTokens
  const outputTokens =
    typeof usage?.completion_tokens === 'number'
      ? usage.completion_tokens
      : metadata.outputTokens
  const cacheReadTokens =
    typeof usage?.prompt_tokens_details?.cached_tokens === 'number'
      ? usage.prompt_tokens_details.cached_tokens
      : 0
  return {
    content,
    id: newId('msg'),
    model: request.model,
    role: 'assistant',
    stop_reason: stopReason,
    stop_sequence: stopSequence,
    type: 'message',
    usage: {
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: cacheReadTokens,
      input_tokens: inputTokens,
      output_tokens: outputTokens,
    },
  }
}

/**
 * Assemble the final Anthropic `message` from validated native SSE stream
 * state so `buildSseFrames` can close any live text block and emit validated
 * `tool_use` blocks and `message_delta` / `message_stop`.
 */
export function nativeStreamCallsToAnthropicMessage(
  params: NativeStreamAnthropicParams,
): AnthropicMessageResult {
  const sortedCalls = [...params.toolCalls.entries()]
    .toSorted(([left], [right]) => left - right)
    .map(([, call]) => call)
  const { content, stopReason, stopSequence } = buildNativeAnthropicBlocks(
    params.rawText,
    sortedCalls,
    params.finishReason,
    params.request.stop_sequences,
  )
  const outputTokens =
    params.completionTokens ?? estimateTokens(params.rawOutput)
  return {
    content,
    id: params.id,
    model: params.request.model,
    role: 'assistant',
    stop_reason: stopReason,
    stop_sequence: stopSequence,
    type: 'message',
    usage: {
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 0,
      input_tokens: params.fallbackInputTokens,
      output_tokens: outputTokens,
    },
  }
}
