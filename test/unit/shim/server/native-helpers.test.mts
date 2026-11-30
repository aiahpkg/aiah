import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { expect, it, vi } from 'vitest'

import { LlamaRequestError } from '../../../../src/backends/llama-server.mts'
import {
  appendNativeContent,
  appendNativeToolDelta,
  appendNativeToolDeltas,
  asNativeToolDelta,
  assertNoNativeError,
  assertNoNativeStreamError,
  assertToolArguments,
  assertToolCallsForFinishReason,
  choiceHasOutput,
  describeShimFailure,
  firstNativeChoice,
  hashToolTraceValue,
  handleNativeChatCompletion,
  inspectNativeSseEvent,
  logNativeCompletion,
  logToolResult,
  logToolResults,
  openCodeReadOutcome,
  nativeErrorDetail,
  nativeFinishReason,
  nativeToolIndex,
  nativeToolText,
  promptOnce,
  promptOnceForRequest,
  parseNativeFrame,
  mayStartToolCall,
  recordNativeStreamChoice,
  safeTextEnd,
  streamChatResponse,
  startShimServer,
  toolPathHash,
  usesNativeChatTools,
  validateNativeCompletion,
  validateNativeToolCalls,
  validateStreamToolCalls,
  writeNativeSseText,
  type NativeStreamState,
  type ShimState,
} from '../../../../src/shim/server.mts'

function nativeState(): NativeStreamState {
  return {
    toolPolicy: {
      names: new Set(['read', 'write']),
      parallel: true,
      required: false,
    },
    firstOutput: false,
    rawOutput: '',
    toolCalls: new Map(),
  }
}

function shimState(): ShimState {
  return { log: vi.fn(), modelId: 'llama-server' } as unknown as ShimState
}

it('distinguishes rate limits and response timeouts on both wire formats', () => {
  for (const format of ['openai', 'anthropic'] as const) {
    expect(
      describeShimFailure(
        new LlamaRequestError('retry soon', 429, '3'),
        format,
      ),
    ).toMatchObject({
      errorType: 'rate_limit_error',
      retryAfter: '3',
      status: 429,
    })
    expect(
      describeShimFailure(
        new DOMException('timed out', 'TimeoutError'),
        format,
      ),
    ).toMatchObject({ errorType: 'timeout_error', status: 504 })
  }
})

it('directly tests redacted tool path/result helpers and malformed inputs', () => {
  const path = '.pullfrog-smoke/fallback.json'
  const pathHash = createHash('sha256').update(path).digest('hex').slice(0, 16)
  expect(hashToolTraceValue(path)).toBe(pathHash)
  expect(toolPathHash(JSON.stringify({ path }))).toEqual({ pathHash })
  expect(toolPathHash(JSON.stringify({ filePath: path }))).toEqual({ pathHash })
  expect(toolPathHash('{')).toEqual({})
  expect(toolPathHash('[]')).toEqual({})
  expect(toolPathHash('{}')).toEqual({})
  expect(
    openCodeReadOutcome(
      '{"content":[{"type":"text","text":"arbitrary success"}]}',
      path,
    ),
  ).toBe('unknown')
  expect(
    openCodeReadOutcome(
      JSON.stringify({
        content: [
          { type: 'text', text: `Read file ${path}, lines 1-1\n1: value` },
        ],
      }),
      path,
    ),
  ).toBe('success')
  expect(
    openCodeReadOutcome(
      `<path>${path}</path>\n<type>file</type>\ncontent`,
      path,
    ),
  ).toBe('success')
  expect(
    openCodeReadOutcome(
      JSON.stringify({
        error: { type: 'tool.execution', message: `File not found: ${path}` },
        content: [],
      }),
      path,
    ),
  ).toBe('missing')

  const cacheControlled = shimState()
  logToolResult(
    cacheControlled,
    {
      content: [{ type: 'text', text: `Read file ${path}, 0 lines` }],
      role: 'tool',
      tool_call_id: 'array-read',
    },
    new Map([['array-read', { name: 'read', path, pathHash }]]),
  )
  expect(cacheControlled.log).toHaveBeenCalledWith(
    expect.stringContaining('outcome=success'),
  )

  const state = shimState()
  const calls = new Map([
    ['read-id', { name: 'read', path: path, pathHash }],
    ['other-id', { name: 'search', pathHash }],
    ['no-path-id', { name: 'read' }],
  ])
  logToolResult(state, { content: 'file data', role: 'user' }, calls)
  logToolResult(state, { content: 'file data', role: 'tool' }, calls)
  logToolResult(
    state,
    { content: 'file data', role: 'tool', tool_call_id: 'unknown' },
    calls,
  )
  logToolResult(
    state,
    { content: 'file data', role: 'tool', tool_call_id: 'other-id' },
    calls,
  )
  logToolResult(
    state,
    { content: 'file data', role: 'tool', tool_call_id: 'no-path-id' },
    calls,
  )
  logToolResult(
    state,
    {
      content: JSON.stringify({
        content: [{ type: 'text', text: `Read file ${path}, 0 lines` }],
      }),
      role: 'tool',
      tool_call_id: 'read-id',
    },
    calls,
  )
  logToolResult(
    state,
    { content: 'read-id', role: 'tool', tool_call_id: 'read-id' },
    calls,
  )
  expect(state.log).toHaveBeenCalledTimes(1)
  expect(state.log).toHaveBeenCalledWith(
    expect.stringContaining(`path_sha256=${pathHash} outcome=success`),
  )

  const missingState = shimState()
  logToolResult(
    missingState,
    {
      content: JSON.stringify({
        isError: true,
        content: [{ type: 'text', text: `File not found: ${path}` }],
      }),
      role: 'tool',
      tool_call_id: 'missing-id',
    },
    new Map([['missing-id', { name: 'read', path, pathHash }]]),
  )
  expect(missingState.log).toHaveBeenCalledWith(
    expect.stringContaining('outcome=missing'),
  )

  const aggregateState = shimState()
  logToolResults(aggregateState, [
    {
      content: null,
      role: 'assistant',
      tool_calls: [
        {
          function: { arguments: JSON.stringify({ path }), name: 'read' },
          id: 'aggregate-id',
          type: 'function',
        },
      ],
    },
    { content: 'secret contents', role: 'tool', tool_call_id: 'aggregate-id' },
  ])
  expect(aggregateState.log).toHaveBeenCalledTimes(1)
  expect(
    String(vi.mocked(aggregateState.log).mock.calls[0]?.[0]),
  ).not.toContain(path)
})

it('records semantic native output immediately after write accepts a frame', async () => {
  const response = new EventEmitter() as EventEmitter & {
    write: (text: string) => boolean
  }
  response.write = () => false
  const onWrite = vi.fn()
  const pending = writeNativeSseText(
    response as never,
    'data: x\n\n',
    new AbortController().signal,
    onWrite,
  )
  await Promise.resolve()
  expect(onWrite).toHaveBeenCalledTimes(1)
  response.emit('drain')
  await pending
})

it('directly tests native completion and tool-call validators', () => {
  expect(
    usesNativeChatTools(
      {
        nativeToolsEnabled: true,
        nativeChatCompletion: vi.fn(),
      } as unknown as ShimState,
      {
        messages: [],
        model: 'llama-server',
        tools: [{ type: 'function', function: { name: 'read' } }],
      },
    ),
  ).toBe(true)
  expect(
    usesNativeChatTools(shimState(), { messages: [], model: 'llama-server' }),
  ).toBe(false)
  expect(nativeFinishReason('stop')).toBe('stop')
  expect(nativeFinishReason('tool_calls')).toBe('tool_calls')
  expect(nativeFinishReason('length')).toBe('length')
  expect(() => nativeFinishReason('content_filter')).toThrow(
    'unsupported finish_reason',
  )
  expect(firstNativeChoice({ choices: [{ finish_reason: 'stop' }] })).toEqual({
    finish_reason: 'stop',
  })
  expect(() => firstNativeChoice({ choices: [] })).toThrow(
    'no completion choices',
  )
  expect(() => firstNativeChoice({ choices: [null] })).toThrow(
    'malformed completion choice',
  )
  expect(() => firstNativeChoice({ choices: [{ index: 1 }] })).toThrow(
    'nonzero completion choice index',
  )
  expect(firstNativeChoice({ choices: [{ index: 0 }] })).toEqual({ index: 0 })
  expect(nativeErrorDetail('server error')).toBe('server error')
  expect(nativeErrorDetail({ message: 'typed error' })).toBe('typed error')
  expect(nativeErrorDetail({ code: 1 })).toBe('unspecified upstream error')
  expect(assertNoNativeError({ error: null })).toBeUndefined()
  expect(() =>
    assertNoNativeError({ error: { message: 'upstream down' } }),
  ).toThrow('upstream down')
  expect(() => assertNoNativeStreamError({ error: 'failed' })).toThrow('failed')
  expect(assertNoNativeStreamError({ error: null })).toBeUndefined()

  const valid = {
    function: { arguments: '{"path":"README.md"}', name: 'read' },
    id: 'call-1',
    type: 'function',
  }
  expect(validateNativeToolCalls(undefined)).toEqual([])
  expect(validateNativeToolCalls([valid])).toEqual(['read'])
  expect(() => validateNativeToolCalls('bad')).toThrow('malformed tool_calls')
  expect(() => validateNativeToolCalls([null])).toThrow('is malformed')
  expect(() => validateNativeToolCalls([{ ...valid, id: '' }])).toThrow('no id')
  expect(() =>
    validateNativeToolCalls([{ id: 'x', function: { arguments: '{}' } }]),
  ).toThrow('no function name')
  expect(() =>
    validateNativeToolCalls([{ id: 'x', function: { name: 'read' } }]),
  ).toThrow('no JSON arguments')
  expect(() => assertToolArguments(2, '{')).toThrow('malformed JSON arguments')
  expect(() => assertToolArguments(2, 'null')).toThrow('must be a JSON object')
  expect(assertToolArguments(2, '{}')).toBeUndefined()
  expect(() => assertToolCallsForFinishReason('tool_calls', [])).toThrow(
    'without a tool call',
  )
  expect(assertToolCallsForFinishReason('stop', [])).toBeUndefined()
  expect(() => assertToolCallsForFinishReason('stop', ['read'])).toThrow(
    'stop with a tool call',
  )
  expect(() => assertToolCallsForFinishReason('length', ['read'])).toThrow(
    'length with a tool call',
  )
  expect(
    validateNativeCompletion(
      {
        choices: [
          { finish_reason: 'tool_calls', message: { tool_calls: [valid] } },
        ],
        usage: { completion_tokens: 7 },
      },
      nativeState().toolPolicy,
    ),
  ).toEqual({
    finishReason: 'tool_calls',
    outputTokens: 7,
    toolNames: ['read'],
  })
  expect(() =>
    validateNativeCompletion(
      {
        choices: [{ finish_reason: 'stop' }],
        error: 'failed',
      },
      nativeState().toolPolicy,
    ),
  ).toThrow('failed')
  expect(() => parseNativeFrame('{')).toThrow('malformed native SSE JSON')
  expect(choiceHasOutput({ delta: { role: 'assistant' } })).toBe(false)
  expect(() =>
    recordNativeStreamChoice(
      { finish_reason: 'tool_calls' },
      { ...nativeState(), finishReason: 'stop' },
    ),
  ).toThrow('choice after finish_reason')
})

it('directly tests native streamed tool accumulation and content checks', () => {
  const state = nativeState()
  expect(appendNativeContent(undefined, state)).toBe(false)
  expect(appendNativeContent({ content: '' }, state)).toBe(false)
  expect(appendNativeContent({ content: 'ok' }, state)).toBe(true)
  expect(appendNativeToolDeltas({}, state)).toBe(false)
  expect(appendNativeToolDeltas({ tool_calls: [] }, state)).toBe(false)
  expect(
    asNativeToolDelta({
      function: { arguments: '{}', name: 'read' },
      id: 'call',
      index: 0,
    }),
  ).toEqual({ arguments: '{}', id: 'call', index: 0, name: 'read' })
  expect(() => asNativeToolDelta(null)).toThrow('malformed tool call delta')
  expect(() => nativeToolIndex(-1)).toThrow('invalid index')
  expect(() => nativeToolIndex(0.5)).toThrow('invalid index')
  expect(nativeToolText(undefined, 'name', 0)).toBe('')
  expect(() => nativeToolText(1, 'name', 0)).toThrow('malformed name')
  expect(() =>
    appendNativeToolDelta(
      { index: 1, function: { name: 'read', arguments: '{}' }, id: 'x' },
      state,
    ),
  ).not.toThrow()
  expect(() => validateStreamToolCalls(state)).toThrow(
    'omitted a tool call index',
  )
  state.toolCalls.clear()
  expect(validateStreamToolCalls(state)).toEqual([])
  expect(safeTextEnd('text', 0, [])).toBe(4)
  expect(safeTextEnd('hello ST', 0, ['STOP'])).toBe(6)
  expect(safeTextEnd('ok\ud83d', 0, [])).toBe(2)
  expect(mayStartToolCall('  ')).toBe(true)
  expect(mayStartToolCall('{"path":')).toBe(true)
  expect(mayStartToolCall('plain text')).toBe(false)
  expect(mayStartToolCall('```yaml\n')).toBe(false)

  const missingId = nativeState()
  missingId.toolCalls.set(0, { arguments: '{}', id: '', name: 'read' })
  expect(() => validateStreamToolCalls(missingId)).toThrow('no id')
  missingId.toolCalls.set(0, { arguments: '{}', id: 'id', name: '' })
  expect(() => validateStreamToolCalls(missingId)).toThrow('no function name')
  missingId.toolCalls.set(0, { arguments: '', id: 'id', name: 'read' })
  expect(() => validateStreamToolCalls(missingId)).toThrow('no JSON arguments')
  missingId.toolCalls.set(0, {
    arguments: '{"x":1}',
    id: 'id',
    name: 'read',
  })
  expect(validateStreamToolCalls(missingId)).toEqual(['read'])

  const outputState = nativeState()
  const outputLog = shimState()
  recordNativeStreamChoice(
    { delta: { content: 'text' }, finish_reason: null },
    outputState,
  )
  expect(outputState.semanticPending).toBe(true)
  expect(outputLog.log).not.toHaveBeenCalled()
  expect(inspectNativeSseEvent(':keepalive', nativeState())).toBe('control')
  const terminalState = nativeState()
  expect(
    inspectNativeSseEvent(
      'data: {"choices":[{"delta":{"content":"x"},"finish_reason":null}]}',
      terminalState,
    ),
  ).toBe('delta')
  terminalState.finishReason = 'stop'
  expect(inspectNativeSseEvent('data: [DONE]', terminalState)).toBe('done')
  expect(() => inspectNativeSseEvent('data: [DONE]', nativeState())).toThrow(
    'without a valid finish_reason',
  )
})

it('waits for streaming backpressure through an abortable drain event', async () => {
  const response = new EventEmitter() as EventEmitter & {
    write: (chunk: string) => boolean
  }
  response.write = () => false
  const pending = writeNativeSseText(
    response as never,
    'data: test\n\n',
    new AbortController().signal,
  )
  setTimeout(() => response.emit('drain'), 0)
  await expect(pending).resolves.toBeUndefined()
})

it('formats native completion logs without exposing call arguments', () => {
  const state = shimState()
  logNativeCompletion(state, {
    finishReason: 'tool_calls',
    outputTokens: 3,
    toolNames: ['read'],
  })
  expect(state.log).toHaveBeenCalledWith(
    '  -> finish_reason=tool_calls output~3tok transport=native tools=["read"]',
  )
})

it('covers direct request helper failures and prompt lifecycles', async () => {
  const response = new EventEmitter() as EventEmitter & {
    writableEnded: boolean
  }
  response.writableEnded = false
  await expect(
    handleNativeChatCompletion(
      shimState(),
      { messages: [], model: 'llama-server' },
      '{}',
      response as never,
    ),
  ).rejects.toThrow('forwarding is unavailable')

  const destroyed = new EventEmitter() as EventEmitter & {
    writableEnded: boolean
  }
  destroyed.writableEnded = false
  const session = {
    destroy: vi.fn(),
    prompt: vi.fn(async () => 'plain response'),
  }
  const state = {
    factory: { create: async () => session },
    log: vi.fn(),
    modelId: 'simulator',
  } as unknown as ShimState
  await expect(
    promptOnce(state, [{ content: 'hi', role: 'user' }]),
  ).resolves.toBe('plain response')
  await expect(
    promptOnceForRequest(
      state,
      [{ content: 'hi', role: 'user' }],
      destroyed as never,
    ),
  ).resolves.toBe('plain response')

  await expect(
    startShimServer({
      backend: {
        name: 'simulator',
        languageModel: async () => {
          throw new Error('model initialization failed')
        },
      } as never,
    }),
  ).rejects.toThrow('model initialization failed')

  const close = vi.fn(async () => {
    throw new Error('already closed')
  })
  const handle = await startShimServer({
    backend: {
      availability: async () => ({ available: true }),
      close,
      languageModel: async () => ({
        create: async () => ({ prompt: async () => 'unused' }),
      }),
      name: 'simulator',
    } as never,
  })
  await expect(handle.close()).resolves.toBeUndefined()
  expect(close).toHaveBeenCalledOnce()
})

it('covers generic stream fallback, backpressure, and pre-header failure', async () => {
  const response = new EventEmitter() as EventEmitter & {
    destroyed: boolean
    end: ReturnType<typeof vi.fn>
    headersSent: boolean
    off: EventEmitter['off']
    once: EventEmitter['once']
    write: ReturnType<typeof vi.fn>
    writeHead: ReturnType<typeof vi.fn>
    writableEnded: boolean
  }
  response.destroyed = false
  response.writableEnded = false
  response.headersSent = false
  response.writeHead = vi.fn(() => {
    response.headersSent = true
  })
  response.write = vi.fn(() => {
    setTimeout(() => response.emit('drain'), 0)
    return false
  })
  response.end = vi.fn(() => {
    response.writableEnded = true
  })
  const state = {
    factory: {
      create: async () => ({
        destroy: vi.fn(),
        prompt: async () => 'plain answer',
      }),
    },
    log: vi.fn(),
    modelId: 'simulator',
  } as unknown as ShimState
  await streamChatResponse(
    state,
    { messages: [], model: 'simulator', stream: true },
    [],
    1,
    response as never,
  )
  expect(response.write).toHaveBeenCalled()
  expect(response.end).toHaveBeenCalledWith('data: [DONE]\n\n')

  const destroyed = new EventEmitter() as EventEmitter & {
    destroyed: boolean
    writableEnded: boolean
  }
  destroyed.destroyed = true
  destroyed.writableEnded = false
  const untouched = {
    ...state,
    factory: { create: vi.fn() },
  } as unknown as ShimState
  await expect(
    streamChatResponse(
      untouched,
      { messages: [], model: 'simulator', stream: true },
      [],
      1,
      destroyed as never,
    ),
  ).resolves.toBeUndefined()
  expect(untouched.factory.create).not.toHaveBeenCalled()

  const failedResponse = new EventEmitter() as EventEmitter & {
    destroyed: boolean
    headersSent: boolean
    writableEnded: boolean
  }
  failedResponse.destroyed = false
  failedResponse.headersSent = false
  failedResponse.writableEnded = false
  const failedState = {
    ...state,
    factory: {
      create: async () => {
        throw new Error('create failed')
      },
    },
  } as unknown as ShimState
  await expect(
    streamChatResponse(
      failedState,
      { messages: [], model: 'simulator', stream: true },
      [],
      1,
      failedResponse as never,
    ),
  ).rejects.toThrow('create failed')

  const cancelledResponse = new EventEmitter() as EventEmitter & {
    destroyed: boolean
    end: ReturnType<typeof vi.fn>
    headersSent: boolean
    write: ReturnType<typeof vi.fn>
    writeHead: ReturnType<typeof vi.fn>
    writableEnded: boolean
  }
  cancelledResponse.destroyed = false
  cancelledResponse.headersSent = false
  cancelledResponse.writableEnded = false
  cancelledResponse.writeHead = vi.fn(() => {
    cancelledResponse.headersSent = true
  })
  cancelledResponse.write = vi.fn(() => true)
  cancelledResponse.end = vi.fn()
  const cancelledState = {
    ...state,
    factory: {
      create: async () => ({
        destroy: vi.fn(),
        prompt: () =>
          new Promise<string>(resolve => {
            setTimeout(() => {
              cancelledResponse.emit('close')
              resolve('late response')
            }, 0)
          }),
      }),
    },
  } as unknown as ShimState
  await expect(
    streamChatResponse(
      cancelledState,
      { messages: [], model: 'simulator', stream: true },
      [],
      1,
      cancelledResponse as never,
    ),
  ).resolves.toBeUndefined()
  expect(cancelledResponse.end).not.toHaveBeenCalled()
})
