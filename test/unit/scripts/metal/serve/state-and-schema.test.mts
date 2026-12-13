import { afterEach, describe, expect, it, vi } from 'vitest'

import { VOCAB } from '../../../../../scripts/boot/metal/serve/constants.mts'
import {
  buildDraftHintFragments,
  buildTemplatePayload,
  normalizeContent,
  normalizeToolChoice,
  normalizeTools,
  parseAndValidateJsonOutput,
  parseToolCallOutput,
  prepareMessages,
  resolveCompletionBudget,
  schemaSupported,
  validateCompletionBody,
  validateSchema,
} from '../../../../../scripts/boot/metal/serve/schema.mts'
import type {
  NormalizedMessage,
  NormalizedTool,
  ResponseFormat,
} from '../../../../../scripts/boot/metal/serve/schema.mts'
import {
  AdapterError,
  AsyncLock,
  GuestRunMachine,
  GuestRunState,
  PrefixCacheMachine,
  PrefixCacheState,
  StateTransitionError,
  StreamState,
  StreamStateMachine,
} from '../../../../../scripts/boot/metal/serve/state.mts'

function makeRange(length: number): number[] {
  return Array.from({ length }, (_, index) => index)
}

function makeTool(
  name: string,
  parameters: Record<string, unknown> = { type: 'object' },
  strict = false,
): NormalizedTool {
  return {
    type: 'function',
    function: {
      name,
      description: '',
      parameters,
      strict,
    },
  }
}

describe('Metal serve state machines and AsyncLock', () => {
  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('enforces PrefixCacheMachine transitions and illegal transition guards', () => {
    const machine = new PrefixCacheMachine()
    expect(machine.state).toBe(PrefixCacheState.EMPTY)

    // Illegal transitions from EMPTY.
    expect(() => machine.commit(4096, 'm', 'abi')).toThrow(StateTransitionError)
    expect(() => machine.confirmCancelled(128)).toThrow(StateTransitionError)
    expect(machine.state).toBe(PrefixCacheState.EMPTY)

    // EMPTY -> EMPTY via invalidate().
    machine.invalidate()
    expect(machine.state).toBe(PrefixCacheState.EMPTY)

    // EMPTY -> IN_FLIGHT -> READY.
    machine.plan(makeRange(256), 128, 0)
    expect(machine.state).toBe(PrefixCacheState.IN_FLIGHT)
    expect(() => machine.plan(makeRange(256), 128, 0)).toThrow(
      StateTransitionError,
    )
    machine.markStarted()
    machine.markSaved()
    expect(machine.pending?.started).toBe(true)
    expect(machine.pending?.saved).toBe(true)
    machine.commit(4096, 'm', 'abi')
    expect(machine.state).toBe(PrefixCacheState.READY)
    expect(machine.cache?.checkpoint).toBe(128)
    expect(machine.pending).toBeNull()

    // Illegal transitions from READY.
    expect(() => machine.commit(4096, 'm', 'abi')).toThrow(StateTransitionError)
    expect(() => machine.confirmCancelled(128)).toThrow(StateTransitionError)
    expect(machine.state).toBe(PrefixCacheState.READY)

    // READY -> IN_FLIGHT -> READY with keepExisting=true.
    machine.plan(makeRange(256), 240, 128)
    machine.commit(4096, 'm', 'abi', true)
    expect(machine.state).toBe(PrefixCacheState.READY)
    expect(machine.cache?.checkpoint).toBe(128)

    // READY -> IN_FLIGHT -> EMPTY (commit with checkpoint === 0).
    machine.plan(makeRange(64), 0, 0)
    expect(machine.state).toBe(PrefixCacheState.IN_FLIGHT)
    machine.commit(4096, 'm', 'abi')
    expect(machine.state).toBe(PrefixCacheState.EMPTY)
    expect(machine.cache).toBeNull()

    // EMPTY -> IN_FLIGHT -> CANCELLED_CONFIRMED -> READY.
    machine.plan(makeRange(300), 256, 0)
    machine.confirmCancelled(128)
    expect(machine.state).toBe(PrefixCacheState.CANCELLED_CONFIRMED)
    expect(machine.pending?.confirmedOnCancel).toBe(true)
    expect(() => machine.confirmCancelled(128)).toThrow(StateTransitionError)
    expect(() => machine.plan(makeRange(300), 256, 0)).toThrow(
      StateTransitionError,
    )
    machine.commit(4096, 'm', 'abi')
    expect(machine.state).toBe(PrefixCacheState.READY)
    expect(machine.cache?.checkpoint).toBe(128)
    expect(machine.cache?.tokens).toEqual(makeRange(128))

    // READY -> IN_FLIGHT -> CANCELLED_CONFIRMED -> EMPTY (invalidate).
    machine.plan(makeRange(300), 256, 128)
    machine.confirmCancelled(128)
    machine.invalidate()
    expect(machine.state).toBe(PrefixCacheState.EMPTY)
    expect(machine.cache).toBeNull()
    expect(machine.pending).toBeNull()

    // setCache(entry) moves directly to READY and setCache(null) invalidates.
    machine.setCache({
      tokens: makeRange(16),
      checkpoint: 16,
      context: 4096,
      model: 'm',
      abi: 'abi',
    })
    expect(machine.state).toBe(PrefixCacheState.READY)
    machine.setCache(null)
    expect(machine.state).toBe(PrefixCacheState.EMPTY)
  })

  it('enforces GuestRunMachine terminal stickiness, validation, and STOPPED_BY_CALLBACK', () => {
    // Happy path: LAUNCHING -> RUNNING -> SAMPLING -> RUNNING -> COMPLETED.
    const run = new GuestRunMachine()
    expect(run.state).toBe(GuestRunState.LAUNCHING)
    expect(run.isTerminal).toBe(false)
    expect(run.transition(GuestRunState.RUNNING)).toBe(true)
    expect(run.transition(GuestRunState.SAMPLING)).toBe(true)
    expect(run.transition(GuestRunState.RUNNING)).toBe(true)
    expect(run.transition(GuestRunState.COMPLETED)).toBe(true)
    expect(run.isTerminal).toBe(true)

    // Invalid non-terminal transitions raise StateTransitionError.
    const launching = new GuestRunMachine()
    expect(() => launching.transition(GuestRunState.COMPLETED)).toThrow(
      StateTransitionError,
    )
    expect(() => launching.transition(GuestRunState.SAMPLING)).toThrow(
      StateTransitionError,
    )
    expect(() =>
      launching.transition(GuestRunState.STOPPED_BY_CALLBACK),
    ).toThrow(StateTransitionError)

    // Terminal states are sticky and cannot be overwritten.
    const terminals = [
      GuestRunState.TIMED_OUT,
      GuestRunState.CANCELLED,
      GuestRunState.STOPPED_BY_CALLBACK,
      GuestRunState.COMPLETED,
      GuestRunState.FAILED,
    ] as const
    const allStates = Object.values(GuestRunState)

    for (const terminal of terminals) {
      const machine = new GuestRunMachine()
      if (
        terminal === GuestRunState.COMPLETED ||
        terminal === GuestRunState.STOPPED_BY_CALLBACK
      ) {
        machine.transition(GuestRunState.RUNNING)
      }
      expect(machine.transition(terminal)).toBe(true)
      expect(machine.isTerminal).toBe(true)
      for (const other of allStates) {
        expect(machine.transition(other)).toBe(false)
        expect(machine.state).toBe(terminal)
      }
    }

    // STOPPED_BY_CALLBACK stays sticky even if wait() later reports failure/SIGTERM.
    const stopped = new GuestRunMachine()
    stopped.transition(GuestRunState.RUNNING)
    expect(stopped.transition(GuestRunState.STOPPED_BY_CALLBACK)).toBe(true)
    expect(stopped.transition(GuestRunState.FAILED)).toBe(false)
    expect(stopped.state).toBe(GuestRunState.STOPPED_BY_CALLBACK)
  })

  it('enforces StreamStateMachine transitions and terminal guards', () => {
    const stream = new StreamStateMachine()
    expect(stream.state).toBe(StreamState.IDLE)
    expect(stream.started).toBe(false)

    stream.transition(StreamState.TEXT_STREAMING)
    expect(stream.started).toBe(true)
    stream.transition(StreamState.TEXT_STREAMING)
    stream.transition(StreamState.TOOL_EMITTED)
    stream.transition(StreamState.TOOL_EMITTED)
    expect(() => stream.transition(StreamState.TEXT_STREAMING)).toThrow(
      StateTransitionError,
    )
    stream.transition(StreamState.FINISHED)
    expect(stream.isTerminal).toBe(true)

    for (const target of Object.values(StreamState)) {
      expect(() => stream.transition(target)).toThrow(StateTransitionError)
    }

    const emptyStream = new StreamStateMachine()
    emptyStream.transition(StreamState.FINISHED)
    expect(emptyStream.started).toBe(true)
  })

  it('enforces AsyncLock FIFO ordering, bounded timeouts, and timer cleanup', async () => {
    const lock = new AsyncLock()
    expect(lock.locked).toBe(false)
    expect(() => lock.release()).toThrow(/unlocked/i)

    expect(lock.tryAcquire()).toBe(true)
    expect(lock.locked).toBe(true)
    expect(lock.tryAcquire()).toBe(false)

    // Non-positive or NaN timeout fails immediately without queueing.
    expect(await lock.acquire(0)).toBe(false)
    expect(await lock.acquire(-5)).toBe(false)
    expect(await lock.acquire(Number.NaN)).toBe(false)

    // FIFO ordering across queued waiters.
    const order: string[] = []
    const w1 = lock.acquire().then(ok => {
      order.push(`w1:${String(ok)}`)
      return ok
    })
    const w2 = lock.acquire().then(ok => {
      order.push(`w2:${String(ok)}`)
      return ok
    })
    const w3 = lock.acquire().then(ok => {
      order.push(`w3:${String(ok)}`)
      return ok
    })

    lock.release()
    expect(await w1).toBe(true)
    lock.release()
    expect(await w2).toBe(true)
    lock.release()
    expect(await w3).toBe(true)
    expect(order).toEqual(['w1:true', 'w2:true', 'w3:true'])
    lock.release()
    expect(lock.locked).toBe(false)

    // Bounded timeout succeeds before deadline, fails after deadline, and clears timers.
    vi.useFakeTimers()
    const clearSpy = vi.spyOn(globalThis, 'clearTimeout')
    expect(await lock.acquire()).toBe(true)

    const timedOutWaiter = lock.acquire(50)
    const fastWaiter = lock.acquire(60_000)

    await vi.advanceTimersByTimeAsync(50)
    expect(await timedOutWaiter).toBe(false)
    expect(lock.locked).toBe(true)

    // Releasing wakes fastWaiter and cancels its 60s timeout timer.
    lock.release()
    expect(await fastWaiter).toBe(true)
    expect(clearSpy).toHaveBeenCalledTimes(1)
    expect(vi.getTimerCount()).toBe(0)

    lock.release()
    expect(lock.locked).toBe(false)
  })
})

describe('JSON Schema subset validation', () => {
  it('fails closed on unsupported or ambiguous schema rules', () => {
    expect(schemaSupported({ type: 'object', patternProperties: {} })).toBe(
      false,
    )
    expect(
      schemaSupported({ oneOf: [{ type: 'string' }], type: 'object' }),
    ).toBe(false)
    expect(schemaSupported({ type: 'string', maxLength: 'short' })).toBe(false)
    expect(schemaSupported({ required: ['name'] })).toBe(false)
    expect(schemaSupported({ properties: { name: {} } })).toBe(false)
    expect(schemaSupported({ maxLength: 5 })).toBe(false)
    expect(schemaSupported({ items: { type: 'string' } })).toBe(false)
    expect(schemaSupported({ type: 'string', pattern: '[invalid' })).toBe(false)
    expect(schemaSupported({ type: 'string', enum: [] })).toBe(false)
    expect(schemaSupported({ type: 'object', required: [123] })).toBe(false)
    expect(schemaSupported({ type: 'array', minItems: -1 })).toBe(false)
    expect(schemaSupported({ type: 'null' })).toBe(true)
    expect(schemaSupported(null)).toBe(false)

    const pathSchema = {
      type: 'object',
      properties: {
        path: { type: 'string', format: 'path', pattern: '^src/' },
      },
    }
    expect(schemaSupported(pathSchema)).toBe(true)
    expect(validateSchema({ path: 'README.md' }, pathSchema)).toBe(false)
    expect(validateSchema({ path: 'src/main.py' }, pathSchema)).toBe(true)
  })

  it('validates schema-valued additionalProperties and strict JSON types (bool != int)', () => {
    const schema = {
      type: 'object',
      additionalProperties: { type: 'string', maxLength: 2 },
    }
    expect(schemaSupported(schema)).toBe(true)
    expect(validateSchema({ x: 'ok' }, schema)).toBe(true)
    expect(validateSchema({ x: 'long' }, schema)).toBe(false)
    expect(validateSchema({ x: 2 }, schema)).toBe(false)
    expect(validateSchema(true, { const: 1 })).toBe(false)
    expect(validateSchema(true, { enum: [1] })).toBe(false)
    expect(validateSchema(true, { type: 'integer' })).toBe(false)
    expect(validateSchema(true, { type: 'number' })).toBe(false)
  })

  it('validates exclusive numeric bounds and rejects NaN, Infinity, and booleans', () => {
    for (const kind of ['integer', 'number'] as const) {
      const schema = {
        type: 'object',
        properties: {
          limit: { type: kind, exclusiveMinimum: 0, exclusiveMaximum: 2 },
        },
      }
      expect(schemaSupported(schema)).toBe(true)
      for (const value of [
        0,
        2,
        true,
        Number.NaN,
        Number.POSITIVE_INFINITY,
        Number.NEGATIVE_INFINITY,
      ]) {
        expect(validateSchema({ limit: value }, schema)).toBe(false)
      }
      expect(validateSchema({ limit: 1 }, schema)).toBe(true)
      expect(validateSchema({ limit: 1.0 }, schema)).toBe(true)
      expect(validateSchema({ limit: 0.5 }, schema)).toBe(kind === 'number')
    }

    for (const bound of [true, '0', Number.POSITIVE_INFINITY, Number.NaN]) {
      expect(
        schemaSupported({ type: 'integer', exclusiveMinimum: bound }),
      ).toBe(false)
      expect(schemaSupported({ type: 'number', exclusiveMaximum: bound })).toBe(
        false,
      )
    }
  })

  it('validates anyOf, oneOf, const, enum, nullable, and structured outputs', () => {
    // anyOf
    const anyOfSchema = {
      anyOf: [
        { type: 'string', minLength: 2 },
        { type: 'integer', minimum: 5 },
      ],
    }
    expect(schemaSupported(anyOfSchema)).toBe(true)
    expect(validateSchema('hi', anyOfSchema)).toBe(true)
    expect(validateSchema(5, anyOfSchema)).toBe(true)
    expect(validateSchema('x', anyOfSchema)).toBe(false)
    expect(validateSchema(4, anyOfSchema)).toBe(false)

    // oneOf requires exactly one matching branch
    const oneOfSchema = {
      oneOf: [
        { type: 'integer', minimum: 0, maximum: 10 },
        { type: 'integer', minimum: 5, maximum: 15 },
      ],
    }
    expect(validateSchema(2, oneOfSchema)).toBe(true)
    expect(validateSchema(12, oneOfSchema)).toBe(true)
    expect(validateSchema(7, oneOfSchema)).toBe(false)
    expect(validateSchema(20, oneOfSchema)).toBe(false)

    // const & enum with deep object/array equality
    expect(validateSchema({ a: [1, 2] }, { const: { a: [1, 2] } })).toBe(true)
    expect(validateSchema({ a: [1, 3] }, { const: { a: [1, 2] } })).toBe(false)
    expect(validateSchema('ok', { enum: ['ok', 'no'] })).toBe(true)
    expect(validateSchema('other', { enum: ['ok', 'no'] })).toBe(false)

    // nullable and multi-type
    expect(validateSchema(null, { nullable: true })).toBe(true)
    expect(validateSchema(null, { type: ['string', 'null'] })).toBe(true)
    expect(validateSchema('abc', { type: ['string', 'null'] })).toBe(true)
    expect(validateSchema(123, { type: ['string', 'null'] })).toBe(false)

    // parseAndValidateJsonOutput: json_object (including ```json fence) & json_schema
    const jsonObjFmt: ResponseFormat = { type: 'json_object' }
    expect(
      parseAndValidateJsonOutput('```json\n{"status":"ok"}\n```', jsonObjFmt),
    ).toEqual({
      text: '{"status":"ok"}',
      parsed: { status: 'ok' },
    })
    expect(() => parseAndValidateJsonOutput('[1,2,3]', jsonObjFmt)).toThrow(
      AdapterError,
    )
    expect(() => parseAndValidateJsonOutput('not json', jsonObjFmt)).toThrow(
      AdapterError,
    )

    const schemaFmt: ResponseFormat = {
      type: 'json_schema',
      json_schema: {
        strict: true,
        schema: {
          oneOf: [
            {
              type: 'object',
              required: ['verdict', 'explanation'],
              properties: {
                verdict: { const: 'regression' },
                explanation: { type: 'string', maxLength: 12 },
              },
              additionalProperties: false,
            },
            {
              type: 'object',
              required: ['verdict'],
              properties: {
                verdict: { enum: ['no finding', 'unknown'] },
                ignored: {},
              },
              additionalProperties: false,
            },
          ],
        },
      },
    }
    expect(
      parseAndValidateJsonOutput(
        '{"verdict":"regression","explanation":"valid"}',
        schemaFmt,
      ).parsed['verdict'],
    ).toBe('regression')
    expect(() =>
      parseAndValidateJsonOutput(
        '{"verdict":"regression","extra":true}',
        schemaFmt,
      ),
    ).toThrow(/does not match/)
  })
})

describe('Tools, messages, completion validation, and draft hints', () => {
  it('validates normalizeTools including strict boolean enforcement', () => {
    expect(normalizeTools(null)).toEqual([])
    expect(normalizeTools(undefined)).toEqual([])

    expect(() =>
      normalizeTools([
        {
          type: 'function',
          function: {
            name: 'read_file',
            strict: 'true',
            parameters: { type: 'object' },
          },
        },
      ]),
    ).toThrow(/Tool strict must be a boolean/)

    expect(() =>
      normalizeTools([
        { type: 'function', function: { name: 'dup', parameters: {} } },
        { type: 'function', function: { name: 'dup', parameters: {} } },
      ]),
    ).toThrow(/unique valid identifiers/)

    expect(() =>
      normalizeTools([
        {
          type: 'function',
          function: { name: 'bad', description: 123, parameters: {} },
        },
      ]),
    ).toThrow(/descriptions must be text/)

    const normalized = normalizeTools([
      {
        type: 'function',
        function: {
          name: 'read_file',
          description: null,
          strict: true,
          parameters: {
            type: 'object',
            properties: { path: { type: 'string' } },
            required: ['path'],
            additionalProperties: false,
          },
        },
      },
    ])
    expect(normalized).toHaveLength(1)
    expect(normalized[0]?.function.strict).toBe(true)
    expect(normalized[0]?.function.description).toBeNull()

    // Non-strict vs strict parseToolCallOutput behavior
    const nonStrictTools = normalizeTools([
      {
        type: 'function',
        function: {
          name: 'read_file',
          parameters: {
            type: 'object',
            properties: { path: { type: 'string' } },
            required: ['path'],
            additionalProperties: false,
          },
        },
      },
    ])
    const nonStrictOut = parseToolCallOutput(
      { function: { name: 'read_file', arguments: '{}' } },
      nonStrictTools,
      'auto',
    )
    expect(nonStrictOut.schemaValid).toBe(false)
    expect(nonStrictOut.argumentsText).toBe('{}')

    expect(() =>
      parseToolCallOutput(
        { function: { name: 'read_file', arguments: '{}' } },
        normalized,
        'auto',
      ),
    ).toThrow(/do not match the declared schema/)
  })

  it('normalizes content arrays across all roles and rejects non-text parts', () => {
    expect(normalizeContent('plain')).toBe('plain')
    expect(normalizeContent(null, true)).toBeNull()
    expect(() => normalizeContent(null, false)).toThrow(
      /message content must be text/,
    )

    const payload = buildTemplatePayload([
      {
        role: 'system',
        content: [
          { type: 'text', text: 'Sys ' },
          { type: 'text', text: 'one.' },
        ],
      },
      {
        role: 'developer',
        content: [
          { type: 'text', text: 'Dev ' },
          { type: 'text', text: 'two.' },
        ],
      },
      {
        role: 'user',
        content: [
          { type: 'text', text: 'User ' },
          { type: 'text', text: 'three.' },
        ],
      },
      {
        role: 'assistant',
        content: [
          { type: 'text', text: 'Asst ' },
          { type: 'text', text: 'four.' },
        ],
      },
      {
        role: 'assistant',
        content: [{ type: 'text', text: 'Calling ' }],
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: { name: 'ping', arguments: '{}' },
          },
        ],
      },
      {
        role: 'tool',
        tool_call_id: 'call_1',
        content: [
          { type: 'text', text: 'Tool ' },
          { type: 'text', text: 'five.' },
        ],
      },
    ])

    expect(payload.messages.map(m => m.role)).toEqual([
      'system',
      'developer',
      'user',
      'assistant',
      'assistant',
      'tool',
    ])
    expect(payload.messages.map(m => m.content)).toEqual([
      'Sys one.',
      'Dev two.',
      'User three.',
      'Asst four.',
      'Calling ',
      'Tool five.',
    ])

    for (const badContent of [
      [{ type: 'image_url', image_url: { url: 'https://example.com/a.png' } }],
      [{ type: 'text', text: 123 }],
      42,
    ]) {
      expect(() =>
        buildTemplatePayload([{ role: 'user', content: badContent }]),
      ).toThrow(/message content must be text/)
    }
  })

  it('merges system messages in prepareMessages and preserves tool history and named tool_choice', () => {
    // prepareMessages merges JSON Schema into existing leading system message without mutating input.
    const original: NormalizedMessage[] = [
      { role: 'system', content: 'Review changes.' },
      { role: 'user', content: 'diff' },
    ]
    const fmt: ResponseFormat = {
      type: 'json_schema',
      json_schema: { schema: { type: 'object' } },
    }
    const merged = prepareMessages(original, fmt)
    expect(merged.map(m => m.role)).toEqual(['system', 'user'])
    expect(merged[0]?.content).toContain('Review changes.')
    expect(merged[0]?.content).toContain('JSON Schema:')
    expect(original[0]?.content).toBe('Review changes.')

    // Prepends new system message when none leads.
    const prepended = prepareMessages([{ role: 'user', content: 'hi' }], {
      type: 'json_object',
    })
    expect(prepended[0]).toEqual({
      role: 'system',
      content: 'Return exactly one complete JSON object.',
    })

    // normalizeToolChoice & buildTemplatePayload with tool history and named tool_choice.
    const tools = [makeTool('read_file'), makeTool('get_time')]
    expect(normalizeToolChoice(tools, null)).toBe('auto')
    expect(normalizeToolChoice(tools, 'none')).toBe('none')
    expect(normalizeToolChoice(tools, 'required')).toBe('required')
    expect(() => normalizeToolChoice([], 'required')).toThrow(
      /requires at least one tool/,
    )
    expect(
      normalizeToolChoice(tools, {
        type: 'function',
        function: { name: 'read_file' },
      }),
    ).toBe('read_file')
    expect(() =>
      normalizeToolChoice(tools, {
        type: 'function',
        function: { name: 'unknown_fn' },
      }),
    ).toThrow(/undeclared function/)

    const historyPayload = buildTemplatePayload(
      [
        { role: 'system', content: 'Use tools carefully.' },
        { role: 'user', content: 'Read the file.' },
        {
          role: 'assistant',
          content: null,
          tool_calls: [
            {
              id: 'call_1',
              type: 'function',
              function: {
                name: 'read_file',
                arguments: '{"path":"README.md"}',
              },
            },
          ],
        },
        { role: 'tool', tool_call_id: 'call_1', content: 'file contents' },
        { role: 'user', content: 'Summarize it.' },
      ],
      null,
      tools,
      'read_file',
      false,
    )
    expect(historyPayload.messages.map(m => m.role)).toEqual([
      'system',
      'user',
      'assistant',
      'tool',
      'user',
    ])
    expect(historyPayload.messages[3]?.tool_call_id).toBe('call_1')
    expect(historyPayload.tools.map(t => t.function.name)).toEqual([
      'read_file',
    ])
    expect(historyPayload.tool_choice).toBe('required')
    expect(historyPayload.parallel_tool_calls).toBe(false)

    // tool_choice: 'none' strips tools.
    const nonePayload = buildTemplatePayload(
      [{ role: 'user', content: 'hi' }],
      { type: 'json_object' },
      tools,
      'none',
    )
    expect(nonePayload.tools).toEqual([])
    expect(nonePayload.tool_choice).toBe('none')
    expect(nonePayload.response_format).toEqual({ type: 'json_object' })
  })

  it('validates completion body keys, types, ranges, stream_options, response_format, and budgets', () => {
    expect(() => validateCompletionBody('not-an-object')).toThrow(
      /must be a JSON object/,
    )
    expect(() =>
      validateCompletionBody({
        messages: [{ role: 'user', content: 'hi' }],
        best_of: 2,
      }),
    ).toThrow(/Unsupported option: best_of/)

    // Valid body with harmless fields, non-greedy sampler, and max_completion_tokens override.
    const valid = validateCompletionBody({
      model: 'openai/gpt-4.1',
      messages: [{ role: 'user', content: 'hello' }],
      stream: true,
      cache_prompt: false,
      temperature: 0.8,
      top_p: 0.9,
      seed: 17,
      presence_penalty: 0.2,
      frequency_penalty: 0.1,
      stop: ['<END>', 'DONE'],
      stream_options: { include_usage: true },
      max_tokens: 12,
      max_completion_tokens: 5,
      slot_id: 2,
      metadata: { request_id: 'req-1' },
      store: false,
      reasoning_effort: 'low',
      service_tier: 'auto',
    })
    expect(valid.model).toBe('openai/gpt-4.1')
    expect(valid.stream).toBe(true)
    expect(valid.cachePrompt).toBe(false)
    expect(valid.params).toEqual({
      temperature: 0.8,
      top_p: 0.9,
      top_k: 40,
      presence_penalty: 0.2,
      frequency_penalty: 0.1,
      seed: 17,
    })
    expect(valid.stopSequences).toEqual(['<END>', 'DONE'])
    expect(valid.includeUsage).toBe(true)
    expect(valid.hasMaxTokens).toBe(true)
    expect(valid.rawMaxTokens).toBe(5)

    // Defaults when omitted: temperature=0 -> top_k=1, cachePrompt=true.
    const defaults = validateCompletionBody({
      messages: [{ role: 'user', content: 'hi' }],
      response_format: { type: 'text' },
    })
    expect(defaults.cachePrompt).toBe(true)
    expect(defaults.params.top_k).toBe(1)
    expect(defaults.responseFormat).toBeNull()

    // Invalid option values.
    const invalidBodies: Array<Record<string, unknown>> = [
      { messages: [], cache_prompt: 'false' },
      { messages: [], stream: 'true' },
      { messages: [], n: 2 },
      { messages: [], model: '   ' },
      { messages: [], model: 'x'.repeat(257) },
      { messages: [], user: 42 },
      { messages: [], temperature: 2.1 },
      { messages: [], top_p: 0 },
      { messages: [], top_k: 0 },
      { messages: [], top_k: VOCAB + 1 },
      { messages: [], presence_penalty: -2.5 },
      { messages: [], frequency_penalty: 3 },
      { messages: [], seed: -1 },
      { messages: [], stop: '' },
      { messages: [], stop: ['a', 'b', 'c', 'd', 'e'] },
      { messages: [], stream_options: { unknown: true } },
      { messages: [], stream_options: { include_usage: 'yes' } },
      { messages: [], stream_options: 'bad' },
      { messages: [], parallel_tool_calls: 'yes' },
      { messages: [], response_format: { type: 'xml' } },
      {
        messages: [],
        tools: [
          { type: 'function', function: { name: 'foo', parameters: {} } },
        ],
        tool_choice: 'required',
        response_format: { type: 'json_object' },
      },
    ]
    for (const body of invalidBodies) {
      expect(() => validateCompletionBody(body)).toThrow(AdapterError)
    }

    // Combining tools + response_format is allowed when tool_choice is 'none'.
    const toolsWithNone = validateCompletionBody({
      messages: [{ role: 'user', content: 'hi' }],
      tools: [{ type: 'function', function: { name: 'foo', parameters: {} } }],
      tool_choice: 'none',
      response_format: { type: 'json_object' },
    })
    expect(toolsWithNone.toolChoice).toBe('none')
    expect(toolsWithNone.responseFormat).toEqual({ type: 'json_object' })

    // resolveCompletionBudget checks.
    expect(
      resolveCompletionBudget(
        { hasMaxTokens: true, rawMaxTokens: 5 },
        100,
        128,
      ),
    ).toBe(5)
    expect(
      resolveCompletionBudget(
        { hasMaxTokens: false, rawMaxTokens: undefined },
        100,
        128,
      ),
    ).toBe(29)

    for (const badLimit of [0, -3, true, '5']) {
      expect(() =>
        resolveCompletionBudget(
          { hasMaxTokens: true, rawMaxTokens: badLimit },
          10,
          128,
        ),
      ).toThrow(/max_tokens must be a positive integer/)
    }

    try {
      resolveCompletionBudget(
        { hasMaxTokens: true, rawMaxTokens: 10 },
        120,
        128,
      )
      expect.unreachable('expected context_length_exceeded')
    } catch (error) {
      expect(error).toBeInstanceOf(AdapterError)
      expect((error as AdapterError).code).toBe('context_length_exceeded')
      expect((error as AdapterError).message).toContain('9 tokens remain')
    }

    try {
      resolveCompletionBudget(
        { hasMaxTokens: false, rawMaxTokens: undefined },
        130,
        128,
      )
      expect.unreachable('expected context_length_exceeded')
    } catch (error) {
      expect(error).toBeInstanceOf(AdapterError)
      expect((error as AdapterError).code).toBe('context_length_exceeded')
      expect((error as AdapterError).message).toContain('leaves 0 tokens')
    }
  })

  it('builds draft hint fragments for schemas, enums, tools, and unconstrained messages', () => {
    const fmt: ResponseFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'review',
        schema: {
          oneOf: [
            {
              type: 'object',
              properties: { verdict: { const: 'no finding' } },
            },
            {
              type: 'object',
              properties: {
                verdict: { const: 'finding' },
                line: { type: 'integer' },
              },
            },
          ],
        },
      },
    }
    const tools = [
      makeTool('lookup_receipt', {
        type: 'object',
        properties: { id: { type: 'string' } },
      }),
    ]
    const frags = buildDraftHintFragments(fmt, tools, 'required')
    expect(frags.some(f => f.includes('"no finding"'))).toBe(true)
    expect(
      frags.some(
        f =>
          f.includes('<function=lookup_receipt>') &&
          f.includes('<parameter=id>'),
      ),
    ).toBe(true)

    const enumFmt: ResponseFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'focused_review',
        schema: {
          type: 'object',
          properties: {
            verdict: {
              type: 'string',
              enum: ['no finding', 'unknown', 'finding'],
            },
            findings: { type: 'array', items: { type: 'string' } },
          },
        },
      },
    }
    const enumTools = [
      makeTool('get_weather', {
        type: 'object',
        properties: {
          unit: { type: 'string', enum: ['celsius', 'fahrenheit'] },
        },
      }),
    ]
    const enumFrags = buildDraftHintFragments(enumFmt, enumTools, 'auto')
    expect(enumFrags.some(f => f.includes('"no finding"'))).toBe(true)
    expect(enumFrags.some(f => f.includes('"unknown"'))).toBe(true)
    expect(enumFrags.some(f => f.includes('"finding"'))).toBe(true)
    expect(enumFrags.some(f => f.includes('"findings":[]'))).toBe(true)
    expect(
      enumFrags.some(f =>
        f.includes('<parameter=unit>\ncelsius\n</parameter>'),
      ),
    ).toBe(true)

    // Unconstrained tool protocol hints.
    const protocolFrags = buildDraftHintFragments(null, [], 'none', [
      {
        role: 'system',
        content: '# Tool protocol\n- lookup_receipt: Get receipt.\n',
      },
      { role: 'user', content: 'Look up receipt' },
    ])
    expect(protocolFrags.some(f => f.includes('lookup_receipt'))).toBe(true)

    // Unconstrained tool receipt hints.
    const toolFrags = buildDraftHintFragments(null, [], 'none', [
      { role: 'user', content: 'Return only the receipt number.' },
      { role: 'tool', tool_call_id: 'c1', content: '{"receipt":"ab12cd34"}' },
    ])
    expect(toolFrags.some(f => f.includes('ab12cd34'))).toBe(true)

    // Unconstrained single-word directive hints.
    const wordFrags = buildDraftHintFragments(null, [], 'none', [
      { role: 'user', content: 'Reply with only the word OK.' },
    ])
    expect(wordFrags.some(f => f.includes('OK'))).toBe(true)
  })

  it('emits non-merged per-field transition hints for multi-field string object schemas', () => {
    const focusedReviewFmt: ResponseFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'focused_review',
        schema: {
          oneOf: [
            {
              type: 'object',
              properties: {
                verdict: { const: 'regression' },
                contract: { type: 'string' },
                explanation: { type: 'string' },
                file: { type: 'string' },
                line: { type: 'integer' },
              },
              required: ['verdict', 'contract', 'explanation', 'file', 'line'],
            },
            {
              type: 'object',
              properties: {
                verdict: { const: 'no finding' },
              },
              required: ['verdict'],
            },
          ],
        },
      },
    }

    const frags = buildDraftHintFragments(focusedReviewFmt, null, null)
    // Both branches' skeleton fragments are preserved before transition hints.
    expect(frags.some(f => f.includes('"verdict":"regression"'))).toBe(true)
    expect(frags.some(f => f.includes('"verdict":"no finding"'))).toBe(true)
    // Non-merged transition hints cleanly separate ","<key>":" without "" BPE merges.
    expect(frags).toContain('","contract":"')
    expect(frags).toContain('","explanation":"')
    expect(frags).toContain('","file":"')
    expect(frags).toContain('","line":')
    // Transition hints do not carry a </think> prefix so they never shadow bridge hints.
    const transitionFrags = frags.filter(f => f.startsWith('","'))
    expect(transitionFrags.every(f => !f.includes('""'))).toBe(true)

    // Objects whose first property is a free-form string and nested object arrays also emit clean transitions.
    const nestedFmt: ResponseFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'nested_findings',
        schema: {
          type: 'object',
          properties: {
            summary: { type: 'string' },
            count: { type: 'integer' },
            notes: { type: 'string' },
            findings: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  path: { type: 'string' },
                  detail: { type: 'string' },
                },
              },
            },
          },
        },
      },
    }
    const nestedFrags = buildDraftHintFragments(nestedFmt, null, null)
    expect(nestedFrags).toContain('{"summary":"')
    expect(nestedFrags).toContain('","count":')
    expect(nestedFrags).toContain(',"notes":"')
    expect(nestedFrags).toContain('","findings":[')
    expect(nestedFrags).toContain('{"path":"')
    expect(nestedFrags).toContain('","detail":"')
  })

  it('preserves templateTools for tool_choice="none" multi-turn tool history while omitting grammar and tool-call hints', () => {
    const tools = normalizeTools([
      {
        type: 'function',
        function: {
          name: 'lookup_receipt',
          description: 'Fetch a receipt by order ID',
          parameters: {
            type: 'object',
            properties: { order_id: { type: 'string' } },
            required: ['order_id'],
          },
        },
      },
    ])

    const multiTurnMessages = [
      { role: 'user', content: 'Look up receipt ORD-42.' },
      {
        role: 'assistant',
        content: null,
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: {
              name: 'lookup_receipt',
              arguments: '{"order_id":"ORD-42"}',
            },
          },
        ],
      },
      {
        role: 'tool',
        tool_call_id: 'call_1',
        content: '{"order_id":"ORD-42","total":"$19.50"}',
      },
    ]

    // Call 4 pattern: multi-turn tool history + tool_choice="none" + no response_format preserves tools
    // so the Jinja template keeps the # Tools system preamble for prefix-cache sharing.
    const preserved = buildTemplatePayload(
      multiTurnMessages,
      null,
      tools,
      'none',
    )
    expect(preserved.tools).toEqual(tools)
    expect(preserved.tool_choice).toBe('none')
    expect(preserved.response_format).toBeUndefined()

    // Tool-call draft hints stay suppressed when tool_choice is "none".
    const hints = buildDraftHintFragments(
      null,
      tools,
      'none',
      multiTurnMessages,
    )
    expect(hints.some(fragment => fragment.includes('<tool_call>'))).toBe(false)
    expect(
      hints.some(fragment => fragment.includes('<function=lookup_receipt>')),
    ).toBe(false)

    // Assistant tool_calls history alone (without a role="tool" reply yet) also preserves tools.
    const assistantOnly = buildTemplatePayload(
      multiTurnMessages.slice(0, 2),
      null,
      tools,
      'none',
    )
    expect(assistantOnly.tools).toEqual(tools)
    expect(assistantOnly.tool_choice).toBe('none')

    // Single-turn tool_choice="none" without tool history still strips tools.
    const noHistory = buildTemplatePayload(
      [{ role: 'user', content: 'Just answer plainly.' }],
      null,
      tools,
      'none',
    )
    expect(noHistory.tools).toEqual([])
    expect(noHistory.tool_choice).toBe('none')

    // Structured response_format with tool_choice="none" still strips tools even with tool history.
    const withFormat = buildTemplatePayload(
      multiTurnMessages,
      { type: 'json_object' },
      tools,
      'none',
    )
    expect(withFormat.tools).toEqual([])
    expect(withFormat.tool_choice).toBe('none')
    expect(withFormat.response_format).toEqual({ type: 'json_object' })
  })

  it('emits single-newline and pretty-printed post-</think> schema hints after primary compact double-newline hints', () => {
    const reviewFmt: ResponseFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'review',
        schema: {
          oneOf: [
            {
              type: 'object',
              properties: { verdict: { const: 'no finding' } },
              required: ['verdict'],
            },
            {
              type: 'object',
              properties: {
                verdict: { const: 'regression' },
                explanation: { type: 'string' },
              },
              required: ['verdict', 'explanation'],
            },
          ],
        },
      },
    }

    const frags = buildDraftHintFragments(reviewFmt, null, null)
    const compactDoubleNoFinding = '</think>\n\n{"verdict":"no finding"}'
    const spacedDoubleNoFinding = '</think>\n\n{"verdict": "no finding"}'
    const compactSingleNoFinding = '</think>\n{"verdict":"no finding"}'
    const spacedSingleNoFinding = '</think>\n{"verdict": "no finding"}'
    const prettyDoubleNoFinding = '</think>\n\n{\n  "verdict": "no finding"\n}'
    const compactSingleRegression =
      '</think>\n{"verdict":"regression","explanation":""}'

    expect(frags[0]).toBe(compactDoubleNoFinding)
    expect(frags).toContain(spacedDoubleNoFinding)
    expect(frags).toContain(compactSingleNoFinding)
    expect(frags).toContain(spacedSingleNoFinding)
    expect(frags).toContain(prettyDoubleNoFinding)
    expect(frags).toContain(compactSingleRegression)

    // Priority order: all existing \n\n compact/spaced skeleton hints precede single-\n and pretty variants.
    const lastDoubleCompactIdx = frags.indexOf(
      '</think>\n\n{"verdict": "regression", "explanation": ""}',
    )
    expect(lastDoubleCompactIdx).toBeGreaterThan(0)
    expect(frags.indexOf(compactSingleNoFinding)).toBeGreaterThan(
      lastDoubleCompactIdx,
    )
    expect(frags.indexOf(spacedSingleNoFinding)).toBeGreaterThan(
      lastDoubleCompactIdx,
    )
    expect(frags.indexOf(prettyDoubleNoFinding)).toBeGreaterThan(
      lastDoubleCompactIdx,
    )

    // Primary enum values also receive single-newline and pretty-printed variants within compact budget.
    const enumFmt: ResponseFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'verdict_enum',
        schema: {
          type: 'object',
          properties: {
            verdict: {
              type: 'string',
              enum: ['no finding', 'unknown', 'regression'],
            },
          },
          required: ['verdict'],
        },
      },
    }
    const enumFrags = buildDraftHintFragments(enumFmt, null, null)
    expect(enumFrags[0]).toBe(compactDoubleNoFinding)
    expect(enumFrags).toContain(compactSingleNoFinding)
    expect(enumFrags).toContain(spacedSingleNoFinding)
    expect(enumFrags).toContain(prettyDoubleNoFinding)
    expect(enumFrags).toContain('</think>\n{"verdict":"unknown"}')
    expect(enumFrags).toContain('</think>\n{"verdict": "unknown"}')
    expect(enumFrags).toContain('</think>\n\n{\n  "verdict": "unknown"\n}')
    expect(enumFrags).toContain('</think>\n{"verdict":"regression"}')

    // When thinkEndTag is null, no </think> prefix is added and pretty JSON is still covered.
    const noThinkFrags = buildDraftHintFragments(
      enumFmt,
      null,
      null,
      null,
      null,
    )
    expect(noThinkFrags[0]).toBe('{"verdict":"no finding"}')
    expect(noThinkFrags.every(f => !f.includes('</think>'))).toBe(true)
    expect(noThinkFrags).toContain('{\n  "verdict": "no finding"\n}')
  })
})
