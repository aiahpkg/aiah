/**
 * @file Shared types for local inference. The public surface
 *   is intentionally small: a session-like adapter, a message shape, and task
 *   options that work in both browser and Node.
 */

import type { InferenceProof } from './proof.mts'

/**
 * A single conversational turn. Mirrors the Prompt API's message shape but is
 * owned here so the Node mock and browser paths stay aligned.
 */
export interface Message {
  content: string
  prefix?: boolean | undefined
  role: 'assistant' | 'system' | 'user'
}

export interface SessionContextStatus {
  contextUsage?: number | undefined
  contextWindow?: number | undefined
  /**
   * Stays true after any retained messages were dropped by the provider.
   */
  overflowed: boolean
}

/**
 * A session that accepts conversational messages and produces text.
 */
export interface SessionLike {
  clone?(): SessionLike | Promise<SessionLike>
  contextStatus?(): SessionContextStatus | Promise<SessionContextStatus>
  destroy?(): void
  /**
   * Returns the `X-Aiah-Proof` cryptographic receipt captured on the most
   * recent completion or stream from this session, when emitted by the server.
   */
  lastProof?(): InferenceProof | undefined
  prompt(
    messages: Message[],
    options?:
      | {
          abortSignal?: AbortSignal | undefined
          responseConstraint?: object | undefined
        }
      | undefined,
  ): Promise<string>
  promptStreaming(
    messages: Message[],
    options?: { abortSignal?: AbortSignal | undefined } | undefined,
  ): AsyncIterable<string> | ReadableStream<string>
  /**
   * Whether each streamed chunk is new text or the full response so far.
   */
  readonly streamChunkMode?: 'delta' | 'snapshot' | undefined
}

/**
 * A factory that can create sessions. The browser's stable `LanguageModel`
 * global conforms to this shape.
 */
export interface LanguageModelLike {
  availability(): Promise<string> | { availability: string }
  /**
   * Native factories retain turns and expose contextStatus to detect loss.
   */
  readonly contextMode?: 'native' | 'replay' | undefined
  create(options?: object | undefined): Promise<SessionLike>
}

export interface PromptOptions {
  abortSignal?: AbortSignal | undefined
  initialPrompts?: Message[] | undefined
  /**
   * Optional callback invoked as soon as a parseable early field is seen during
   * streaming. Receives the partial raw response and the parsed value.
   */
  onEarlyField?:
    | ((field: { name: string; raw: string; value: unknown }) => void)
    | undefined
  /**
   * A JSON Schema passed to a backend that supports constrained decoding
   * (`responseConstraint`). Backends that cannot honor it may ignore the option
   * or report an unsupported constraint without resending
   * a stateful turn. Tasks pass plain JSON Schema objects here and validate
   * responses with `ata build`-compiled validators.
   */
  responseConstraint?: object | undefined
  systemPrompt?: string | undefined
  temperature?: number | undefined
  topK?: number | undefined
}

// Published API shape; renaming the exported interface or reshaping the
// bag is a breaking change.
export interface StructuredPromptOptions<T> extends PromptOptions {
  // oxlint-disable-next-line socket/no-required-in-options-bag -- public API
  prefill: string
  /**
   * How many times to re-prompt when the reply is empty or unparseable. Total
   * attempts are `retries + 1`; a small on-device model drops an empty or
   * malformed first reply often enough that one deterministic re-ask recovers
   * most of them. Defaults to 2 (up to 3 attempts).
   */
  retries?: number | undefined
  // oxlint-disable-next-line socket/no-required-in-options-bag -- public API
  schema: SchemaLike<T>
  // oxlint-disable-next-line socket/prefer-refined-record -- open key set
  synonymMap?: Record<string, string[]> | undefined
}

export interface SchemaLike<T> {
  parse(value: unknown): T
}

export interface TaskResult<T> {
  data?: T | undefined
  error?: string | undefined
  /**
   * The backend that produced this result, when known (the registry name:
   * 'llama-server', 'simulator', ...). Stamped so a
   * verdict's origin is reproducible by every consumer.
   */
  model?: string | undefined
  ok: boolean
  /**
   * Deterministic `X-Aiah-Proof` receipt captured from the inference server,
   * when emitted.
   */
  proof?: InferenceProof | undefined
  raw: string
}

export interface LanguageModelState {
  /**
   * The selected backend's registry name, the identity fallback when the
   * model itself is unknown. Absent for caller-built models.
   */
  backendName?: string | undefined
  cloneCapable: boolean
  /**
   * The detected model identity (e.g. 'Gemma 4'), queried once at model
   * creation and cached here for every subsequent TaskResult stamp. Undefined
   * when detection failed or the model names no known family.
   */
  modelName?: string | undefined
  namespace: 'modern' | 'none'
  session: SessionLike
}
