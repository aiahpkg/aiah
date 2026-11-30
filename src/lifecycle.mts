import { awaitCancellable } from './cancellation.mts'
import { createAiahModel, destroySession } from './model/index.mts'
import type { AiahModel } from './model/index.mts'
import type { BackendName } from './backends/types.mts'

export interface AiahOperationContext {
  abortSignal: AbortSignal
}

export interface AiahOperationOptions {
  abortSignal?: AbortSignal | undefined
  backend?: BackendName | undefined
  timeoutMs?: number | undefined
}

export async function withAiahModel<T>(
  callback: (model: AiahModel, context: AiahOperationContext) => Promise<T>,
  options: AiahOperationOptions = {},
): Promise<T> {
  const timeoutMs = options.timeoutMs ?? 5000
  if (!Number.isFinite(timeoutMs) || timeoutMs < 100 || timeoutMs > 5000) {
    throw new RangeError(
      'Interactive inference budget must be between 100 and 5000 milliseconds.',
    )
  }
  options.abortSignal?.throwIfAborted()
  const controller = new AbortController()
  const signal =
    options.abortSignal === undefined
      ? controller.signal
      : AbortSignal.any([controller.signal, options.abortSignal])
  const timer = setTimeout(
    () =>
      controller.abort(
        new DOMException(
          'Interactive inference deadline exceeded',
          'TimeoutError',
        ),
      ),
    timeoutMs - Math.min(250, timeoutMs / 10),
  )
  let model: AiahModel | undefined
  try {
    model = await createAiahModel({
      abortSignal: signal,
      backend: options.backend,
      interactive: true,
    })
    signal.throwIfAborted()
    return await awaitCancellable(
      callback(model, { abortSignal: signal }),
      signal,
    )
  } finally {
    controller.abort(
      new DOMException('Interactive inference finished', 'AbortError'),
    )
    clearTimeout(timer)
    if (model !== undefined) {
      destroySession(model.rawSession())
    }
  }
}
