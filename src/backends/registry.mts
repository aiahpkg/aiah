/**
 * @file Backend registry and selection. Selection precedence: explicit
 *   `backend` option, then the `AIAH_BACKEND` env var, then the availability
 *   probe order. Explicit choices are authoritative — an unavailable explicit
 *   backend throws with its reason instead of falling through.
 */

import { awaitCancellable } from '../cancellation.mts'

import { joinOr } from '../_vowen/arrays/join.mts'

import { createAppleFmBackend } from './apple-fm/index.mts'
import { createLlamaServerBackend } from './llama-server.mts'
import { createSimulatorBackend } from './simulator.mts'
import { createWindowsPhiSilicaBackend } from './windows-phi-silica.mts'
import type { AiahBackend, BackendAvailability, BackendName } from './types.mts'

export const AIAH_BACKEND_ENV_VAR = 'AIAH_BACKEND'

export const backendNames: readonly BackendName[] = [
  'apple-fm',
  'llama-server',
  'simulator',
  'windows-phi-silica',
]

export const defaultProbeOrder: readonly BackendName[] = [
  'llama-server',
  'apple-fm',
  'windows-phi-silica',
]

export interface SelectBackendOptions {
  abortSignal?: AbortSignal | undefined
  interactive?: boolean | undefined
  /**
   * Explicit backend: a registry name or a caller-built `AiahBackend`
   * instance. Wins over the env var and the probe.
   */
  backend?: BackendName | AiahBackend | undefined
  /**
   * Env source, `process.env` by default. Injectable for tests.
   */
  env?: Record<string, string | undefined> | undefined
  /**
   * Availability probe order when nothing explicit is set. Defaults to
   * `defaultProbeOrder`.
   */
  probe?: readonly BackendName[] | undefined
}

export function createBackend(
  name: BackendName,
  options: { env?: Record<string, string | undefined> | undefined } = {},
): AiahBackend {
  switch (name) {
    case 'apple-fm':
      return createAppleFmBackend(options)
    case 'llama-server':
      return createLlamaServerBackend(options)
    case 'simulator':
      return createSimulatorBackend()
    case 'windows-phi-silica':
      return createWindowsPhiSilicaBackend()
    default:
      throw new Error(
        `Unknown aiah backend "${String(name)}"; expected ${joinOr([...backendNames])}.`,
      )
  }
}

export function isBackendName(value: string): value is BackendName {
  return (backendNames as readonly string[]).includes(value)
}

export function readEnvBackend(
  env: Record<string, string | undefined>,
): BackendName | undefined {
  const value = env[AIAH_BACKEND_ENV_VAR]
  if (value === undefined || value === '') {
    return undefined
  }
  if (!isBackendName(value)) {
    throw new Error(
      `${AIAH_BACKEND_ENV_VAR} is "${value}"; expected ${joinOr([...backendNames])}. ` +
        'Unset it or pick a declared backend.',
    )
  }
  return value
}

function unavailableReason(availability: BackendAvailability): string {
  return availability.reason ?? 'no reason given'
}

export async function requireAvailable(
  backend: AiahBackend,
  source: string,
  signal?: AbortSignal,
): Promise<AiahBackend> {
  signal?.throwIfAborted()
  const availability = await awaitCancellable(
    backend.availability({ abortSignal: signal }),
    signal,
  )
  signal?.throwIfAborted()
  if (availability.available) {
    return backend
  }
  throw new Error(
    `Backend "${backend.name}" (selected via ${source}) is unavailable: ` +
      unavailableReason(availability),
  )
}

export async function selectBackend(
  options: SelectBackendOptions = {},
): Promise<AiahBackend> {
  const opts = { __proto__: null, ...options } as typeof options
  opts.abortSignal?.throwIfAborted()
  if (opts.interactive) {
    return await selectInteractiveBackend(opts)
  }
  if (typeof opts.backend === 'object') {
    return await requireAvailable(
      opts.backend,
      'explicit backend instance',
      opts.abortSignal,
    )
  }
  if (typeof opts.backend === 'string') {
    return await requireAvailable(
      createBackend(opts.backend, { env: opts.env }),
      'explicit backend option',
      opts.abortSignal,
    )
  }
  const env = opts.env ?? (typeof process === 'undefined' ? {} : process.env)
  const envName = readEnvBackend(env)
  if (envName !== undefined) {
    return await requireAvailable(
      createBackend(envName, { env }),
      `${AIAH_BACKEND_ENV_VAR} env var`,
      opts.abortSignal,
    )
  }
  const reasons: string[] = []
  for (const name of opts.probe ?? defaultProbeOrder) {
    opts.abortSignal?.throwIfAborted()
    const backend = createBackend(name, { env })
    const availability = await awaitCancellable(
      backend.availability({ abortSignal: opts.abortSignal }),
      opts.abortSignal,
    )
    opts.abortSignal?.throwIfAborted()
    if (availability.available) {
      return backend
    }
    reasons.push(`${name}: ${unavailableReason(availability)}`)
  }
  throw new Error(
    `No aiah backend is available. Probed in order — ${reasons.join(' | ')}. ` +
      'Select the simulator backend explicitly or bring an engine up.',
  )
}

export async function selectInteractiveBackend(
  options: SelectBackendOptions,
): Promise<AiahBackend> {
  const opts = { __proto__: null, ...options } as typeof options
  opts.abortSignal?.throwIfAborted()
  const env = opts.env ?? (typeof process === 'undefined' ? {} : process.env)
  const chosen = opts.backend ?? readEnvBackend(env) ?? 'llama-server'
  if (chosen !== 'llama-server') {
    throw new Error(
      'Interactive inference requires the cancellable local llama-server backend.',
    )
  }
  const backend = createLlamaServerBackend({ env })
  const availability = await awaitCancellable(
    backend.availability({ abortSignal: opts.abortSignal }),
    opts.abortSignal,
  )
  opts.abortSignal?.throwIfAborted()
  if (!availability.available) {
    throw new Error(
      'Local llama-server is unavailable. Start the local server explicitly.',
    )
  }
  return backend
}
