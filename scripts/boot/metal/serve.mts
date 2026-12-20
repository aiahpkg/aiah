#!/usr/bin/env node
import { isMainModule as isCliMain, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run the loopback HTTP OpenAI/Anthropic bare-metal inference server backed by aiah-kvm.',
  help: 'Usage: node scripts/boot/metal/serve.mts --guest-dir <dir> --model <gguf> --tokenizer-bin <bin> [options]',
  category: 'metal',
  tags: ['metal', 'serve', 'http', 'openai', 'anthropic', 'kvm'],
  passthroughArgs: true,
  mutates: false,
}

import { randomBytes } from 'node:crypto'
import {
  closeSync,
  mkdirSync,
  openSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import type { Server } from 'node:http'
import { basename, dirname, join } from 'node:path'
import { parseArgs } from 'node:util'
import { isMainThread } from 'node:worker_threads'

import { MetalAdapter } from './serve/adapter.mts'
import {
  CONTEXT,
  DEFAULT_CONTEXT,
  resolveModelFamilyProfile,
  validateLoopbackHost,
} from './serve/constants.mts'
import type { ModelFamilyId } from './serve/model-profile.mts'
import { createServer, listenServer } from './serve/http-server.mts'

export * from './serve/adapter.mts'
export * from './serve/constants.mts'
export * from './serve/http-server.mts'
export * from './serve/prefix-cache.mts'
export * from './serve/schema.mts'
export * from './serve/state.mts'
export * from './serve/tokenizer.mts'

const DEFAULT_HOST = '127.0.0.1'
const DEFAULT_PORT = 8402
const MAX_PORT = 65_535

const USAGE_TEXT = [
  'Usage: serve.mts --guest-dir DIR --model GGUF --tokenizer-bin BIN [options]',
  '',
  'Options:',
  '  --guest-dir DIR              Prepared guest.mts guest directory (required)',
  '  --model GGUF                 Verified model GGUF used by the native tokenizer (required)',
  '  --draft-model GGUF           Optional companion draft model GGUF',
  '  --tokenizer-bin BIN          Native persistent tokenizer/template helper executable (required)',
  `  --host HOST                  Loopback host to bind (default: ${DEFAULT_HOST})`,
  `  --port PORT                  TCP port 0..${MAX_PORT} (default: ${DEFAULT_PORT})`,
  `  --context N                  Context window 1..${CONTEXT} (default: ${DEFAULT_CONTEXT})`,
  '  --wait-for-stage-file PATH   Poll until this stage-ready file appears before booting warm guest',
  '  --pidfile PATH               Write server PID to this file immediately on startup',
  '  --snapshot-cow PATH          Boot warm guest via CoW fork from an AIAH_SNAP_V2 snapshot file',
  '  --snapshot-save PATH         Capture an AIAH_SNAP_V2 warm-ready snapshot at guest-ready',
  '  --model-family NAME          Model family: qwen35, gemma4, or moe (default: AIAH_METAL_MODEL_FAMILY or qwen35)',
  '  --repack-q4-0                Enable parallel in-RAM Q4_0 4x8 nibble repack in aiah-kvm',
  '  --no-repack-q4-0             Disable automatic Q4_0 4x8 repack for gemma4/moe',
  '  --repack-in-place            Repack disposable job-local /dev/shm GGUF in-place (MAP_SHARED, 0 extra RAM)',
  '  --repack-cache PATH          Reuse or atomically build a pre-repacked GGUF cache file for 0 ms repeat repack',
  '  --vocab-cache PATH           Serialized tokenizer vocab/grammar index cache for fast warm restarts',
  '  --tokenizer-sock PATH        Attach to a persistent warm aiah-metal-tokenizer Unix control socket (with spawn fallback)',
  '  -h, --help                   Show this help message and exit',
].join('\n')

export interface ServeCliArgs {
  readonly guestDir: string
  readonly model: string
  readonly draftModel: string | null
  readonly tokenizerBin: string
  readonly host: string
  readonly port: number
  readonly context: number
  readonly waitForStageFile: string | null
  readonly streamProgressFile: string | null
  readonly pidfile: string | null
  readonly snapshotCow: string | null
  readonly snapshotSave: string | null
  readonly modelFamily: ModelFamilyId | null
  readonly repackQ4_0: boolean | undefined
  readonly repackInPlace: boolean | undefined
  readonly repackCache: string | null
  readonly vocabCache: string | null
  readonly tokenizerSock: string | null
}

export class CliError extends Error {
  readonly exitCode: number

  constructor(message: string, exitCode = 2) {
    super(message)
    this.name = 'CliError'
    this.exitCode = exitCode
  }
}

export function writePidfile(pidPath: string): void {
  const dir = dirname(pidPath)
  const name = basename(pidPath)
  mkdirSync(dir, { recursive: true })
  const tmpPath = join(
    dir,
    `.${name}.${process.pid}.${randomBytes(6).toString('hex')}.tmp`,
  )
  let cleanupTmp = false
  try {
    const fd = openSync(tmpPath, 'wx', 0o644)
    cleanupTmp = true
    try {
      writeFileSync(fd, `${process.pid}\n`, 'utf8')
    } finally {
      closeSync(fd)
    }
    renameSync(tmpPath, pidPath)
    cleanupTmp = false
  } finally {
    if (cleanupTmp) {
      try {
        unlinkSync(tmpPath)
      } catch {}
    }
  }
}

function requireStringOption(value: string | undefined, flag: string): string {
  if (value === undefined || value.length === 0) {
    throw new CliError(`${flag} is required`, 2)
  }
  return value
}

function parseIntOption(
  raw: string | undefined,
  flag: string,
  fallback: number,
  min: number,
  max: number,
): number {
  if (raw === undefined) {
    return fallback
  }
  const trimmed = raw.trim()
  if (!/^-?\d+$/u.test(trimmed)) {
    throw new CliError(`${flag} must be between ${min} and ${max}`, 2)
  }
  const parsed = Number.parseInt(trimmed, 10)
  if (!Number.isSafeInteger(parsed) || parsed < min || parsed > max) {
    throw new CliError(`${flag} must be between ${min} and ${max}`, 2)
  }
  return parsed
}

function parseRawCliValues(argv: readonly string[]): {
  'guest-dir'?: string | undefined
  model?: string | undefined
  'draft-model'?: string | undefined
  'tokenizer-bin'?: string | undefined
  host?: string | undefined
  port?: string | undefined
  context?: string | undefined
  'wait-for-stage-file'?: string | undefined
  'stream-progress-file'?: string | undefined
  pidfile?: string | undefined
  'snapshot-cow'?: string | undefined
  'snapshot-save'?: string | undefined
  'model-family'?: string | undefined
  'repack-q4-0'?: boolean | undefined
  'no-repack-q4-0'?: boolean | undefined
  'repack-in-place'?: boolean | undefined
  'repack-cache'?: string | undefined
  'vocab-cache'?: string | undefined
  'tokenizer-sock'?: string | undefined
  help?: boolean | undefined
} {
  try {
    return parseArgs({
      args: [...argv],
      strict: true,
      allowPositionals: false,
      options: {
        'guest-dir': { type: 'string' },
        model: { type: 'string' },
        'draft-model': { type: 'string' },
        'tokenizer-bin': { type: 'string' },
        host: { type: 'string' },
        port: { type: 'string' },
        context: { type: 'string' },
        'wait-for-stage-file': { type: 'string' },
        'stream-progress-file': { type: 'string' },
        pidfile: { type: 'string' },
        'snapshot-cow': { type: 'string' },
        'snapshot-save': { type: 'string' },
        'model-family': { type: 'string' },
        'repack-q4-0': { type: 'boolean' },
        'no-repack-q4-0': { type: 'boolean' },
        'repack-in-place': { type: 'boolean' },
        'repack-cache': { type: 'string' },
        'vocab-cache': { type: 'string' },
        'tokenizer-sock': { type: 'string' },
        help: { type: 'boolean', short: 'h' },
      },
    }).values
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    throw new CliError(message, 2)
  }
}

function parseFamilyContextBounds(
  rawFamily: string | undefined,
  envFamily: string | undefined,
): {
  modelFamily: ModelFamilyId | null
  maxContext: number
  defaultContext: number
} {
  const effectiveFamily =
    rawFamily ??
    (envFamily && envFamily.trim().length > 0 ? envFamily : undefined)
  if (effectiveFamily === undefined) {
    return {
      modelFamily: null,
      maxContext: CONTEXT,
      defaultContext: DEFAULT_CONTEXT,
    }
  }
  try {
    const profile = resolveModelFamilyProfile(effectiveFamily)
    return {
      modelFamily: rawFamily !== undefined ? profile.id : null,
      maxContext: profile.context,
      defaultContext: profile.defaultContext,
    }
  } catch (error) {
    throw new CliError(
      error instanceof Error ? error.message : 'Invalid --model-family',
      2,
    )
  }
}

function parseRepackQ4_0Option(
  enable: boolean | undefined,
  disable: boolean | undefined,
): boolean | undefined {
  if (enable === true && disable === true) {
    throw new CliError(
      '--repack-q4-0 and --no-repack-q4-0 are mutually exclusive',
      2,
    )
  }
  if (enable === true) {
    return true
  }
  return disable === true ? false : undefined
}

function parseRepackStorageOptions(
  rawInPlace: boolean | undefined,
  rawCache: string | undefined,
): {
  readonly repackInPlace: boolean | undefined
  readonly repackCache: string | null
} {
  const repackInPlace = rawInPlace === true ? true : undefined
  const repackCache = rawCache ?? null
  if (repackInPlace === true && repackCache !== null) {
    throw new CliError(
      '--repack-in-place and --repack-cache are mutually exclusive',
      2,
    )
  }
  if (repackCache !== null && repackCache.trim().length === 0) {
    throw new CliError('--repack-cache requires a non-empty path', 2)
  }
  return { repackInPlace, repackCache }
}

function normalizeOptionalFlag(value: string | undefined): string | null {
  return value !== undefined && value.trim().length > 0 ? value.trim() : null
}

export function parseCliArgs(
  argv: readonly string[],
  env: NodeJS.ProcessEnv = process.env,
): ServeCliArgs {
  const values = parseRawCliValues(argv)
  if (values.help === true) {
    throw new CliError(USAGE_TEXT, 0)
  }
  const guestDir = requireStringOption(values['guest-dir'], '--guest-dir')
  const model = requireStringOption(values.model, '--model')
  const tokenizerBin = requireStringOption(
    values['tokenizer-bin'],
    '--tokenizer-bin',
  )
  const { modelFamily, maxContext, defaultContext } = parseFamilyContextBounds(
    values['model-family'],
    env['AIAH_METAL_MODEL_FAMILY'],
  )
  const repackQ4_0 = parseRepackQ4_0Option(
    values['repack-q4-0'],
    values['no-repack-q4-0'],
  )
  const { repackInPlace, repackCache } = parseRepackStorageOptions(
    values['repack-in-place'],
    values['repack-cache'],
  )
  const context = parseIntOption(
    values.context,
    '--context',
    defaultContext,
    1,
    maxContext,
  )
  const port = parseIntOption(values.port, '--port', DEFAULT_PORT, 0, MAX_PORT)
  const rawHost = values.host ?? DEFAULT_HOST
  let host: string
  try {
    host = validateLoopbackHost(rawHost)
  } catch (error) {
    const message =
      error instanceof Error
        ? error.message
        : '--host must be a loopback address'
    throw new CliError(message, 2)
  }
  return {
    guestDir,
    model,
    draftModel: values['draft-model'] ?? null,
    tokenizerBin,
    host,
    port,
    context,
    waitForStageFile: values['wait-for-stage-file'] ?? null,
    streamProgressFile: values['stream-progress-file'] ?? null,
    pidfile: values.pidfile ?? null,
    snapshotCow: values['snapshot-cow'] ?? null,
    snapshotSave: values['snapshot-save'] ?? null,
    modelFamily,
    repackQ4_0,
    repackInPlace,
    repackCache,
    vocabCache:
      values['vocab-cache'] && values['vocab-cache'].trim().length > 0
        ? values['vocab-cache'].trim()
        : null,
    tokenizerSock: normalizeOptionalFlag(values['tokenizer-sock']),
  }
}

function closeServer(server: Server): Promise<void> {
  return new Promise<void>(resolveClose => {
    server.close(() => {
      resolveClose()
    })
    server.closeAllConnections()
  })
}

function installShutdownHandlers(
  server: Server,
  closeAdapter: () => Promise<void> | void,
): void {
  let shutdownPromise: Promise<void> | null = null
  const shutdown = (): void => {
    if (shutdownPromise !== null) {
      return
    }
    shutdownPromise = (async () => {
      try {
        await closeServer(server)
      } catch {}
      try {
        await closeAdapter()
      } catch {}
      process.exit(0)
    })()
  }
  process.on('SIGTERM', shutdown)
  process.on('SIGINT', shutdown)
}

function buildAdapterOptions(args: ServeCliArgs) {
  return {
    guestDir: args.guestDir,
    tokenizerBin: args.tokenizerBin,
    context: args.context,
    model: args.model,
    draftModel: args.draftModel,
    startWarmGuest: true,
    deferWarmGuest:
      args.snapshotCow === null &&
      !process.env['AIAH_METAL_SNAPSHOT_COW']?.trim(),
    waitForStageFile: args.waitForStageFile,
    streamProgressFile: args.streamProgressFile,
    snapshotCowPath: args.snapshotCow ?? undefined,
    snapshotSavePath: args.snapshotSave ?? undefined,
    modelFamily: args.modelFamily ?? undefined,
    repackQ4_0: args.repackQ4_0,
    repackInPlace: args.repackInPlace,
    repackCachePath: args.repackCache ?? undefined,
    vocabCachePath: args.vocabCache ?? undefined,
    tokenizerSock: args.tokenizerSock ?? undefined,
    asyncPersist: true,
  }
}

export async function main(argv?: readonly string[]): Promise<void> {
  let args: ServeCliArgs
  try {
    args = parseCliArgs(argv ?? process.argv.slice(2))
  } catch (error) {
    if (error instanceof CliError) {
      const target = error.exitCode === 0 ? process.stdout : process.stderr
      target.write(`${error.message}\n`)
      process.exit(error.exitCode)
    }
    throw error
  }
  if (args.pidfile !== null) {
    writePidfile(args.pidfile)
  }
  const adapter = await MetalAdapter.create(buildAdapterOptions(args))
  const server = createServer(adapter)
  try {
    const bound = await listenServer(server, args.host, args.port)
    installShutdownHandlers(server, () => adapter.close())
    process.stdout.write(`metal-ready ${bound.url}\n`)
    setImmediate(() => {
      adapter.startWarmGuestBackground()
    })
  } catch (error) {
    try {
      await closeServer(server)
    } catch {}
    try {
      await adapter.close()
    } catch {}
    throw error
  }
}

if (isMainThread && isCliMain(import.meta.url)) {
  await runMain(() => main(), SCRIPT_META)
}
