#!/usr/bin/env node
import { randomBytes } from 'node:crypto'
import {
  closeSync,
  mkdirSync,
  openSync,
  realpathSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import type { Server } from 'node:http'
import { basename, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'

import { MetalAdapter } from './serve/adapter.mts'
import {
  CONTEXT,
  DEFAULT_CONTEXT,
  validateLoopbackHost,
} from './serve/constants.mts'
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
  readonly pidfile: string | null
  readonly snapshotCow: string | null
  readonly snapshotSave: string | null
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
  pidfile?: string | undefined
  'snapshot-cow'?: string | undefined
  'snapshot-save'?: string | undefined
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
        pidfile: { type: 'string' },
        'snapshot-cow': { type: 'string' },
        'snapshot-save': { type: 'string' },
        help: { type: 'boolean', short: 'h' },
      },
    }).values
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    throw new CliError(message, 2)
  }
}

export function parseCliArgs(argv: readonly string[]): ServeCliArgs {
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
  const context = parseIntOption(
    values.context,
    '--context',
    DEFAULT_CONTEXT,
    1,
    CONTEXT,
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
    pidfile: values.pidfile ?? null,
    snapshotCow: values['snapshot-cow'] ?? null,
    snapshotSave: values['snapshot-save'] ?? null,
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
  const adapter = await MetalAdapter.create({
    guestDir: args.guestDir,
    tokenizerBin: args.tokenizerBin,
    context: args.context,
    model: args.model,
    draftModel: args.draftModel,
    startWarmGuest: true,
    deferWarmGuest: true,
    waitForStageFile: args.waitForStageFile,
    snapshotCowPath: args.snapshotCow ?? undefined,
    snapshotSavePath: args.snapshotSave ?? undefined,
    asyncPersist: true,
  })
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

function isMainModule(): boolean {
  const entry = process.argv[1]
  if (!entry) {
    return false
  }
  const selfPath = fileURLToPath(import.meta.url)
  try {
    return realpathSync(entry) === realpathSync(selfPath)
  } catch {
    return resolve(entry) === selfPath
  }
}

if (isMainModule()) {
  main().catch((error: unknown) => {
    const message =
      error instanceof Error ? (error.stack ?? error.message) : String(error)
    process.stderr.write(`${message}\n`)
    process.exit(1)
  })
}
