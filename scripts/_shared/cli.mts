import { realpathSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

import manifest from '../../package.json' with { type: 'json' }

export type ScriptCategory =
  | 'bench'
  | 'bot'
  | 'build'
  | 'catalog'
  | 'check'
  | 'metal'
  | 'perf'
  | 'pullfrog'
  | 'release'
  | 'setup'
  | 'ship'
  | 'test'
  | 'util'
  | 'vowen'

export interface ScriptMeta {
  readonly name?: string | undefined
  readonly describe?: string | undefined
  readonly help?: string | undefined
  readonly category?: ScriptCategory | undefined
  readonly tags?: readonly string[] | undefined
  readonly examples?: readonly string[] | undefined
  readonly npmScript?: string | undefined
  readonly json?: 'native' | 'result' | undefined
  readonly mutates?: boolean | undefined
  readonly passthroughArgs?: boolean | undefined
  readonly commandBoundary?: '--exec' | 'exec' | undefined
}

export interface DescribePayload {
  readonly name: string
  readonly version: string
  readonly description: string
  readonly category?: ScriptCategory | undefined
  readonly tags?: readonly string[] | undefined
  readonly npmScript?: string | undefined
  readonly help?: string | undefined
  readonly examples?: readonly string[] | undefined
  readonly json?: 'native' | 'result' | undefined
  readonly mutates?: boolean | undefined
}

export function isMainModule(url: string, entry = process.argv[1]): boolean {
  if (!entry) {
    return false
  }
  const modulePath = path.resolve(fileURLToPath(url))
  const entryPath = path.resolve(entry)
  if (modulePath === entryPath) {
    return true
  }
  try {
    return realpathSync(modulePath) === realpathSync(entryPath)
  } catch {
    return false
  }
}

export function hasBareDoubleDash(argv: readonly string[]): boolean {
  return argv.includes('--')
}

export function isJsonRequested(argv: readonly string[]): boolean {
  return argv.includes('--json')
}

export function isDryRunRequested(argv: readonly string[]): boolean {
  return argv.includes('--dry-run')
}

export function handleDryRunFlag(
  meta: ScriptMeta,
  plan: Record<string, unknown> = {},
  argv = process.argv.slice(2),
  entryPath = process.argv[1],
): boolean {
  const controlArgs = sliceControlArgs(argv, meta)
  if (!controlArgs.includes('--dry-run')) {
    return false
  }
  const name =
    meta.name ?? (entryPath ? path.basename(entryPath) : 'script.mts')
  const payload = {
    ok: true,
    dryRun: true,
    script: name,
    description: meta.describe ?? '',
    ...plan,
  }
  process.stdout.write(
    isJsonRequested(controlArgs)
      ? `${JSON.stringify(payload, null, 2)}\n`
      : `[dry-run] ${name}: ${meta.describe ?? 'would execute mutating operation'}\n`,
  )
  return true
}

export function helpRequest(
  argv: readonly string[],
): 'describe' | 'help' | undefined {
  if (argv.includes('--describe')) {
    return 'describe'
  }
  if (argv.includes('-h') || argv.includes('--help')) {
    return 'help'
  }
  return undefined
}

function isStandaloneDescribe(argv: readonly string[]): boolean {
  return (
    argv.includes('--describe') &&
    argv.every(arg => arg === '--describe' || arg === '--json')
  )
}

export function buildDescribePayload(
  meta: ScriptMeta,
  entryPath = process.argv[1],
): DescribePayload {
  const name =
    meta.name ?? (entryPath ? path.basename(entryPath) : 'script.mts')
  return {
    name,
    version: manifest.version,
    description: meta.describe ?? '',
    ...(meta.category !== undefined ? { category: meta.category } : {}),
    ...(meta.tags && meta.tags.length > 0 ? { tags: [...meta.tags] } : {}),
    ...(meta.npmScript !== undefined ? { npmScript: meta.npmScript } : {}),
    ...(meta.help !== undefined ? { help: meta.help } : {}),
    ...(meta.examples && meta.examples.length > 0
      ? { examples: [...meta.examples] }
      : {}),
    ...(meta.json !== undefined ? { json: meta.json } : {}),
    ...(meta.mutates !== undefined ? { mutates: meta.mutates } : {}),
  }
}

export function formatHelpText(meta: ScriptMeta): string {
  const sections: string[] = []
  if (meta.describe) {
    sections.push(meta.describe)
  }
  if (meta.help) {
    sections.push(meta.help)
  }
  if (meta.examples && meta.examples.length > 0) {
    const lines = meta.examples.map(example => `  ${example}`).join('\n')
    sections.push(`Examples:\n${lines}`)
  }
  return sections.join('\n\n')
}

function sliceControlArgs(
  args: readonly string[],
  meta: ScriptMeta,
): readonly string[] {
  const doubleDash = args.indexOf('--')
  const boundary = meta.commandBoundary
    ? args.indexOf(meta.commandBoundary)
    : -1
  let cutoff = -1
  if (doubleDash >= 0 && boundary >= 0) {
    cutoff = Math.min(doubleDash, boundary)
  } else if (doubleDash >= 0) {
    cutoff = doubleDash
  } else if (boundary >= 0) {
    cutoff = boundary
  }
  return cutoff < 0 ? args : args.slice(0, cutoff)
}

function handleMetaQuery(
  controlArgs: readonly string[],
  meta: ScriptMeta,
  entryPath: string | undefined,
): boolean {
  if (meta.passthroughArgs) {
    if (!isStandaloneDescribe(controlArgs) || !meta.describe) {
      return false
    }
    const output = isJsonRequested(controlArgs)
      ? JSON.stringify(buildDescribePayload(meta, entryPath))
      : meta.describe
    process.stdout.write(`${output}\n`)
    return true
  }
  const request = helpRequest(controlArgs)
  if (request === 'describe' && meta.describe) {
    const output = isJsonRequested(controlArgs)
      ? JSON.stringify(buildDescribePayload(meta, entryPath))
      : meta.describe
    process.stdout.write(`${output}\n`)
    return true
  }
  if (request === 'help' && (meta.help || meta.describe)) {
    const output = isJsonRequested(controlArgs)
      ? JSON.stringify(buildDescribePayload(meta, entryPath))
      : formatHelpText(meta)
    process.stdout.write(`${output}\n`)
    return true
  }
  return false
}

function stripControlJsonFlags(
  liveArgv: readonly string[],
  meta: ScriptMeta,
): string[] {
  const userArgs = liveArgv.slice(2)
  const controlLen = sliceControlArgs(userArgs, meta).length
  const filteredControl = userArgs
    .slice(0, controlLen)
    .filter(arg => arg !== '--json')
  return [
    ...liveArgv.slice(0, 2),
    ...filteredControl,
    ...userArgs.slice(controlLen),
  ]
}

function decodeStdoutChunk(chunk: unknown, encoding?: unknown): string {
  if (typeof chunk === 'string') {
    return chunk
  }
  if (Buffer.isBuffer(chunk)) {
    return chunk.toString(
      typeof encoding === 'string' ? (encoding as BufferEncoding) : 'utf8',
    )
  }
  if (chunk instanceof Uint8Array) {
    return Buffer.from(
      chunk.buffer,
      chunk.byteOffset,
      chunk.byteLength,
    ).toString('utf8')
  }
  return String(chunk)
}

function runWithAutoJsonCapture(
  main: () => unknown | Promise<unknown>,
  meta: ScriptMeta,
): Promise<{ result: unknown; capturedOutput: string }> {
  const prevArgv = process.argv
  const prevWrite = process.stdout.write.bind(process.stdout)
  const chunks: string[] = []
  if (process.argv.includes('--json')) {
    process.argv = stripControlJsonFlags(process.argv, meta)
  }
  process.stdout.write = ((
    chunk: unknown,
    encodingOrCb?: unknown,
    cb?: unknown,
  ): boolean => {
    const encoding = typeof encodingOrCb === 'string' ? encodingOrCb : undefined
    chunks.push(decodeStdoutChunk(chunk, encoding))
    const callback =
      typeof encodingOrCb === 'function'
        ? encodingOrCb
        : typeof cb === 'function'
          ? cb
          : undefined
    if (callback) {
      ;(callback as () => void)()
    }
    return true
  }) as typeof process.stdout.write
  return Promise.resolve()
    .then(() => main())
    .then(result => ({ result, capturedOutput: chunks.join('').trim() }))
    .finally(() => {
      process.stdout.write = prevWrite
      process.argv = prevArgv
    })
}

async function executeAutoJsonMain(
  main: () => unknown | Promise<unknown>,
  meta: ScriptMeta,
  scriptName: string,
): Promise<void> {
  const { result, capturedOutput } = await runWithAutoJsonCapture(main, meta)
  const exitCode =
    typeof result === 'number' && Number.isInteger(result)
      ? result
      : typeof process.exitCode === 'number'
        ? process.exitCode
        : 0
  if (exitCode !== 0) {
    process.exitCode = exitCode
  }
  const payload = {
    ok: exitCode === 0,
    script: scriptName,
    exitCode,
    ...(result !== undefined && typeof result !== 'number' ? { result } : {}),
    ...(capturedOutput ? { output: capturedOutput } : {}),
  }
  process.stdout.write(`${JSON.stringify(payload)}\n`)
}

function reportMainError(
  error: unknown,
  scriptName: string,
  wantsResultJson: boolean,
  wantsAutoJson: boolean,
): void {
  const message = error instanceof Error ? error.message : String(error)
  if (wantsResultJson) {
    process.stdout.write(`${JSON.stringify({ ok: false, error: message })}\n`)
  } else if (wantsAutoJson) {
    process.stdout.write(
      `${JSON.stringify({ ok: false, script: scriptName, exitCode: 1, error: message })}\n`,
    )
  } else {
    process.stderr.write(`${message}\n`)
  }
  process.exitCode = 1
}

export async function runMainAsync(
  main: () => unknown | Promise<unknown>,
  meta: ScriptMeta = {},
  argv = process.argv.slice(2),
  entryPath = process.argv[1],
): Promise<void> {
  const controlArgs = sliceControlArgs(argv, meta)
  if (handleMetaQuery(controlArgs, meta, entryPath)) {
    return
  }
  const jsonRequested = isJsonRequested(controlArgs)
  const wantsResultJson = jsonRequested && meta.json === 'result'
  const wantsAutoJson =
    jsonRequested && meta.json === undefined && !meta.passthroughArgs
  const scriptName =
    meta.name ?? (entryPath ? path.basename(entryPath) : 'script.mts')
  try {
    if (wantsAutoJson) {
      await executeAutoJsonMain(main, meta, scriptName)
      return
    }
    const result = await main()
    if (typeof result === 'number' && Number.isInteger(result)) {
      process.exitCode = result
    } else if (wantsResultJson) {
      process.stdout.write(`${JSON.stringify(result)}\n`)
    }
  } catch (error) {
    reportMainError(error, scriptName, wantsResultJson, wantsAutoJson)
  }
}

export function runMain(
  main: () => unknown | Promise<unknown>,
  meta: ScriptMeta = {},
): Promise<void> {
  return runMainAsync(main, meta)
}
