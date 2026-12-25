/**
 * @file Argument parsing for the aiah CLI. Pure and synchronous so tests
 *   exercise every path without a process boundary.
 */

import { joinOr } from '../_pulk/arrays/join.mts'

import { backendNames, isBackendName } from '../backends/registry.mts'
import { TASK_COMMANDS, TASK_NAMES } from './commands.mts'
import type { TaskCommand } from './commands.mts'
import type { BackendName } from '../backends/types.mts'

export const CLI_COMMANDS = [
  'backends',
  'batch',
  ...TASK_NAMES,
  'serve',
  'title',
  'verify-proof',
].toSorted()

const CLI_COMMAND_SET: ReadonlySet<string> = new Set(CLI_COMMANDS)

export type CliCommand =
  | TaskCommand
  | 'backends'
  | 'batch'
  | 'serve'
  | 'title'
  | 'verify-proof'

export interface CliArgs {
  backend: BackendName | undefined
  command: CliCommand | undefined
  help: boolean
  input: string | undefined
  instruction: string | undefined
  maxLength: number | undefined
  minLength: number | undefined
  port: number | undefined
  proof: boolean
  raw: boolean
  timeoutMs: number | undefined
}

/**
 * A CLI invocation the parser rejects: unknown command or flag, missing flag
 * value, or a flag that contradicts the command. The runner prints the
 * message plus usage and exits 2.
 */
export class CliUsageError extends Error {}

const MAX_PORT = 65_535

const VALUE_FLAGS = new Set([
  '--backend',
  '--input',
  '--instruction',
  '--max-length',
  '--min-length',
  '--port',
  '--timeout',
])

const VALUE_FLAG_HANDLERS: Readonly<
  Record<string, (args: CliArgs, value: string) => void>
> = {
  '--backend': (args, value) => {
    args.backend = parseCliBackend(value)
  },
  '--input': (args, value) => {
    args.input = value
  },
  '--instruction': (args, value) => {
    args.instruction = value
  },
  '--max-length': (args, value) => {
    args.maxLength = parseCliLength('--max-length', value)
  },
  '--min-length': (args, value) => {
    args.minLength = parseCliLength('--min-length', value)
  },
  '--port': (args, value) => {
    args.port = parseCliPort(value)
  },
  '--timeout': (args, value) => {
    args.timeoutMs = parseCliTimeout(value)
  },
}

export function assignCliArgument(
  args: CliArgs,
  token: string,
  next: () => string | undefined,
): void {
  const eq = token.indexOf('=')
  const hasInline = token.startsWith('--') && eq !== -1
  const flag = hasInline ? token.slice(0, eq) : token
  const inline = hasInline ? token.slice(eq + 1) : undefined
  if (Object.hasOwn(VALUE_FLAG_HANDLERS, flag)) {
    VALUE_FLAG_HANDLERS[flag]!(args, takeCliValue(flag, inline, next))
    return
  }
  switch (flag) {
    case '--help':
    case '-h':
      args.help = true
      break
    case '--proof':
      args.proof = true
      break
    case '--raw':
      args.raw = true
      break
    default:
      assignCliCommand(args, token)
  }
}

export function assignCliCommand(args: CliArgs, token: string): void {
  if (token.startsWith('-')) {
    throw new CliUsageError(`aiah: unknown option ${token}.`)
  }
  if (args.command !== undefined) {
    throw new CliUsageError(
      `aiah: unexpected argument "${token}" after the ${args.command} command.`,
    )
  }
  if (!isCliCommand(token)) {
    throw new CliUsageError(
      `aiah: unknown command "${token}"; expected ${joinOr([...CLI_COMMANDS])}.`,
    )
  }
  args.command = token
}

export function isCliCommand(value: string): value is CliCommand {
  return CLI_COMMAND_SET.has(value)
}

export function parseCliArgs(argv: string[]): CliArgs {
  const args: CliArgs = {
    backend: undefined,
    command: undefined,
    help: false,
    input: undefined,
    instruction: undefined,
    maxLength: undefined,
    minLength: undefined,
    port: undefined,
    proof: false,
    raw: false,
    timeoutMs: undefined,
  }
  for (let i = 0, { length } = argv; i < length; i += 1) {
    const token = argv[i]!
    const takesNext = !token.includes('=') && VALUE_FLAGS.has(token)
    if (takesNext) {
      i += 1
    }
    const nextValue = takesNext ? argv[i] : undefined
    assignCliArgument(args, token, () => nextValue)
  }
  validateCliArgs(args)
  return args
}

export function parseCliBackend(value: string): BackendName {
  if (!isBackendName(value)) {
    throw new CliUsageError(
      `aiah: --backend ${value} is not a declared backend; expected ${joinOr([...backendNames])}.`,
    )
  }
  return value
}

export function parseCliLength(flag: string, value: string): number {
  const parsed = Number(value)
  if (!Number.isInteger(parsed) || parsed < 0) {
    throw new CliUsageError(
      `aiah: ${flag} ${value} is not a valid length; expected a non-negative integer.`,
    )
  }
  return parsed
}

export function parseCliPort(value: string): number {
  const parsed = Number(value)
  if (!Number.isInteger(parsed) || parsed < 0 || parsed > MAX_PORT) {
    throw new CliUsageError(
      `aiah: --port ${value} is not a valid port; expected an integer from 0 to ${MAX_PORT} (0 lets the OS pick a free port).`,
    )
  }
  return parsed
}

export function parseCliTimeout(value: string): number {
  const parsed = Number(value)
  if (!Number.isFinite(parsed) || parsed <= 0) {
    throw new CliUsageError(
      `aiah: --timeout ${value} is not a positive number of milliseconds.`,
    )
  }
  return parsed
}

export function takeCliValue(
  flag: string,
  inline: string | undefined,
  next: () => string | undefined,
): string {
  if (inline !== undefined) {
    return inline
  }
  const value = next()
  if (value === undefined) {
    throw new CliUsageError(`aiah: ${flag} needs a value.`)
  }
  return value
}

export function usageText(): string {
  return [
    'Usage: aiah <command> [options]',
    '',
    'Single-shot, keyless, on-device AI. Input arrives on stdin or --input;',
    'the parsed result prints as one JSON line on stdout.',
    '',
    'Commands:',
    '  backends              probe every declared backend, print availability JSON',
    '  batch                 run many tasks from a JSONL manifest over one backend launch',
    ...TASK_NAMES.map(
      name => `  ${name.padEnd(22)}${TASK_COMMANDS[name].description}`,
    ),
    '  serve                 listen on loopback for Anthropic Messages and OpenAI chat requests',
    '  title                 name a chat or prompt offline on CPU (no LLM backend required)',
    '  verify-proof          verify an X-Aiah-Proof header or Proof-of-Inference receipt offline',
    '',
    'Options:',
    `  --backend <name>      pick a backend: ${backendNames.join(', ')};`,
    '                        default: AIAH_BACKEND, then llama-server for lockstep/patch,',
    '                        otherwise try llama-server first.',
    '  --input <path>        read input from a file instead of stdin',
    '  --instruction <text>  the change patch should make; required for patch',
    '  --max-length <n>      maximum title length in characters for title',
    '  --min-length <n>      preferred minimum title length in characters for title',
    '  --port <n>            loopback port for serve; default 8402, 0 picks a free port',
    '  --proof               include X-Aiah-Proof receipt and badge envelope in JSON output',
    '  --raw                 print the raw model reply instead of the parsed JSON',
    '  --timeout <ms>        per-prompt budget; default 120000, env AIAH_TIMEOUT_MS',
    '  -h, --help            show this help',
    '',
    'Exit codes: 0 success, 1 model or task failure, 2 usage error,',
    '69 no backend available — CI steps treat 69 as a clean skip.',
  ].join('\n')
}

function validateCommandFlagConflicts(args: CliArgs): void {
  if (args.raw && args.command === 'batch') {
    throw new CliUsageError(
      'aiah: --raw does not apply to the batch command — batch output is always JSONL.',
    )
  }
  if (args.raw && args.proof) {
    throw new CliUsageError('aiah: --proof cannot be combined with --raw.')
  }
  if (
    args.proof &&
    (args.command === 'backends' ||
      args.command === 'batch' ||
      args.command === 'serve' ||
      args.command === 'title' ||
      args.command === 'verify-proof')
  ) {
    throw new CliUsageError(
      args.command === 'verify-proof'
        ? 'aiah: --proof does not apply to verify-proof — pass the receipt on stdin or via --input.'
        : `aiah: --proof only applies to task commands, not ${args.command}.`,
    )
  }
  validateTitleLengthFlags(args)
}

function validateTitleLengthFlags(args: CliArgs): void {
  if (args.command === undefined || args.command === 'title') {
    return
  }
  if (args.maxLength !== undefined) {
    throw new CliUsageError(
      `aiah: --max-length only applies to the title command, not ${args.command}.`,
    )
  }
  if (args.minLength !== undefined) {
    throw new CliUsageError(
      `aiah: --min-length only applies to the title command, not ${args.command}.`,
    )
  }
}

export function validateCliArgs(args: CliArgs): void {
  if (
    args.command === 'patch' &&
    !args.help &&
    args.instruction === undefined
  ) {
    throw new CliUsageError(
      'aiah: patch needs --instruction <text> describing the change.',
    )
  }
  if (
    args.instruction !== undefined &&
    args.command !== undefined &&
    args.command !== 'patch'
  ) {
    throw new CliUsageError(
      `aiah: --instruction only applies to the patch command, not ${args.command}.`,
    )
  }
  if (
    args.port !== undefined &&
    args.command !== undefined &&
    args.command !== 'serve'
  ) {
    throw new CliUsageError(
      `aiah: --port only applies to the serve command, not ${args.command}.`,
    )
  }
  validateCommandFlagConflicts(args)
}
