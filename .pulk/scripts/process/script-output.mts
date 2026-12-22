import process from 'node:process'
import type { StdioOptions } from 'node:child_process'

interface ScriptLogger {
  debug(message: string): void
  error(message: string): void
  fail(message: string): void
  group(label?: string): void
  groupEnd(): void
  info(message: string): void
  log(message: string): void
  step(message: string): void
  substep(message: string): void
  success(message: string): void
  warn(message: string): void
  write(chunk: string): void
}

function createScriptLogger(jsonMode: boolean): ScriptLogger {
  let indentDepth = 0
  const prefix = () => '  '.repeat(indentDepth)
  const writeOut = (message: string) => {
    const stream = jsonMode ? process.stderr : process.stdout
    stream.write(`${prefix()}${message}\n`)
  }
  const writeErr = (message: string) => {
    process.stderr.write(`${prefix()}${message}\n`)
  }
  return {
    debug: writeErr,
    error: writeErr,
    fail: writeErr,
    group(label?: string) {
      if (label !== undefined) {
        writeOut(label)
      }
      indentDepth += 1
    },
    groupEnd() {
      if (indentDepth > 0) {
        indentDepth -= 1
      }
    },
    info: writeOut,
    log: writeOut,
    step: writeOut,
    substep(message: string) {
      writeOut(`  ${message}`)
    },
    success: writeOut,
    warn: writeErr,
    write(chunk: string) {
      const stream = jsonMode ? process.stderr : process.stdout
      stream.write(chunk)
    },
  }
}

export function getScriptArgs(
  options: { argv?: readonly string[] | undefined } = {},
): string[] {
  const argv = options.argv ?? process.argv.slice(2)
  return argv.filter(arg => arg !== '--json')
}

export function getScriptLogger(
  options: { argv?: readonly string[] | undefined } = {},
): ScriptLogger {
  const argv = options.argv ?? process.argv.slice(2)
  return createScriptLogger(argv.includes('--json'))
}

export function scriptStdio(
  stdio: StdioOptions,
  options: { argv?: readonly string[] | undefined } = {},
): StdioOptions {
  const argv = options.argv ?? process.argv.slice(2)
  if (!argv.includes('--json')) {
    return stdio
  }
  if (stdio === 'inherit') {
    return ['inherit', 2, 'inherit']
  }
  if (
    Array.isArray(stdio) &&
    (stdio[1] === 'inherit' || stdio[1] === 1 || stdio[1] === process.stdout)
  ) {
    return stdio.map((stream, index) => (index === 1 ? 2 : stream))
  }
  return stdio
}

export function writeScriptStderr(
  ...args: Parameters<typeof process.stderr.write>
): boolean {
  const stream = process.stderr
  return stream.write(...args)
}

export function writeScriptStdout(
  ...args: Parameters<typeof process.stdout.write>
): boolean {
  const stream = process.argv.includes('--json')
    ? process.stderr
    : process.stdout
  return stream.write(...args)
}
