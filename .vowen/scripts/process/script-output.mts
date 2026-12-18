import process from 'node:process'
import type { StdioOptions } from 'node:child_process'

interface ScriptLogger {
  info(message: string): void
  log(message: string): void
  success(message: string): void
  warn(message: string): void
  error(message: string): void
  fail(message: string): void
  write(chunk: string): void
}

const stdoutMessage = (message: string) => process.stdout.write(`${message}\n`)
const stderrMessage = (message: string) => process.stderr.write(`${message}\n`)
const stdoutWrite = (chunk: string) => {
  process.stdout.write(chunk)
}
const stderrWrite = (chunk: string) => {
  process.stderr.write(chunk)
}

const logger: ScriptLogger = {
  info: stdoutMessage,
  log: stdoutMessage,
  success: stdoutMessage,
  warn: stderrMessage,
  error: stderrMessage,
  fail: stderrMessage,
  write: stdoutWrite,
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
  return argv.includes('--json')
    ? {
        info: stderrMessage,
        log: stderrMessage,
        success: stderrMessage,
        warn: stderrMessage,
        error: stderrMessage,
        fail: stderrMessage,
        write: stderrWrite,
      }
    : logger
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
