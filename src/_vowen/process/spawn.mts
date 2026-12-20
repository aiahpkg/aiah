/**
 * @file Vowen copypasta: async child_process.spawn wrapper.
 */

import { spawn as nodeSpawn } from 'node:child_process'
import type { ChildProcess, SpawnOptions } from 'node:child_process'

export interface ChildResult<T extends string | Buffer = string | Buffer> {
  readonly code: number | null
  readonly signal: NodeJS.Signals | null
  readonly stdout: T
  readonly stderr: T
  readonly process: ChildProcess
}

export interface ChildPromise<
  T extends string | Buffer = string | Buffer,
> extends Promise<ChildResult<T>> {
  readonly process: ChildProcess
}

export interface SpawnWrapperOptions extends SpawnOptions {
  throws?: boolean | undefined
  stdioString?: boolean | undefined
  timeout?: number | undefined
}

export function spawn(
  command: string,
  args: readonly string[] | undefined,
  options: SpawnWrapperOptions & { stdioString: false },
): ChildPromise<Buffer>
export function spawn(
  command: string,
  args?: readonly string[] | undefined,
  options?: SpawnWrapperOptions & { stdioString?: true | undefined },
): ChildPromise<string>
export function spawn(
  command: string,
  args?: readonly string[] | undefined,
  options?: SpawnWrapperOptions | undefined,
): ChildPromise<string | Buffer>
export function spawn(
  command: string,
  args: readonly string[] = [],
  options: SpawnWrapperOptions = {},
): ChildPromise {
  const {
    throws = true,
    stdioString = true,
    timeout,
    ...spawnOptions
  } = options
  const child = nodeSpawn(command, [...args], spawnOptions)
  const stdout: Buffer[] = []
  const stderr: Buffer[] = []
  if (child.stdout) {
    child.stdout.on('data', chunk => stdout.push(Buffer.from(chunk)))
  }
  if (child.stderr) {
    child.stderr.on('data', chunk => stderr.push(Buffer.from(chunk)))
  }
  let timer: NodeJS.Timeout | undefined
  const clearTimer = () => {
    if (timer !== undefined) {
      clearTimeout(timer)
      timer = undefined
    }
  }
  const result = new Promise<ChildResult>((resolve, reject) => {
    child.once('error', error => {
      clearTimer()
      reject(error)
    })
    if (timeout !== undefined) {
      timer = setTimeout(() => child.kill('SIGTERM'), timeout)
      timer.unref()
    }
    child.once('close', (code, signal) => {
      clearTimer()
      const output = (chunks: Buffer[]) => {
        const buffer = Buffer.concat(chunks)
        return stdioString ? buffer.toString('utf8') : buffer
      }
      const value: ChildResult = {
        code,
        signal,
        stdout: output(stdout),
        stderr: output(stderr),
        process: child,
      }
      if (throws && code !== 0) {
        const err = new Error(
          `${command} exited with code ${String(code ?? signal)}`,
        ) as Error & ChildResult
        Object.assign(err, value)
        reject(err)
        return
      }
      resolve(value)
    })
  }) as ChildPromise
  Object.defineProperty(result, 'process', { value: child, enumerable: true })
  return result
}
