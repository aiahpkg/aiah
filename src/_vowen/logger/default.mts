/**
 * @file Vowen copypasta: lightweight AOT-safe logger (avoids
 *   `console.Console`).
 */

export interface Logger {
  log(...args: unknown[]): this
  info(...args: unknown[]): this
  error(...args: unknown[]): this
  warn(...args: unknown[]): this
  fail(...args: unknown[]): this
}

class DefaultLogger implements Logger {
  log(...args: unknown[]): this {
    console.log(...args)
    return this
  }

  info(...args: unknown[]): this {
    console.error(...args)
    return this
  }

  error(...args: unknown[]): this {
    console.error(...args)
    return this
  }

  warn(...args: unknown[]): this {
    console.warn(...args)
    return this
  }

  fail(...args: unknown[]): this {
    console.error(...args)
    return this
  }
}

const defaultLogger = new DefaultLogger()

export function getDefaultLogger(): Logger {
  return defaultLogger
}
