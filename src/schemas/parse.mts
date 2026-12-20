/**
 * @file Adapter turning an `ata build` compiled validator into Aiah's
 *   `SchemaLike<T>` contract without runtime codegen.
 */

import type { SchemaLike } from '../types.mts'

export interface CompiledValidationError {
  readonly instancePath?: string | undefined
  readonly message?: string | undefined
}

export interface CompiledValidationResult {
  readonly errors: readonly CompiledValidationError[]
  readonly valid: boolean
}

export type CompiledValidator = (data: unknown) => CompiledValidationResult

export function createCompiledSchemaLike<T>(
  name: string,
  validate: CompiledValidator,
): SchemaLike<T> {
  return {
    parse(value: unknown): T {
      const result = validate(value)
      if (!result.valid) {
        const first = result.errors[0]
        const location = first?.instancePath ? `${first.instancePath}: ` : ''
        const detail = first?.message ?? 'validation failed'
        throw new TypeError(`Invalid ${name}: ${location}${detail}`)
      }
      return value as T
    },
  }
}
