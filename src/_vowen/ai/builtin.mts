/**
 * @file Vowen copypasta: LanguageModelFactory duck-type guard.
 */

export interface BuiltinLanguageModelFactory {
  availability(options?: unknown): Promise<string>
  create(options?: unknown): Promise<unknown>
}

export function isLanguageModelFactory(
  value: unknown,
): value is BuiltinLanguageModelFactory {
  if (
    (typeof value !== 'function' && typeof value !== 'object') ||
    value === null
  ) {
    return false
  }
  const record = value as Record<string, unknown>
  return (
    typeof record['availability'] === 'function' &&
    typeof record['create'] === 'function'
  )
}
