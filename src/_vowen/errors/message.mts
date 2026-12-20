/**
 * @file Vowen copypasta: error message formatting with cause chain traversal.
 */

function messageWithCauses(error: Error): string {
  const seen = new Set<unknown>()
  const parts: string[] = []
  let current: unknown = error
  while (current instanceof Error && !seen.has(current)) {
    seen.add(current)
    const msg = current.message.trim()
    if (msg.length > 0 && !parts.includes(msg)) {
      parts.push(msg)
    }
    current = (current as { cause?: unknown }).cause
  }
  return parts.join(': ')
}

export function errorMessage(value: unknown): string {
  if (value instanceof Error) {
    return messageWithCauses(value) || 'Unknown error'
  }
  if (value === null || value === undefined) {
    return 'Unknown error'
  }
  const message = String(value)
  return message === '' || message === '[object Object]'
    ? 'Unknown error'
    : message
}
