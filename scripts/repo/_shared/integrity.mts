import { timingSafeEqual } from 'node:crypto'

export interface IntegrityMetadata {
  value: string
  src?: string | undefined
  date?: string | undefined
}

export function integrityValue(value: unknown): string | undefined {
  const candidate =
    typeof value === 'string'
      ? value
      : typeof value === 'object' && value !== null && 'value' in value
        ? (value as { value?: unknown }).value
        : undefined
  return typeof candidate === 'string' &&
    /^sha(?:256|384|512)-.+$/.test(candidate)
    ? candidate
    : undefined
}

export function checksumsMatch(
  expected: string | IntegrityMetadata,
  actualHex: string,
): boolean {
  const value = integrityValue(expected)
  const match = value && /^sha(256|384|512)-(.+)$/.exec(value)
  if (!match || !/^(?:[\da-f]{2})+$/i.test(actualHex)) {
    return false
  }
  const byteLength = Number(match[1]) / 8
  const digest = match[2]!
  const expectedBytes = Buffer.from(
    digest,
    digest.length === byteLength * 2 && /^[\da-f]+$/i.test(digest)
      ? 'hex'
      : 'base64',
  )
  const actualBytes = Buffer.from(actualHex, 'hex')
  return (
    expectedBytes.length === byteLength &&
    actualBytes.length === byteLength &&
    timingSafeEqual(expectedBytes, actualBytes)
  )
}
