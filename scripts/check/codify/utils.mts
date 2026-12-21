import { readFileSync } from 'node:fs'

import { canStartRegex, skipJsRegex } from '../codify-extra.mts'

export function readJsonFile<T>(filePath: string): T {
  return JSON.parse(readFileSync(filePath, 'utf8')) as T
}

function readQuotedLiteral(
  source: string,
  start: number,
  quote: string,
): { text: string; end: number } {
  let i = start + 1
  while (i < source.length) {
    const ch = source[i]!
    if (ch === '\\') {
      i += 2
      continue
    }
    if (ch === quote) {
      return { text: source.slice(start, i + 1), end: i }
    }
    i += 1
  }
  return { text: source.slice(start), end: source.length - 1 }
}

function readBlockCommentEnd(
  source: string,
  start: number,
): {
  newlines: string
  end: number
} {
  const closeIndex = source.indexOf('*/', start + 2)
  const end = closeIndex < 0 ? source.length - 1 : closeIndex + 1
  const slice = source.slice(start, end + 1)
  const newlines = '\n'.repeat((slice.match(/\n/g) ?? []).length)
  return { newlines, end }
}

function readSlashToken(
  source: string,
  i: number,
  lastSig: string,
  lastSigIdx: number,
): { text: string; end: number; sig?: string } | undefined {
  const next = source[i + 1]
  if (next === '/') {
    const nl = source.indexOf('\n', i + 2)
    return nl < 0
      ? { text: '', end: source.length - 1 }
      : { text: '\n', end: nl }
  }
  if (next === '*') {
    const block = readBlockCommentEnd(source, i)
    return { text: block.newlines, end: block.end }
  }
  if (canStartRegex(source, lastSig, lastSigIdx)) {
    const regexEnd = skipJsRegex(source, i)
    if (regexEnd !== undefined) {
      return {
        text: source.slice(i, regexEnd + 1),
        end: regexEnd,
        sig: '/',
      }
    }
  }
  return undefined
}

export function stripJsComments(source: string): string {
  let out = ''
  let lastSig = ''
  let lastSigIdx = -1
  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i]!
    if (ch === "'" || ch === '"' || ch === '`') {
      const lit = readQuotedLiteral(source, i, ch)
      out += lit.text
      lastSig = ch
      lastSigIdx = lit.end
      i = lit.end
      continue
    }
    if (ch === '/') {
      const slash = readSlashToken(source, i, lastSig, lastSigIdx)
      if (slash) {
        out += slash.text
        if (slash.sig) {
          lastSig = slash.sig
          lastSigIdx = slash.end
        }
        i = slash.end
        continue
      }
    }
    out += ch
    if (!/\s/.test(ch)) {
      lastSig = ch
      lastSigIdx = i
    }
  }
  return out
}
