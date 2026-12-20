/**
 * @file Vowen copypasta: JSON stringify and atomic-style file writer.
 */

import { writeFile } from 'node:fs/promises'

export interface WriteJsonOptions {
  EOL?: string | undefined
  finalEOL?: boolean | undefined
  spaces?: number | string | undefined
}

export function stringify(
  json: unknown,
  options: WriteJsonOptions = {},
): string {
  const eol = options.EOL ?? '\n'
  const finalEol = options.finalEOL ?? true
  const spaces = options.spaces ?? 2
  const text = JSON.stringify(json, null, spaces)
  const normalized = eol === '\n' ? text : text.replace(/\n/g, eol)
  return finalEol ? `${normalized}${eol}` : normalized
}

export async function writeJson(
  filepath: string,
  json: unknown,
  options: WriteJsonOptions = {},
): Promise<void> {
  await writeFile(filepath, stringify(json, options), 'utf8')
}
