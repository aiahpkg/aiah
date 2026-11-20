import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

import manifest from '../../../package.json' with { type: 'json' }

export interface ScriptMeta {
  describe?: string
  help?: string
  json?: 'native' | 'result'
}

export function isMainModule(url: string): boolean {
  const entry = process.argv[1]
  return (
    entry !== undefined &&
    path.resolve(fileURLToPath(url)) === path.resolve(entry)
  )
}

export async function runMain(
  main: () => unknown | Promise<unknown>,
  meta: ScriptMeta = {},
): Promise<void> {
  const args = process.argv.slice(2)
  if (args.includes('--describe') && meta.describe) {
    const description = args.includes('--json')
      ? JSON.stringify({
          name: path.basename(process.argv[1]!),
          version: manifest.version,
          description: meta.describe,
        })
      : meta.describe
    process.stdout.write(`${description}\n`)
    return
  }
  if ((args.includes('-h') || args.includes('--help')) && meta.help) {
    process.stdout.write(`${meta.describe ?? ''}\n\n${meta.help}\n`)
    return
  }
  try {
    const result = await main()
    if (typeof result === 'number' && Number.isInteger(result)) {
      process.exitCode = result
    } else if (args.includes('--json') && meta.json === 'result') {
      process.stdout.write(`${JSON.stringify(result)}\n`)
    }
  } catch (error) {
    process.stderr.write(
      `${error instanceof Error ? error.message : String(error)}\n`,
    )
    process.exitCode = 1
  }
}
