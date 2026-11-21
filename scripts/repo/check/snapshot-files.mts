import { readdirSync } from 'node:fs'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../../test/snapshots/', import.meta.url))
for (const [dir, suffix] of [
  ['termless', '.svg'],
  ['vite', '.snap'],
] as const) {
  const folder = join(root, dir)
  for (const entry of readdirSync(folder, {
    recursive: true,
    withFileTypes: true,
  })) {
    if (entry.isDirectory()) {
      continue
    }
    if (
      !entry.isFile() ||
      relative(folder, entry.parentPath) ||
      !entry.name.endsWith(suffix)
    ) {
      console.error(
        'Unexpected snapshot output:',
        relative(root, join(entry.parentPath, entry.name)),
      )
      process.exitCode = 1
    }
  }
}
