import { readdirSync } from 'node:fs'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Verify test/snapshots/{termless,vite} only contain expected .svg and .snap files.',
  help: 'Usage: node scripts/check/snapshot-files.mts',
  category: 'check',
  tags: ['check', 'snapshots', 'termless', 'vite', 'files'],
  mutates: false,
}

export function findUnexpectedSnapshotFiles(
  root = fileURLToPath(new URL('../../test/snapshots/', import.meta.url)),
): string[] {
  const unexpected: string[] = []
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
        unexpected.push(relative(root, join(entry.parentPath, entry.name)))
      }
    }
  }
  return unexpected
}

function main(): number {
  const unexpected = findUnexpectedSnapshotFiles()
  for (const relPath of unexpected) {
    console.error('Unexpected snapshot output:', relPath)
  }
  return unexpected.length === 0 ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
