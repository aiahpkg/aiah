import { execFileSync } from 'node:child_process'
import {
  chmodSync,
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readlinkSync,
  realpathSync,
  rmSync,
  symlinkSync,
  unlinkSync,
} from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { handleDryRunFlag, isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

/**
 * Normalize symlinks inside `.cache/python` so the tree can be archived into a
 * relocatable CI cache: remove symlinks escaping `root` and rewrite internal
 * absolute symlinks into relative links.
 */
export function normalizeCacheSymlinks(rootDir: string): {
  removed: number
  rewritten: number
} {
  if (!existsSync(rootDir)) {
    return { removed: 0, rewritten: 0 }
  }
  const resolvedRoot = realpathSync(rootDir)
  let removed = 0
  let rewritten = 0

  const resolveSymlinkTarget = (dir: string, rawTarget: string): string => {
    const candidate = path.isAbsolute(rawTarget)
      ? path.resolve(rawTarget)
      : path.resolve(dir, rawTarget)
    try {
      return realpathSync(candidate)
    } catch {
      return candidate
    }
  }

  const walk = (dir: string): void => {
    for (const entry of readdirSync(dir)) {
      const fullPath = path.join(dir, entry)
      const stat = lstatSync(fullPath)
      if (stat.isSymbolicLink()) {
        const rawTarget = readlinkSync(fullPath)
        const targetAbs = resolveSymlinkTarget(dir, rawTarget)
        const relToRoot = path.relative(resolvedRoot, targetAbs)
        if (relToRoot.startsWith('..') || path.isAbsolute(relToRoot)) {
          unlinkSync(fullPath)
          removed += 1
        } else if (path.isAbsolute(rawTarget)) {
          unlinkSync(fullPath)
          symlinkSync(path.relative(dir, targetAbs), fullPath)
          rewritten += 1
        }
      } else if (stat.isDirectory()) {
        walk(fullPath)
      }
    }
  }
  walk(resolvedRoot)
  return { removed, rewritten }
}

export function runConformanceSetup(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): void {
  const runnerTemp = env.RUNNER_TEMP
  const cacheKey = env.CACHE_KEY
  if (!runnerTemp) {
    throw new Error('RUNNER_TEMP is required.')
  }
  const uvBinDir = path.join(runnerTemp, 'uv-bin')
  mkdirSync(uvBinDir, { recursive: true })
  const uvWhich = execFileSync('which', ['uv'], { encoding: 'utf8' }).trim()
  const uvDest = path.join(uvBinDir, 'uv')
  copyFileSync(realpathSync(uvWhich), uvDest)
  chmodSync(uvDest, 0o755)

  execFileSync('pnpm', ['run', 'setup:e2e', '--conformance'], {
    cwd: root,
    stdio: 'inherit',
  })
  rmSync(path.join(root, '.cache/python/uv/environments-v2'), {
    recursive: true,
    force: true,
  })
  normalizeCacheSymlinks(path.join(root, '.cache/python'))

  if (cacheKey) {
    try {
      execFileSync(
        process.execPath,
        [
          '.vowen/scripts/cache/save.mts',
          '--key',
          cacheKey,
          '--path',
          '.cache/python',
          '--path',
          'upstream/llama.cpp',
          '--path',
          uvBinDir,
        ],
        { cwd: root, stdio: 'inherit' },
      )
    } catch {
      // Cache save is best-effort.
    }
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for ci.yml llama-cpp-conformance: stage uv, setup e2e fixtures, normalize cache symlinks, and save cache.',
  help: 'Usage: node scripts/ci/conformance-setup.mts [--dry-run] [--json]',
  category: 'setup',
  tags: ['ci', 'conformance', 'llama', 'python', 'cache'],
  json: 'native',
  mutates: true,
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return 0
    }
    return runConformanceSetup()
  }, SCRIPT_META)
}
