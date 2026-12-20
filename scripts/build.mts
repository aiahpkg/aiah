/**
 * @file Build runner. Bundles the browser and Node entries with rolldown and
 *   emits TypeScript declarations with tsc.
 */

import { chmod, copyFile, cp, readFile, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { safeDelete } from './_shared/fs-safe.mts'
import { getDefaultLogger } from '../src/_vowen/logger/default.mts'
import { spawn } from '../src/_vowen/process/spawn.mts'

import { handleDryRunFlag, isMainModule, runMain } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

const logger = getDefaultLogger()
const distPath = path.join(REPO_ROOT, 'dist')
const browserDistPath = path.join(REPO_ROOT, 'packages', 'browser', 'dist')
const nodeDistPath = path.join(REPO_ROOT, 'packages', 'node', 'dist')

async function run(command: string, args: string[]): Promise<number> {
  try {
    await spawn(command, args, { cwd: REPO_ROOT, stdio: 'inherit' })
    return 0
  } catch {
    return 1
  }
}

async function copyDeclarations(
  targetDistPath: string,
  entryDeclaration: string,
): Promise<void> {
  const rootIndexDecl = path.join(distPath, 'index.d.mts')
  const rootEntryDecl = path.join(distPath, entryDeclaration)
  const chunkDir = path.join(distPath, 'chunk')
  await cp(distPath, targetDistPath, {
    recursive: true,
    filter: source =>
      !source.endsWith('.js') &&
      !source.endsWith('.mjs') &&
      source !== chunkDir &&
      source !== rootIndexDecl &&
      source !== rootEntryDecl,
  })
  await copyFile(rootEntryDecl, path.join(targetDistPath, 'index.d.mts'))
}

async function main(): Promise<void> {
  await Promise.all([
    safeDelete(distPath),
    safeDelete(browserDistPath),
    safeDelete(nodeDistPath),
  ])

  let exitCode = await run(process.execPath, [
    fileURLToPath(
      new URL(
        './bin/ata.js',
        import.meta.resolve('ata-validator/package.json'),
      ),
    ),
    'build',
    'schemas/*.json',
    '--out-dir',
    'src/schemas/generated',
    '--no-source',
    '--errors',
    'inline',
    '--strict',
    '--strict-schema',
    '--pattern-fallback',
    'reject',
  ])
  if (exitCode !== 0) {
    logger.error('Schema compilation failed')
    process.exitCode = exitCode
    return
  }

  exitCode = await run(process.execPath, [
    fileURLToPath(
      new URL('./bin/cli.mjs', import.meta.resolve('rolldown/package.json')),
    ),
    '--config',
    '.config/rolldown.config.mts',
  ])
  if (exitCode !== 0) {
    logger.error('Source bundle failed')
    process.exitCode = exitCode
    return
  }

  exitCode = await run(process.execPath, [
    fileURLToPath(
      new URL('./bin/tsc', import.meta.resolve('typescript/package.json')),
    ),
    '--project',
    'tsconfig.dts.json',
  ])
  if (exitCode !== 0) {
    logger.error('Type declarations failed')
    process.exitCode = exitCode
    return
  }
  await copyDeclarations(browserDistPath, 'browser.d.mts')
  await copyFile(
    path.join(distPath, 'index.d.mts'),
    path.join(browserDistPath, 'core-entry.d.mts'),
  )
  const browserIndexDts = await readFile(
    path.join(browserDistPath, 'index.d.mts'),
    'utf8',
  )
  await writeFile(
    path.join(browserDistPath, 'index.d.mts'),
    browserIndexDts.replaceAll("'./index.mts'", "'./core-entry.mts'"),
  )
  await copyDeclarations(nodeDistPath, 'node.d.mts')
  await Promise.all([
    chmod(path.join(distPath, 'cli.js'), 0o755),
    chmod(path.join(nodeDistPath, 'cli.js'), 0o755),
    chmod(path.join(distPath, 'metal-serve.mjs'), 0o755),
  ])
}

const SCRIPT_META = {
  describe: 'Build the runtime bundles and their declaration dependencies.',
  help: 'Usage: pnpm run build [--dry-run] [--json]',
  json: 'result',
  mutates: true,
} as const

if (isMainModule(import.meta.url)) {
  runMain(() => {
    if (
      handleDryRunFlag(SCRIPT_META, {
        outputs: ['dist/', 'packages/browser/dist/', 'packages/node/dist/'],
      })
    ) {
      return 0
    }
    return main()
  }, SCRIPT_META)
}
