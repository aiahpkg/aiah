/**
 * @file Check the packed runtime and declarations in an isolated consumer.
 */

import {
  access,
  copyFile,
  mkdir,
  mkdtemp,
  readdir,
  readFile,
  realpath,
  symlink,
  writeFile,
} from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'
import process from 'node:process'
import { parseArgs } from 'node:util'
// oxlint-disable-next-line eslint/no-restricted-imports, vowen/no-dynamic-codegen -- browser-global smoke test in Node
import { runInNewContext } from 'node:vm'

import { safeDelete } from '../_shared/fs-safe.mts'
import { spawn } from '../../src/_vowen/process/spawn.mts'
import { rolldown } from 'rolldown'

import { REPO_ROOT } from '../paths/root.mts'
import { isMainModule, runMain } from '../_shared/cli.mts'

export interface PackageCheckResult {
  browser: boolean
  runtime: boolean
  source: boolean
  types: boolean
}

export async function checkPackedSourceExports(
  consumerRoot: string,
): Promise<void> {
  const packageRoot = path.join(consumerRoot, 'node_modules', '@aiah/core')
  const manifest = JSON.parse(
    await readFile(path.join(packageRoot, 'package.json'), 'utf8'),
  ) as { exports?: Record<string, unknown> | undefined }
  for (const [name, target] of Object.entries(manifest.exports ?? {})) {
    if (target === null || typeof target !== 'object') {
      continue
    }
    const source = (target as { source?: unknown | undefined }).source
    if (typeof source !== 'string') {
      continue
    }
    const sourcePath = path.resolve(packageRoot, source)
    if (!sourcePath.startsWith(`${packageRoot}${path.sep}`)) {
      throw new Error(`Packed source export ${name} escapes the package root.`)
    }
    try {
      await access(sourcePath)
    } catch {
      throw new Error(`Packed source export ${name} is missing: ${source}.`)
    }
  }
}

async function packIntoConsumer(
  packageDir: string,
  packageName: string,
  temporaryRoot: string,
): Promise<string> {
  const packDir = await mkdtemp(path.join(temporaryRoot, 'pack-'))
  await spawn(
    'npm',
    ['pack', '--force', '--ignore-scripts', '--pack-destination', packDir],
    { cwd: packageDir },
  )
  const archives = (await readdir(packDir)).filter(name =>
    name.endsWith('.tgz'),
  )
  if (archives.length !== 1) {
    throw new Error(
      `Package check expected one tarball for ${packageName}. Run pnpm run build and retry pnpm run check:package.`,
    )
  }
  const packageRoot = path.join(temporaryRoot, 'node_modules', packageName)
  await mkdir(packageRoot, { recursive: true })
  await spawn('tar', [
    '-xzf',
    path.join(packDir, archives[0]!),
    '-C',
    packageRoot,
    '--strip-components=1',
  ])
  return packageRoot
}

export async function preparePackageConsumer(
  temporaryRoot: string,
): Promise<string> {
  const packageRoot = await packIntoConsumer(
    REPO_ROOT,
    '@aiah/core',
    temporaryRoot,
  )
  const browserRoot = await packIntoConsumer(
    path.join(REPO_ROOT, 'packages', 'browser'),
    '@aiah/browser',
    temporaryRoot,
  )
  const nodeRoot = await packIntoConsumer(
    path.join(REPO_ROOT, 'packages', 'node'),
    '@aiah/node',
    temporaryRoot,
  )
  for (const [pkgName, pkgDir] of [
    ['@aiah/core', packageRoot],
    ['@aiah/browser', browserRoot],
    ['@aiah/node', nodeRoot],
  ] as const) {
    const pkgManifest = JSON.parse(
      await readFile(path.join(pkgDir, 'package.json'), 'utf8'),
    ) as {
      dependencies?: Record<string, string> | undefined
      optionalDependencies?: Record<string, string> | undefined
    }
    const runtimeDeps = [
      ...Object.keys(pkgManifest.dependencies ?? {}),
      ...Object.keys(pkgManifest.optionalDependencies ?? {}),
    ]
    if (runtimeDeps.length > 0) {
      throw new Error(
        `Packed ${pkgName} must have zero runtime dependencies (found: ${runtimeDeps.join(', ')}).`,
      )
    }
  }
  const manifest = JSON.parse(
    await readFile(path.join(packageRoot, 'package.json'), 'utf8'),
  ) as {
    dependencies?: Record<string, string> | undefined
  }
  const dependencies = Object.keys(manifest.dependencies ?? {})
  for (const name of [...dependencies, '@types/node']) {
    const destination = path.join(temporaryRoot, 'node_modules', name)
    await mkdir(path.dirname(destination), { recursive: true })
    await symlink(
      await realpath(path.join(REPO_ROOT, 'node_modules', name)),
      destination,
      'dir',
    )
  }
  const fixtures = path.join(
    REPO_ROOT,
    'test',
    'integration',
    'fixture',
    'package',
  )
  const copied = await Promise.allSettled(
    ['browser.mts', 'consumer.mts'].map(name =>
      copyFile(path.join(fixtures, name), path.join(temporaryRoot, name)),
    ),
  )
  for (const result of copied) {
    if (result.status === 'rejected') {
      throw result.reason
    }
  }
  return temporaryRoot
}

export async function checkPackageTypes(
  consumerRoot: string,
  quiet = false,
): Promise<void> {
  const stdio = quiet ? 'pipe' : 'inherit'
  const tscBin = path.join(
    REPO_ROOT,
    'node_modules',
    'typescript',
    'bin',
    'tsc',
  )
  await spawn(
    process.execPath,
    [
      tscBin,
      '--module',
      'nodenext',
      '--moduleResolution',
      'nodenext',
      '--target',
      'esnext',
      '--lib',
      'esnext,dom,dom.iterable',
      '--strict',
      '--skipLibCheck',
      'false',
      '--noEmitOnError',
      '--types',
      'node',
      '--typeRoots',
      path.join(consumerRoot, 'node_modules', '@types'),
      '--outDir',
      path.join(consumerRoot, 'compiled'),
      path.join(consumerRoot, 'consumer.mts'),
      path.join(consumerRoot, 'browser.mts'),
    ],
    { cwd: consumerRoot, stdio },
  )
  // Verify browser-safe declarations (@aiah/browser, @aiah/core, @aiah/core/bench)
  // compile with zero Node ambient types (prevents leaks like NodeJS.Timeout).
  const browserTypesPath = path.join(consumerRoot, 'browser-types.mts')
  await writeFile(
    browserTypesPath,
    [
      "import type * as browser from '@aiah/browser'",
      "import type * as core from '@aiah/core'",
      "import type * as bench from '@aiah/core/bench'",
      'export type BrowserSafeModules = [typeof browser, typeof core, typeof bench]',
      '',
    ].join('\n'),
    'utf8',
  )
  await spawn(
    process.execPath,
    [
      tscBin,
      '--noEmit',
      '--module',
      'nodenext',
      '--moduleResolution',
      'nodenext',
      '--target',
      'esnext',
      '--lib',
      'esnext,dom,dom.iterable',
      '--strict',
      '--skipLibCheck',
      'false',
      '--typeRoots',
      path.join(consumerRoot, '.empty-types'),
      path.join(consumerRoot, 'browser.mts'),
      browserTypesPath,
    ],
    { cwd: consumerRoot, stdio },
  )
}

export async function checkBrowserPackage(consumerRoot: string): Promise<void> {
  const bundle = await rolldown({
    experimental: { attachDebugInfo: 'none' },
    input: path.join(consumerRoot, 'browser.mts'),
    platform: 'browser',
    onwarn(warning) {
      throw new Error(warning.message)
    },
  })
  try {
    const result = await bundle.generate({
      format: 'iife',
      name: 'aiahConsumer',
      codeSplitting: false,
    })
    const entry = result.output.find(
      chunk => chunk.type === 'chunk' && chunk.isEntry,
    )
    if (entry?.type !== 'chunk') {
      throw new Error('Browser consumer build emitted no entry chunk.')
    }
    // oxlint-disable-next-line vowen/no-dynamic-codegen -- browser-global smoke test in Node
    const passed: unknown = await runInNewContext(
      `${entry.code}\naiahConsumer.runBrowserSmoke()`,
      {
        AbortController,
        AbortSignal,
        atob,
        clearTimeout,
        console,
        DOMException,
        performance,
        ReadableStream,
        setTimeout,
        structuredClone,
        TextDecoder,
        TextEncoder,
      },
      { timeout: 5000 },
    )
    if (passed !== true) {
      throw new Error(
        'Packed browser helpers failed the structured prompt. Fix the browser bundle and rerun pnpm run check:package.',
      )
    }
  } finally {
    await bundle.close()
  }
}

export async function checkPackedPackage(
  options: { readonly quiet?: boolean | undefined } = {},
): Promise<PackageCheckResult> {
  const quiet = Boolean(options.quiet)
  await spawn(process.execPath, [path.join(REPO_ROOT, 'scripts/build.mts')], {
    cwd: REPO_ROOT,
    stdio: quiet ? 'pipe' : 'inherit',
  })
  const temporaryRoot = await mkdtemp(path.join(os.tmpdir(), 'aiah-package-'))
  try {
    const consumerRoot = await preparePackageConsumer(temporaryRoot)
    await checkPackedSourceExports(consumerRoot)
    await checkPackageTypes(consumerRoot, quiet)
    await spawn(
      process.execPath,
      [path.join(consumerRoot, 'compiled', 'consumer.mjs')],
      {
        cwd: consumerRoot,
        env: { ...process.env, NODE_OPTIONS: '', NODE_PATH: '' },
      },
    )
    await checkBrowserPackage(consumerRoot)
    return { browser: true, runtime: true, source: true, types: true }
  } finally {
    await safeDelete(temporaryRoot)
  }
}

export const SCRIPT_META = {
  describe:
    'Build and verify the packed package in isolated Node, browser, and TypeScript consumers.',
  help: 'Usage: pnpm run check:package [--json]',
  category: 'check',
  tags: ['check', 'package', 'tarball', 'pack', 'exports', 'types', 'browser'],
  examples: ['pnpm run check:package', 'pnpm run check:package --json'],
  npmScript: 'check:package',
  json: 'native',
  mutates: false,
} as const

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })
  const startedAt = performance.now()
  try {
    const result = await checkPackedPackage({ quiet: values.json })
    const durationMs = Math.round(performance.now() - startedAt)
    if (values.json) {
      process.stdout.write(
        `${JSON.stringify({ ok: true, ...result, durationMs }, null, 2)}\n`,
      )
    } else {
      process.stdout.write(
        `Packed package check passed (source, types, runtime, browser in ${durationMs}ms).\n`,
      )
    }
    return 0
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (values.json) {
      process.stdout.write(
        `${JSON.stringify({ ok: false, error: message }, null, 2)}\n`,
      )
      return 1
    }
    throw error
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
