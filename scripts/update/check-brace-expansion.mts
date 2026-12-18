import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import {
  existsSync,
  globSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import path, { join } from 'node:path'
import process from 'node:process'

import { parse as parseYaml } from 'yaml'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export interface PatchContractItem {
  readonly key: string
  readonly patchPath: string
  readonly ok: boolean
  readonly detail: string
}

export interface PatchContractsReport {
  readonly ok: boolean
  readonly mode: 'installed' | 'candidate'
  readonly checked: number
  readonly contracts: readonly PatchContractItem[]
  readonly errors: readonly string[]
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Verify installed patchedDependencies compatibility contracts (or test an unpatched brace-expansion candidate version).',
  help: [
    'Usage: pnpm run check:patches [--json] [<brace-expansion-version>]',
    '',
    'Modes:',
    '  (default)   Audit pnpm-workspace.yaml patchedDependencies, patches/aiah/*.patch files, and live ESM/CJS compatibility shims.',
    '  <version>   Install an unpatched brace-expansion candidate in a temp directory and verify ESM + CJS default export contracts.',
  ].join('\n'),
  category: 'check',
  tags: [
    'update',
    'patches',
    'brace-expansion',
    'dependencies',
    'compat',
    'check',
  ],
  examples: [
    'pnpm run check:patches',
    'pnpm run check:patches --json',
    'pnpm run check:patches -- 5.0.13',
  ],
  npmScript: 'check:patches',
  json: 'native',
  mutates: false,
}

export function checkBraceExpansionContract(version: string): void {
  if (!version || !/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(version)) {
    throw new Error(
      'Pass the exact unpatched brace-expansion candidate version',
    )
  }
  const cwd = mkdtempSync(join(tmpdir(), 'brace-contract-'))
  try {
    writeFileSync(
      join(cwd, 'package.json'),
      JSON.stringify({
        private: true,
        dependencies: { 'brace-expansion': version },
      }),
    )
    execFileSync(
      'pnpm',
      ['install', '--ignore-scripts', '--no-frozen-lockfile'],
      { cwd, stdio: 'inherit' },
    )
    execFileSync(
      process.execPath,
      [
        '--input-type=module',
        '-e',
        `
        import assert from 'node:assert/strict'
        import { createRequire } from 'node:module'
        const modules = {
          ESM: await import('brace-expansion'),
          CommonJS: createRequire(import.meta.url)('brace-expansion'),
        }
        for (const [format, api] of Object.entries(modules)) {
          try {
            assert.equal(typeof api.default, 'function', 'default alias missing')
            assert.equal(api.default, api.expand)
            assert.deepEqual(api.default('{a,b}'), ['a', 'b'])
            console.log(format, 'passed')
          } catch (error) {
            console.error(format, error.message)
            process.exitCode = 1
          }
        }
 `,
      ],
      { cwd, stdio: 'inherit' },
    )
    console.log('Unpatched candidate satisfies both module contracts.')
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
}

function tryRequireInstalledModule(
  req: NodeJS.Require,
  pkgName: string,
): unknown {
  try {
    return req(pkgName)
  } catch (error) {
    const code = (error as NodeJS.ErrnoException | undefined)?.code
    if (code === 'MODULE_NOT_FOUND' || code === 'ERR_MODULE_NOT_FOUND') {
      return undefined
    }
    throw error
  }
}

export function extractPatchedPackageName(key: string): string {
  const atIdx = key.startsWith('@') ? key.indexOf('@', 1) : key.indexOf('@')
  return atIdx > 0 ? key.slice(0, atIdx) : key
}

async function verifyRuntimeShim(
  pkgName: string,
  root: string,
): Promise<string | undefined> {
  const req = createRequire(path.join(root, 'package.json'))
  if (pkgName === 'brace-expansion') {
    const cjs = tryRequireInstalledModule(req, 'brace-expansion') as
      | { default?: unknown; expand?: unknown }
      | undefined
    if (cjs === undefined) {
      return undefined
    }
    assert.equal(typeof cjs.default, 'function', 'CJS default export missing')
    assert.equal(cjs.default, cjs.expand, 'CJS default !== expand')
    return 'CJS default/expand contract verified.'
  }
  if (pkgName === 'minimatch') {
    const cjs = tryRequireInstalledModule(req, 'minimatch') as
      | { default?: unknown; minimatch?: unknown }
      | undefined
    if (cjs === undefined) {
      return undefined
    }
    assert.equal(typeof cjs.default, 'function', 'CJS default export missing')
    return 'CJS default export contract verified.'
  }
  return undefined
}

async function verifySinglePatchContract(
  root: string,
  key: string,
  relPatch: string,
  errors: string[],
): Promise<PatchContractItem> {
  const normalizedPatch = relPatch.replaceAll('\\', '/')
  const fullPatch = path.join(root, normalizedPatch)
  if (!existsSync(fullPatch)) {
    const msg = `Missing patch file ${normalizedPatch} for ${key}.`
    errors.push(msg)
    return { key, patchPath: normalizedPatch, ok: false, detail: msg }
  }
  const content = readFileSync(fullPatch, 'utf8')
  const hasDiffHeader =
    content.includes('diff --git ') || content.includes('--- ')
  if (!hasDiffHeader || content.trim().length === 0) {
    const msg = `Patch file ${normalizedPatch} is empty or lacks unified diff headers.`
    errors.push(msg)
    return { key, patchPath: normalizedPatch, ok: false, detail: msg }
  }
  const pkgName = extractPatchedPackageName(key)
  let detail = `Patch file ${normalizedPatch} valid (${content.split('\n').length} lines).`
  try {
    const runtimeMsg = await verifyRuntimeShim(pkgName, root)
    if (runtimeMsg) {
      detail = `${detail} ${runtimeMsg}`
    }
  } catch (error) {
    const msg = `${key} runtime contract failed: ${error instanceof Error ? error.message : String(error)}`
    errors.push(msg)
    return { key, patchPath: normalizedPatch, ok: false, detail: msg }
  }
  return { key, patchPath: normalizedPatch, ok: true, detail }
}

export async function verifyInstalledPatchContracts(
  root = REPO_ROOT,
): Promise<PatchContractsReport> {
  const wsPath = path.join(root, 'pnpm-workspace.yaml')
  const errors: string[] = []
  const contracts: PatchContractItem[] = []
  if (!existsSync(wsPath)) {
    return {
      ok: false,
      mode: 'installed',
      checked: 0,
      contracts,
      errors: ['Missing pnpm-workspace.yaml.'],
    }
  }

  const parsed = parseYaml(readFileSync(wsPath, 'utf8')) as {
    patchedDependencies?: Record<string, string>
  } | null
  const patched = parsed?.patchedDependencies ?? {}
  const referencedFiles = new Set<string>()

  for (const [key, relPatch] of Object.entries(patched).toSorted(([a], [b]) =>
    a.localeCompare(b),
  )) {
    referencedFiles.add(relPatch.replaceAll('\\', '/'))
    contracts.push(await verifySinglePatchContract(root, key, relPatch, errors))
  }

  const diskPatches = globSync('patches/aiah/*.patch', { cwd: root })
    .map(p => p.replaceAll('\\', '/'))
    .toSorted()
  for (const diskPatch of diskPatches) {
    if (!referencedFiles.has(diskPatch)) {
      errors.push(
        `Orphaned patch file ${diskPatch} is not referenced in pnpm-workspace.yaml patchedDependencies.`,
      )
    }
  }

  return {
    ok: errors.length === 0,
    mode: 'installed',
    checked: contracts.length,
    contracts,
    errors,
  }
}

async function main(): Promise<number> {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const json = args.includes('--json')
  const positionals = args.filter(arg => !arg.startsWith('-'))
  if (positionals.length > 0) {
    const version = positionals[0]!
    checkBraceExpansionContract(version)
    if (json) {
      process.stdout.write(
        `${JSON.stringify({ ok: true, mode: 'candidate', version }, null, 2)}\n`,
      )
    }
    return 0
  }

  const report = await verifyInstalledPatchContracts(REPO_ROOT)
  if (json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }
  process.stdout.write(
    `check:patches ${report.ok ? 'passed' : 'failed'} (${report.checked} patched dependency contract(s))\n`,
  )
  for (const item of report.contracts) {
    process.stdout.write(
      `  ${item.ok ? '✓' : '✗'} ${item.key}: ${item.detail}\n`,
    )
  }
  for (const err of report.errors) {
    process.stderr.write(`  - ${err}\n`)
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
