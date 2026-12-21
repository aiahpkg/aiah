import { spawnSync } from 'node:child_process'
import { existsSync, globSync, readFileSync, rmSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'
import { stripJsComments } from './utils.mts'

export const SCHEMAS_DIR = 'schemas'
export const GENERATED_SCHEMAS_DIR = 'src/schemas/generated'

const DYNAMIC_CODEGEN_PATTERNS: ReadonlyArray<readonly [RegExp, string]> = [
  [/\beval\s*(?:\?\.)?\s*\(/, 'direct eval()'],
  [/,\s*eval\s*\)/, 'indirect eval()'],
  [
    /\b(?:new\s+)?(?:Async|Generator|AsyncGenerator)?Function\s*(?:\?\.)?\s*\(/,
    'Function() constructor',
  ],
  [
    /\bconstructor\s*\.\s*constructor\s*\(|\[['"]constructor['"]\]/,
    'constructor.constructor dynamic codegen',
  ],
  [/\b(?:setTimeout|setInterval)\s*\(\s*['"`]/, 'string-arg timer eval'],
  [
    /(?:\bfrom\s+|\brequire\s*\(\s*)['"](?:node:)?vm['"]/,
    'node:vm dynamic realm import',
  ],
]

export interface SchemaVerifyOptions {
  readonly root?: string | undefined
  readonly generate?: number | undefined
  readonly seed?: number | undefined
  readonly runAtaVerify?: boolean | undefined
}

export interface SchemaVerifyReport {
  readonly ok: boolean
  readonly schemaCount: number
  readonly generatedCount: number
  readonly ataVerified: boolean
  readonly errors: readonly string[]
}

export function resolveAtaBin(): string {
  return fileURLToPath(
    new URL('./bin/ata.js', import.meta.resolve('ata-validator/package.json')),
  )
}

export function findDynamicCodegenViolations(
  relPath: string,
  source: string,
): string[] {
  const cleaned = stripJsComments(source)
  const errors: string[] = []
  for (const [pattern, label] of DYNAMIC_CODEGEN_PATTERNS) {
    if (pattern.test(cleaned)) {
      errors.push(
        `${relPath} contains disallowed dynamic codegen (${label}); generated validators must be pure static AOT JS.`,
      )
    }
  }
  return errors
}

function collectParityErrors(
  schemaStems: readonly string[],
  generatedFiles: readonly string[],
): string[] {
  const errors: string[] = []
  const schemaSet = new Set(schemaStems)
  const generatedSet = new Set(generatedFiles)

  for (const stem of schemaStems) {
    const mjsRel = `${GENERATED_SCHEMAS_DIR}/${stem}.compiled.mjs`
    const dtsRel = `${GENERATED_SCHEMAS_DIR}/${stem}.compiled.d.mts`
    if (!generatedSet.has(mjsRel)) {
      errors.push(
        `Missing compiled validator for schemas/${stem}.json: expected ${mjsRel} (run \`pnpm run check:codify -- --fix\`).`,
      )
    }
    if (!generatedSet.has(dtsRel)) {
      errors.push(
        `Missing compiled type declaration for schemas/${stem}.json: expected ${dtsRel} (run \`pnpm run check:codify -- --fix\`).`,
      )
    }
  }

  for (const genRel of generatedFiles) {
    const base = path.posix.basename(genRel)
    const match = /^(.+)\.compiled\.(?:mjs|d\.mts)$/.exec(base)
    if (!match?.[1] || !schemaSet.has(match[1])) {
      errors.push(
        `Orphaned generated validator file ${genRel} has no matching schemas/${match?.[1] ?? base}.json source.`,
      )
    }
  }
  return errors
}

interface AtaVerifySchemaItem {
  readonly schema?: string
  readonly module?: string
  readonly stale?: boolean
  readonly missing?: boolean
  readonly disagreements?: unknown[]
  readonly error?: string | null
}

function collectAtaItemErrors(
  items: readonly AtaVerifySchemaItem[],
  errors: string[],
): void {
  for (const item of items) {
    const label = item.module ?? item.schema ?? '<unknown>'
    if (item.missing) {
      errors.push(`ata verify: missing compiled module for ${label}.`)
    }
    if (item.stale) {
      errors.push(
        `ata verify: ${label} is stale relative to its source schema (rebuild with \`pnpm run check:codify -- --fix\`).`,
      )
    }
    if (Array.isArray(item.disagreements) && item.disagreements.length > 0) {
      errors.push(
        `ata verify: ${label} disagreed with runtime validator on ${item.disagreements.length} document(s).`,
      )
    }
    if (item.error) {
      errors.push(`ata verify: ${label} error: ${item.error}`)
    }
  }
}

function runAtaVerifyCheck(
  root: string,
  generate: number,
  seed: number,
  expectedSchemaCount: number,
  errors: string[],
): boolean {
  const ataBin = resolveAtaBin()
  const res = spawnSync(
    process.execPath,
    [
      ataBin,
      'verify',
      `${SCHEMAS_DIR}/*.json`,
      '--out-dir',
      GENERATED_SCHEMAS_DIR,
      '--generate',
      String(generate),
      '--seed',
      String(seed),
      '--json',
    ],
    {
      cwd: root,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 30_000,
    },
  )
  const raw = (res.stdout || '').trim()
  if (!raw) {
    errors.push(
      `ata verify produced no JSON output (exit ${res.status ?? 'null'}): ${(res.stderr || '').trim().slice(0, 200)}`,
    )
    return false
  }
  let parsed: { ok?: unknown; schemas?: AtaVerifySchemaItem[] }
  try {
    parsed = JSON.parse(raw) as {
      ok?: unknown
      schemas?: AtaVerifySchemaItem[]
    }
  } catch {
    errors.push(`ata verify emitted invalid JSON: ${raw.slice(0, 200)}`)
    return false
  }
  const verifiedSchemas = Array.isArray(parsed.schemas) ? parsed.schemas : []
  collectAtaItemErrors(verifiedSchemas, errors)
  if (verifiedSchemas.length !== expectedSchemaCount) {
    errors.push(
      `ata verify reported ${verifiedSchemas.length} schema(s) but expected ${expectedSchemaCount}.`,
    )
  }
  if (parsed.ok !== true && errors.length === 0) {
    errors.push(
      `ata verify failed (exit ${res.status ?? 'null'}): ${(res.stderr || '').trim().slice(0, 200)}`,
    )
  }
  return true
}

export function verifySchemasParityAndSafety(
  options: SchemaVerifyOptions = {},
): SchemaVerifyReport {
  const root = options.root ?? REPO_ROOT
  const generate = options.generate ?? 5
  const seed = options.seed ?? 1
  const shouldRunAta = options.runAtaVerify ?? true

  const schemaFiles = globSync(`${SCHEMAS_DIR}/*.json`, { cwd: root })
    .map(f => f.replaceAll('\\', '/'))
    .toSorted()
  const generatedFiles = globSync(`${GENERATED_SCHEMAS_DIR}/*`, { cwd: root })
    .map(f => f.replaceAll('\\', '/'))
    .toSorted()

  if (schemaFiles.length === 0 && generatedFiles.length === 0) {
    return {
      ok: true,
      schemaCount: 0,
      generatedCount: 0,
      ataVerified: false,
      errors: [],
    }
  }

  const schemaStems = schemaFiles.map(f => path.posix.basename(f, '.json'))
  const errors: string[] = collectParityErrors(schemaStems, generatedFiles)

  for (const genRel of generatedFiles) {
    if (!genRel.endsWith('.compiled.mjs')) {
      continue
    }
    const source = readFileSync(path.resolve(root, genRel), 'utf8')
    errors.push(...findDynamicCodegenViolations(genRel, source))
  }

  let ataVerified = false
  if (shouldRunAta && schemaFiles.length > 0 && errors.length === 0) {
    ataVerified = runAtaVerifyCheck(
      root,
      generate,
      seed,
      schemaFiles.length,
      errors,
    )
  }

  return {
    ok: errors.length === 0,
    schemaCount: schemaFiles.length,
    generatedCount: generatedFiles.length,
    ataVerified,
    errors,
  }
}

export function rebuildGeneratedSchemas(
  root = REPO_ROOT,
  dryRun = false,
): { changedFiles: string[]; removedOrphans: string[] } {
  const schemaFiles = globSync(`${SCHEMAS_DIR}/*.json`, { cwd: root })
    .map(f => f.replaceAll('\\', '/'))
    .toSorted()
  const schemaStems = new Set(
    schemaFiles.map(f => path.posix.basename(f, '.json')),
  )
  const generatedFiles = globSync(`${GENERATED_SCHEMAS_DIR}/*`, { cwd: root })
    .map(f => f.replaceAll('\\', '/'))
    .toSorted()
  const orphans = generatedFiles.filter(genRel => {
    const match = /^(.+)\.compiled\.(?:mjs|d\.mts)$/.exec(
      path.posix.basename(genRel),
    )
    return !match?.[1] || !schemaStems.has(match[1])
  })

  if (!dryRun) {
    for (const orphan of orphans) {
      rmSync(path.resolve(root, orphan), { force: true })
    }
    if (schemaFiles.length > 0) {
      const ataBin = resolveAtaBin()
      const res = spawnSync(
        process.execPath,
        [
          ataBin,
          'build',
          `${SCHEMAS_DIR}/*.json`,
          '--out-dir',
          GENERATED_SCHEMAS_DIR,
          '--no-source',
          '--errors',
          'inline',
          '--strict',
          '--strict-schema',
          '--pattern-fallback',
          'reject',
        ],
        { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] },
      )
      if (res.status !== 0) {
        throw new Error(
          `ata build failed (exit ${res.status ?? 'null'}): ${(res.stderr || res.stdout || '').trim()}`,
        )
      }
    }
  }

  const changedFiles = [
    ...orphans,
    ...(schemaFiles.length > 0
      ? [`${GENERATED_SCHEMAS_DIR}/*.compiled.{mjs,d.mts}`]
      : []),
  ]
  return { changedFiles, removedOrphans: orphans }
}

export function checkSchemasSync(root = REPO_ROOT): CodifyCheckResult {
  const report = verifySchemasParityAndSafety({
    root,
    generate: 5,
    seed: 1,
    runAtaVerify: existsSync(path.resolve(root, SCHEMAS_DIR)),
  })
  return {
    id: 'schemas-sync',
    ok: report.ok,
    summary: report.ok
      ? `${report.schemaCount} schema(s) verified 1:1 with compiled AOT validators (ata verify + zero dynamic codegen).`
      : `${report.errors.length} schema sync violation(s).`,
    errors: report.errors,
  }
}
