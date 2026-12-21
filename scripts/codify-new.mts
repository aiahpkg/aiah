import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

const CHECK_ID_RE = /^[a-z][a-z0-9-]{1,48}[a-z0-9]$/

export interface ScaffoldCodifyOptions {
  readonly id: string
  readonly summary?: string | undefined
  readonly root?: string | undefined
  readonly dryRun?: boolean | undefined
}

export interface ScaffoldCodifyResult {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly id: string
  readonly functionName: string
  readonly modulePath: string
  readonly touchedFiles: readonly string[]
}

export function checkIdToFunctionName(id: string): string {
  const pascal = id
    .split('-')
    .filter(Boolean)
    .map(part => part[0]!.toUpperCase() + part.slice(1))
    .join('')
  return `check${pascal}`
}

export function validateCodifyCheckId(id: string): void {
  if (!CHECK_ID_RE.test(id) || id.includes('--')) {
    throw new Error(
      `Invalid codify check id "${id}". Use lowercase kebab-case (e.g. "manifest-fields").`,
    )
  }
}

function escapeSingleQuoted(value: string): string {
  return value.replaceAll('\\', '\\\\').replaceAll("'", "\\'")
}

function hasExistingCodifyId(source: string, id: string): boolean {
  const escaped = id.replaceAll(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const unionStart = source.indexOf('export type CodifyCheckId')
  const unionEnd = source.indexOf('\nexport interface CodifyCheckResult')
  if (unionStart >= 0 && unionEnd > unionStart) {
    return new RegExp(`'${escaped}'`).test(source.slice(unionStart, unionEnd))
  }
  const allStart = source.indexOf(
    'export const ALL_CODIFY_IDS: readonly CodifyCheckId[] = [',
  )
  const allEnd = allStart >= 0 ? source.indexOf('\n]', allStart) : -1
  if (allStart >= 0 && allEnd > allStart) {
    return new RegExp(`'${escaped}'`).test(source.slice(allStart, allEnd))
  }
  return false
}

export function renderCodifyRuleModule(
  id: string,
  fnName: string,
  summary: string,
): string {
  const escapedSummary = escapeSingleQuoted(summary)
  return [
    "import { REPO_ROOT } from '../../paths/root.mts'",
    "import type { CodifyCheckResult } from './types.mts'",
    '',
    `export function ${fnName}(root = REPO_ROOT): CodifyCheckResult {`,
    '  const errors: string[] = []',
    '  // TODO: implement invariant validation against `root`.',
    '  void root',
    '  return {',
    `    id: '${id}',`,
    '    ok: errors.length === 0,',
    '    summary:',
    '      errors.length === 0',
    `        ? '${escapedSummary}'`,
    `        : \`\${errors.length} ${id} violation(s).\`,`,
    '    errors,',
    '  }',
    '}',
    '',
  ].join('\n')
}

export function patchCodifyTypesSource(source: string, id: string): string {
  if (hasExistingCodifyId(source, id)) {
    throw new Error(`Codify check "${id}" already exists in codify/types.mts.`)
  }
  const unionAnchor = '\nexport interface CodifyCheckResult'
  const unionIdx = source.indexOf(unionAnchor)
  if (unionIdx < 0) {
    throw new Error(
      'Unable to locate CodifyCheckId union anchor in scripts/check/codify/types.mts.',
    )
  }
  return `${source.slice(0, unionIdx).trimEnd()}\n  | '${id}'\n${source.slice(unionIdx)}`
}

export function patchCodifySource(
  source: string,
  id: string,
  fnName: string,
  summary: string,
  modular = true,
): string {
  if (hasExistingCodifyId(source, id)) {
    throw new Error(`Codify check "${id}" already exists in codify.mts.`)
  }

  let updated = source
  const hasInlineUnion = updated.includes('export type CodifyCheckId')
  if (hasInlineUnion) {
    updated = patchCodifyTypesSource(updated, id)
  }

  const allIdsAnchor =
    'export const ALL_CODIFY_IDS: readonly CodifyCheckId[] = ['
  const allIdsIdx = updated.indexOf(allIdsAnchor)
  if (allIdsIdx < 0) {
    throw new Error(
      'Unable to locate ALL_CODIFY_IDS in scripts/check/codify.mts.',
    )
  }

  if (modular && !hasInlineUnion) {
    const typesImportAnchor = 'import type {\n  CodifyCheckId,'
    const typesImportIdx = updated.indexOf(typesImportAnchor)
    if (typesImportIdx >= 0) {
      updated =
        updated.slice(0, typesImportIdx) +
        `import { ${fnName} } from './codify/${id}.mts'\n` +
        updated.slice(typesImportIdx)
    }
    const exportBlockStart = updated.indexOf('\nexport {\n')
    const exportBlockEnd =
      exportBlockStart >= 0 ? updated.indexOf('\n}\n', exportBlockStart) : -1
    if (exportBlockStart >= 0 && exportBlockEnd > exportBlockStart) {
      updated =
        updated.slice(0, exportBlockEnd) +
        `\n  ${fnName},` +
        updated.slice(exportBlockEnd)
    }
  } else {
    const escapedSummary = escapeSingleQuoted(summary)
    const stubFn = [
      `export function ${fnName}(root = REPO_ROOT): CodifyCheckResult {`,
      '  const errors: string[] = []',
      '  // TODO: implement invariant validation against `root`.',
      '  void root',
      '  return {',
      `    id: '${id}',`,
      '    ok: errors.length === 0,',
      '    summary:',
      '      errors.length === 0',
      `        ? '${escapedSummary}'`,
      `        : \`\${errors.length} ${id} violation(s).\`,`,
      '    errors,',
      '  }',
      '}',
      '',
    ].join('\n')
    const nextAllIdsIdx = updated.indexOf(allIdsAnchor)
    updated =
      updated.slice(0, nextAllIdsIdx) +
      `${stubFn}\n` +
      updated.slice(nextAllIdsIdx)
  }

  const allIdsStart = updated.indexOf(allIdsAnchor)
  const allIdsEnd = updated.indexOf('\n]', allIdsStart)
  if (allIdsEnd < 0) {
    throw new Error('Unable to locate closing bracket of ALL_CODIFY_IDS.')
  }
  updated =
    updated.slice(0, allIdsEnd) + `\n  '${id}',` + updated.slice(allIdsEnd)

  const runnersAnchor = 'const CODIFY_RUNNERS: Record<'
  const runnersStart = updated.indexOf(runnersAnchor)
  const runnersEnd = updated.indexOf('\n}', runnersStart)
  if (runnersStart < 0 || runnersEnd < 0) {
    throw new Error('Unable to locate CODIFY_RUNNERS map.')
  }
  updated =
    updated.slice(0, runnersEnd) +
    `\n  '${id}': root => ${fnName}(root),` +
    updated.slice(runnersEnd)

  const helpEndAnchor = "  ].join('\\n'),"
  const helpEndIdx = updated.indexOf(helpEndAnchor)
  if (helpEndIdx >= 0) {
    const padded = id.padEnd(20)
    updated =
      updated.slice(0, helpEndIdx) +
      `    '  ${padded} ${escapeSingleQuoted(summary)}',\n` +
      updated.slice(helpEndIdx)
  }

  return updated
}

export function patchCodifyTestSource(
  testSource: string,
  id: string,
  fnName: string,
): string {
  const importAnchor = "} from '../../../scripts/check/codify.mts'"
  let updated = testSource
  const importIdx = updated.indexOf(importAnchor)
  if (importIdx >= 0 && !updated.includes(fnName)) {
    updated =
      updated.slice(0, importIdx) + `  ${fnName},\n` + updated.slice(importIdx)
  }

  updated = updated.replace(
    /expect\(ALL_CODIFY_IDS\)\.toHaveLength\((\d+)\)/,
    (_m, countStr: string) =>
      `expect(ALL_CODIFY_IDS).toHaveLength(${Number.parseInt(countStr, 10) + 1})`,
  )

  const testStub = [
    '',
    `describe('check:codify — ${id}', () => {`,
    `  it('passes on a valid fixture', () => {`,
    `    const result = ${fnName}()`,
    `    expect(result.id).toBe('${id}')`,
    `    expect(result.ok).toBe(true)`,
    '  })',
    '})',
    '',
  ].join('\n')

  return `${updated.trimEnd()}\n${testStub}`
}

export function scaffoldCodifyCheck(
  options: ScaffoldCodifyOptions,
): ScaffoldCodifyResult {
  validateCodifyCheckId(options.id)
  const root = options.root ?? REPO_ROOT
  const fnName = checkIdToFunctionName(options.id)
  const summary =
    options.summary ?? `Verify ${options.id} repository invariant.`
  const codifyPath = path.join(root, 'scripts/check/codify.mts')
  const typesPath = path.join(root, 'scripts/check/codify/types.mts')
  const moduleRel = `scripts/check/codify/${options.id}.mts`
  const modulePath = path.join(root, moduleRel)
  const testPath = path.join(root, 'test/unit/scripts/codify.test.mts')

  if (!existsSync(codifyPath)) {
    throw new Error(`Missing ${codifyPath}`)
  }

  const codifyRaw = readFileSync(codifyPath, 'utf8')
  const isModular = !codifyRaw.includes('export type CodifyCheckId')
  const touchedFiles: string[] = []

  let nextTypes: string | undefined
  if (isModular && existsSync(typesPath)) {
    nextTypes = patchCodifyTypesSource(
      readFileSync(typesPath, 'utf8'),
      options.id,
    )
    touchedFiles.push('scripts/check/codify/types.mts')
  }

  const nextModule = isModular
    ? renderCodifyRuleModule(options.id, fnName, summary)
    : undefined
  if (nextModule !== undefined) {
    touchedFiles.push(moduleRel)
  }

  const nextCodify = patchCodifySource(
    codifyRaw,
    options.id,
    fnName,
    summary,
    isModular,
  )
  touchedFiles.push('scripts/check/codify.mts')

  let nextTest: string | undefined
  if (existsSync(testPath)) {
    nextTest = patchCodifyTestSource(
      readFileSync(testPath, 'utf8'),
      options.id,
      fnName,
    )
    touchedFiles.push('test/unit/scripts/codify.test.mts')
  }

  if (!options.dryRun) {
    if (nextTypes !== undefined) {
      writeFileSync(typesPath, nextTypes, 'utf8')
    }
    if (nextModule !== undefined) {
      mkdirSync(path.dirname(modulePath), { recursive: true })
      writeFileSync(modulePath, nextModule, 'utf8')
    }
    writeFileSync(codifyPath, nextCodify, 'utf8')
    if (nextTest !== undefined) {
      writeFileSync(testPath, nextTest, 'utf8')
    }
  }

  return {
    ok: true,
    dryRun: Boolean(options.dryRun),
    id: options.id,
    functionName: fnName,
    modulePath: isModular ? moduleRel : 'scripts/check/codify.mts',
    touchedFiles,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Scaffold a new check:codify guardrail rule module under scripts/check/codify/ and matching unit test stub in one command.',
  help: [
    'Usage: pnpm run codify:new -- --id <check-id> [--summary "<desc>"] [--dry-run] [--json]',
    '',
    'Options:',
    '  --id <check-id>    Kebab-case identifier for the new codify check',
    '  --summary <text>   One-line pass summary for the check',
    '  --dry-run          Validate and print planned edits without modifying files',
    '  --json             Emit machine-readable JSON result',
  ].join('\n'),
  category: 'check',
  tags: ['codify', 'scaffold', 'new', 'generator', 'guardrails'],
  examples: [
    'pnpm run codify:new -- --id manifest-fields --dry-run',
    'pnpm run codify:new -- --id license-headers --summary "All source files have license headers."',
  ],
  npmScript: 'codify:new',
  json: 'native',
  mutates: true,
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      id: { type: 'string' },
      summary: { type: 'string' },
      root: { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })
  const id = values.id ?? (values['dry-run'] ? 'sample-check' : undefined)
  if (!id) {
    throw new Error('Missing required flag --id <check-id>.')
  }
  const result = scaffoldCodifyCheck({
    id,
    summary: values.summary,
    root: values.root,
    dryRun: values['dry-run'],
  })
  if (values.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return 0
  }
  process.stdout.write(
    `${result.dryRun ? '[dry-run] Would scaffold' : 'Scaffolded'} codify check "${result.id}" (${result.functionName}) in: ${result.touchedFiles.join(', ')}\n`,
  )
  return 0
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
