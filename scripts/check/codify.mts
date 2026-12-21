import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'
import { applyCodifyFixes } from './codify-fix.mts'
import type { CodifyFixAction, CodifyFixReport } from './codify-fix.mts'
import {
  checkBotConfigSync,
  checkHooksIntegrity,
  checkPatchContracts,
  checkScriptMetaCoverage,
  checkShellScriptsAudit,
  checkSiblingIsaParity,
  checkThinWorkflows,
  MAX_WORKFLOW_RUN_STEP_LINES,
  SIBLING_ISA_ALLOWLIST,
  SIBLING_ISA_KERNEL_FILES,
  SIBLING_ISA_KERNEL_PAIRS,
} from './codify-extra.mts'
import { checkActionsShaPins } from './codify/actions-sha-pin.mts'
import {
  API_UNDOCUMENTED_ALLOWLIST_PATH,
  checkApiSync,
  extractExportedSymbols,
} from './codify/api-sync.mts'
import { checkCatalogSync } from './codify/catalog-sync.mts'
import { checkCoverageBadges } from './codify/coverage-badges.mts'
import {
  checkFormatterGuards,
  computeMissingSubmoduleIgnores,
  extractGitmodulePaths,
  patternCoversSubmodule,
  REQUIRED_OXFMT_IGNORES,
  REQUIRED_OXLINT_IGNORES,
} from './codify/formatter-guards.mts'
import { checkLockfileSync } from './codify/lockfile-sync.mts'
import { checkPinCoupling } from './codify/pin-coupling.mts'
import {
  checkPublishOrchestratorInvariants,
  checkReleaseSync,
} from './codify/release-sync.mts'
import {
  checkSchemasSync,
  findDynamicCodegenViolations,
  rebuildGeneratedSchemas,
  verifySchemasParityAndSafety,
} from './codify/schemas-sync.mts'
import {
  checkSnippetsLockSync,
  SNIPPETS_LOCK_PATH,
  syncSnippetsLock,
} from './codify/snippets-lock-sync.mts'
import {
  checkStagedCodifyFiles,
  getDiffBaseFiles,
  getStagedFiles,
  isCodifyGovernedFile,
  isCoreCodifyManifestFile,
} from './codify/staged-files.mts'
import type {
  CodifyCheckId,
  CodifyCheckResult,
  CodifyReport,
  CodifyRunOptions,
} from './codify/types.mts'

export {
  API_UNDOCUMENTED_ALLOWLIST_PATH,
  applyCodifyFixes,
  checkActionsShaPins,
  checkApiSync,
  checkBotConfigSync,
  checkCatalogSync,
  checkCoverageBadges,
  checkFormatterGuards,
  checkHooksIntegrity,
  checkLockfileSync,
  checkPatchContracts,
  checkPinCoupling,
  checkPublishOrchestratorInvariants,
  checkReleaseSync,
  checkSchemasSync,
  checkScriptMetaCoverage,
  checkShellScriptsAudit,
  checkSiblingIsaParity,
  checkSnippetsLockSync,
  checkStagedCodifyFiles,
  checkThinWorkflows,
  computeMissingSubmoduleIgnores,
  extractExportedSymbols,
  extractGitmodulePaths,
  findDynamicCodegenViolations,
  getDiffBaseFiles,
  isCodifyGovernedFile,
  isCoreCodifyManifestFile,
  MAX_WORKFLOW_RUN_STEP_LINES,
  patternCoversSubmodule,
  rebuildGeneratedSchemas,
  REQUIRED_OXFMT_IGNORES,
  REQUIRED_OXLINT_IGNORES,
  SIBLING_ISA_ALLOWLIST,
  SIBLING_ISA_KERNEL_FILES,
  SIBLING_ISA_KERNEL_PAIRS,
  SNIPPETS_LOCK_PATH,
  syncSnippetsLock,
  verifySchemasParityAndSafety,
}
export type {
  CodifyCheckId,
  CodifyCheckResult,
  CodifyFixAction,
  CodifyFixReport,
  CodifyReport,
  CodifyRunOptions,
}

export const ALL_CODIFY_IDS: readonly CodifyCheckId[] = [
  'pin-coupling',
  'release-sync',
  'formatter-guards',
  'lockfile-sync',
  'api-sync',
  'actions-sha-pin',
  'coverage-badges',
  'catalog-sync',
  'script-meta-coverage',
  'bot-config-sync',
  'thin-workflows',
  'hooks-integrity',
  'sibling-isa-parity',
  'shell-scripts-audit',
  'patch-contracts',
  'schemas-sync',
  'snippets-lock-sync',
]

const CODIFY_RUNNERS: Record<
  CodifyCheckId,
  (root: string, changedFiles?: readonly string[]) => CodifyCheckResult
> = {
  'pin-coupling': root => checkPinCoupling(root),
  'release-sync': root => checkReleaseSync(root),
  'formatter-guards': root => checkFormatterGuards(root),
  'lockfile-sync': root => checkLockfileSync(root),
  'api-sync': (root, changedFiles) => checkApiSync(root, changedFiles),
  'actions-sha-pin': root => checkActionsShaPins(root),
  'coverage-badges': root => checkCoverageBadges(root),
  'catalog-sync': root => checkCatalogSync(root),
  'script-meta-coverage': root => checkScriptMetaCoverage(root),
  'bot-config-sync': root => checkBotConfigSync(root),
  'thin-workflows': root => checkThinWorkflows(root),
  'hooks-integrity': root => checkHooksIntegrity(root),
  'sibling-isa-parity': root => checkSiblingIsaParity(root),
  'shell-scripts-audit': root => checkShellScriptsAudit(root),
  'patch-contracts': root => checkPatchContracts(root),
  'schemas-sync': root => checkSchemasSync(root),
  'snippets-lock-sync': root => checkSnippetsLockSync(root),
}

export function runCodifyChecks(options: CodifyRunOptions = {}): CodifyReport {
  const startedAt = performance.now()
  const root = options.root ?? REPO_ROOT
  const selectedIds = options.only?.length ? options.only : ALL_CODIFY_IDS
  const checks: CodifyCheckResult[] = []
  if (options.staged) {
    checks.push(checkStagedCodifyFiles(root))
  }
  for (const id of selectedIds) {
    checks.push(CODIFY_RUNNERS[id](root, options.changedFiles))
  }
  return {
    ok: checks.every(c => c.ok),
    durationMs: Math.round(performance.now() - startedAt),
    checks,
  }
}

function parseOnlyIds(raw: string | undefined): CodifyCheckId[] | undefined {
  if (raw === undefined) {
    return undefined
  }
  const ids = raw
    .split(',')
    .map(part => part.trim())
    .filter(Boolean)
  if (ids.length === 0) {
    throw new Error(
      `Flag --only requires at least one codify check id. Valid checks: ${ALL_CODIFY_IDS.join(', ')}`,
    )
  }
  const valid = new Set<string>(ALL_CODIFY_IDS)
  for (const id of ids) {
    if (!valid.has(id)) {
      throw new Error(
        `Unknown codify check "${id}". Valid checks: ${ALL_CODIFY_IDS.join(', ')}`,
      )
    }
  }
  return ids as CodifyCheckId[]
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Enforce all 17 Aiah codify guardrails (weight & runtime pins, release sync, formatter guards, lockfile sync, API sync, Actions SHA pins, coverage badges, catalog, script-meta, bot config, thin workflows/actions, hooks integrity, sibling ISA parity, shell script hygiene, patch contracts, compiled schemas, and Vowen snippets lock).',
  help: [
    'Usage: pnpm run check:codify [--only <id[,id...]>] [--fix [--dry-run]] [--staged] [--diff-base <ref>] [--list|--list-checks] [--json]',
    '',
    'Options:',
    '  --fix                 Auto-remediate deterministic drift (catalog-sync, api-sync, release-sync, formatter-guards, hooks-integrity, coverage-badges, schemas-sync, snippets-lock-sync)',
    '  --dry-run             With --fix, preview planned remediations without modifying files',
    '',
    'Checks:',
    '  pin-coupling          Verify model.pin + mtp.pin + guest.pin + upstream/smolmaxxing runtime.pin/aiah.patch coupling',
    '  release-sync          Verify .config/release.json, .config/publish.json, workspace versions, and publish-npm orchestrator invariants',
    '  formatter-guards      Verify .oxfmtrc.json / .oxlintrc.json protect C/C++/asm/.inc/patches and .gitmodules submodules',
    '  lockfile-sync         Verify package.json, pnpm-workspace.yaml catalog, and pnpm-lock.yaml match',
    '  api-sync              Verify bidirectional src/ <-> docs/api.md sync, Aiah env naming, and staged/PR diff coupling',
    '  actions-sha-pin       Verify all external GitHub Actions are pinned to 40-char commit SHAs',
    '  coverage-badges       Verify Vowen-aligned coverage SVG badges and README raw-GitHub markup',
    '  catalog-sync          Verify package.json scripts, SCRIPT_META, AGENTS.md, and .config/scripts-catalog.md',
    '  script-meta-coverage  Verify all runnable CLI entrypoints under scripts/ use runMain, define static SCRIPT_META + mutates, and have valid relative imports',
    '  bot-config-sync       Validate .config/aiah-bot.json against schema and package.json scripts',
    '  thin-workflows        Enforce <= 3-line inline run step budget across .github/workflows/*.yml and .github/actions/**/action.yml',
    '  hooks-integrity       Verify .git-hooks/{pre-commit,pre-push}, setup:hooks, and local git core.hooksPath',
    '  sibling-isa-parity    Audit AVX2 <-> AVX-512 sibling kernel parity across core.h, gemma4.c, moe.h, moe_model.c, quant.h, quant_avx{2,512}.c, qwen35.c, and qwen35_mtp.c',
    '  shell-scripts-audit   Audit shell scripts for shebangs, strict error policy, LF endings, and bash -n syntax',
    '  patch-contracts       Audit pnpm-workspace.yaml patchedDependencies comments, unified diff integrity, and zero orphaned patches',
    '  schemas-sync          Verify 1:1 schemas/*.json <-> src/schemas/generated/*.compiled.{mjs,d.mts} parity, ata verify, and zero dynamic codegen',
    '  snippets-lock-sync    Verify every SHA-256 hash in .vowen/snippets.lock.json matches its file on disk',
  ].join('\n'),
  category: 'check',
  tags: [
    'codify',
    'code-is-law',
    'code-as-law',
    'law',
    'check',
    'pins',
    'release',
    'formatter',
    'lockfile',
    'api',
    'actions',
    'sha',
    'coverage',
    'badge',
    'catalog',
    'schemas',
    'snippets',
  ],
  examples: [
    'pnpm run check:codify',
    'pnpm run check:codify --json',
    'pnpm run check:codify --only pin-coupling,release-sync',
    'pnpm run check:codify -- --fix --dry-run --json',
    'pnpm run check:codify --staged',
    'pnpm run check:codify -- --diff-base origin/main',
    'pnpm run check:codify --list-checks',
  ],
  npmScript: 'check:codify',
  json: 'native',
  mutates: false,
}

function resolveChangedFiles(
  root: string,
  staged: boolean,
  diffBase: string | undefined,
): string[] | undefined {
  if (!staged && diffBase === undefined) {
    return undefined
  }
  const changedSet = new Set<string>()
  if (staged) {
    for (const file of getStagedFiles(root)) {
      changedSet.add(file)
    }
  }
  if (diffBase !== undefined) {
    for (const file of getDiffBaseFiles(root, diffBase)) {
      changedSet.add(file)
    }
  }
  return [...changedSet]
}

function renderCodifyFixOutput(
  fixReport: CodifyFixReport,
  json: boolean,
): number {
  if (json) {
    process.stdout.write(`${JSON.stringify(fixReport, null, 2)}\n`)
    return fixReport.ok ? 0 : 1
  }
  for (const action of fixReport.fixed) {
    process.stdout.write(
      `${action.dryRun ? '[dry-run]' : '[fixed]'} [${action.id}] ${action.summary}\n`,
    )
  }
  if (fixReport.unfixable.length > 0) {
    process.stderr.write(
      `Unfixable check(s) require manual action: ${fixReport.unfixable.join(', ')}\n`,
    )
  }
  return fixReport.ok ? 0 : 1
}

function renderCodifyReport(report: CodifyReport, json: boolean): number {
  if (json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }
  for (const check of report.checks) {
    const icon = check.ok ? '✓' : '✗'
    process.stdout.write(`${icon} [${check.id}] ${check.summary}\n`)
    for (const err of check.errors) {
      process.stderr.write(`    - ${err}\n`)
    }
  }
  process.stdout.write(
    `\nCodify check ${report.ok ? 'passed' : 'failed'} (${report.checks.filter(c => c.ok).length}/${report.checks.length} ok in ${report.durationMs}ms).\n`,
  )
  return report.ok ? 0 : 1
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      only: { type: 'string' },
      fix: { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      staged: { type: 'boolean', default: false },
      'diff-base': { type: 'string' },
      list: { type: 'boolean', default: false },
      'list-checks': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  if (values.list || values['list-checks']) {
    process.stdout.write(
      values.json
        ? `${JSON.stringify({ checks: ALL_CODIFY_IDS }, null, 2)}\n`
        : `${ALL_CODIFY_IDS.join('\n')}\n`,
    )
    return 0
  }

  const only = parseOnlyIds(values.only)
  const changedFiles = resolveChangedFiles(
    REPO_ROOT,
    values.staged,
    values['diff-base'],
  )
  const runOnce = () =>
    runCodifyChecks({
      root: REPO_ROOT,
      only,
      changedFiles,
      staged: values.staged,
    })
  const report = runOnce()

  if (values.fix) {
    const fixReport = applyCodifyFixes(report, runOnce, {
      root: REPO_ROOT,
      dryRun: values['dry-run'],
    })
    return renderCodifyFixOutput(fixReport, values.json)
  }

  return renderCodifyReport(report, values.json)
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
