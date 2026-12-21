import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'
import { verifySchemasParityAndSafety } from './codify/schemas-sync.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Verify 1:1 `schemas/*.json` <-> `src/schemas/generated/*.compiled.{mjs,d.mts}` parity, run ata verify, and assert zero dynamic codegen in generated validators.',
  help: [
    'Usage: pnpm run schemas:verify [--generate <n>] [--seed <n>] [--root <dir>] [--json]',
    '',
    'Options:',
    '  --generate <n>  Generated documents per schema for ata verify (default: 20)',
    '  --seed <n>      Deterministic RNG seed for ata verify (default: 1)',
    '  --root <dir>    Repository root override',
    '  --json          Emit machine-readable JSON verification report',
  ].join('\n'),
  category: 'check',
  tags: ['schemas', 'ata', 'verify', 'validators', 'codegen', 'aot'],
  examples: [
    'pnpm run schemas:verify',
    'pnpm run schemas:verify -- --json',
    'pnpm run schemas:verify -- --generate 50 --json',
  ],
  npmScript: 'schemas:verify',
  json: 'native',
  mutates: false,
}

function parsePositiveInt(
  raw: string | undefined,
  fallback: number,
  name: string,
): number {
  if (raw === undefined) {
    return fallback
  }
  const n = Number.parseInt(raw, 10)
  if (!Number.isInteger(n) || n < 1) {
    throw new Error(`Flag --${name} must be a positive integer (got "${raw}").`)
  }
  return n
}

function main(): number {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      generate: { type: 'string' },
      seed: { type: 'string' },
      root: { type: 'string' },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })
  const root = values.root ? path.resolve(values.root) : REPO_ROOT
  const generate = parsePositiveInt(values.generate, 20, 'generate')
  const seed = parsePositiveInt(values.seed, 1, 'seed')
  const report = verifySchemasParityAndSafety({
    root,
    generate,
    seed,
    runAtaVerify: true,
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }
  if (report.ok) {
    process.stdout.write(
      `✓ Verified ${report.schemaCount} schema(s) (${report.generatedCount} generated files, ata verify + zero dynamic codegen).\n`,
    )
    return 0
  }
  for (const err of report.errors) {
    process.stderr.write(`✗ ${err}\n`)
  }
  return 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
