/**
 * @file Write per-package V8 coverage SVG badges and README hashes after
 *   verifying >= 99% coverage.
 */

import { isMainModule, runMain } from '../../_shared/cli.mts'
import { runSelectedPackages } from '../package-coverage.mts'

async function main(): Promise<void> {
  await runSelectedPackages({ writeBadge: true })
}

const SCRIPT_META = {
  describe:
    'Verify >= 99% V8 coverage per package and update SVG badges and README hashes.',
  help: 'Usage: node scripts/check/package-coverage/write-badge.mts [--package=core|node|browser]',
  json: 'result',
} as const

if (isMainModule(import.meta.url)) {
  runMain(main, SCRIPT_META)
}
