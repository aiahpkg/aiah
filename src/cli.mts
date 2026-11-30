/**
 * @file Aiah CLI entry point.
 */

import { getDefaultLogger } from '@socketsecurity/lib/logger/default'

import { runCli } from './cli/run.mts'
import { isMainModule } from './is-main-module.mts'

/* c8 ignore start - bin entrypoint; exercised via subprocess */
const logger = getDefaultLogger()

async function main(): Promise<void> {
  const code = await runCli(process.argv.slice(2))
  process.exit(code)
}

if (isMainModule(import.meta.url)) {
  main().catch((error: unknown) => {
    logger.fail(error)
    process.exit(1)
  })
}
/* c8 ignore stop */
