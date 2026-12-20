/**
 * @file Aiah CLI entry point.
 */

import { getDefaultLogger } from './_vowen/logger/default.mts'
import { runCli } from './cli/run.mts'

/* c8 ignore start - bin entrypoint; exercised via subprocess */
const logger = getDefaultLogger()

async function main(): Promise<void> {
  const code = await runCli(process.argv.slice(2))
  process.exit(code)
}

main().catch((error: unknown) => {
  logger.fail(error)
  process.exit(1)
})
/* c8 ignore stop */
