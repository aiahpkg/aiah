import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'

async function main(): Promise<void> {
  const { main: runBenchmark } = await import('../src/bench/run.mts')
  await runBenchmark()
}

const SCRIPT_META: ScriptMeta = {
  describe: 'runs the Aiah benchmark scenarios against one selected backend',
  help: 'Usage: pnpm run bench [--backend <name> | --routed | --mock] [--scenario <name-or-prefix>] [--timeout <ms>] [--json]',
  json: 'native',
  mutates: false,
}

if (isMainModule(import.meta.url)) {
  runMain(main, SCRIPT_META)
}
