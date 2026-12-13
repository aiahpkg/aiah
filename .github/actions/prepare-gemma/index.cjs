const indexStartMs = Date.now()
// Use the runner's Node 24 and runtime credentials for Vowen's cache client.
const { spawnSync } = require('node:child_process')
const path = require('node:path')
const result = spawnSync(
  'bash',
  [path.join(__dirname, 'prepare.sh'), ...process.argv.slice(2)],
  {
    stdio: 'inherit',
    env: {
      ...process.env,
      // Normalize hyphenated GitHub Actions INPUT_* names into POSIX-safe bash variables.
      ...(process.env['INPUT_BATCH-CONCURRENCY'] !== undefined &&
      process.env.INPUT_BATCH_CONCURRENCY === undefined
        ? { INPUT_BATCH_CONCURRENCY: process.env['INPUT_BATCH-CONCURRENCY'] }
        : {}),
      ...(process.env['INPUT_SNAPSHOT-COW'] !== undefined &&
      process.env.INPUT_SNAPSHOT_COW === undefined
        ? { INPUT_SNAPSHOT_COW: process.env['INPUT_SNAPSHOT-COW'] }
        : {}),
      ...(process.env['INPUT_MODEL-FAMILY'] !== undefined &&
      process.env.INPUT_MODEL_FAMILY === undefined
        ? { INPUT_MODEL_FAMILY: process.env['INPUT_MODEL-FAMILY'] }
        : {}),
      AIAH_NODE: process.execPath,
      AIAH_ROOT: path.resolve(__dirname, '../../..'),
      ...(process.env.AIAH_PREPARE_INDEX_START_MS
        ? {}
        : { AIAH_PREPARE_INDEX_START_MS: String(indexStartMs) }),
    },
  },
)
process.exitCode = result.status ?? 1
