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
      AIAH_NODE: process.execPath,
      AIAH_ROOT: path.resolve(__dirname, '../../..'),
      ...(process.env.AIAH_PREPARE_INDEX_START_MS
        ? {}
        : { AIAH_PREPARE_INDEX_START_MS: String(indexStartMs) }),
    },
  },
)
process.exitCode = result.status ?? 1
