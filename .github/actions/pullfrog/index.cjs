// Run the inlined Pullfrog action directly on the runner's built-in Node 24.
'use strict'

const { spawnSync } = require('node:child_process')
const path = require('node:path')

const result = spawnSync(process.execPath, [path.join(__dirname, 'run.mts')], {
  stdio: 'inherit',
})
process.exitCode = result.status ?? 1
