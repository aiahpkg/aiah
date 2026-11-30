import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
const version = process.argv[2]
if (!version || !/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(version)) {
  throw Error('Pass the exact unpatched brace-expansion candidate version')
}
const cwd = mkdtempSync(join(tmpdir(), 'brace-contract-'))
try {
  writeFileSync(
    join(cwd, 'package.json'),
    JSON.stringify({
      private: true,
      dependencies: { 'brace-expansion': version },
    }),
  )
  execFileSync(
    'pnpm',
    ['install', '--ignore-scripts', '--no-frozen-lockfile'],
    { cwd, stdio: 'inherit' },
  )
  execFileSync(
    process.execPath,
    [
      '--input-type=module',
      '-e',
      `
        import assert from 'node:assert/strict'
        import { createRequire } from 'node:module'
        const modules = {
          ESM: await import('brace-expansion'),
          CommonJS: createRequire(import.meta.url)('brace-expansion'),
        }
        for (const [format, api] of Object.entries(modules)) {
          try {
            assert.equal(typeof api.default, 'function', 'default alias missing')
            assert.equal(api.default, api.expand)
            assert.deepEqual(api.default('{a,b}'), ['a', 'b'])
            console.log(format, 'passed')
          } catch (error) {
            console.error(format, error.message)
            process.exitCode = 1
          }
        }
 `,
    ],
    { cwd, stdio: 'inherit' },
  )
  console.log('Unpatched candidate satisfies both module contracts.')
} finally {
  rmSync(cwd, { recursive: true, force: true })
}
