import path from 'node:path'
import { fileURLToPath } from 'node:url'
import process from 'node:process'

import { vitiatePlugin } from '@vitiate/core/plugin'
import { defineConfig } from 'vitest/config'

const repoRoot = path.dirname(fileURLToPath(import.meta.url))
const fuzzMode = process.env['VITIATE_FUZZ'] === '1'
const fuzzTimeMs = Number(process.env['FUZZ_TIME_MS']) || 15_000

export default defineConfig({
  plugins: fuzzMode
    ? [
        vitiatePlugin({
          instrument: { include: ['src/**/*.mts'] },
          fuzz: {
            fuzzTimeMs,
            stopOnCrash: true,
            detectors: { prototypePollution: true },
          },
        }),
      ]
    : [],
  resolve: {
    alias: {
      '@jdalton/aiah': path.join(repoRoot, 'src/index.mts'),
      '@jdalton/aiah/bench': path.join(repoRoot, 'src/bench/index.mts'),
      '@jdalton/aiah/node': path.join(repoRoot, 'src/node.mts'),
    },
  },
  test: {
    include: fuzzMode ? ['test/**/*.fuzz.mts'] : ['test/**/*.test.mts'],
    resolveSnapshotPath(testPath, extension) {
      const relative = path.relative(path.join(repoRoot, 'test'), testPath)
      const filename = relative.split(path.sep).join('__') + extension
      return path.join(repoRoot, 'test/snapshots/vite', filename)
    },
    environment: 'node',
    setupFiles: ['test/_shared/setup.mts'],
    testTimeout: 30_000,
    hookTimeout: 30_000,
    clearMocks: true,
    restoreMocks: true,
    passWithNoTests: false,
  },
})
