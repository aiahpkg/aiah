import path from 'node:path'
import { fileURLToPath } from 'node:url'
import process from 'node:process'

import { vitiatePlugin } from '@vitiate/core/plugin'
import { defineConfig } from 'vitest/config'

const repoRoot = path.dirname(fileURLToPath(import.meta.url))
const fuzzMode = process.env['VITIATE_FUZZ'] === '1'
const fuzzTimeMs = Number(process.env['FUZZ_TIME_MS']) || 15_000

const isolatedTests = [
  'test/unit/backends/apple-fm/edges.test.mts',
  'test/unit/backends/apple-fm/import.test.mts',
  'test/unit/backends/apple-fm/shim/build.test.mts',
  'test/unit/backends/apple-fm/shim/process.test.mts',
  'test/unit/bench/run/main.test.mts',
  'test/unit/bench/scenarios/deterministic-regression.test.mts',
  'test/unit/changelog.test.mts',
  'test/unit/cli/run/edges.test.mts',
  'test/unit/debounce.test.mts',
  'test/unit/conversation/aiah.test.mts',
  'test/unit/perf/footprint.test.mts',
  'test/unit/pullfrog/entrypoints.test.mts',
  'test/unit/pullfrog/report.test.mts',
  'test/unit/pullfrog/review/refs.test.mts',
  'test/unit/setup-actions.test.mts',
  'test/unit/ship/intake.test.mts',
  'test/unit/ship/merge.test.mts',
  'test/unit/ship/observe.test.mts',
]

const sharedResolve = {
  alias: {
    '@aiah/browser': path.join(repoRoot, 'src/browser.mts'),
    '@aiah/core/bench': path.join(repoRoot, 'src/bench/index.mts'),
    '@aiah/core/title': path.join(repoRoot, 'src/title.mts'),
    '@aiah/core': path.join(repoRoot, 'src/index.mts'),
    '@aiah/node': path.join(repoRoot, 'src/node.mts'),
  },
}

const sharedTest = {
  resolveSnapshotPath(testPath: string, extension: string) {
    const relative = path.relative(path.join(repoRoot, 'test'), testPath)
    const filename = relative.split(path.sep).join('__') + extension
    return path.join(repoRoot, 'test/snapshots/vite', filename)
  },
  environment: 'node' as const,
  setupFiles: ['test/_shared/setup.mts'],
  testTimeout: 30_000,
  hookTimeout: 30_000,
  clearMocks: true,
  restoreMocks: true,
  passWithNoTests: false,
}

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
  resolve: sharedResolve,
  test: fuzzMode
    ? {
        ...sharedTest,
        include: ['test/**/*.fuzz.mts'],
      }
    : {
        ...sharedTest,
        projects: [
          {
            resolve: sharedResolve,
            test: {
              ...sharedTest,
              name: 'shared',
              include: ['test/**/*.test.mts'],
              exclude: isolatedTests,
              isolate: false,
            },
          },
          {
            resolve: sharedResolve,
            test: {
              ...sharedTest,
              name: 'isolated',
              include: isolatedTests,
              isolate: true,
            },
          },
        ],
      },
})
