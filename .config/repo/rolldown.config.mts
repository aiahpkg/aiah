/**
 * @file Build the browser, Node, CLI, and benchmark entries as CommonJS.
 */

import path from 'node:path'
import { fileURLToPath } from 'node:url'

import type { RolldownOptions } from 'rolldown'
import { acornWasmPlugin } from './rolldown-plugin/acorn.mts'

const rootPath = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../..',
)
const srcPath = path.join(rootPath, 'src')
const distPath = path.join(rootPath, 'dist')
const browserDistPath = path.join(rootPath, 'packages', 'browser', 'dist')
const nodeDistPath = path.join(rootPath, 'packages', 'node', 'dist')

const baseConfig: RolldownOptions = {
  experimental: { attachDebugInfo: 'none' },
  external: ['@sinclair/typebox'],
  output: {
    chunkFileNames: 'chunk/[name]-[hash].js',
    dir: distPath,
    format: 'cjs' as const,
    minify: false,
    sourcemap: false,
  },
  treeshake: true,
}

const browserBackendsPlugin = {
  name: 'browser-backends',
  resolveId(source: string, importer: string | undefined) {
    if (importer === undefined || !source.startsWith('.')) {
      return undefined
    }
    const resolved = path.resolve(path.dirname(importer), source)
    if (resolved === path.join(srcPath, 'backends', 'apple-fm', 'index.mts')) {
      return path.join(srcPath, 'backends', 'apple-fm', 'browser.mts')
    }
    return undefined
  },
}

const coreConfig: RolldownOptions = {
  ...baseConfig,
  input: path.join(srcPath, 'index.mts'),
  output: {
    ...baseConfig.output,
    entryFileNames: 'index.js',
  },
  platform: 'browser',
  plugins: [browserBackendsPlugin],
}

const browserConfig: RolldownOptions = {
  ...baseConfig,
  input: path.join(srcPath, 'browser.mts'),
  output: {
    ...baseConfig.output,
    dir: browserDistPath,
    entryFileNames: 'index.js',
  },
  platform: 'browser',
  plugins: [browserBackendsPlugin],
}

const nodeConfig: RolldownOptions = {
  ...baseConfig,
  input: {
    cli: path.join(srcPath, 'cli.mts'),
    index: path.join(srcPath, 'node.mts'),
  },
  output: {
    ...baseConfig.output,
    banner: chunk => (chunk.name === 'cli' ? '#!/usr/bin/env node' : ''),
    dir: nodeDistPath,
    entryFileNames: '[name].js',
  },
  platform: 'node',
}

const rootCliConfig: RolldownOptions = {
  ...baseConfig,
  input: {
    cli: path.join(srcPath, 'cli.mts'),
  },
  output: {
    ...baseConfig.output,
    banner: chunk => (chunk.name === 'cli' ? '#!/usr/bin/env node' : ''),
    entryFileNames: '[name].js',
  },
  platform: 'node',
}

const benchConfig: RolldownOptions = {
  ...baseConfig,
  plugins: [acornWasmPlugin()],
  input: path.join(srcPath, 'bench/index.mts'),
  output: {
    ...baseConfig.output,
    entryFileNames: 'bench/index.js',
    format: 'cjs',
  },
  platform: 'browser',
}

const configs: readonly RolldownOptions[] = [
  coreConfig,
  browserConfig,
  nodeConfig,
  rootCliConfig,
  benchConfig,
]

export default configs
