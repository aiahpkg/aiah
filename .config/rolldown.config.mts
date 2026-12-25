/**
 * @file Build the browser, Node, CLI, and benchmark entries as CommonJS.
 */

import path from 'node:path'
import { fileURLToPath } from 'node:url'

import type { Plugin, RolldownOptions } from 'rolldown'
import { acornWasmPlugin } from './rolldown-plugin/acorn.mts'

const configPath = fileURLToPath(import.meta.url)
const rootPath = path.resolve(path.dirname(configPath), '..')
const srcPath = path.join(rootPath, 'src')
const distPath = path.join(rootPath, 'dist')
const browserDistPath = path.join(rootPath, 'packages', 'browser', 'dist')
const nodeDistPath = path.join(rootPath, 'packages', 'node', 'dist')
const cacheRootPath = path.join(rootPath, 'node_modules', '.cache', 'rolldown')
const lockfilePath = path.join(rootPath, 'pnpm-lock.yaml')
const acornPluginPath = path.join(
  rootPath,
  '.config',
  'rolldown-plugin',
  'acorn.mts',
)

function createExperimental(
  cacheName: string,
  extraBuildDependencies: readonly string[] = [],
): NonNullable<RolldownOptions['experimental']> {
  return {
    attachDebugInfo: 'none',
    cache: {
      assumeUnchanged: ['**/node_modules/**'],
      buildDependencies: [configPath, lockfilePath, ...extraBuildDependencies],
      dir: path.join(cacheRootPath, cacheName),
    },
  }
}

const baseConfig: RolldownOptions = {
  output: {
    chunkFileNames: 'chunk/[name]-[hash].js',
    dir: distPath,
    format: 'cjs' as const,
    minify: false,
    sourcemap: false,
  },
  treeshake: true,
}

const browserBackendsPlugin: Plugin = {
  name: 'browser-backends',
  resolveId: {
    cache: true,
    handler(source: string, importer: string | undefined) {
      if (importer === undefined || !source.startsWith('.')) {
        return undefined
      }
      const resolved = path.resolve(path.dirname(importer), source)
      if (
        resolved === path.join(srcPath, 'backends', 'apple-fm', 'index.mts')
      ) {
        return path.join(srcPath, 'backends', 'apple-fm', 'browser.mts')
      }
      return undefined
    },
  },
}

const coreConfig: RolldownOptions = {
  ...baseConfig,
  experimental: createExperimental('core'),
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
  experimental: createExperimental('browser'),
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
  experimental: createExperimental('node'),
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
  experimental: createExperimental('root-cli'),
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
  experimental: createExperimental('bench', [acornPluginPath]),
  plugins: [acornWasmPlugin()],
  input: path.join(srcPath, 'bench/index.mts'),
  output: {
    ...baseConfig.output,
    entryFileNames: 'bench/index.js',
    format: 'cjs',
  },
  platform: 'browser',
}

const titleConfig: RolldownOptions = {
  ...baseConfig,
  experimental: createExperimental('title'),
  input: path.join(srcPath, 'title.mts'),
  output: {
    ...baseConfig.output,
    codeSplitting: false,
    entryFileNames: 'title/index.js',
    format: 'cjs',
  },
  platform: 'browser',
}

const metalServeConfig: RolldownOptions = {
  experimental: createExperimental('metal-serve'),
  input: path.join(rootPath, 'scripts', 'boot', 'metal', 'serve.mts'),
  output: {
    codeSplitting: false,
    dir: distPath,
    entryFileNames: 'metal-serve.mjs',
    format: 'esm',
    minify: false,
    sourcemap: false,
  },
  platform: 'node',
  treeshake: true,
}

const configs: readonly RolldownOptions[] = [
  coreConfig,
  browserConfig,
  nodeConfig,
  rootCliConfig,
  benchConfig,
  titleConfig,
  metalServeConfig,
]

export default configs
