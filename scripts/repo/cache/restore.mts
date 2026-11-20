import { createHash } from 'node:crypto'
import { createReadStream } from 'node:fs'
import fs from 'node:fs/promises'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'
import { safeDelete } from '@socketsecurity/lib-stable/fs/safe'
import { spawn } from '@socketsecurity/lib-stable/process/spawn/child'

import type { ChromiumLauncherLike } from '../../../src/backends/chrome-page.mts'
import { isMainModule, runMain } from '../_shared/cli.mts'
import { auditGemmaArchive } from './archive.mts'
import { hashCacheFile } from './util.mts'

const HOST = 'github.com'
const MANIFEST = 'manifest.sha256'
const MAX_ARCHIVE_BYTES = 16 * 1024 ** 3
const MAX_PART_BYTES = 1_000_000_000
const MAX_PARTS = Math.ceil(MAX_ARCHIVE_BYTES / MAX_PART_BYTES)
const MAX_MANIFEST_BYTES = 76 * MAX_PARTS
const PART_PATTERN = /^([a-f0-9]{64})  (part-\d{4})$/
const HASH_PATTERN = /^[a-f0-9]{64}$/

interface ReleaseAsset {
  name: string
  size: number
  state: string
}

function partName(index: number): string {
  return `part-${String(index).padStart(4, '0')}`
}

function assertSource(repository: string, tag: string): void {
  if (
    !/^[a-zA-Z0-9][a-zA-Z0-9-]{0,38}\/[a-zA-Z0-9_.-]{1,100}$/.test(
      repository,
    ) ||
    !/^gemma-cache-[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}$/.test(tag)
  ) {
    throw new Error('Expected a GitHub owner/repo and a gemma-cache-* tag.')
  }
}

async function releaseAssets(
  repository: string,
  tag: string,
): Promise<string[]> {
  const { stdout: visibility } = await spawn(
    'gh',
    ['api', '--hostname', HOST, `repos/${repository}`, '--jq', '.visibility'],
    { stdioString: true, timeout: 30_000 },
  )
  if (visibility.trim() !== 'private') {
    throw new Error('Gemma caches must come from a private repository.')
  }
  const { stdout } = await spawn(
    'gh',
    [
      'release',
      'view',
      tag,
      '--repo',
      `${HOST}/${repository}`,
      '--json',
      'assets,isDraft,isPrerelease,tagName',
    ],
    { stdioString: true, timeout: 30_000 },
  )
  const release = JSON.parse(stdout) as {
    assets: ReleaseAsset[]
    isDraft: boolean
    isPrerelease: boolean
    tagName: string
  }
  if (
    release.isDraft !== false ||
    release.isPrerelease !== true ||
    release.tagName !== tag ||
    !Array.isArray(release.assets) ||
    release.assets.length < 2 ||
    release.assets.length > MAX_PARTS + 1
  ) {
    throw new Error('Expected a published private Gemma cache prerelease.')
  }
  return transportAssetNames(release.assets)
}

function transportAssetNames(unorderedAssets: ReleaseAsset[]): string[] {
  const assets = unorderedAssets.toSorted((left, right) =>
    left.name.localeCompare(right.name),
  )
  let archiveBytes = 0
  for (const [index, asset] of assets.entries()) {
    if (
      asset.name !== (index === 0 ? MANIFEST : partName(index - 1)) ||
      asset.state !== 'uploaded' ||
      !Number.isSafeInteger(asset.size) ||
      asset.size < 1 ||
      asset.size > (index === 0 ? MAX_MANIFEST_BYTES : MAX_PART_BYTES)
    ) {
      throw new Error('Gemma cache release has an invalid asset name or size.')
    }
    if (index > 0) {
      archiveBytes += asset.size
    }
  }
  if (archiveBytes > MAX_ARCHIVE_BYTES) {
    throw new Error('Gemma cache release exceeds the archive size limit.')
  }
  return assets.map(asset => asset.name)
}

async function download(
  repository: string,
  tag: string,
  destination: string,
): Promise<void> {
  assertSource(repository, tag)
  const assets = await releaseAssets(repository, tag)
  await fs.mkdir(destination, { mode: 0o700 })
  try {
    await spawn(
      'gh',
      [
        'release',
        'download',
        tag,
        '--repo',
        `${HOST}/${repository}`,
        '--dir',
        destination,
        ...assets.flatMap(asset => ['--pattern', asset]),
      ],
      { stdioString: true, timeout: 1_800_000 },
    )
  } catch (error) {
    await safeDelete(destination)
    throw error
  }
}

async function regularFileSize(file: string): Promise<number> {
  // oxlint-disable-next-line socket/prefer-exists-sync -- inspect file type and size
  const stat = await fs.lstat(file)
  if (!stat.isFile() || stat.size === 0) {
    throw new Error('Gemma cache parts must be nonempty regular files.')
  }
  return stat.size
}

async function verifyParts(
  directory: string,
  manifestSha256: string,
): Promise<string[]> {
  const manifestPath = path.join(directory, MANIFEST)
  if (
    !HASH_PATTERN.test(manifestSha256) ||
    (await regularFileSize(manifestPath)) > MAX_MANIFEST_BYTES
  ) {
    throw new Error(
      'Expected a bounded manifest and its SHA256 from the prebake.',
    )
  }
  const bytes = await fs.readFile(manifestPath)
  const manifest = bytes.toString('utf8')
  if (
    !manifest.endsWith('\n') ||
    createHash('sha256').update(bytes).digest('hex') !== manifestSha256
  ) {
    throw new Error('Gemma cache manifest SHA256 does not match the prebake.')
  }
  const lines = manifest.slice(0, -1).split('\n')
  const entries = await fs.readdir(directory)
  if (lines.length > MAX_PARTS || entries.length !== lines.length + 1) {
    throw new Error('Gemma cache directory does not match its manifest.')
  }
  const parts: string[] = []
  let archiveBytes = 0
  for (const [index, line] of lines.entries()) {
    const match = PART_PATTERN.exec(line)
    if (!match || match[2] !== partName(index)) {
      throw new Error('Gemma cache manifest parts must be numbered in order.')
    }
    const part = path.join(directory, match[2])
    const partBytes = await regularFileSize(part)
    archiveBytes += partBytes
    if (
      partBytes > MAX_PART_BYTES ||
      archiveBytes > MAX_ARCHIVE_BYTES ||
      (await hashCacheFile(part)) !== match[1]
    ) {
      throw new Error(`Gemma cache integrity check failed for ${match[2]}.`)
    }
    parts.push(part)
  }
  return parts
}

async function assemble(parts: string[], archive: string): Promise<void> {
  const output = await fs.open(archive, 'wx', 0o600)
  try {
    for (const part of parts) {
      for await (const bytes of createReadStream(part)) {
        await output.writeFile(bytes)
      }
    }
  } finally {
    await output.close()
  }
}

async function restore(
  directory: string,
  manifestSha256: string,
  destination: string,
): Promise<string> {
  const parts = await verifyParts(directory, manifestSha256)
  await fs.mkdir(destination, { mode: 0o700 })
  try {
    const archive = path.join(destination, 'transport.tar.gz')
    await assemble(parts, archive)
    await auditGemmaArchive(archive)
    await spawn(
      'tar',
      [
        '--extract',
        '--gzip',
        '--file',
        archive,
        '--directory',
        destination,
        '--no-same-owner',
        '--no-same-permissions',
      ],
      { stdioString: true, timeout: 600_000 },
    )
    await safeDelete(archive)
    const imageIdPath = path.join(destination, 'image-id')
    if ((await regularFileSize(imageIdPath)) > 72) {
      throw new Error('Gemma cache image ID is too long.')
    }
    const imageId = (await fs.readFile(imageIdPath, 'utf8')).trim()
    if (!/^sha256:[a-f0-9]{64}$/.test(imageId)) {
      throw new Error(
        'Gemma cache does not identify an immutable Docker image.',
      )
    }
    return imageId
  } catch (error) {
    await safeDelete(destination)
    throw error
  }
}

async function benchmark(scenarioName: string): Promise<number> {
  const [
    { createChromeBuiltinBackend },
    { allScenarios, formatReport, runEval },
    { createAiahModel, destroySession },
    { chromium },
  ] = await Promise.all([
    import('../../../src/backends/chrome-builtin.mts'),
    import('../../../src/bench/index.mts'),
    import('../../../src/model.mts'),
    import('playwright-core'),
  ])
  const scenario = allScenarios.find(entry => entry.name === scenarioName)
  if (!scenario) {
    throw new Error('Choose an exact Aiah benchmark scenario name.')
  }
  const launcher = chromium as unknown as ChromiumLauncherLike
  const backend = createChromeBuiltinBackend({
    allowDownload: false,
    launcher: {
      launchPersistentContext: (profile, options) =>
        launcher.launchPersistentContext(profile, {
          ...options,
          chromiumSandbox: true,
        }),
    },
    model: 'gemma4',
  })
  try {
    const model = await createAiahModel({ backend, temperature: 0, topK: 1 })
    try {
      const report = await runEval({
        evidence: 'real',
        identifyModel: true,
        model,
        scenarios: [scenario],
      })
      process.stdout.write(`${formatReport(report)}\n`)
      if (report.model !== 'Gemma 4') {
        throw new Error('The benchmark did not confirm the Gemma 4 model.')
      }
      return report.passed === report.total ? 0 : 1
    } finally {
      destroySession(model.rawSession())
    }
  } finally {
    await backend.close()
  }
}

async function main(): Promise<number | undefined> {
  const { positionals } = parseArgs({ allowPositionals: true })
  const [command, first, second, third] = positionals
  if (command === 'bench' && positionals.length === 2 && first) {
    return await benchmark(first)
  }
  if (positionals.length === 4 && first && second && third) {
    if (command === 'download') {
      await download(first, second, path.resolve(third))
      return
    }
    if (command === 'restore') {
      const image = await restore(
        path.resolve(first),
        second,
        path.resolve(third),
      )
      process.stdout.write(`${image}\n`)
      return
    }
  }
  throw new Error(
    'Use download <owner/repo> <tag> <destination>, restore <parts> <manifest-sha256> <destination>, or bench <scenario>.',
  )
}

if (isMainModule(import.meta.url)) {
  runMain(main)
}
