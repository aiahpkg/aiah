#!/usr/bin/env node
/**
 * Vowen-canonical Homebrew publish runner.
 * Renders Formula/<name>.rb from an immutable, published GitHub Release tag and
 * per-platform sha256s, and with --apply --tap owner/repo publishes the formula
 * to the Homebrew tap with strict immutable-release and burn-forward guards:
 *
 * - Source release preflight: refuses draft or missing GitHub Releases and
 *   verifies per-asset sha256 digests when reported by GitHub.
 * - Point of no return & burn-forward enforcement: once a version lands on tap
 *   main (or in tap main history / immutable tap tag <name>-<tag>), it is
 *   permanent. Re-publishing the same version with different content or
 *   downgrading to an older version hard-fails — burn the version and cut the
 *   next version bump.
 * - Re-running with byte-identical formula content is safely idempotent.
 * - Never force-pushes branches or re-tags published releases.
 */

import { execFileSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

export const SCRIPT_META = {
  describe:
    'Render and publish an immutable Homebrew formula from a published GitHub Release, or dispatch publish-brew.yml locally.',
  help: [
    'Usage:',
    '  pnpm run publish:brew [--tag <vX.Y.Z>] [--name <formula>] [--tap <owner/repo>] [--mode <pr|push>] [--dry-run] [--json]',
    '  node .vowen/scripts/publish/brew.mts --name <formula> --tag <vX.Y.Z> --release-repo <owner/repo> --sha <platform>=<hex> [--out <file>] [--tap <owner/repo>] [--pr] [--apply]',
    '',
    'Options:',
    '  --name <formula>        Formula and binary name (default: first package.json bin key)',
    '  --tag <vX.Y.Z>          Published immutable GitHub Release tag (default: v<package.json.version>)',
    '  --release-repo <o/r>    GitHub repository hosting release binaries (default: git origin)',
    '  --sha <platform>=<hex>  Per-platform sha256 (macos-arm|macos-intel|linux-arm|linux-intel)',
    '  --tap <owner/repo>      Target Homebrew tap repository',
    '  --mode <pr|push>        Workflow dispatch tap update mode (default: pr)',
    '  --pr                    Open a PR in tap instead of pushing directly to main',
    '  --apply                 Apply formula update to tap (required for remote mutations)',
    '  --dispatch              Dispatch publish-brew.yml workflow on GitHub Actions',
    '  --workflow-dry-run      Dispatch publish-brew.yml with workflow input dry_run=true',
    '  --dry-run               Preview planned dispatch or formula render without mutating',
    '  --json                  Emit machine-readable JSON output',
    '  --describe              Print script description (combine with --json for metadata)',
    '  -h, --help              Show usage and options',
  ].join('\n'),
  category: 'release',
  tags: ['publish', 'brew', 'homebrew', 'formula', 'tap', 'release'],
  examples: [
    'pnpm run publish:brew --dry-run --json',
    'pnpm run publish:brew -- --tap aiahpkg/homebrew-tap --dry-run --json',
  ],
  npmScript: 'publish:brew',
  json: 'native',
} as const

export interface DispatchPublishBrewOptions {
  readonly name?: string | undefined
  readonly tag?: string | undefined
  readonly releaseRepo?: string | undefined
  readonly tap?: string | undefined
  readonly mode?: 'pr' | 'push' | undefined
  readonly ref?: string | undefined
  readonly dryRun?: boolean | undefined
  readonly workflowDryRun?: boolean | undefined
  readonly root?: string | undefined
}

export interface DispatchPublishBrewResult {
  readonly ok: boolean
  readonly verdict: 'dispatched' | 'dry-run'
  readonly dryRun: boolean
  readonly workflowDryRun: boolean
  readonly workflow: string
  readonly repo: string
  readonly ref: string
  readonly name: string
  readonly tag: string
  readonly tap?: string | undefined
  readonly mode: 'pr' | 'push'
  readonly plannedCommand: readonly string[]
}

export interface DispatchPublishBrewDeps {
  readonly readText?: ((filePath: string) => string) | undefined
  readonly run?:
    | ((cmd: string, args: readonly string[], cwd: string) => string)
    | undefined
}

export interface FormulaAsset {
  os: 'macos' | 'linux'
  arch: 'arm' | 'intel'
  assetName: string
  sha256: string
}

export interface FormulaSpec {
  name: string
  desc: string
  homepage: string
  license: string
  version: string
  releaseRepo: string
  tag: string
  assets: FormulaAsset[]
  caveats?: string | undefined
  testSnippet?: string | undefined
}

export interface PublishedReleaseAsset {
  name: string
  digest?: string | null | undefined
}

export interface PublishedReleaseInfo {
  tagName: string
  isDraft: boolean
  isImmutable?: boolean | undefined
  assets?: PublishedReleaseAsset[] | undefined
}

export interface HistoricalFormulaEntry {
  commit: string
  content: string
}

export interface TapImmutabilityInput {
  name: string
  tag: string
  version: string
  tap: string
  newFormula: string
  currentFormula: string | undefined
  historicalFormulasForVersion: readonly HistoricalFormulaEntry[]
  highestPublishedVersion?: string | undefined
  existingTapTagCommit: string | undefined
  existingTapTagFormula: string | undefined
}

export interface TapImmutabilityVerdict {
  action: 'publish' | 'noop' | 'reject'
  code?: 'burned' | 'downgrade' | 'invalid' | undefined
  reason?: string | undefined
  needsTag?: boolean | undefined
}

export interface PublishBrewOptions {
  apply: boolean
  caveats?: string | undefined
  desc?: string | undefined
  formulaFile?: string | undefined
  homepage?: string | undefined
  license: string
  name: string
  out?: string | undefined
  pr: boolean
  releaseRepo: string
  shas: string[]
  tag: string
  tap?: string | undefined
}

export interface PublishBrewDeps {
  exec: (
    cmd: string,
    args: readonly string[],
    options?: {
      cwd?: string | undefined
      env?: NodeJS.ProcessEnv | undefined
      capture?: boolean | undefined
    },
  ) => string
  existsSync: (filePath: string) => boolean
  mkdirSync: (dirPath: string, options?: { recursive?: boolean }) => void
  mkdtempSync: (prefix: string) => string
  readFileSync: (filePath: string, encoding: 'utf8') => string
  rmSync: (
    dirPath: string,
    options?: { recursive?: boolean; force?: boolean },
  ) => void
  writeFileSync: (filePath: string, content: string, encoding: 'utf8') => void
  log: (msg: string) => void
  writeStdout: (text: string) => void
  env: NodeJS.ProcessEnv
}

const SEMVER_RE =
  /^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/
const TAG_SEMVER_RE =
  /^v(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/
const FORMULA_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/
const GITHUB_REPO_RE = /^[\w.-]+\/[\w.-]+$/

export function formulaClassName(name: string): string {
  return name
    .split(/[-_]/)
    .filter(Boolean)
    .map(part => part[0]!.toUpperCase() + part.slice(1))
    .join('')
}

export function formulaTapTag(name: string, tag: string): string {
  return `${name}-${tag}`
}

export function extractFormulaVersion(formulaText: string): string | undefined {
  const match = /^\s*version\s+"([^"]+)"\s*$/m.exec(formulaText)
  return match?.[1]
}

function comparePrereleasePart(
  partA: string | undefined,
  partB: string | undefined,
): number {
  if (partA === undefined) {
    return -1
  }
  if (partB === undefined) {
    return 1
  }
  const isNumA = /^\d+$/.test(partA)
  const isNumB = /^\d+$/.test(partB)
  if (isNumA && isNumB) {
    const numA = BigInt(partA)
    const numB = BigInt(partB)
    return numA === numB ? 0 : numA < numB ? -1 : 1
  }
  if (isNumA) {
    return -1
  }
  if (isNumB) {
    return 1
  }
  return partA < partB ? -1 : 1
}

function comparePrerelease(
  preA: string | undefined,
  preB: string | undefined,
): number {
  if (preA === preB) {
    return 0
  }
  if (preA === undefined) {
    return 1
  }
  if (preB === undefined) {
    return -1
  }
  const partsA = preA.split('.')
  const partsB = preB.split('.')
  const len = Math.max(partsA.length, partsB.length)
  for (let i = 0; i < len; i += 1) {
    if (partsA[i] !== partsB[i]) {
      const cmp = comparePrereleasePart(partsA[i], partsB[i])
      if (cmp !== 0) {
        return cmp
      }
    }
  }
  return 0
}

export function compareSemver(a: string, b: string): number {
  const matchA = SEMVER_RE.exec(a)
  const matchB = SEMVER_RE.exec(b)
  if (!matchA) {
    throw new Error(`invalid semver version "${a}"`)
  }
  if (!matchB) {
    throw new Error(`invalid semver version "${b}"`)
  }
  for (let i = 1; i <= 3; i += 1) {
    const numA = Number(matchA[i])
    const numB = Number(matchB[i])
    if (numA !== numB) {
      return numA < numB ? -1 : 1
    }
  }
  return comparePrerelease(matchA[4], matchB[4])
}

function compareSemverSafe(a: string, b: string): number | undefined {
  if (!SEMVER_RE.test(a) || !SEMVER_RE.test(b)) {
    return undefined
  }
  return compareSemver(a, b)
}

function downgradeVerdict(
  name: string,
  tag: string,
  tap: string,
  newerVersion: string,
  source: 'tip' | 'history',
): TapImmutabilityVerdict {
  const where =
    source === 'tip'
      ? `${tap} is already at newer version v${newerVersion}`
      : `${tap} already published newer version v${newerVersion} in its release history/tags`
  return {
    action: 'reject',
    code: 'downgrade',
    reason:
      `Homebrew formula ${name} cannot publish ${tag} because ${where}. ` +
      `Releases are strictly forward-only. Fix: bump past v${newerVersion}, cut a new immutable GitHub Release, and publish the new tag.`,
  }
}

function checkHistoricalDowngrade(
  input: TapImmutabilityInput,
): TapImmutabilityVerdict | undefined {
  if (input.highestPublishedVersion === undefined) {
    return undefined
  }
  const highCmp = compareSemverSafe(
    input.version,
    input.highestPublishedVersion,
  )
  if (highCmp !== undefined && highCmp < 0) {
    return downgradeVerdict(
      input.name,
      input.tag,
      input.tap,
      input.highestPublishedVersion,
      'history',
    )
  }
  return undefined
}

function evaluateExistingTapTag(
  input: TapImmutabilityInput,
  tapTag: string,
): TapImmutabilityVerdict {
  if (input.existingTapTagFormula !== input.newFormula) {
    return {
      action: 'reject',
      code: 'burned',
      reason:
        `Homebrew formula ${input.name} ${input.tag} is already tagged on ${input.tap} (${tapTag} at ${input.existingTapTagCommit!.slice(0, 12)}) with different content/checksums. ` +
        `Version ${input.version} is past the point of no return and burned — never overwrite or re-tag a published release. ` +
        `Fix: bump to the next version, cut a new immutable GitHub Release, and publish the new tag.`,
    }
  }
  const historyDowngrade = checkHistoricalDowngrade(input)
  if (historyDowngrade) {
    return historyDowngrade
  }
  if (input.currentFormula === input.newFormula) {
    return { action: 'noop', needsTag: false }
  }
  if (input.currentFormula !== undefined) {
    const currentVersion = extractFormulaVersion(input.currentFormula)
    const cmp =
      currentVersion !== undefined
        ? compareSemverSafe(input.version, currentVersion)
        : undefined
    if (currentVersion && cmp !== undefined && cmp < 0) {
      return downgradeVerdict(
        input.name,
        input.tag,
        input.tap,
        currentVersion,
        'tip',
      )
    }
  }
  return {
    action: 'reject',
    code: 'burned',
    reason:
      `Homebrew formula ${input.name} ${input.tag} was already tagged on ${input.tap} (${tapTag}) and is no longer the tip of main. ` +
      `Version ${input.version} is burned and cannot be re-published. Fix: bump to the next version, cut a new immutable GitHub Release, and publish the new tag.`,
  }
}

function evaluateCurrentFormula(
  input: TapImmutabilityInput,
  currentFormula: string,
): TapImmutabilityVerdict | undefined {
  if (currentFormula === input.newFormula) {
    return { action: 'noop', needsTag: true }
  }
  const currentVersion = extractFormulaVersion(currentFormula)
  if (!currentVersion || !SEMVER_RE.test(currentVersion)) {
    return {
      action: 'reject',
      code: 'invalid',
      reason: `Existing Formula/${input.name}.rb in ${input.tap} has no valid SemVer version "..." declaration; refusing to overwrite.`,
    }
  }
  const cmp = compareSemver(input.version, currentVersion)
  if (cmp === 0) {
    return {
      action: 'reject',
      code: 'burned',
      reason:
        `Homebrew formula ${input.name} ${input.tag} is already published in ${input.tap} with different content/checksums. ` +
        `Version ${input.version} is past the point of no return and burned — never overwrite a published formula version. ` +
        `Fix: bump to the next version, cut a new immutable GitHub Release, and publish the new tag.`,
    }
  }
  if (cmp < 0) {
    return downgradeVerdict(
      input.name,
      input.tag,
      input.tap,
      currentVersion,
      'tip',
    )
  }
  return undefined
}

export function evaluateTapImmutability(
  input: TapImmutabilityInput,
): TapImmutabilityVerdict {
  if (!SEMVER_RE.test(input.version)) {
    return {
      action: 'reject',
      code: 'invalid',
      reason: `Target Homebrew formula version "${input.version}" is not a valid SemVer 2.0 version.`,
    }
  }

  const tapTag = formulaTapTag(input.name, input.tag)
  if (input.existingTapTagCommit !== undefined) {
    return evaluateExistingTapTag(input, tapTag)
  }

  for (const entry of input.historicalFormulasForVersion) {
    if (entry.content !== input.newFormula) {
      return {
        action: 'reject',
        code: 'burned',
        reason:
          `Homebrew formula ${input.name} ${input.tag} was already published in ${input.tap} history (${entry.commit.slice(0, 12)}) with different content/checksums. ` +
          `Version ${input.version} is permanently burned. Fix: bump to the next version, cut a new immutable GitHub Release, and publish the new tag.`,
      }
    }
  }

  const historyDowngrade = checkHistoricalDowngrade(input)
  if (historyDowngrade) {
    return historyDowngrade
  }

  if (input.currentFormula !== undefined) {
    const currentVerdict = evaluateCurrentFormula(input, input.currentFormula)
    if (currentVerdict) {
      return currentVerdict
    }
  }

  if (input.historicalFormulasForVersion.length > 0) {
    return {
      action: 'reject',
      code: 'burned',
      reason:
        `Homebrew formula ${input.name} ${input.tag} was previously published and reverted in ${input.tap} history. ` +
        `Version ${input.version} is burned and cannot be re-published. Fix: bump to the next version, cut a new immutable GitHub Release, and publish the new tag.`,
    }
  }

  return { action: 'publish' }
}

export function verifyPublishedRelease(
  releaseRepo: string,
  tag: string,
  assets: readonly FormulaAsset[],
  release: PublishedReleaseInfo | undefined,
): void {
  if (!release || release.tagName !== tag) {
    throw new Error(
      `GitHub Release ${tag} does not exist in ${releaseRepo}. Cut and publish the immutable GitHub Release before publishing to Homebrew.`,
    )
  }
  if (release.isDraft !== false) {
    throw new Error(
      `GitHub Release ${tag} in ${releaseRepo} is still a DRAFT. Never publish a Homebrew formula pointing at an unpublished/mutable draft release.`,
    )
  }
  if (release.isImmutable === false) {
    throw new Error(
      `GitHub Release ${tag} in ${releaseRepo} is NOT immutable (isImmutable=false). Enable "Enforce immutable releases" on ${releaseRepo} (or the organization) before publishing to Homebrew so release assets cannot be mutated after checksums are pinned.`,
    )
  }
  if (assets.length > 0 && !Array.isArray(release.assets)) {
    throw new Error(
      `GitHub Release ${tag} in ${releaseRepo} returned no asset metadata; cannot verify release binaries.`,
    )
  }
  if (release.assets) {
    const byName = new Map(release.assets.map(asset => [asset.name, asset]))
    for (const asset of assets) {
      const remote = byName.get(asset.assetName)
      if (!remote) {
        throw new Error(
          `Release asset "${asset.assetName}" is missing from published GitHub Release ${releaseRepo}@${tag}.`,
        )
      }
      if (typeof remote.digest === 'string' && remote.digest.length > 0) {
        const match = /^sha256:([0-9a-f]{64})$/i.exec(remote.digest)
        if (!match) {
          throw new Error(
            `Release asset "${asset.assetName}" on ${releaseRepo}@${tag} has unparseable digest "${remote.digest}".`,
          )
        }
        if (match[1]!.toLowerCase() !== asset.sha256.toLowerCase()) {
          throw new Error(
            `SHA-256 mismatch for "${asset.assetName}" on immutable GitHub Release ${releaseRepo}@${tag}: expected ${asset.sha256}, release reports ${match[1]!.toLowerCase()}.`,
          )
        }
      }
    }
  }
}

export function assetUrl(
  releaseRepo: string,
  tag: string,
  assetName: string,
): string {
  return `https://github.com/${releaseRepo}/releases/download/${tag}/${assetName}`
}

export function platformAssetName(
  name: string,
  osName: 'macos' | 'linux',
  arch: 'arm' | 'intel',
): string {
  const suffix = arch === 'arm' ? 'arm64' : 'x86_64'
  return `${name}-${osName}-${suffix}`
}

export function parseAssetChecksums(
  name: string,
  pairs: string[],
): FormulaAsset[] {
  const assets: FormulaAsset[] = []
  const seenPlatforms = new Set<string>()
  for (const pair of pairs) {
    const eq = pair.indexOf('=')
    if (eq === -1) {
      throw new Error(
        `malformed --sha entry (want <platform>=<sha256>): ${pair}`,
      )
    }
    const platform = pair.slice(0, eq)
    const sha256 = pair.slice(eq + 1)
    if (!/^[0-9a-f]{64}$/.test(sha256)) {
      throw new Error(`malformed sha256 in --sha ${platform}=…`)
    }
    const [osPart, archPart] = platform.split('-')
    const osName =
      osPart === 'macos' ? 'macos' : osPart === 'linux' ? 'linux' : undefined
    const arch =
      archPart === 'arm' ? 'arm' : archPart === 'intel' ? 'intel' : undefined
    if (!osName || !arch) {
      throw new Error(
        `unknown --sha platform "${platform}" (want macos-arm|macos-intel|linux-arm|linux-intel)`,
      )
    }
    if (seenPlatforms.has(platform)) {
      throw new Error(`duplicate --sha platform "${platform}"`)
    }
    seenPlatforms.add(platform)
    assets.push({
      os: osName,
      arch,
      assetName: platformAssetName(name, osName, arch),
      sha256,
    })
  }
  return assets
}

function renderOsBlock(
  osName: 'macos' | 'linux',
  assets: FormulaAsset[],
  releaseRepo: string,
  tag: string,
): string {
  const lines = [`  on_${osName} do`]
  for (const arch of ['arm', 'intel'] as const) {
    const asset = assets.find(a => a.os === osName && a.arch === arch)
    if (!asset) {
      continue
    }
    lines.push(
      `    on_${arch} do`,
      `      url "${assetUrl(releaseRepo, tag, asset.assetName)}"`,
      `      sha256 "${asset.sha256}"`,
      `    end`,
    )
  }
  lines.push('  end')
  return lines.join('\n')
}

export function renderFormula(spec: FormulaSpec): string {
  const className = formulaClassName(spec.name)
  const blocks: string[] = []
  if (spec.assets.some(a => a.os === 'macos')) {
    blocks.push(renderOsBlock('macos', spec.assets, spec.releaseRepo, spec.tag))
  }
  if (spec.assets.some(a => a.os === 'linux')) {
    blocks.push(renderOsBlock('linux', spec.assets, spec.releaseRepo, spec.tag))
  }

  const caveats = spec.caveats
    ? `\n  def caveats\n    <<~EOS\n${spec.caveats
        .split(/\r?\n/)
        .map(l => `      ${l}`)
        .join('\n')}\n    EOS\n  end\n`
    : ''

  const testSnippet =
    spec.testSnippet ??
    `assert_match "", shell_output("#{bin}/${spec.name} --help")`

  return `class ${className} < Formula
  desc "${spec.desc}"
  homepage "${spec.homepage}"
  version "${spec.version}"
  license "${spec.license}"

${blocks.join('\n\n')}

  def install
    bin.install Dir["${spec.name}-*"].first => "${spec.name}"
  end
${caveats}
  test do
    ${testSnippet}
  end
end
`
}

export function buildSpec(
  name: string,
  tag: string,
  releaseRepo: string,
  shas: string[],
  options?: {
    caveats?: string | undefined
    desc?: string | undefined
    homepage?: string | undefined
    license?: string | undefined
  },
): FormulaSpec {
  return {
    assets: parseAssetChecksums(name, shas),
    caveats: options?.caveats,
    desc: options?.desc ?? `${name} — published by Vowen`,
    homepage: options?.homepage ?? `https://github.com/${releaseRepo}`,
    license: options?.license ?? 'MIT',
    name,
    releaseRepo,
    tag,
    version: tag.replace(/^v/, ''),
  }
}

function resolveDefaultRepo(root = process.cwd()): string | undefined {
  try {
    const url = execFileSync('git', ['config', '--get', 'remote.origin.url'], {
      cwd: root,
      encoding: 'utf8',
    }).trim()
    const match = url.match(/github\.com[:/]([^/]+\/[^/.]+)(?:\.git)?$/)
    return match?.[1]
  } catch {
    return undefined
  }
}

function createDefaultDeps(): PublishBrewDeps {
  return {
    exec: (cmd, args, options) => {
      if (options?.capture) {
        return execFileSync(cmd, [...args], {
          cwd: options.cwd,
          encoding: 'utf8',
          env: options.env,
          stdio: ['ignore', 'pipe', 'pipe'],
        })
      }
      execFileSync(cmd, [...args], {
        cwd: options?.cwd,
        env: options?.env,
        stdio: 'inherit',
      })
      return ''
    },
    existsSync,
    mkdirSync: (dirPath, options) => mkdirSync(dirPath, options),
    mkdtempSync,
    readFileSync: (filePath, encoding) => readFileSync(filePath, encoding),
    rmSync: (dirPath, options) => rmSync(dirPath, options),
    writeFileSync: (filePath, content, encoding) =>
      writeFileSync(filePath, content, encoding),
    log: msg => console.log(msg),
    writeStdout: text => {
      process.stdout.write(text)
    },
    env: process.env,
  }
}

function extractErrorText(error: unknown): string {
  if (error && typeof error === 'object') {
    const record = error as { stderr?: unknown; message?: unknown }
    if (typeof record.stderr === 'string' && record.stderr.trim().length > 0) {
      return record.stderr.trim()
    }
    if (Buffer.isBuffer(record.stderr) && record.stderr.length > 0) {
      return record.stderr.toString('utf8').trim()
    }
    if (typeof record.message === 'string') {
      return record.message.trim()
    }
  }
  return String(error)
}

function inspectPublishedRelease(
  releaseRepo: string,
  tag: string,
  deps: PublishBrewDeps,
): PublishedReleaseInfo | undefined {
  const releaseToken = deps.env['RELEASE_GH_TOKEN'] || deps.env['GH_TOKEN']
  const releaseEnv: NodeJS.ProcessEnv = { ...deps.env }
  if (releaseToken) {
    releaseEnv['GH_TOKEN'] = releaseToken
  }
  const viewRelease = (fields: string): PublishedReleaseInfo => {
    const raw = deps.exec(
      'gh',
      ['release', 'view', tag, '--repo', releaseRepo, '--json', fields],
      { capture: true, env: releaseEnv },
    )
    return JSON.parse(raw) as PublishedReleaseInfo
  }
  try {
    return viewRelease('tagName,isDraft,isImmutable,assets')
  } catch (error) {
    const detail = extractErrorText(error)
    if (/unknown json field/i.test(detail)) {
      try {
        return viewRelease('tagName,isDraft,assets')
      } catch (fallbackError) {
        const fallbackDetail = extractErrorText(fallbackError)
        if (/release not found|\b404\b/i.test(fallbackDetail)) {
          return undefined
        }
        throw new Error(
          `Failed to inspect GitHub Release ${tag} in ${releaseRepo}: ${fallbackDetail}`,
        )
      }
    }
    if (/release not found|\b404\b/i.test(detail)) {
      return undefined
    }
    throw new Error(
      `Failed to inspect GitHub Release ${tag} in ${releaseRepo}: ${detail}`,
    )
  }
}

function updateHighestVersion(
  currentHighest: string | undefined,
  candidate: string | undefined,
): string | undefined {
  if (!candidate || !SEMVER_RE.test(candidate)) {
    return currentHighest
  }
  if (currentHighest === undefined) {
    return candidate
  }
  return compareSemver(candidate, currentHighest) > 0
    ? candidate
    : currentHighest
}

function inspectFormulaHistory(
  workdir: string,
  formulaRelPath: string,
  version: string,
  initialHighest: string | undefined,
  deps: PublishBrewDeps,
): {
  historicalFormulasForVersion: HistoricalFormulaEntry[]
  highestPublishedVersion: string | undefined
} {
  const historicalFormulasForVersion: HistoricalFormulaEntry[] = []
  let highestPublishedVersion = initialHighest
  try {
    const logOut = deps
      .exec('git', ['log', '--format=%H', '--', formulaRelPath], {
        cwd: workdir,
        capture: true,
      })
      .trim()
    const commits = logOut ? logOut.split(/\r?\n/).filter(Boolean) : []
    for (const commit of commits) {
      try {
        const content = deps.exec(
          'git',
          ['show', `${commit}:${formulaRelPath}`],
          { cwd: workdir, capture: true },
        )
        const histVersion = extractFormulaVersion(content)
        highestPublishedVersion = updateHighestVersion(
          highestPublishedVersion,
          histVersion,
        )
        if (
          histVersion !== undefined &&
          (histVersion === version ||
            compareSemverSafe(histVersion, version) === 0)
        ) {
          historicalFormulasForVersion.push({ commit, content })
        }
      } catch {
        // Commit deleted Formula/<name>.rb; skip
      }
    }
  } catch {
    // Empty repo or no commits yet
  }
  return { historicalFormulasForVersion, highestPublishedVersion }
}

function inspectHighestTapTagVersion(
  workdir: string,
  name: string,
  initialHighest: string | undefined,
  deps: PublishBrewDeps,
): string | undefined {
  let highest = initialHighest
  try {
    const tagPrefix = `${name}-v`
    const tagsOut = deps
      .exec('git', ['tag', '-l', `${tagPrefix}*`], {
        cwd: workdir,
        capture: true,
      })
      .trim()
    const matchingTags = tagsOut ? tagsOut.split(/\r?\n/).filter(Boolean) : []
    for (const existingTag of matchingTags) {
      if (existingTag.startsWith(tagPrefix)) {
        highest = updateHighestVersion(
          highest,
          existingTag.slice(tagPrefix.length),
        )
      }
    }
  } catch {
    // No tags or git tag query failed
  }
  return highest
}

function inspectTapState(
  workdir: string,
  name: string,
  tag: string,
  version: string,
  deps: PublishBrewDeps,
): Pick<
  TapImmutabilityInput,
  | 'currentFormula'
  | 'historicalFormulasForVersion'
  | 'highestPublishedVersion'
  | 'existingTapTagCommit'
  | 'existingTapTagFormula'
> {
  const formulaRelPath = `Formula/${name}.rb`
  const formulaAbsPath = path.join(workdir, formulaRelPath)
  const currentFormula = deps.existsSync(formulaAbsPath)
    ? deps.readFileSync(formulaAbsPath, 'utf8')
    : undefined

  const initialHighest = updateHighestVersion(
    undefined,
    currentFormula ? extractFormulaVersion(currentFormula) : undefined,
  )
  const history = inspectFormulaHistory(
    workdir,
    formulaRelPath,
    version,
    initialHighest,
    deps,
  )
  const highestPublishedVersion = inspectHighestTapTagVersion(
    workdir,
    name,
    history.highestPublishedVersion,
    deps,
  )

  const tapTag = formulaTapTag(name, tag)
  let existingTapTagCommit: string | undefined
  let existingTapTagFormula: string | undefined
  try {
    const commit = deps
      .exec(
        'git',
        ['rev-parse', '-q', '--verify', `refs/tags/${tapTag}^{commit}`],
        { cwd: workdir, capture: true },
      )
      .trim()
    if (commit) {
      existingTapTagCommit = commit
      try {
        existingTapTagFormula = deps.exec(
          'git',
          ['show', `${tapTag}:${formulaRelPath}`],
          { cwd: workdir, capture: true },
        )
      } catch {
        existingTapTagFormula = undefined
      }
    }
  } catch {
    existingTapTagCommit = undefined
  }

  return {
    currentFormula,
    historicalFormulasForVersion: history.historicalFormulasForVersion,
    highestPublishedVersion,
    existingTapTagCommit,
    existingTapTagFormula,
  }
}

function stageTapPr(
  workdir: string,
  options: PublishBrewOptions & { tap: string },
  formula: string,
  deps: PublishBrewDeps,
): void {
  const branch = `brew/${options.name}-${options.tag}`
  let remoteBranchExists = false
  try {
    const remoteRef = deps
      .exec('git', ['ls-remote', '--heads', 'origin', branch], {
        cwd: workdir,
        capture: true,
      })
      .trim()
    remoteBranchExists = remoteRef.length > 0
  } catch {
    remoteBranchExists = false
  }
  if (remoteBranchExists) {
    deps.exec('git', ['fetch', 'origin', branch], { cwd: workdir })
    let existingBranchFormula: string | undefined
    try {
      existingBranchFormula = deps.exec(
        'git',
        ['show', `FETCH_HEAD:Formula/${options.name}.rb`],
        { cwd: workdir, capture: true },
      )
    } catch {
      existingBranchFormula = undefined
    }
    if (existingBranchFormula !== formula) {
      throw new Error(
        `Staged PR branch "${branch}" already exists on ${options.tap} with different formula content. ` +
          `Refusing to force-overwrite a staged release branch. Inspect/close the existing PR branch intentionally or bump to the next version.`,
      )
    }
  } else {
    deps.exec('git', ['checkout', '-b', branch], { cwd: workdir })
    deps.writeFileSync(
      path.join(workdir, 'Formula', `${options.name}.rb`),
      formula,
      'utf8',
    )
    deps.exec('git', ['add', `Formula/${options.name}.rb`], { cwd: workdir })
    deps.exec('git', ['commit', '-m', `${options.name} ${options.tag}`], {
      cwd: workdir,
    })
    deps.exec('git', ['push', '-u', 'origin', branch], { cwd: workdir })
  }
  const existingPr = deps
    .exec(
      'gh',
      [
        'pr',
        'list',
        '--repo',
        options.tap,
        '--head',
        branch,
        '--state',
        'open',
        '--json',
        'url',
      ],
      { cwd: workdir, capture: true },
    )
    .trim()
  if (existingPr === '[]' || existingPr === '') {
    deps.exec(
      'gh',
      [
        'pr',
        'create',
        '--repo',
        options.tap,
        '--base',
        'main',
        '--head',
        branch,
        '--title',
        `${options.name} ${options.tag}`,
        '--body',
        [
          `Update Homebrew formula for \`${options.name}\` \`${options.tag}\` from immutable GitHub Release \`${options.releaseRepo}@${options.tag}\`.`,
          '',
          '> **Point of no return:** Merging this PR publishes this version permanently to the Homebrew tap. Never overwrite or force-push a published version; if a fix is needed after merge, burn `' +
            options.tag +
            '` and cut the next version bump.',
        ].join('\n'),
      ],
      { cwd: workdir },
    )
  }
  deps.log(
    `Opened/verified staged PR for Formula/${options.name}.rb (${options.tag}) in ${options.tap}`,
  )
}

function pushTapDirect(
  workdir: string,
  options: PublishBrewOptions & { tap: string },
  formula: string,
  tapTag: string,
  deps: PublishBrewDeps,
): void {
  deps.writeFileSync(
    path.join(workdir, 'Formula', `${options.name}.rb`),
    formula,
    'utf8',
  )
  deps.exec('git', ['add', `Formula/${options.name}.rb`], { cwd: workdir })
  deps.exec('git', ['commit', '-m', `${options.name} ${options.tag}`], {
    cwd: workdir,
  })
  deps.exec('git', ['push', 'origin', 'main'], { cwd: workdir })
  deps.exec(
    'git',
    ['tag', '-a', tapTag, '-m', `${options.name} ${options.tag}`],
    { cwd: workdir },
  )
  deps.exec('git', ['push', 'origin', tapTag], { cwd: workdir })
  deps.log(
    `Formula/${options.name}.rb pushed to ${options.tap} and permanently marked with immutable tag ${tapTag}`,
  )
}

function validatePublishBrewOptions(options: PublishBrewOptions): void {
  if (!options.name || !options.tag || !options.releaseRepo) {
    throw new Error('--name, --tag, and --release-repo are required')
  }
  if (!FORMULA_NAME_RE.test(options.name)) {
    throw new Error(
      `--name must match ${FORMULA_NAME_RE.source}, got "${options.name}"`,
    )
  }
  if (!TAG_SEMVER_RE.test(options.tag)) {
    throw new Error(`--tag must look like vX.Y.Z, got "${options.tag}"`)
  }
  if (!GITHUB_REPO_RE.test(options.releaseRepo)) {
    throw new Error(
      `--release-repo must be in owner/repo format, got "${options.releaseRepo}"`,
    )
  }
  if (options.tap !== undefined && !GITHUB_REPO_RE.test(options.tap)) {
    throw new Error(`--tap must be in owner/repo format, got "${options.tap}"`)
  }
  if (options.shas.length === 0) {
    throw new Error('at least one --sha <platform>=<hex> is required')
  }
}

export async function publishBrew(
  options: PublishBrewOptions,
  deps: PublishBrewDeps = createDefaultDeps(),
): Promise<{ formula: string; action: 'render' | 'noop' | 'pr' | 'push' }> {
  validatePublishBrewOptions(options)

  const spec = buildSpec(
    options.name,
    options.tag,
    options.releaseRepo,
    options.shas,
    {
      caveats: options.caveats,
      desc: options.desc,
      homepage: options.homepage,
      license: options.license,
    },
  )
  const formula = renderFormula(spec)

  if (options.formulaFile) {
    const attestedFormula = deps.readFileSync(options.formulaFile, 'utf8')
    if (attestedFormula !== formula) {
      throw new Error(
        `Attested formula file "${options.formulaFile}" does not match the freshly rendered formula for ${options.name} ${options.tag}. Refusing to publish mismatched bytes.`,
      )
    }
  }

  if (options.out) {
    deps.writeFileSync(options.out, formula, 'utf8')
  }

  if (!options.apply || !options.tap) {
    if (!options.out) {
      deps.writeStdout(formula)
    }
    return { formula, action: 'render' }
  }

  const releaseInfo = inspectPublishedRelease(
    options.releaseRepo,
    options.tag,
    deps,
  )
  verifyPublishedRelease(
    options.releaseRepo,
    options.tag,
    spec.assets,
    releaseInfo,
  )

  const tapOptions = { ...options, tap: options.tap }
  const workdir = deps.mkdtempSync(path.join(os.tmpdir(), 'brew-tap-'))
  try {
    deps.exec('git', [
      'clone',
      `https://github.com/${tapOptions.tap}.git`,
      workdir,
    ])
    deps.mkdirSync(path.join(workdir, 'Formula'), { recursive: true })

    const tapState = inspectTapState(
      workdir,
      options.name,
      options.tag,
      spec.version,
      deps,
    )
    const verdict = evaluateTapImmutability({
      name: options.name,
      tag: options.tag,
      version: spec.version,
      tap: tapOptions.tap,
      newFormula: formula,
      ...tapState,
    })
    if (verdict.action === 'reject') {
      throw new Error(verdict.reason)
    }

    const tapTag = formulaTapTag(options.name, options.tag)
    if (verdict.action === 'noop') {
      if (!options.pr && verdict.needsTag) {
        deps.exec(
          'git',
          ['tag', '-a', tapTag, '-m', `${options.name} ${options.tag}`],
          { cwd: workdir },
        )
        deps.exec('git', ['push', 'origin', tapTag], { cwd: workdir })
        deps.log(
          `Formula/${options.name}.rb already current in ${tapOptions.tap}; created missing immutable marker tag ${tapTag}`,
        )
      } else {
        deps.log(
          `Formula/${options.name}.rb at ${options.tag} is already published and identical in ${tapOptions.tap}`,
        )
      }
      return { formula, action: 'noop' }
    }

    if (options.pr) {
      stageTapPr(workdir, tapOptions, formula, deps)
      return { formula, action: 'pr' }
    }

    pushTapDirect(workdir, tapOptions, formula, tapTag, deps)
    return { formula, action: 'push' }
  } finally {
    deps.rmSync(workdir, { recursive: true, force: true })
  }
}

function readLocalPackageMeta(root: string): {
  name: string
  version: string
  binName?: string | undefined
} {
  try {
    const pkg = JSON.parse(
      readFileSync(path.join(root, 'package.json'), 'utf8'),
    ) as {
      name?: unknown
      version?: unknown
      bin?: unknown
    }
    const version =
      typeof pkg.version === 'string' && pkg.version ? pkg.version : '0.0.0'
    const rawName = typeof pkg.name === 'string' ? pkg.name : ''
    let binName: string | undefined
    if (typeof pkg.bin === 'string' && rawName) {
      binName = rawName.replace(/^@[^/]+\//, '')
    } else if (pkg.bin && typeof pkg.bin === 'object') {
      const firstKey = Object.keys(pkg.bin as Record<string, unknown>)[0]
      if (firstKey) {
        binName = firstKey
      }
    }
    return {
      name: binName ?? (rawName.replace(/^@[^/]+\//, '') || 'app'),
      version,
      binName,
    }
  } catch {
    return { name: 'app', version: '0.0.0' }
  }
}

function handleMetaArgs(
  argv: readonly string[],
  root = process.cwd(),
): boolean {
  const normalized = argv[0] === '--' ? argv.slice(1) : argv
  const doubleDash = normalized.indexOf('--')
  const control = doubleDash >= 0 ? normalized.slice(0, doubleDash) : normalized
  const wantsDescribe = control.includes('--describe')
  const wantsHelp = control.includes('-h') || control.includes('--help')
  if (!wantsDescribe && !wantsHelp) {
    return false
  }
  const json = control.includes('--json')
  const meta = readLocalPackageMeta(root)
  const payload = {
    name: path.basename(fileURLToPath(import.meta.url)),
    version: meta.version,
    description: SCRIPT_META.describe,
    category: SCRIPT_META.category,
    tags: [...SCRIPT_META.tags],
    examples: [...SCRIPT_META.examples],
    npmScript: SCRIPT_META.npmScript,
    help: SCRIPT_META.help,
    json: SCRIPT_META.json,
  }
  const text = wantsDescribe
    ? SCRIPT_META.describe
    : `${SCRIPT_META.describe}\n\n${SCRIPT_META.help}`
  process.stdout.write(`${json ? JSON.stringify(payload) : text}\n`)
  return true
}

function readDispatchDefaults(
  root: string,
  readText: (filePath: string) => string,
): { pkgName: string; pkgVersion: string } {
  try {
    const pkg = JSON.parse(readText(path.join(root, 'package.json'))) as {
      name?: unknown
      version?: unknown
      bin?: unknown
    }
    const pkgVersion =
      typeof pkg.version === 'string' && pkg.version ? pkg.version : '0.0.0'
    const rawName = typeof pkg.name === 'string' ? pkg.name : ''
    const binKey =
      pkg.bin && typeof pkg.bin === 'object'
        ? Object.keys(pkg.bin as Record<string, unknown>)[0]
        : undefined
    return {
      pkgName: binKey || rawName.replace(/^@[^/]+\//, '') || 'app',
      pkgVersion,
    }
  } catch {
    return { pkgName: 'app', pkgVersion: '0.0.0' }
  }
}

function validateDispatchTarget(
  name: string,
  tag: string,
  repo: string,
  tap: string | undefined,
): void {
  if (!FORMULA_NAME_RE.test(name)) {
    throw new Error(
      `--name must match ${FORMULA_NAME_RE.source}, got "${name}"`,
    )
  }
  if (!TAG_SEMVER_RE.test(tag)) {
    throw new Error(`--tag must look like vX.Y.Z, got "${tag}"`)
  }
  if (!GITHUB_REPO_RE.test(repo)) {
    throw new Error(
      `--release-repo must be in owner/repo format, got "${repo}"`,
    )
  }
  if (tap !== undefined && !GITHUB_REPO_RE.test(tap)) {
    throw new Error(`--tap must be in owner/repo format, got "${tap}"`)
  }
}

function buildDispatchGhArgs(params: {
  workflow: string
  repo: string
  ref: string
  tag: string
  name: string
  mode: 'pr' | 'push'
  dryRun: boolean
  tap?: string | undefined
}): string[] {
  const args = [
    'workflow',
    'run',
    params.workflow,
    '--repo',
    params.repo,
    '--ref',
    params.ref,
    '-f',
    `tag=${params.tag}`,
    '-f',
    `name=${params.name}`,
    '-f',
    `mode=${params.mode}`,
    '-f',
    `dry_run=${String(params.dryRun)}`,
  ]
  if (params.tap) {
    args.push('-f', `tap=${params.tap}`)
  }
  return args
}

function parseDispatchMode(rawMode: string | undefined): 'pr' | 'push' {
  if (rawMode === undefined || rawMode === 'pr') {
    return 'pr'
  }
  if (rawMode === 'push') {
    return 'push'
  }
  throw new Error(`--mode must be "pr" or "push", got "${rawMode}"`)
}

export function dispatchPublishBrew(
  options: DispatchPublishBrewOptions = {},
  deps: DispatchPublishBrewDeps = {},
): DispatchPublishBrewResult {
  const root = options.root ?? process.cwd()
  const readText = deps.readText ?? (p => readFileSync(p, 'utf8'))
  const run =
    deps.run ??
    ((cmd, cmdArgs, cwd) =>
      execFileSync(cmd, [...cmdArgs], { cwd, encoding: 'utf8', stdio: 'pipe' }))
  const defaults = readDispatchDefaults(root, readText)
  const name = options.name || defaults.pkgName
  const tag = options.tag || `v${defaults.pkgVersion}`
  const repo = options.releaseRepo || resolveDefaultRepo(root) || 'owner/repo'
  const ref = options.ref || 'main'
  const mode = parseDispatchMode(options.mode)
  const dryRun = options.dryRun === true
  const workflowDryRun = options.workflowDryRun ?? (dryRun || !options.tap)
  const workflow = 'publish-brew.yml'

  validateDispatchTarget(name, tag, repo, options.tap)
  const ghArgs = buildDispatchGhArgs({
    workflow,
    repo,
    ref,
    tag,
    name,
    mode,
    dryRun: workflowDryRun,
    tap: options.tap,
  })
  if (!dryRun) {
    run('gh', ghArgs, root)
  }
  const result: DispatchPublishBrewResult = {
    ok: true,
    verdict: dryRun ? 'dry-run' : 'dispatched',
    dryRun,
    workflowDryRun,
    workflow,
    repo,
    ref,
    name,
    tag,
    mode,
    plannedCommand: ['gh', ...ghArgs],
  }
  return options.tap ? { ...result, tap: options.tap } : result
}

async function runSetupSubcommand(args: readonly string[]): Promise<void> {
  const filteredArgs = args.filter(
    (arg, index) => !(index === 0 && arg === 'setup') && arg !== '--setup',
  )
  const setupPath = './setup-brew.mts'
  const { main: setupMain } = (await import(setupPath)) as {
    main: (args: string[]) => Promise<void>
  }
  await setupMain(filteredArgs)
}

function writeDispatchResult(
  result: DispatchPublishBrewResult,
  json: boolean,
): void {
  if (json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return
  }
  const message = result.dryRun
    ? `Dry-run publish-brew plan for ${result.name} ${result.tag}: ${result.plannedCommand.join(' ')}\n`
    : `Dispatched ${result.workflow} for ${result.name} ${result.tag} on ${result.repo}@${result.ref} (dry_run=${String(result.workflowDryRun)}).\n`
  process.stdout.write(message)
}

function parseCliValues(args: string[]) {
  return parseArgs({
    args,
    options: {
      apply: { default: false, type: 'boolean' },
      caveats: { type: 'string' },
      desc: { type: 'string' },
      dispatch: { default: false, type: 'boolean' },
      'dry-run': { default: false, type: 'boolean' },
      'formula-file': { type: 'string' },
      homepage: { type: 'string' },
      json: { default: false, type: 'boolean' },
      license: { default: 'MIT', type: 'string' },
      mode: { default: 'pr', type: 'string' },
      name: { type: 'string' },
      out: { type: 'string' },
      pr: { default: false, type: 'boolean' },
      ref: { type: 'string' },
      'release-repo': { type: 'string' },
      sha: { default: [], multiple: true, type: 'string' },
      tag: { type: 'string' },
      tap: { type: 'string' },
      'workflow-dry-run': { default: false, type: 'boolean' },
    },
    strict: true,
  }).values
}

function buildPublishOptions(
  values: ReturnType<typeof parseCliValues>,
  shas: string[],
  dryRun: boolean,
): PublishBrewOptions {
  return {
    apply: !dryRun && values.apply,
    caveats: values.caveats,
    desc: values.desc,
    formulaFile: values['formula-file'],
    homepage: values.homepage,
    license: values.license,
    name: values.name ?? '',
    out: values.out,
    pr: values.pr,
    releaseRepo: values['release-repo'] ?? resolveDefaultRepo() ?? '',
    shas,
    tag: values.tag ?? '',
    tap: values.tap,
  }
}

function hasRenderOrApplyFlag(
  values: ReturnType<typeof parseCliValues>,
  shas: readonly string[],
): boolean {
  return (
    shas.length > 0 ||
    values.apply ||
    values.pr ||
    values.out !== undefined ||
    values['formula-file'] !== undefined ||
    values.desc !== undefined ||
    values.homepage !== undefined ||
    values.caveats !== undefined
  )
}

export async function main(argv = process.argv.slice(2)): Promise<void> {
  if (handleMetaArgs(argv)) {
    return
  }
  const normalized = argv[0] === '--' ? argv.slice(1) : argv
  if (normalized[0] === 'setup' || normalized.includes('--setup')) {
    await runSetupSubcommand(normalized)
    return
  }
  const values = parseCliValues(normalized)
  const shas = values.sha ?? []
  const dryRun = values['dry-run']
  if (values.dispatch || !hasRenderOrApplyFlag(values, shas)) {
    const result = dispatchPublishBrew({
      name: values.name,
      tag: values.tag,
      releaseRepo: values['release-repo'],
      tap: values.tap,
      mode: parseDispatchMode(values.mode),
      ref: values.ref,
      dryRun,
      workflowDryRun: values['workflow-dry-run'] ? true : undefined,
    })
    writeDispatchResult(result, values.json)
    return
  }
  const result = await publishBrew(buildPublishOptions(values, shas, dryRun))
  if (values.json) {
    process.stdout.write(
      `${JSON.stringify({ ok: true, dryRun, ...result }, null, 2)}\n`,
    )
  }
}

if (
  process.argv[1] &&
  pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url
) {
  try {
    await main()
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (process.argv.slice(2).includes('--json')) {
      process.stdout.write(
        `${JSON.stringify({ ok: false, error: message }, null, 2)}\n`,
      )
    } else {
      console.error(message)
    }
    process.exitCode = 1
  }
}
