// max-file-lines: pure-domain-engine: cohesive Homebrew formula renderer, SemVer comparator, and tap immutability evaluator.
/**
 * @file Pure Homebrew formula rendering, SemVer comparison, release asset
 *   digest verification, and tap immutability / burn-forward evaluation for
 *   `publish-brew.mts`.
 */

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

export const SEMVER_RE =
  /^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/
export const TAG_SEMVER_RE =
  /^v(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/
export const FORMULA_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/
export const GITHUB_REPO_RE = /^[\w.-]+\/[\w.-]+$/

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

export function compareSemverSafe(a: string, b: string): number | undefined {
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
