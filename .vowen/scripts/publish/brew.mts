#!/usr/bin/env node
// max-file-lines: cli-orchestrator: cohesive Homebrew tap git/PR publishing, workflow dispatch, and CLI runner.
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

import {
  dispatchPublishBrew,
  parseDispatchMode,
  resolveDefaultRepo,
  writeDispatchResult,
} from './publish-brew-dispatch.mts'
import type {
  DispatchPublishBrewDeps,
  DispatchPublishBrewOptions,
  DispatchPublishBrewResult,
} from './publish-brew-dispatch.mts'
import {
  FORMULA_NAME_RE,
  GITHUB_REPO_RE,
  SEMVER_RE,
  TAG_SEMVER_RE,
  assetUrl,
  buildSpec,
  compareSemver,
  compareSemverSafe,
  evaluateTapImmutability,
  extractFormulaVersion,
  formulaClassName,
  formulaTapTag,
  parseAssetChecksums,
  platformAssetName,
  renderFormula,
  verifyPublishedRelease,
} from './publish-brew-formula.mts'
import type {
  FormulaAsset,
  FormulaSpec,
  HistoricalFormulaEntry,
  PublishedReleaseAsset,
  PublishedReleaseInfo,
  TapImmutabilityInput,
  TapImmutabilityVerdict,
} from './publish-brew-formula.mts'

export {
  assetUrl,
  buildSpec,
  compareSemver,
  dispatchPublishBrew,
  evaluateTapImmutability,
  extractFormulaVersion,
  formulaClassName,
  formulaTapTag,
  parseAssetChecksums,
  platformAssetName,
  renderFormula,
  verifyPublishedRelease,
}
export type {
  DispatchPublishBrewDeps,
  DispatchPublishBrewOptions,
  DispatchPublishBrewResult,
  FormulaAsset,
  FormulaSpec,
  HistoricalFormulaEntry,
  PublishedReleaseAsset,
  PublishedReleaseInfo,
  TapImmutabilityInput,
  TapImmutabilityVerdict,
}

export const SCRIPT_META = {
  describe:
    'Render and publish an immutable Homebrew formula from a published GitHub Release, or dispatch publish-brew.yml locally.',
  help: [
    'Usage:',
    '  pnpm run publish:brew [--tag <vX.Y.Z>] [--name <formula>] [--tap <owner/repo>] [--mode <pr|push>] [--dry-run] [--json]',
    '  node packages/ship/scripts/publish-brew.mts --name <formula> --tag <vX.Y.Z> --release-repo <owner/repo> --sha <platform>=<hex> [--out <file>] [--tap <owner/repo>] [--pr] [--apply]',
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
  mutates: true,
  tags: ['publish', 'brew', 'homebrew', 'formula', 'tap', 'release'],
  examples: [
    'pnpm run publish:brew --dry-run --json',
    'pnpm run publish:brew -- --tap aiahpkg/homebrew-tap --dry-run --json',
  ],
  npmScript: 'publish:brew',
  json: 'native',
  intents: [
    'publish homebrew formula',
    'publish brew formula',
    'render homebrew formula',
    'update homebrew tap',
  ],
  replaces: ['brew bump-formula-pr'],
  recipes: [
    {
      intent: 'preview homebrew formula publish dry run',
      args: ['--dry-run', '--json'],
      mutates: false,
      describe: 'Preview Homebrew formula dispatch without mutating tap',
    },
  ],
} as const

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
