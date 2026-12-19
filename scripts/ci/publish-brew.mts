/**
 * @file CI helper for `.github/workflows/publish-brew.yml`. Keeps workflow
 *   steps thin (`<= 10` lines per run block) while enforcing Vowen's
 *   immutable-release, fail-closed, and attested-formula invariants.
 */

import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  rmSync,
} from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

const TAG_SEMVER_RE =
  /^v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/
const FORMULA_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/
const GITHUB_REPO_RE = /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/

export const BREW_PLATFORM_PAIRS = [
  ['macos-arm', 'macos-arm64'],
  ['macos-intel', 'macos-x86_64'],
  ['linux-arm', 'linux-arm64'],
  ['linux-intel', 'linux-x86_64'],
] as const

export interface PublishBrewCiDeps {
  readonly exec?:
    | ((
        cmd: string,
        args: readonly string[],
        options?: {
          cwd?: string | undefined
          env?: NodeJS.ProcessEnv | undefined
          inherit?: boolean | undefined
        },
      ) => string)
    | undefined
}

function defaultExec(
  cmd: string,
  args: readonly string[],
  options?: {
    cwd?: string | undefined
    env?: NodeJS.ProcessEnv | undefined
    inherit?: boolean | undefined
  },
): string {
  if (options?.inherit) {
    execFileSync(cmd, [...args], {
      cwd: options.cwd,
      env: options.env,
      stdio: 'inherit',
    })
    return ''
  }
  return execFileSync(cmd, [...args], {
    cwd: options?.cwd,
    env: options?.env,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  })
}

export function validateBrewInputs(params: {
  readonly tag: string
  readonly name: string
  readonly tap?: string | undefined
  readonly repo?: string | undefined
}): void {
  if (!TAG_SEMVER_RE.test(params.tag)) {
    throw new Error(
      `tag must be a valid SemVer tag (vX.Y.Z), got "${params.tag}"`,
    )
  }
  if (!FORMULA_NAME_RE.test(params.name)) {
    throw new Error(
      `name must match ${FORMULA_NAME_RE.source}, got "${params.name}"`,
    )
  }
  if (params.tap && !GITHUB_REPO_RE.test(params.tap)) {
    throw new Error(`tap must be in owner/repo format, got "${params.tap}"`)
  }
  if (params.repo !== undefined && !GITHUB_REPO_RE.test(params.repo)) {
    throw new Error(`repo must be in owner/repo format, got "${params.repo}"`)
  }
}

export function parseTapCoordinates(tap: string): {
  readonly owner: string
  readonly repo: string
} {
  if (!GITHUB_REPO_RE.test(tap)) {
    throw new Error(`tap must be in owner/repo format, got "${tap}"`)
  }
  const slash = tap.indexOf('/')
  return {
    owner: tap.slice(0, slash),
    repo: tap.slice(slash + 1),
  }
}

export function collectPlatformShaArgs(
  assetsDir: string,
  name: string,
): string[] {
  const shaArgs: string[] = []
  for (const [plat, suffix] of BREW_PLATFORM_PAIRS) {
    const file = path.join(assetsDir, `${name}-${suffix}`)
    if (existsSync(file)) {
      const hex = createHash('sha256').update(readFileSync(file)).digest('hex')
      shaArgs.push('--sha', `${plat}=${hex}`)
    }
  }
  if (shaArgs.length === 0) {
    throw new Error(
      `No platform binary assets matching ${name}-* found in ${assetsDir}`,
    )
  }
  return shaArgs
}

function extractStderr(error: unknown): string {
  if (error && typeof error === 'object') {
    const rec = error as { stderr?: unknown; message?: unknown }
    if (typeof rec.stderr === 'string' && rec.stderr.trim()) {
      return rec.stderr.trim()
    }
    if (Buffer.isBuffer(rec.stderr) && rec.stderr.length > 0) {
      return rec.stderr.toString('utf8').trim()
    }
    if (typeof rec.message === 'string') {
      return rec.message.trim()
    }
  }
  return String(error)
}

function fetchReleaseMetadata(
  exec: NonNullable<PublishBrewCiDeps['exec']>,
  repo: string,
  tag: string,
  env: NodeJS.ProcessEnv,
): { tagName?: unknown; isDraft?: unknown; isImmutable?: unknown } {
  let raw: string
  try {
    raw = exec(
      'gh',
      [
        'release',
        'view',
        tag,
        '--repo',
        repo,
        '--json',
        'tagName,isDraft,isImmutable',
      ],
      { env },
    )
  } catch (error) {
    if (!/unknown json field/i.test(extractStderr(error))) {
      throw error
    }
    raw = exec(
      'gh',
      ['release', 'view', tag, '--repo', repo, '--json', 'tagName,isDraft'],
      { env },
    )
  }
  return JSON.parse(raw) as {
    tagName?: unknown
    isDraft?: unknown
    isImmutable?: unknown
  }
}

function assertReleaseImmutable(
  tag: string,
  data: { tagName?: unknown; isDraft?: unknown; isImmutable?: unknown },
): boolean | string {
  if (data.tagName !== tag) {
    throw new Error(
      `Release tag mismatch: expected ${tag}, got ${String(data.tagName)}`,
    )
  }
  if (data.isDraft !== false) {
    throw new Error(
      `GitHub Release ${tag} is still a DRAFT. Publish the immutable release before running publish-brew.`,
    )
  }
  if (data.isImmutable === false) {
    throw new Error(
      `GitHub Release ${tag} is NOT immutable (isImmutable=false). Enable Enforce immutable releases before running publish-brew.`,
    )
  }
  return typeof data.isImmutable === 'boolean' ? data.isImmutable : 'unknown'
}

function readPackageFormulaMeta(root: string): {
  readonly desc: string
  readonly license: string
} {
  const fallback = {
    desc: 'Local on-device AI CLI for Node and bare-metal inference',
    license: 'MIT',
  }
  try {
    const pkg = JSON.parse(
      readFileSync(path.join(root, 'package.json'), 'utf8'),
    ) as { description?: unknown; license?: unknown }
    return {
      desc:
        typeof pkg.description === 'string' && pkg.description.trim()
          ? pkg.description.trim()
          : fallback.desc,
      license:
        typeof pkg.license === 'string' && pkg.license.trim()
          ? pkg.license.trim()
          : fallback.license,
    }
  } catch {
    return fallback
  }
}

export function verifyImmutableReleaseStep(
  env: NodeJS.ProcessEnv = process.env,
  options: { readonly dryRun?: boolean | undefined } = {},
  deps: PublishBrewCiDeps = {},
): {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly repo: string
  readonly tag: string
  readonly name: string
  readonly isImmutable?: boolean | string | undefined
} {
  const repo = env['REPO'] ?? env['GITHUB_REPOSITORY'] ?? 'aiahpkg/aiah'
  const tag = env['TAG'] ?? (options.dryRun ? 'v0.0.0' : '')
  const name = env['NAME'] ?? 'aiah'
  const tap = env['TAP'] || undefined
  validateBrewInputs({ tag, name, tap, repo })
  if (options.dryRun) {
    return { ok: true, dryRun: true, repo, tag, name }
  }
  const exec = deps.exec ?? defaultExec
  const refRaw = exec('gh', ['api', `/repos/${repo}/git/ref/tags/${tag}`], {
    env,
  })
  const refData = JSON.parse(refRaw) as { ref?: unknown } | unknown[]
  const expectedRef = `refs/tags/${tag}`
  if (Array.isArray(refData) || refData.ref !== expectedRef) {
    throw new Error(
      `Exact git tag ref ${expectedRef} does not exist on origin.`,
    )
  }
  const data = fetchReleaseMetadata(exec, repo, tag, env)
  const isImmutable = assertReleaseImmutable(tag, data)
  return { ok: true, dryRun: false, repo, tag, name, isImmutable }
}

export function renderFormulaStep(
  env: NodeJS.ProcessEnv = process.env,
  options: {
    readonly dryRun?: boolean | undefined
    readonly root?: string | undefined
  } = {},
  deps: PublishBrewCiDeps = {},
): {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly formulaPath: string
  readonly assetsDir: string
} {
  const root = options.root ?? REPO_ROOT
  const repo = env['REPO'] ?? env['GITHUB_REPOSITORY'] ?? 'aiahpkg/aiah'
  const tag = env['TAG'] ?? (options.dryRun ? 'v0.0.0' : '')
  const name = env['NAME'] ?? 'aiah'
  const assetsDir = env['BREW_ASSETS_DIR'] ?? '/tmp/brew-assets'
  const formulaPath = path.join(assetsDir, `${name}.rb`)
  validateBrewInputs({ tag, name, repo })
  if (options.dryRun) {
    return { ok: true, dryRun: true, formulaPath, assetsDir }
  }
  const exec = deps.exec ?? defaultExec
  const pkgMeta = readPackageFormulaMeta(root)
  rmSync(assetsDir, { recursive: true, force: true })
  mkdirSync(assetsDir, { recursive: true })
  exec(
    'gh',
    [
      'release',
      'download',
      tag,
      '--repo',
      repo,
      '--dir',
      assetsDir,
      '--pattern',
      `${name}-*`,
    ],
    { cwd: root, env, inherit: true },
  )
  const shaArgs = collectPlatformShaArgs(assetsDir, name)
  exec(
    process.execPath,
    [
      '.vowen/scripts/publish/brew.mts',
      '--name',
      name,
      '--tag',
      tag,
      '--release-repo',
      repo,
      '--desc',
      pkgMeta.desc,
      '--homepage',
      `https://github.com/${repo}`,
      '--license',
      pkgMeta.license,
      ...shaArgs,
      '--out',
      formulaPath,
    ],
    { cwd: root, env, inherit: true },
  )
  return { ok: true, dryRun: false, formulaPath, assetsDir }
}

function configureBotGitAuth(
  exec: NonNullable<PublishBrewCiDeps['exec']>,
  token: string,
  env: NodeJS.ProcessEnv,
): void {
  exec('git', ['config', '--global', 'user.name', 'vowen-bot[bot]'], { env })
  exec(
    'git',
    [
      'config',
      '--global',
      'user.email',
      'vowen-bot[bot]@users.noreply.github.com',
    ],
    { env },
  )
  exec(
    'git',
    [
      'config',
      '--global',
      `url.https://x-access-token:${token}@github.com/.insteadOf`,
      'https://github.com/',
    ],
    { env },
  )
}

function parseTapMode(rawMode: string | undefined): 'pr' | 'push' {
  if (rawMode === undefined || rawMode === '' || rawMode === 'pr') {
    return 'pr'
  }
  if (rawMode === 'push') {
    return 'push'
  }
  throw new Error(`MODE must be "pr" or "push", got "${rawMode}"`)
}

function readPublishTapEnv(
  env: NodeJS.ProcessEnv,
  dryRun = false,
): {
  repo: string
  tag: string
  name: string
  tap: string
  mode: 'pr' | 'push'
  assetsDir: string
  formulaPath: string
} {
  const repo = env['REPO'] ?? env['GITHUB_REPOSITORY'] ?? 'aiahpkg/aiah'
  const tag = env['TAG'] ?? (dryRun ? 'v0.0.0' : '')
  const name = env['NAME'] ?? 'aiah'
  const tap = env['TAP'] ?? (dryRun ? 'aiahpkg/homebrew-tap' : '')
  const mode = parseTapMode(env['MODE'])
  const assetsDir = env['BREW_ASSETS_DIR'] ?? '/tmp/brew-assets'
  const formulaPath = path.join(assetsDir, `${name}.rb`)
  return { repo, tag, name, tap, mode, assetsDir, formulaPath }
}

function assertTapMainBranchExists(
  exec: NonNullable<PublishBrewCiDeps['exec']>,
  tap: string,
  env: NodeJS.ProcessEnv,
): void {
  try {
    const raw = exec('gh', ['api', `/repos/${tap}/git/ref/heads/main`], { env })
    const refData = JSON.parse(raw) as { ref?: unknown } | unknown[]
    if (Array.isArray(refData) || refData.ref !== 'refs/heads/main') {
      throw new Error(`Expected refs/heads/main on ${tap}`)
    }
  } catch (error) {
    const detail = extractStderr(error)
    throw new Error(
      `Tap repository ${tap} has no "main" branch yet (${detail}). Refusing to push an orphan PR branch in mode=pr; initialize "main" (for example with a README) or bootstrap the first release with --mode push.`,
    )
  }
}

export function publishTapStep(
  env: NodeJS.ProcessEnv = process.env,
  options: {
    readonly dryRun?: boolean | undefined
    readonly root?: string | undefined
  } = {},
  deps: PublishBrewCiDeps = {},
): {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly tap: string
  readonly mode: 'pr' | 'push'
  readonly formulaPath: string
} {
  const root = options.root ?? REPO_ROOT
  const cfg = readPublishTapEnv(env, Boolean(options.dryRun))
  if (!cfg.tap) {
    throw new Error('TAP is required in owner/repo format for publish-tap')
  }
  validateBrewInputs(cfg)
  if (options.dryRun) {
    return {
      ok: true,
      dryRun: true,
      tap: cfg.tap,
      mode: cfg.mode,
      formulaPath: cfg.formulaPath,
    }
  }
  const token = env['GH_TOKEN']
  if (!token) {
    throw new Error(`Failed to mint GitHub App bot token for ${cfg.tap}`)
  }
  const exec = deps.exec ?? defaultExec
  if (cfg.mode === 'pr') {
    assertTapMainBranchExists(exec, cfg.tap, env)
  }
  const pkgMeta = readPackageFormulaMeta(root)
  configureBotGitAuth(exec, token, env)
  const shaArgs = collectPlatformShaArgs(cfg.assetsDir, cfg.name)
  exec(
    process.execPath,
    [
      '.vowen/scripts/publish/brew.mts',
      '--name',
      cfg.name,
      '--tag',
      cfg.tag,
      '--release-repo',
      cfg.repo,
      '--desc',
      pkgMeta.desc,
      '--homepage',
      `https://github.com/${cfg.repo}`,
      '--license',
      pkgMeta.license,
      ...shaArgs,
      '--formula-file',
      cfg.formulaPath,
      '--tap',
      cfg.tap,
      ...(cfg.mode === 'pr' ? ['--pr'] : []),
      '--apply',
    ],
    { cwd: root, env, inherit: true },
  )
  return {
    ok: true,
    dryRun: false,
    tap: cfg.tap,
    mode: cfg.mode,
    formulaPath: cfg.formulaPath,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for publish-brew.yml: verify immutable release, render formula, parse tap coordinates, and publish to Homebrew tap.',
  help: [
    'Usage: node scripts/ci/publish-brew.mts <verify-release|render-formula|parse-tap|publish-tap> [--dry-run] [--json]',
    '',
    'Options:',
    '  --dry-run  Validate inputs and emit planned action without mutating GitHub or tap',
    '  --json     Emit machine-readable JSON output',
  ].join('\n'),
  category: 'release',
  tags: ['ci', 'homebrew', 'brew', 'release', 'formula', 'tap'],
  examples: [
    'node scripts/ci/publish-brew.mts verify-release --dry-run --json',
    'node scripts/ci/publish-brew.mts render-formula --dry-run --json',
  ],
  json: 'native',
  mutates: true,
}

function writeOut(value: unknown, json: boolean, human: string): void {
  process.stdout.write(
    json ? `${JSON.stringify(value, null, 2)}\n` : `${human}\n`,
  )
}

function main(): void {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { positionals, values } = parseArgs({
    args,
    options: {
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: true,
  })
  const sub = positionals[0]
  const dryRun = values['dry-run']
  if (!sub && dryRun) {
    writeOut(
      {
        ok: true,
        dryRun: true,
        subcommands: [
          'verify-release',
          'render-formula',
          'parse-tap',
          'publish-tap',
        ],
      },
      values.json,
      'Dry-run publish-brew CI helper (subcommands: verify-release, render-formula, parse-tap, publish-tap).',
    )
    return
  }
  if (sub === 'verify-release') {
    const res = verifyImmutableReleaseStep(process.env, { dryRun })
    writeOut(
      res,
      values.json,
      `Verified published GitHub Release ${res.tag} (isImmutable=${String(res.isImmutable ?? 'dry-run')}).`,
    )
    return
  }
  if (sub === 'render-formula') {
    const res = renderFormulaStep(process.env, { dryRun })
    writeOut(res, values.json, `Rendered Homebrew formula: ${res.formulaPath}`)
    return
  }
  if (sub === 'parse-tap') {
    const tap = process.env['TAP'] || (dryRun ? 'aiahpkg/homebrew-tap' : '')
    const coords = parseTapCoordinates(tap)
    if (process.env['GITHUB_OUTPUT'] && !dryRun) {
      appendFileSync(
        process.env['GITHUB_OUTPUT'],
        `owner=${coords.owner}\nrepo=${coords.repo}\n`,
      )
    }
    writeOut(
      { ok: true, dryRun, ...coords },
      values.json,
      `Parsed tap ${coords.owner}/${coords.repo}`,
    )
    return
  }
  if (sub === 'publish-tap') {
    const res = publishTapStep(process.env, { dryRun })
    writeOut(
      res,
      values.json,
      `Published ${res.formulaPath} to ${res.tap} (mode=${res.mode}, dryRun=${res.dryRun}).`,
    )
    return
  }
  throw new Error(
    `Unknown subcommand "${sub ?? ''}". Expected verify-release, render-formula, parse-tap, or publish-tap.`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
